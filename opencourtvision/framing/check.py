"""Framing checker core (pure numpy + OpenCV ORB via ball.geometry.transfer_homography; no learned model).

Coordinates: court metres as in pose.court (x across from the near-left doubles sideline 0..10.97, y from the near
baseline 0..23.77, net at 11.885). H maps court -> image px of the checked frame.

Verdicts (priority order; every active one is listed in Verdict.warnings, the first is Verdict.verdict):
  camera_moved       court fit drifted more than DRIFT_FRAC of the frame diagonal from the fit locked at setup
  court_cut_off      a court corner / line is outside the frame (Verdict.cut lists which corners and sides)
  too_low_or_tilted  horizon roll > ROLL_DEG, or the far half too foreshortened (phone too low) for far-court calls
  far_team_missing   fewer than players_per_side people standing in the far half / near half over the last WINDOW
  near_team_missing  frames (live), or in this frame (single-frame call)
  ok
"""
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from ..pose.court import COURT_L, COURT_W

NET_Y = COURT_L / 2
CHECK = dict(
    EDGE_FRAC=0.005,        # a corner closer than this (share of width/height) to the frame edge counts as cut off
    DRIFT_FRAC=0.01,        # camera_moved when visible court points moved > 1% of the frame diagonal (~7 px at 640x360)
    ROLL_DEG=4.0,           # horizon roll above this -> level the phone
    ELEV_MIN_DEG=3.5,       # viewing elevation at the far baseline below this -> phone too low (17 Oct setup: 5.3-5.6 deg)
    ZONE_X=(-4.0, COURT_W + 4.0), ZONE_Y=(-6.5, COURT_L + 6.5),   # play zone for counting players (excludes benches)
    WINDOW=20,              # live: frames in the team-presence window (2 s at 10 Hz)
    PRESENT_MIN=0.3,        # live: a side is present if it shows enough players in >= 30% of the window
    DEBOUNCE=3,             # live: a warning must hold this many consecutive checks before it is shown
    TEAM_MIN=1,             # a team is missing when fewer than this many of its players are seen (1 = nobody on that side)
    HALF_VISIBLE_MIN=0.5,   # a half that is mostly out of frame is reported as court_cut_off, not as a missing team
    MOTION="homography",    # drift model: "homography" (ORB + RANSAC 8-dof, sees pitch/yaw) or "similarity" (ball.geometry)
    ORB_N=1500, MIN_INLIERS=25,
)
VERDICTS = ("camera_moved", "court_cut_off", "too_low_or_tilted", "far_team_missing", "near_team_missing", "ok")
CORNERS = dict(near_left=(0.0, 0.0), near_right=(COURT_W, 0.0), far_right=(COURT_W, COURT_L), far_left=(0.0, COURT_L))
SIDES = dict(near_baseline=("near_left", "near_right"), far_baseline=("far_left", "far_right"),
             left_sideline=("near_left", "far_left"), right_sideline=("near_right", "far_right"))


def normalise_H(H):
    """Scale H so w > 0 in front of the camera (court centre), and H[2,2]-free of sign flips. DLT fits can come out with
    w < 0 everywhere, which breaks 'q[2] > 0' visibility tests."""
    H = np.asarray(H, float)
    w = (H @ np.array([COURT_W / 2, NET_Y, 1.0]))[2]
    return H / w * abs(w) / np.abs(H).max() if w != 0 else H


def _proj(H, pts):
    P = np.c_[np.asarray(pts, float), np.ones(len(pts))] @ np.asarray(H, float).T
    return P[:, :2] / P[:, 2:3], P[:, 2]


def court_corners_px(H):
    xy, w = _proj(normalise_H(H), list(CORNERS.values()))
    return {k: (tuple(xy[i]), bool(w[i] > 0)) for i, k in enumerate(CORNERS)}


def _court_grid(n=12):
    X, Y = np.meshgrid(np.linspace(0, COURT_W, n), np.linspace(0, COURT_L, 2 * n))
    return np.c_[X.ravel(), Y.ravel()]


def horizon_roll_deg(H):
    """Roll of the ground plane's vanishing line (the horizon) in degrees, independent of where the phone points."""
    a, b, _ = np.linalg.inv(normalise_H(H)).T @ np.array([0.0, 0.0, 1.0])
    ang = np.degrees(np.arctan2(-a, b))
    return float((ang + 90.0) % 180.0 - 90.0)


def far_elevation_deg(H):
    """Camera elevation seen at the far baseline centre, from foreshortening: a small ground patch looks
    sin(elevation) times shorter along the line of sight than across it. Independent of resolution and zoom."""
    c = [(COURT_W / 2, COURT_L - 0.5), (COURT_W / 2, COURT_L + 0.5), (COURT_W / 2 - 0.5, COURT_L), (COURT_W / 2 + 0.5, COURT_L)]
    xy, w = _proj(normalise_H(H), c)
    if (w <= 0).any(): return 0.0
    dy, dx = np.hypot(*(xy[1] - xy[0])), np.hypot(*(xy[3] - xy[2]))
    return float(np.degrees(np.arcsin(min(1.0, dy / max(dx, 1e-9)))))


def geometry_warnings(H, size, p=None):
    """-> (warnings list, cut dict(corners=[...], sides=[...], edges=[...]), info)."""
    p = {**CHECK, **(p or {})}
    W, Hh = size; mx, my = p["EDGE_FRAC"] * W, p["EDGE_FRAC"] * Hh
    out_c, edges = [], set()
    for k, ((u, v), front) in court_corners_px(H).items():
        if not front:
            out_c.append(k); edges.add("top" if k.startswith("far") else "bottom"); continue
        bad = False
        if u < mx: edges.add("left"); bad = True
        if u > W - mx: edges.add("right"); bad = True
        if v < my: edges.add("top"); bad = True
        if v > Hh - my: edges.add("bottom"); bad = True
        if bad: out_c.append(k)
    sides = [s for s, (a, b) in SIDES.items() if a in out_c or b in out_c]
    warn = []
    if out_c: warn.append("court_cut_off")
    roll = horizon_roll_deg(H); elev = far_elevation_deg(H)
    low = elev < p["ELEV_MIN_DEG"]
    if abs(roll) > p["ROLL_DEG"] or low: warn.append("too_low_or_tilted")
    return warn, dict(corners=out_c, sides=sides, edges=sorted(edges)), dict(roll_deg=round(roll, 2), elevation_deg=round(elev, 2),
                                                                              too_low=bool(low), tilted=bool(abs(roll) > p["ROLL_DEG"]))


def _boxes(boxes):
    """Any box list / array -> (N, >=4) float array of finite boxes (NaN rows dropped)."""
    if boxes is None or np.size(boxes) == 0: return np.zeros((0, 4))
    b = np.asarray(boxes, float)
    b = b.reshape(-1, b.shape[-1])
    return b[np.isfinite(b[:, :4]).all(1)]


def players_by_side(H, boxes, p=None):
    """Count people whose feet (box bottom centre) stand in the play zone, per half. boxes: (N, >=4) x0,y0,x1,y1[,conf]."""
    p = {**CHECK, **(p or {})}
    b = _boxes(boxes)
    if not len(b): return dict(near=0, far=0)
    feet = np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]
    Hi = np.linalg.inv(normalise_H(H))
    c, w = _proj(Hi, feet)
    ok = (w != 0) & (c[:, 0] >= p["ZONE_X"][0]) & (c[:, 0] <= p["ZONE_X"][1]) & (c[:, 1] >= p["ZONE_Y"][0]) & (c[:, 1] <= p["ZONE_Y"][1])
    return dict(near=int((ok & (c[:, 1] < NET_Y)).sum()), far=int((ok & (c[:, 1] >= NET_Y)).sum()))


def drift_px(H_a, H_b, size):
    """Mean image displacement of the court points visible in frame under H_a, between fits H_a and H_b (px)."""
    g = _court_grid()
    a, wa = _proj(normalise_H(H_a), g); b, wb = _proj(normalise_H(H_b), g)
    W, Hh = size
    vis = (wa > 0) & (wb > 0) & (a[:, 0] >= 0) & (a[:, 0] < W) & (a[:, 1] >= 0) & (a[:, 1] < Hh)
    if not vis.any(): return float("inf")
    return float(np.hypot(*(a[vis] - b[vis]).T).mean())


def _to_bgr(gray):
    g = np.asarray(gray)
    return np.repeat(g[..., None], 3, axis=2) if g.ndim == 2 else g


def _hint(warnings, cut, info, counts, pps):
    """One short instruction for the most important warning."""
    if not warnings: return "looks good"
    w = warnings[0]
    if w == "camera_moved": return "phone moved: put it back or tap re-lock"
    if w == "court_cut_off":
        e = set(cut["edges"])
        if {"left", "right"} <= e or {"top", "bottom"} <= e: return "move phone back (or switch to 0.5x)"
        if "top" in e: return "tilt up"
        if "bottom" in e: return "tilt down"
        if "left" in e: return "turn phone left"
        if "right" in e: return "turn phone right"
    if w == "too_low_or_tilted":
        if info.get("tilted"):
            return f"level the phone (rotate {abs(info['roll_deg']):.0f}° {'clockwise' if info['roll_deg'] > 0 else 'anticlockwise'})"
        return "raise phone (higher = better far-court calls)"
    if w == "far_team_missing": return "far players not in view: check the far side is in frame"
    if w == "near_team_missing": return "near players not in view: tilt down or move phone back"
    return "check framing"


@dataclass
class Verdict:
    verdict: str
    warnings: list
    hint: str
    cut: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)
    drift_px: float = None
    drift_frac: float = None
    info: dict = field(default_factory=dict)
    shown: list = field(default_factory=list)     # live: debounced warnings to actually display

    def to_dict(self):
        return dict(verdict=self.verdict, warnings=list(self.warnings), hint=self.hint, cut=self.cut, counts=self.counts,
                    drift_px=self.drift_px, drift_frac=self.drift_frac, info=self.info, shown=list(self.shown))


class FramingChecker:
    """Stateful checker: lock() at setup, check() per frame. track=False skips the drift estimate (setup screen before
    the fit is locked: geometry + players only)."""

    def __init__(self, size, players_per_side=2, p=None):
        self.size = tuple(int(v) for v in size); self.pps = int(players_per_side)
        self.p = {**CHECK, **(p or {})}
        self.H_lock = None; self.ref = None
        self.hist = deque(maxlen=self.p["WINDOW"]); self.streak = {}

    def lock(self, ref_gray, H):
        self.H_lock = normalise_H(H); self.ref = None if ref_gray is None else _to_bgr(ref_gray)
        self._ref_feat = None; self.hist.clear(); self.streak = {}
        return self

    def estimate_H(self, gray, boxes=None):
        """Current court fit from the locked frame (players masked so moving people do not vote). None if not reliable."""
        img = _to_bgr(gray)
        mask = np.full(img.shape[:2], 255, np.uint8)
        for b in _boxes(boxes):
            x0, y0, x1, y1 = (int(round(v)) for v in b[:4]); mask[max(0, y0 - 4):y1 + 4, max(0, x0 - 4):x1 + 4] = 0
        if self.p["MOTION"] == "similarity":
            from ..ball.geometry import transfer_homography
            return transfer_homography(self.ref, img, self.H_lock, mask=mask, min_inliers=self.p["MIN_INLIERS"])
        return self._orb_homography(img, mask)

    def _orb_homography(self, img, mask):
        import cv2
        if getattr(self, "_ref_feat", None) is None:
            orb = cv2.ORB_create(self.p["ORB_N"])
            g1 = cv2.cvtColor(self.ref, cv2.COLOR_BGR2GRAY)
            self._orb = orb; self._ref_feat = orb.detectAndCompute(g1, None)
        k1, d1 = self._ref_feat
        g2 = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        k2, d2 = self._orb.detectAndCompute(g2, mask)
        if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10: return None, dict(inliers=0)
        m = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d1, d2, k=2)
        good = [a for a, *b in m if b and a.distance < 0.75 * b[0].distance]
        if len(good) < self.p["MIN_INLIERS"]: return None, dict(inliers=0, matches=len(good))
        p1 = np.float32([k1[a.queryIdx].pt for a in good]); p2 = np.float32([k2[a.trainIdx].pt for a in good])
        G, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 3.0)
        n = int(inl.sum()) if inl is not None else 0
        if G is None or n < self.p["MIN_INLIERS"]: return None, dict(inliers=n, matches=len(good))
        return G @ self.H_lock, dict(inliers=n, matches=len(good))

    def check(self, gray, boxes=None, live=True, track=True):
        p = self.p; diag = float(np.hypot(*self.size))
        H = self.H_lock; d = None; moved = False; tinfo = {}
        if track and self.ref is not None:
            Hn, tinfo = self.estimate_H(gray, boxes)
            if Hn is None:
                moved = True; d = float("inf")              # the court is not where it was: treat as moved
            else:
                d = drift_px(self.H_lock, Hn, self.size); moved = d > p["DRIFT_FRAC"] * diag; H = normalise_H(Hn)
        warns, cut, info = geometry_warnings(H, self.size, p)
        counts = players_by_side(H, boxes, p)
        self.hist.append(counts)
        need = min(self.pps, p["TEAM_MIN"])
        if live and len(self.hist) >= 3:
            pres = {s: np.mean([c[s] >= need for c in self.hist]) for s in ("far", "near")}
            far_missing, near_missing = pres["far"] < p["PRESENT_MIN"], pres["near"] < p["PRESENT_MIN"]
        else:
            far_missing, near_missing = counts["far"] < need, counts["near"] < need
        # a half that is mostly out of frame already explains missing players: report the cause, not both
        from ..robust.framing import side_visible_fraction
        vis = {s: side_visible_fraction(H, self.size, s) for s in ("far", "near")}
        info["half_visible"] = {k: round(v, 3) for k, v in vis.items()}
        if far_missing and vis["far"] >= p["HALF_VISIBLE_MIN"]: warns.append("far_team_missing")
        if near_missing and vis["near"] >= p["HALF_VISIBLE_MIN"]: warns.append("near_team_missing")
        if moved: warns.insert(0, "camera_moved")
        warns = [v for v in VERDICTS if v in warns]
        for v in VERDICTS[:-1]:
            self.streak[v] = self.streak.get(v, 0) + 1 if v in warns else 0
        shown = [v for v in warns if self.streak.get(v, 0) >= p["DEBOUNCE"]] if live else list(warns)
        info.update(transfer=tinfo)
        return Verdict(verdict=warns[0] if warns else "ok", warnings=warns, hint=_hint(warns, cut, info, counts, self.pps),
                       cut=cut, counts=counts, drift_px=None if d is None else round(d, 2),
                       drift_frac=None if d is None else (round(d / diag, 5) if np.isfinite(d) else None), info=info, shown=shown)
