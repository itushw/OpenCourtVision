"""Engine call for the app's record screen: one session per recording, about one check per second.

    from opencourtvision.framing.api import FramingSession
    s = FramingSession()                                         # 640x360 check frame, doubles
    s.setup(frame, court_corners=[(x, y)] * 4)                   # the setup tap (near-left, near-right, far-right, far-left)
    r = s.check(frame, person_boxes)                             # ~1 Hz before and during recording
    r["status"], r["fix"], r["checks"]                           # "ok" | "warn", one plain-language fix, five checks
    s.relock(frame)                                              # user tapped Re-lock after the phone moved

frame: any size, gray or BGR (it is downscaled to the check size here). court_corners and person boxes are in that
frame's pixels. Person boxes come from any detector (Apple Vision human rectangles on iPhone, RF-DETR Nano on the Mac):
x0, y0, x1, y1[, conf]. The session keeps the setup frame and the court fit in memory only; nothing is written, and no
face, pose or identity feature is computed (boxes only).

Result (schema vamos.framing.v1, JSON-safe):
    status   "ok" | "warn"   (warn when any check warns)
    fix      the one fix to show now, or None
    checks   {steady, baselines, lines, level, players: {status, fix}}
    counts   players seen per half {near, far}
    drift_px camera drift from the setup frame, in check-frame px (None before setup)
    ms       time this check took
When #28 (opencourtvision.api) lands, it re-exports FramingSession as api.framing_session.
"""
import time

import numpy as np

from .check import FramingChecker, normalise_H

SCHEMA = "vamos.framing.v1"
SIZE = (640, 360)
LIVE = dict(WINDOW=5, DEBOUNCE=2)      # at ~1 Hz: team presence over 5 s; a warning must hold 2 checks (~2 s)


def _small(frame, size):
    import cv2
    g = np.asarray(frame)
    if g.ndim == 3: g = cv2.cvtColor(g, cv2.COLOR_BGR2GRAY)
    s = size[0] / g.shape[1]
    out = g if g.shape[1] == size[0] and g.shape[0] == size[1] else cv2.resize(g, size, interpolation=cv2.INTER_AREA)
    return out, s


def court_H_from_corners(corners):
    """Four tapped doubles-court corners (near-left, near-right, far-right, far-left; image px) -> H court m -> image px."""
    from ..pose.court import COURT_L, COURT_W, homography
    return normalise_H(homography([(0, 0), (COURT_W, 0), (COURT_W, COURT_L), (0, COURT_L)], [tuple(map(float, c)) for c in corners]))


class FramingSession:
    def __init__(self, size=SIZE, players_per_side=2, p=None):
        self.size = tuple(size); self.pps = players_per_side
        self.p = {**LIVE, **(p or {})}
        self.fc = None; self.scale = 1.0

    def setup(self, frame, court_corners=None, H=None):
        """Lock the setup frame and its court fit (from the 4-corner tap, or a given H court -> frame px)."""
        g, s = _small(frame, self.size)
        Hf = court_H_from_corners(court_corners) if H is None else normalise_H(H)
        self.scale = s
        self.fc = FramingChecker(self.size, self.pps, self.p).lock(g, np.diag([s, s, 1.0]) @ Hf)
        return self.check(frame, None, _first=True)

    def relock(self, frame):
        """Accept the camera where it is now: the tracked fit becomes the new setup fit."""
        if self.fc is None: raise RuntimeError("call setup() first")
        g, s = _small(frame, self.size)
        Hn, _ = self.fc.estimate_H(g)
        self.fc.lock(g, Hn if Hn is not None else self.fc.H_lock)
        return self.check(frame, None, _first=True)

    def check(self, frame, person_boxes=None, _first=False):
        if self.fc is None: raise RuntimeError("call setup() first")
        t0 = time.perf_counter()
        g, s = _small(frame, self.size)
        b = None
        if person_boxes is not None and np.size(person_boxes):
            b = np.asarray(person_boxes, float).reshape(len(person_boxes), -1).copy(); b[:, :4] *= s
        v = self.fc.check(g, b, live=not _first, track=not _first)
        warn = any(c["status"] == "warn" for c in v.checks.values())
        return dict(schema=SCHEMA, status="warn" if warn else "ok", fix=v.fix, checks=v.checks, counts=v.counts,
                    drift_px=v.drift_px, ms=round(1000 * (time.perf_counter() - t0), 1))
