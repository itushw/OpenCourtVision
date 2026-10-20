#!/usr/bin/env python3
"""Framing-check bench on the 17 Oct match (PRIVATE data, read-only; only aggregate numbers are written to the repo).

    python benchmarks/framing_check_17oct.py --data /workspace/pw/fc17 --det rfn384 --out benchmarks/results/framing_check_17oct.json

--data holds frames/NNN.jpg (640 px proxies of the detbench frames), frameset.json (per-frame court fit, view id) and
dets_<family>.json (person boxes at 4K). Cases:
  clean        lock on a point's first bench frame, check its other frames (same point, seconds apart: camera unmoved)
  real_move    frames of a view checked against the lock of the previous view (the phone really was moved on 17 Oct)
  synthetic    lock on the frame, check one random warp of it (shift / rotate / zoom / zoom_out / tilt / squash, random
               magnitude); truth = A @ H exactly
  team_removed lock on the frame; far or near players' boxes removed (the team is not in the picture / not detected)
  drift_scan   (not scored) every frame against the first frame of its view: how far the phone wandered during the match
Per warning: precision / recall / F1 over the cases where that warning is scored, plus per-frame latency (1 thread).
"""
import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from opencourtvision.framing import CHECK, FramingChecker, drift_px, geometry_warnings, normalise_H  # noqa: E402
from opencourtvision.framing.check import players_by_side  # noqa: E402
from opencourtvision.framing.synth import apply_warp, warp_matrix  # noqa: E402

SIZE = (640, 360)
KINDS = ("shift", "rotate", "zoom", "zoom_out", "tilt", "squash")
WARN = ("camera_moved", "court_cut_off", "too_low_or_tilted", "far_team_missing", "near_team_missing", "corner_out")
CORNER_NAMES = ("near_left", "near_right", "far_right", "far_left")


def load(data, det, conf):
    import cv2
    fs = json.load(open(os.path.join(data, "frameset.json")))
    sx = SIZE[0] / fs["width"]
    S = np.diag([sx, sx, 1.0])
    raw = json.load(open(os.path.join(data, f"dets_{det.split('_')[0] if det.startswith('rfn') else 'vision'}.json")))["dets"][det]
    frames = []
    for f in fs["frames"]:
        if not f.get("view_ok", True): continue
        img = cv2.imread(os.path.join(data, "frames", f"{f['id']:03d}.jpg"), cv2.IMREAD_GRAYSCALE)
        if img is None: continue
        b = np.array([d[:5] for d in raw.get(str(f["id"]), []) if d[4] >= conf and (len(d) < 6 or d[5] == 1)], float).reshape(-1, 5)
        b[:, :4] *= sx
        frames.append(dict(id=f["id"], seg=f["seg"], t=f["t"], view=f["view"], img=img, H=normalise_H(S @ np.linalg.inv(np.array(f["H_img2court"]))), boxes=b))
    return sorted(frames, key=lambda x: x["t"])


def truth_geom(H):
    w, cut, info = geometry_warnings(H, SIZE)
    return set(w), set(cut["corners"])


class Score:
    def __init__(self): self.c = {w: dict(tp=0, fp=0, fn=0, tn=0) for w in WARN}; self.by_case = {}

    def add(self, case, w, truth, pred):
        k = ("tp" if pred else "fn") if truth else ("fp" if pred else "tn")
        self.c[w][k] += 1
        self.by_case.setdefault(case, {w2: dict(tp=0, fp=0, fn=0, tn=0) for w2 in WARN})[w][k] += 1

    @staticmethod
    def prf(d):
        p = d["tp"] / (d["tp"] + d["fp"]) if d["tp"] + d["fp"] else None
        r = d["tp"] / (d["tp"] + d["fn"]) if d["tp"] + d["fn"] else None
        f = 2 * p * r / (p + r) if p and r else None
        rnd = lambda x: None if x is None else round(x, 3)
        return dict(precision=rnd(p), recall=rnd(r), f1=rnd(f), **d)


def main():
    import cv2
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--det", default="rfn384"); ap.add_argument("--conf", type=float, default=0.5)
    ap.add_argument("--motion", default=None); ap.add_argument("--out", default=None); ap.add_argument("--seed", type=int, default=17); ap.add_argument("--reps", type=int, default=2)
    a = ap.parse_args()
    cv2.setNumThreads(1)
    rng = np.random.default_rng(a.seed)
    fr = load(a.data, a.det, a.conf)
    views = []
    for f in fr:
        if not views or views[-1] != f["view"]: views.append(f["view"])
    ref = {}
    for f in fr: ref.setdefault(f["view"], f)
    prev = {v: views[i - 1] for i, v in enumerate(views) if i}
    thr = CHECK["DRIFT_FRAC"] * float(np.hypot(*SIZE))
    sc = Score(); lat = []; lat_geo = []; amb = 0; n_cases = {}
    pp = dict(MOTION=a.motion) if a.motion else None
    checkers = {v: FramingChecker(SIZE, p=pp).lock(ref[v]["img"], ref[v]["H"]) for v in ref}

    def run(case, fc, img, boxes, H_true, team_truth=None, score_moved=True):
        nonlocal amb
        t0 = time.perf_counter(); v = fc.check(img, boxes, live=False); lat.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter(); fc.check(img, boxes, live=False, track=False); lat_geo.append(1000 * (time.perf_counter() - t0))
        n_cases[case] = n_cases.get(case, 0) + 1
        d = drift_px(fc.H_lock, H_true, SIZE)
        if score_moved:
            if 0.5 * thr < d < 2.0 * thr: amb += 1          # ambiguous band around the threshold: not scored
            else: sc.add(case, "camera_moved", d >= 2.0 * thr, "camera_moved" in v.warnings)
        g, gc = truth_geom(H_true)
        for w in ("court_cut_off", "too_low_or_tilted"):
            sc.add(case, w, w in g, w in v.warnings)
        for c in CORNER_NAMES:                       # which corner is out: the part the hint depends on
            sc.add(case, "corner_out", c in gc, c in v.cut.get("corners", []))
        if team_truth is not None:
            for side in ("far", "near"):
                # a team whose half is mostly out of frame is reported as court_cut_off by design; skip those
                if v.info["half_visible"][side] < CHECK["HALF_VISIBLE_MIN"]: continue
                sc.add(case, f"{side}_team_missing", side in team_truth, f"{side}_team_missing" in v.warnings)
        return v

    own = lambda f: FramingChecker(SIZE, p=pp).lock(f["img"], f["H"])
    by_seg = {}
    for f in fr: by_seg.setdefault(f["seg"], []).append(f)
    for seg, fs in by_seg.items():
        fs = sorted(fs, key=lambda x: x["t"])
        fc = own(fs[0])
        for f in fs[1:]:
            if abs(f["t"] - fs[0]["t"]) <= 10.0 and f["view"] == fs[0]["view"]:
                run("clean", fc, f["img"], f["boxes"], fs[0]["H"], team_truth=set())
    drift_scan = []
    for f in fr:
        d = checkers[f["view"]].check(f["img"], f["boxes"], live=False)
        drift_scan.append(dict(t=round(f["t"]), view=f["view"], drift_px=d.drift_px))
        if f["view"] in prev and f is not ref[f["view"]]:
            run("real_move", checkers[prev[f["view"]]], f["img"], f["boxes"], f["H"], team_truth=None)
        fc = own(f)
        for _ in range(a.reps):
            kind = KINDS[int(rng.integers(len(KINDS)))]; mag = float(rng.uniform(0.0, 1.0))
            A = warp_matrix(kind, SIZE, mag, rng)
            img2, H2, b2 = apply_warp(f["img"], f["H"], f["boxes"], A, SIZE)
            run(f"synthetic_{kind}", fc, img2, b2, H2, team_truth=None)
        side_of = []
        if len(f["boxes"]):
            from opencourtvision.framing.check import NET_Y, _proj
            c, _ = _proj(np.linalg.inv(f["H"]), np.c_[(f["boxes"][:, 0] + f["boxes"][:, 2]) / 2, f["boxes"][:, 3]])
            side_of = np.where(c[:, 1] >= NET_Y, "far", "near")
        for side in ("far", "near"):
            keep = np.array([s != side for s in side_of], bool) if len(side_of) else np.zeros(0, bool)
            run("team_removed", fc, f["img"], f["boxes"][keep] if len(keep) else f["boxes"], f["H"], team_truth={side}, score_moved=False)

    # detector-side truth check on clean frames: how often does the detector itself see 2 + 2 in the zone
    full = sum(1 for f in fr if (lambda c: c["far"] >= 2 and c["near"] >= 2)(players_by_side(f["H"], f["boxes"])))
    res = dict(schema="vamos.bench.framing_check.v1", motion=checkers[views[0]].p["MOTION"], data="17 Oct doubles, detbench frames (PRIVATE; numbers only)", frames=len(fr),
               views=views, detector=a.det, conf=a.conf, seed=a.seed, reps=a.reps, size=list(SIZE), params=CHECK,
               drift_threshold_px=round(thr, 2), ambiguous_drift_cases_unscored=amb, cases=n_cases,
               detector_sees_2plus2=round(full / len(fr), 3),
               drift_scan=dict(per_view_max_px={str(v): max((x["drift_px"] or 0) for x in drift_scan if x["view"] == v) for v in ref},
                               frames_over_threshold=sum(1 for x in drift_scan if (x["drift_px"] or 0) > thr), of=len(drift_scan),
                               first_over_threshold_s={str(v): next((x["t"] for x in drift_scan if x["view"] == v and (x["drift_px"] or 0) > thr), None) for v in ref}),
               overall={w: Score.prf(sc.c[w]) for w in WARN},
               by_case={c: {w: Score.prf(d) for w, d in v.items() if sum(d.values())} for c, v in sc.by_case.items()},
               latency_ms=dict(full_median=round(statistics.median(lat), 2), full_p95=round(float(np.percentile(lat, 95)), 2),
                               geometry_only_median=round(statistics.median(lat_geo), 3), threads=1, cpu=os.uname().machine,
                               frame=f"{SIZE[0]}x{SIZE[1]} gray"))
    s = json.dumps(res, indent=1)
    print(json.dumps({c: v.get("camera_moved") for c, v in res["by_case"].items()}))
    if a.out:
        open(a.out, "w").write(s + "\n")
    print(json.dumps(dict(overall=res["overall"], latency=res["latency_ms"], cases=n_cases, amb=amb, det2p2=res["detector_sees_2plus2"]), indent=1))


if __name__ == "__main__":
    main()
