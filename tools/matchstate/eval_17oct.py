"""Eval match-state / one-tap keep-gate on the 17 Oct labels (fixture-safe; summary only).

  python tools/matchstate/eval_17oct.py [--labels PATH] [--out PATH]

Labels: --labels PATH or $OCV_LABELS_17OCT (private, kept outside git); without either it runs on the synthetic
labels from tests/synth_labels.py (101 point + 65 non_point).
Audio hits optional via --prelabels (contacts); without them, hit features are empty and
rules that need rhythm degrade gracefully.
"""
import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from opencourtvision.matchstate.classify import (  # noqa: E402
    FEAT,
    Seg,
    fit_ridge,
    predict_batch,
    score_signals,
    vec,
)


def load_segs(labels_path, prelabels_path=None):
    raw = json.load(open(labels_path))
    pts = raw["points"] if isinstance(raw, dict) else raw
    hits_all = []
    match_end = None
    file_dur = max(p["end"] for p in pts)
    if prelabels_path and os.path.exists(prelabels_path):
        PL = json.load(open(prelabels_path))
        hits_all = sorted(c["t"] for r in PL.get("rallies", []) for c in r.get("contacts", []))
        file_dur = max(file_dur, hits_all[-1] if hits_all else file_dur)
    # proxy match end: last labelled point's end
    last_pt = max((p for p in pts if p.get("kind") == "point"), key=lambda p: p["end"], default=None)
    match_end = last_pt["end"] if last_pt else None
    segs = []
    for p in pts:
        h = [t for t in hits_all if p["start"] - 0.05 <= t <= p["end"] + 0.05]
        segs.append(Seg(
            idx=int(p["idx"]), start=float(p["start"]), end=float(p["end"]),
            kind=p.get("kind"), winner=p.get("winner"), server=p.get("server"),
            score_before=p.get("score_before"), hits=h, file_dur=file_dur, match_end_s=match_end,
        ))
    segs.sort(key=lambda s: s.start)
    return segs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=os.environ.get("OCV_LABELS_17OCT"))
    ap.add_argument("--prelabels")
    ap.add_argument("--out", default=os.path.join(ROOT, "benchmarks/results/matchstate_17oct.json"))
    a = ap.parse_args()
    if not a.labels:                      # private labels never live in git: fall back to the synthetic test labels
        import tempfile
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        from synth_labels import write_synthetic_point_labels
        a.labels = write_synthetic_point_labels(os.path.join(tempfile.mkdtemp(), "labels.json"))
    segs = load_segs(a.labels, a.prelabels)
    sig = score_signals(segs)

    # fit ridge on first half indices, test on second (by time order)
    # time-order split on full-sequence features
    full = predict_batch(segs)
    X = np.stack([vec(r["features"]) for r in full])
    y = np.array([1.0 if s.kind == "point" else 0.0 for s in segs])
    # time-order split
    n = len(segs)
    tr = np.arange(n) < n // 2
    te = ~tr
    w = fit_ridge(X[tr], y[tr], lam=0.5)
    # choose thresh to keep point recall >= 0.98 on train
    p_tr = 1 / (1 + np.exp(-np.clip(np.c_[X[tr], np.ones(tr.sum())] @ w, -30, 30)))
    thresh = 0.05
    best = None
    for t in np.linspace(0.02, 0.7, 35):
        rec = ((p_tr >= t) & (y[tr] >= 0.5)).sum() / max(1, (y[tr] >= 0.5).sum())
        rej = ((p_tr < t) & (y[tr] < 0.5)).sum() / max(1, (y[tr] < 0.5).sum())
        # require >= 0.98 point recall on train; maximise non-point rejection
        if rec >= 0.98 and (best is None or rej > best[0]):
            best = (rej, float(t))
    if best:
        thresh = best[1]
    p_te = 1 / (1 + np.exp(-np.clip(np.c_[X[te], np.ones(te.sum())] @ w, -30, 30)))
    keep = p_te >= thresh
    yt = y[te]
    tp = int(((keep) & (yt >= 0.5)).sum()); fn = int(((~keep) & (yt >= 0.5)).sum())
    tn = int(((~keep) & (yt < 0.5)).sum()); fp = int(((keep) & (yt < 0.5)).sum())
    n_pt = max(1, int((yt >= 0.5).sum()))
    model = dict(
        split="time_order_half",
        thresh=thresh,
        point_recall=round(tp / n_pt, 3),
        false_reject_points=fn,
        nonpoint_reject_rate=round(tn / max(1, int((yt < 0.5).sum())), 3),
        false_keep_nonpoints=fp,
        taps_per_100=round(100.0 * (fn + fp) / n_pt, 1),
        n_test=int(te.sum()),
        feat_names=list(FEAT),
    )
    # challenge notes
    challenge = {
        "serve_ritual": "Strong prior when pause_before is long + first hit is a serve; alone keeps too many casual feeds. Need toss/receiver pose (EU) or audio 'ready' — partial in US.",
        "formation_doubles": "Needs 4-player ID gate (§2.5.1); until then duration+hit-count is a weak proxy and over-keeps.",
        "server_rotation": "Useful consistency check once score/server are trusted; circular with PW. Use as soft prior only.",
        "cooperative_rhythm": "Best single rejector of continuous warm-up (high cover_frac) vs discrete points; measured in score_signals.",
        "between_point_behaviour": "Changeover gaps (>=60s) are precise but rare; ball-collection needs player tracks.",
        "audio_callouts": "Currently weak on 17 Oct (0 recognised callouts historically); still worth a keyword spotter.",
        "score_state_post_match": "After decoded match end, default post_match — high precision, needs working score decoder.",
    }
    out = dict(
        schema="ocv.matchstate_17oct.v1",
        n_segments=len(segs),
        n_points=sum(s.kind == "point" for s in segs),
        n_non_points=sum(s.kind == "non_point" for s in segs),
        signal_ablation=sig,
        ridge_model=model,
        challenge=challenge,
        priority="after point-winner calibration; before tracker opts",
    )
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(dict(signal_ablation={k: v for k, v in sig.items()}, ridge=model), indent=2))


if __name__ == "__main__":
    main()
