"""Point segments and lossless rendering.

Segments are padded (lead before the first hit, tail after the last) and snapped outward to video keyframes,
so the video stream can be stream-copied (no re-encode, full 4K quality). Audio is re-encoded to AAC with
short fades to avoid clicks at the cuts.
"""
import bisect
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor

from ..ffmpeg import ffmpeg_bin, video_codec


def build_segments(R, start, KF, dur, lead=4.0, tail=2.0, merge_gap=1.0):
    """Rallies (>= 2 hits) plus isolated loud single hits (possible aces / serve winners, flagged serve_only)."""
    G = [r for r in R if r["t0"] >= start - 0.01 and r["amax"] >= 16 and (r["hits"] >= 2 or (r["amax"] >= 20 and r["pause_before"] >= 8))]
    segs = []
    for r in G:
        a, b = r["t0"] - lead, r["t1"] + tail
        if segs and a < segs[-1]["b"] + merge_gap:
            segs[-1]["b"] = b
            segs[-1]["rallies"].append(r)
        else:
            segs.append(dict(a=a, b=b, rallies=[r]))
    for s in segs:
        s["A"] = KF[max(0, bisect.bisect_right(KF, s["a"]) - 1)]
        i = bisect.bisect_left(KF, s["b"])
        s["B"] = KF[i] if i < len(KF) else dur
        s["hits"] = sum(r["hits"] for r in s["rallies"])
        s["fault_like"] = s["hits"] <= 2 and s["rallies"][-1]["pause_after"] < 20
        s["serve_only"] = s["hits"] == 1
    for i, s in enumerate(segs):
        s["gap_after"] = segs[i + 1]["A"] - s["B"] if i + 1 < len(segs) else 0
    return segs


def _tag(video):
    # QuickTime-friendly tag for HEVC sources (e.g. 4K phone/SwingVision footage); left alone for other codecs.
    return ["-tag:v", "hvc1"] if video_codec(video) == "hevc" else []


def cut_segment(video, s, out, tag=None):
    d = s["B"] - s["A"]
    tag = _tag(video) if tag is None else tag
    subprocess.run([ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-y", "-ss", f"{s['A']:.6f}", "-i", video, "-t", f"{d:.6f}",
                    "-map", "0:v:0", "-map", "0:a:0", "-c:v", "copy", *tag, "-c:a", "aac", "-b:a", "256k",
                    "-af", f"afade=t=in:d=0.2,afade=t=out:st={max(0, d - 0.2):.3f}:d=0.2",
                    "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", out], check=True)
    return out


def concat(files, listfile, out, tag=()):
    with open(listfile, "w") as f:
        f.writelines(f"file '{os.path.abspath(p)}'\n" for p in files)
    subprocess.run([ffmpeg_bin(), "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", listfile,
                    "-c", "copy", *tag, "-movflags", "+faststart", out], check=True)


def render(video, segs, hl, workdir, outdir, name="Match", threads=3):
    """Cut every segment (cached in workdir/segs) and write '<name> - points only 4K.mp4' and '<name> - highlights 4K.mp4'."""
    sd = os.path.join(workdir, "segs")
    os.makedirs(sd, exist_ok=True)
    os.makedirs(outdir, exist_ok=True)
    t0 = time.time()
    tag = _tag(video)

    def cut(i):
        s = segs[i]
        o = os.path.join(sd, f"p{i + 1:03d}_{s['A']:.3f}.mp4")
        if not os.path.exists(o):
            cut_segment(video, s, o, tag)
        return o

    with ThreadPoolExecutor(threads) as ex:
        files = list(ex.map(cut, range(len(segs))))
    for title, idx in ((f"{name} - points only 4K.mp4", range(len(segs))), (f"{name} - highlights 4K.mp4", hl)):
        concat([files[i] for i in idx], os.path.join(workdir, "concat.txt"), os.path.join(outdir, title), tag)
    return round(time.time() - t0, 1)
