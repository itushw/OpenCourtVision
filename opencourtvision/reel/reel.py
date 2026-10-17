"""Ball-follow 9:16 reel from a moments config (JSON). See examples/reel_moments.example.json.

Per moment: detect + track the ball -> crop path -> sendcmd-driven crop on the source -> 1080x1920 with
0.5x slow-mo ramps at contact times and captions. Then concat (video copy) + audio polish (hit-transient
emphasis, loudness) -> final mp4. Also writes ball_stats.json and ball_debug_sheet.jpg in the work dir.
"""
import json
import os
import subprocess

import cv2
import numpy as np

from ..ffmpeg import default_font, ffmpeg_bin, fontfile_opt, is_macos
from . import ball


def _esc(s):
    return str(s).replace("'", "\u2019")  # a straight quote would end the quoted drawtext value


def resolve_moments(cfg, rallies):
    def hits_in(a, b):
        return [t for r in rallies for t in r["times"] if a <= t <= b]

    def snap(t):  # cut on a hit: start 0.12 s before the first hit at/after t
        h = hits_in(t, t + 3)
        return (h[0] - 0.12) if h else t

    out = []
    for m in cfg["moments"]:
        a = snap(m["start"]) if m.get("snap") and rallies else m["start"]
        out.append(dict(name=m["name"], a=a, b=m["end"], ramps=m.get("ramps", []), caption=m.get("caption", ""),
                        punch=m.get("punch", False), title=m.get("title", False), end_card=m.get("end_card", False)))
    return out


def build(cfg, work, out=None, tracknet_dir=None):
    src = os.path.abspath(cfg["source"])
    out = os.path.abspath(out or cfg["output"])
    os.makedirs(work, exist_ok=True)
    rallies = json.load(open(cfg["rallies"])) if cfg.get("rallies") else []
    font = cfg.get("font") or default_font()
    FF = ffmpeg_bin()
    SW, SH = cfg.get("source_size", [3840, 2160])
    AW, AH = 1280, 720
    S = SW / AW
    CW0 = cfg.get("crop_width", int(round(SH * 9 / 16 / 2) * 2))  # 1215 px default window for 2160p sources
    if "crop_width" not in cfg and SH == 2160:
        CW0 = 1215
    FPS = cfg.get("fps", 60)
    SLOW = cfg.get("slow", 0.5)
    PRE, POST = 0.35, 0.45
    hw = cfg.get("hwaccel", ball.default_hwaccel())
    vcodec = cfg.get("vcodec", "h264_videotoolbox" if is_macos() else "libx264")
    tn = ball.TrackNet(tracknet_dir) if tracknet_dir else None
    title, end = cfg.get("title", ""), cfg.get("end_card", {})

    stats = {"frames": 0, "ball_frames": 0, "ball_in_crop": 0}
    dbg, segs = [], []
    for k, m in enumerate(resolve_moments(cfg, rallies)):
        name, a, b, ramps, cap, punch = m["name"], m["a"], m["b"], m["ramps"], m["caption"], m["punch"]
        cands, act, fd, small = ball.detect(ball.decode(src, a, b, AW, AH, FPS, hw), a, FPS, [a + (b - a) * 0.5], keep_small=tn is not None)
        hsv_pos = ball.track(cands, AW, AH)
        n = len(hsv_pos)
        if n == 0:
            raise RuntimeError(f"moment {name}: no frames decoded")
        tn_pos = tn.run(small) if tn else np.full((n, 2), np.nan)
        small = None
        pos = np.where(np.isnan(tn_pos), hsv_pos, tn_pos)  # fuse: TrackNet first, HSV fills gaps
        hd, td, fdz = ~np.isnan(hsv_pos[:, 0]), ~np.isnan(tn_pos[:, 0]), ~np.isnan(pos[:, 0])
        both = hd & td
        agree = float(np.mean(np.hypot(*(hsv_pos[both] - tn_pos[both]).T) < 25)) if both.any() else None
        stats.setdefault("det", {})[name] = dict(hsv=round(float(hd.mean()), 3), tracknet=round(float(td.mean()), 3), fused=round(float(fdz.mean()), 3), agree_within_25px=agree)
        for key, arr in (("hsv", hd), ("tracknet", td), ("fused", fdz)):
            stats["n_" + key] = stats.get("n_" + key, 0) + int(arr.sum())
        cx, bx = ball.path(pos, act, SW / 2, S)
        ts = a + np.arange(n) / FPS
        z = ball.zoom_at(ts, ramps, punch, PRE, POST)
        cw = (np.round(CW0 / z / 2) * 2).astype(int)
        ch = (np.round(SH / z / 2) * 2).astype(int)
        x = np.clip(np.round(cx - cw / 2), 0, SW - cw).astype(int)
        y = ((SH - ch) // 2).astype(int)
        det = ~np.isnan(bx)
        inn = det & (bx >= x + 20) & (bx <= x + cw - 20)
        stats["frames"] += n
        stats["ball_frames"] += int(det.sum())
        stats["ball_in_crop"] += int(inn.sum())
        stats[name] = dict(frames=n, ball_det=round(float(det.mean()), 2), in_crop=round(inn.sum() / max(1, det.sum()), 3))
        with open(os.path.join(work, f"cmd_{name}.txt"), "w") as f:
            for i in range(n):
                f.write(f"{i / FPS:.4f} crop w {cw[i]}, crop h {ch[i]}, crop x {x[i]}, crop y {y[i]};\n")
        for dt, (i, img) in fd.items():
            im = img.copy()
            X, Wd = x[i] / S, cw[i] / S
            cv2.rectangle(im, (int(X), 0), (int(X + Wd), AH - 1), (0, 255, 255), 3)
            if det[i]:
                cv2.circle(im, (int(pos[i][0]), int(pos[i][1])), 12, (0, 0, 255), 3)
            cv2.putText(im, f'{name} t={dt:.1f} ball={"yes" if det[i] else "lost"}', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
            dbg.append(cv2.resize(im, (640, 360)))
        # render moment: crop path -> 1080x1920, ramps (slow-mo at contact), caption
        rel = [h - a for h in ramps]
        parts, cur = [], 0.0
        for h in rel:
            parts.append((cur, h - PRE, 1.0))
            parts.append((h - PRE, h + POST, SLOW))
            cur = h + POST
        parts.append((cur, b - a, 1.0))
        parts = [p for p in parts if p[1] - p[0] > 0.02]
        fc = [f"[0:v]sendcmd=f=cmd_{name}.txt,crop=w={CW0}:h={SH}:x=0:y=0:exact=1,scale=1080:1920:flags=lanczos,setsar=1,fps={FPS},split={len(parts)}"
              + "".join(f"[vs{i}]" for i in range(len(parts))),
              "[0:a]aresample=48000,asplit=" + str(len(parts)) + "".join(f"[as{i}]" for i in range(len(parts)))]
        cat = ""
        for i, (p0, p1, sp) in enumerate(parts):
            if sp == 1.0:
                fc.append(f"[vs{i}]trim={p0:.4f}:{p1:.4f},setpts=PTS-STARTPTS[v{i}]")
                fc.append(f"[as{i}]atrim={p0:.4f}:{p1:.4f},asetpts=PTS-STARTPTS[a{i}]")
            else:
                fc.append(f"[vs{i}]trim={p0:.4f}:{p1:.4f},setpts=(PTS-STARTPTS)/{sp},minterpolate=fps={FPS}:mi_mode=blend[v{i}]")
                fc.append(f"[as{i}]atrim={p0:.4f}:{p1:.4f},asetpts=PTS-STARTPTS,atempo={sp}[a{i}]")
            cat += f"[v{i}][a{i}]"
        fc.append(f"{cat}concat=n={len(parts)}:v=1:a=1[cv][ca]")

        def dt_(s, size, y, en, col="white"):
            return (f"drawtext={fontfile_opt(font)}text='{_esc(s)}':fontsize={size}:fontcolor={col}:borderw=5:bordercolor=black@0.7:"
                    f"box=1:boxcolor=black@0.45:boxborderw=22:x=(w-tw)/2:y={y}:enable='{en}'")

        txt = []
        if m["title"] and title:
            txt.append(dt_(title, 92, 330, "lt(t,1.6)"))
            if cap:
                txt.append(dt_(cap, 70, 330, "between(t,1.7,4.5)"))
        elif cap:
            txt.append(dt_(cap, 70, 330, "lt(t,2.6)"))
        if m["end_card"]:
            fo = fontfile_opt(font)
            txt = ["drawbox=x=0:y=0:w=iw:h=ih:color=black@0.45:t=fill:enable='gte(t,0.25)'"]
            for text, size, col, yy in ((end.get("top", ""), 96, "white", 780), (end.get("middle", "def."), 64, "0xF2C14E", 905),
                                        (end.get("bottom", ""), 96, "white", 1000), (end.get("score", ""), 72, "white@0.9", 1150)):
                if text:
                    txt.append(f"drawtext={fo}text='{_esc(text)}':fontsize={size}:fontcolor={col}:x=(w-tw)/2:y={yy}:enable='gte(t,0.25)'")
        fc.append("[cv]" + (",".join(txt) if txt else "null") + "[ov]")
        o = f"seg_{k:02d}_{name}.mov"
        hwa = ["-hwaccel", hw] if hw else []
        subprocess.run(["nice", "-n", "10", FF, "-nostdin", "-loglevel", "error", "-y", *hwa, "-ss", f"{a:.3f}", "-t", f"{b - a:.3f}", "-i", src,
                        "-filter_complex", ";".join(fc), "-map", "[ov]", "-map", "[ca]", "-r", str(FPS), "-c:v", vcodec, "-b:v", "13M", "-maxrate", "16M",
                        "-bufsize", "26M", "-profile:v", "high", "-pix_fmt", "yuv420p", "-c:a", "pcm_s16le", "-ar", "48000", o], check=True, cwd=work)
        segs.append(o)
        print(name, stats[name], flush=True)

    with open(os.path.join(work, "concat.txt"), "w") as f:
        f.writelines(f"file '{s}'\n" for s in segs)
    af = ("asplit[a][b];[b]highpass=f=1500,lowpass=f=6000,volume=1.8[h];"
          "[a][h]amix=inputs=2:normalize=0,loudnorm=I=-12.5:TP=-1.5:LRA=11,alimiter=limit=0.84:level=false,aresample=48000")
    subprocess.run(["nice", "-n", "10", FF, "-nostdin", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", "concat.txt", "-filter_complex", f"[0:a]{af}[ao]",
                    "-map", "0:v", "-map", "[ao]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out], check=True, cwd=work)
    if dbg:
        rows = [np.hstack(dbg[i:i + 3] + [np.zeros_like(dbg[0])] * (3 - len(dbg[i:i + 3]))) for i in range(0, len(dbg), 3)]
        cv2.imwrite(os.path.join(work, "ball_debug_sheet.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
    stats["pct_ball_frames_in_crop"] = round(100 * stats["ball_in_crop"] / max(1, stats["ball_frames"]), 1)
    stats["pct_frames_with_ball_detected"] = round(100 * stats["ball_frames"] / max(1, stats["frames"]), 1)
    for key in ("hsv", "tracknet", "fused"):
        stats["pct_detect_" + key] = round(100 * stats.get("n_" + key, 0) / max(1, stats["frames"]), 1)
    json.dump(stats, open(os.path.join(work, "ball_stats.json"), "w"), indent=1)
    print(json.dumps(stats))
    return stats
