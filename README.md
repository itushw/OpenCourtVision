# OpenCourtVision

Multimodal tools that fuse **audio and vision** to turn a fixed-camera tennis match recording (phone on the fence,
SwingVision-style setups, or any 4K camera) into the outputs below. No single signal is trusted on its own: hits, bounces,
point boundaries and the score are only accepted when independent audio and visual evidence agree.

- **Point detection (audio + vision)**: ball-hit transients in the 1.5–6 kHz band fused with ball tracking and player movement; a point ends only when the signals agree it is over.
- **Automatic warmup / match-start detection**: finds where the continuous warmup hitting ends and the first serve starts.
- **Lossless 4K cuts**: keyframe-snapped point segments, stream-copied (no video re-encode). You get a "points only" cut and a highlights cut.
- **Highlights**: long rallies and loud crowd/player reactions, or story beats (see below).
- **Score tracking (multi-signal)**: spoken score callouts (English and Spanish) are one input alongside serve order, side and the point winner from video; disagreements are flagged, never silently fixed.
- **Ball-follow 9:16 reel**: tracks the ball and pans a vertical crop over the 4K frame, with slow-mo ramps at contact and captions. *(work in progress)*
- **Story / shot finder**: per-point excitement, a momentum curve, story beats (opener, turning point, longest rally, peak, close) and difficult-shot candidates. *(work in progress)*

Everything runs locally. The primary target is Apple Silicon (developed on an M2 Pro); the core pipeline also runs on Linux.

## Quickstart

```bash
git clone https://github.com/voantony/OpenCourtVision   # private repo, access required
cd OpenCourtVision
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[reel,dev]"          # add ".[stt]" on Apple Silicon for callout transcription
python benchmarks/run_eval.py         # generates synthetic clips and runs the detection benchmark
ocv-swingcut path/to/match.mp4 --final "6-4 6-3" --work work/ --story --render exports/
```

`work/` then holds `segments.csv`, `score_timeline.csv`, `story.json` and `swingcut_report.json`, and
`exports/` holds `Match - points only 4K.mp4` and `Match - highlights 4K.mp4`.

## Requirements

- Python 3.10+ with `numpy` and `scipy` (core). Add `opencv-python` for the reel and `mlx-whisper` for `--stt`.
- **ffmpeg / ffprobe.** We recommend a **static build** (for example from evermeet.cx or osxexperts.net for macOS arm64, or johnvansickle.com for Linux), dropped into `~/bin/ffmpeg` and `~/bin/ffprobe`. Lookup order is `$OCV_FFMPEG`/`$OCV_FFPROBE`, then `~/bin/`, then `PATH`. A static build avoids Homebrew dependency churn and gives the same filters everywhere. The pipeline needs `drawtext` (libfreetype), `loudnorm`, `minterpolate`, `sendcmd` and, on macOS, `h264_videotoolbox`.
- **Apple Silicon target (M2 Pro).** `--stt` uses mlx-whisper on the Apple GPU. The reel decodes with `-hwaccel videotoolbox` and encodes with `h264_videotoolbox`, and the optional TrackNet runs on `mps`. On Linux the reel falls back to software decode and `libx264`, and `--stt` is unavailable.
- Fonts: `$OCV_FONT`, else macOS Arial Bold or DejaVu Sans Bold, else the fontconfig default.

See `requirements.txt` (pip) or `pyproject.toml` extras: `reel`, `stt`, `tracknet`, `dev`.

## Usage

### `ocv-swingcut`: full match pipeline

```bash
ocv-swingcut match.mp4 --final "6-4 6-3"                  # analysis only (cached in <video dir>/../work)
ocv-swingcut match.mp4 --final "6-4 6-3" --stt            # + score callouts (Apple Silicon)
ocv-swingcut match.mp4 --final "6-4 6-3" --story --hl 12 --hl_max 240 --render exports/ --name "Club final"
ocv-swingcut match.mp4 --final "6-4 6-3" --start 512.3    # override a wrong match-start guess
```

Every stage caches in `--work`; delete a cache file (e.g. `rallies.json`) to recompute that stage.
`--model` takes an mlx-whisper model dir or Hugging Face repo (default `mlx-community/whisper-large-v3-turbo`, or `$OCV_WHISPER_MODEL`).

### `ocv-match-start`: standalone warmup → match detector

```bash
ocv-match-start match.mp4 --out start.json --sheet start_sheet.jpg
ocv-match-start match.wav --transcript whisper.json      # fuse with the first cluster of spoken score calls
```

### `ocv-reel`: ball-follow 9:16 reel *(WIP)*

```bash
cp examples/reel_moments.example.json my_reel.json      # list moments (start/end s, slow-mo ramps, captions)
ocv-reel my_reel.json --work work/reel --out exports/reel.mp4 [--tracknet /path/to/TrackNet]
```

Moments can `snap` to the first detected hit (this needs `rallies.json` from `ocv-swingcut`). `ball_stats.json` and
`ball_debug_sheet.jpg` in the work dir show detection coverage. TrackNet weights are **not** shipped; point
`--tracknet` at a checkout that provides `model.BallTrackerNet` and `model_best.pt`.

### Shell helpers

```bash
scripts/static_reel.sh match.mp4 examples/static_reel_clips.example.txt reel.mp4 cover.jpg   # fixed-crop reel, no tracking
TITLE="FINAL · 6-4 6-3" WINNERS="Team A" LOSERS="Team B" SCORE="6-4  6-3" scripts/static_reel.sh ...
scripts/progress.sh work/ exports/      # live view of long STT/render jobs
```

## Architecture

```mermaid
flowchart LR
    V[match video] --> A[detection.audio<br/>16 kHz wav, band loudness,<br/>hit onsets, rallies]
    A --> M[detection.match_start<br/>warmup cutoff]
    A --> S[scoring.callouts<br/>STT before each rally,<br/>parse + score timeline]
    M --> R[render.cuts<br/>keyframe-snapped segments]
    R --> G[scoring.games<br/>changeovers from final score]
    R --> ST[story.ranking<br/>excitement, beats,<br/>difficult shots]
    G --> H[highlight selection<br/>pipeline.py]
    ST --> H
    S --> REP[reports<br/>segments.csv, score_timeline.csv,<br/>swingcut_report.json]
    H --> REP
    H --> L[render.cuts<br/>lossless points-only + highlights]
    A -. rallies.json .-> REEL[reel.ball + reel.reel<br/>ball track, crop path,<br/>9:16 render]
```

| Package | Responsibility |
|---|---|
| `opencourtvision/detection/` | `audio.py`: hit onsets and rally grouping. `match_start.py`: warmup cutoff and rhythm/callout estimator |
| `opencourtvision/scoring/` | `games.py`: sets and changeovers. `callouts.py`: STT, callout parsing, score timeline |
| `opencourtvision/story/` | `ranking.py`: excitement, momentum, story beats, difficult shots |
| `opencourtvision/render/` | `cuts.py`: segments, lossless cut and concat |
| `opencourtvision/reel/` | `ball.py`: detection, tracking, crop path, zoom, optional TrackNet. `reel.py`: moments → 9:16 reel |
| `opencourtvision/pipeline.py` | wires the stages for `ocv-swingcut` |
| `opencourtvision/cli/` | thin argparse entry points |
| `opencourtvision/synthetic.py` | synthetic clips for tests and benchmarks |
| `benchmarks/` | `make_samples.py`, `run_eval.py`, committed ground truth |

## Benchmark

`python benchmarks/run_eval.py` generates synthetic clips (ffmpeg `testsrc` video plus decaying 2–5 kHz "pops"
at known times over noise, with distractor thumps and chatter in the noisy clip) and reports hit precision, recall
and F1 at ±50 ms, timing error, rally count, and match-start error. No real footage is used. Current output:

```
clip | gt_hits | detected | precision | recall | f1 | timing_err_ms_mean | timing_err_ms_max | gt_rallies | detected_rallies | detect_runtime_s
hits_clean | 36 | 36 | 1.0 | 1.0 | 1.0 | 3.3 | 8.0 | 5 | 5 | 0.14
hits_noisy | 36 | 15 | 1.0 | 0.417 | 0.588 | 3.4 | 8.0 | 5 | 5 | 0.13
match_sim | 234 | 234 | 1.0 | 1.0 | 1.0 | 3.5 | 8.0 | 23 | 23 | 0.64

match start (match_sim): truth 281.48 s | warmup_cutoff 281.48 s (err +0.0 s, conf high) | rhythm estimate 171.41 s (err -110.07 s)
```

Known weaknesses that this exposes: recall drops sharply at low SNR (`hits_noisy`), and the standalone rhythm
estimator fires early when its 5-minute window still overlaps the warmup. Improving either is a good first task.

## Status

| Part | Status |
|---|---|
| Audio hit/rally detection, warmup cutoff, lossless cuts, highlights | Stable core, tuned on real fixed-camera doubles recordings |
| Callout score tracking | Works for clear English/Spanish calls; mixed-language and noisy speech need work |
| Story/shot finder | WIP: multimodal ranking in progress (see feature branches) |
| Ball-follow reel | WIP: HSV+motion tracker (+ optional TrackNet); coverage varies with lighting and ball colour |
| Padel, stroke labelling | Not started (see `.github/ISSUE_SEED/`) |

## Contributing

Internal development guide: [CONTRIBUTING.md](CONTRIBUTING.md). Security issues: [SECURITY.md](SECURITY.md).

## Contact

Antony Vo, antonyvo@mail.grokbot.com

## License

Proprietary. Copyright (c) 2026 Antony Vo. All rights reserved. See [LICENSE](LICENSE).
