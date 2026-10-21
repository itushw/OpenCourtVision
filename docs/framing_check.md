# Record-screen framing check

Setup is the biggest adoption hurdle. Before recording, and live while recording, Vamos checks that every court line and
both teams are in frame, and warns when the phone moves, is tilted or is too low. Each check gives one verdict and one
short instruction.

Code: `opencourtvision/framing/` (`check.py` checker, `synth.py` failure synthesis). Tests: `tests/test_framing_check.py`.
Bench: `benchmarks/framing_check_17oct.py` → `benchmarks/results/framing_check_17oct*.json` (aggregate numbers only).

## v2: five app-facing checks, one plain fix (21 Oct)

The app shows five checks, each `ok` or `warn`, and **one** plain-language fix at a time (`opencourtvision/framing/status.py`):

| check | warns when | example fix |
|---|---|---|
| `steady` | the court moved > 1% of the frame diagonal from the setup frame, or can't be re-found | "The phone moved. Put it back where it was, or tap Re-lock if the new spot is good." |
| `baselines` | a corner of the near or far baseline is outside the picture | "Tilt the phone up, the far baseline is cut off." / "Turn the phone right, the near baseline is cut off." / "Move the phone back or switch to 0.5x, both baselines don't fit." |
| `lines` | a sideline is cut off, or the lines are where the fit says but the picture barely shows them | "Turn the phone left, the left sideline is cut off." / "Can't see the court lines clearly. Wipe the lens or turn away from the glare." |
| `level` | horizon roll > 4°, or the phone is too low for far-court calls | "Level the phone, it's tilted about 8°." / "Raise the phone, it's too low to see the far court well." |
| `players` | nobody seen on one half over the live window | "Can't see the far players. Make sure the far side of the court is in the picture." |

The fix shown is the first warning in that order: a moved phone makes everything else stale, a cut baseline usually
also cuts a sideline, and players are the last thing worth nagging about. Missing players are not reported when the
picture is soft or the phone moved (one cause, one fix).

New in v2:
- **Line evidence** (`line_report`): every court line is sampled under the current fit. Each line reports its share
  inside the frame and its share on visible paint (white top-hat ridge, the same filter as the per-point court refit in
  `tools/ball_track_v2/court_refit.py`). `lines_unclear` fires when under 35% of in-frame samples sit on paint
  (17 Oct clean frames: ~0.8).
- **Blur is not a move.** A detail measure (mean gradient at 320 px) is compared with the setup frame. When the picture
  has lost more than half its detail, the checker reports `lines_unclear` and never `camera_moved`: ORB on a smudged
  frame can produce a confident wrong homography. Laplacian variance was tried first and rejected, because a sigma-1 blur
  alone drops it to 0.04×.
- **Courtside benches:** a person standing more than 0.5 m outside a sideline and within 3 m of the net isn't counted
  as a player. On 17 Oct, people sat there all match and counted as a near team.
- **`boxes=None`** means "the detector didn't run this time", so there's no player call. An empty array means "ran
  and saw nobody".
- **`far_roi(H)`**: a crop rect around the far half for a second detector pass. Far players are about 20 px tall at
  640×360.
- **Engine call** `opencourtvision/framing/api.py`: `FramingSession().setup(frame, court_corners=[4 taps])`, then
  `check(frame, person_boxes)` at ~1 Hz, and `relock(frame)`. It returns JSON with schema `vamos.framing.v1` and the
  fields `status`, `fix`, `checks`, `counts`, `drift_px` and `ms`. Live defaults for 1 Hz: a 5 s team window, and a
  warning must hold for 2 checks. When #28 lands, it can re-export this as `api.framing_session`.
- **Debug overlay** `opencourtvision/framing/overlay.py`: court lines, person boxes, the fix banner and check chips. For
  docs and benches only.
- Privacy: only boxes are used, with no faces, pose or identity features. The session keeps the setup frame and fit in
  memory and writes nothing.

### v2 evaluation (`benchmarks/framing_check_eval.py` → `benchmarks/results/framing_check_eval.json`)

Data: the per-point court-refit frames of 17 Oct (2 frames per point, 1280×720 proxies, checked at 640×360 gray).
Truth comes from the per-point ORB court fits (`H_refit`), never from the checker. View 2 (3 points) is excluded
because its stored auto court fit landed on the fence, so it can't serve as truth. RF-DETR Nano (384, conf 0.5) runs on
the exact pixels checked, including every edited frame, as a full frame plus a far-court crop merged by NMS.

Cases:
- `same_point`: one frame of a point checked against the point's other frame.
- `view_drift`: every point checked against the view's setup frame, which includes the real creep on points 46–53.
- `synthetic`: shift, rotate, zoom, tilt, squash and zoom-out.
- `fullframe`: the same view zoomed out until the whole court fits, which is the "good framing" control.
- `blur` / `haze`: lens smudge, fog or glare at a mild and a bad level.
- `erase_far` / `erase_near`: that team's pixels are replaced by the empty-court median background of the view, then the
  detector is re-run.
- `live`: each view in time order through the debounced live checker.

| check | precision | recall | false-alarm rate (truth ok) |
|---|---|---|---|
| steady (camera moved) | 1.000 | 0.985 (135/137) | 0.000 (0/989) |
| baselines | 1.000 | 0.997 | 0.000 (0/102) |
| lines (cut or unclear) | 1.000 | 0.997 | 0.000 (0/102) |
| lines unclear (blur/haze only) | 1.000 | 1.000 (196/196) | 0.000 (0/196 mild) |
| level | 1.000 | 0.760 (rotate 15/15; squash mid-recording 4/10) | 0.000 |
| players (team missing) | 0.965 | 0.974 (far 98/98, near 93/98) | 0.006 (7/1078) |

- **Real camera move, 17 Oct points 47–53: 12/12 caught.** The refit measured 85–127 px of max-corner drift at
  1280 px, which is about 28 px of mean court shift at 640.
- **False alarms on real unedited footage:** 1 of 98 frames had a single-frame false warning (players). In live mode
  there were 0 false warnings in 196 checks.
- **Whole-court "good framing" control:** 4 of 98 frames had any warning, all of them players, either far players
  too small after the zoom-out or frames between points with nobody on court.
- The baselines and lines negatives come only from the zoomed-out controls (102). On 17 Oct the near-right corner was
  out of frame in every real frame, so those real frames are true positives.
- The two `steady` misses are the debounce in live mode (the first check after a move).
- `level` misses are squash warps while recording: ORB can't re-find the court, so it reports `steady` instead. At
  setup, the fit comes from the tap and `level` is exact.

**Latency on the box CPU** (x86-64, unloaded, 640×360):
- full check (ORB drift + lines + geometry + players), 1 thread: median **19 ms**, p95 24 ms
- setup-screen check without tracking: **0.7 ms**
- RF-DETR Nano 384 full frame + far crop, 4 threads: median 135 ms
- RF-DETR Nano full frame only, 1 thread: about 200–250 ms

On the phone the person boxes come from Apple Vision on the ANE, not from this CPU number. At 1 check per second the
checker itself uses about 2% of one core.

Not measured or stubbed in v2:
- Consecutive 1 Hz frames. The live numbers use the per-point frames in time order (tens of seconds apart), so
  detector misses there are less correlated than on a real 1 Hz stream.
- Auto court detection. The fit still comes from the 4-corner setup tap. A wrong tap shows up as low line support,
  but there's no dedicated "re-tap" message yet.
- A "2 players per side" rule. Players are counted as "nobody on that half". On 17 Oct a 2-per-side rule would fire
  constantly, because one near player was often off the right edge. That case is already caught by `baselines`, since
  the near-right corner is out.

## What it outputs (v1 verdicts, still in Verdict.warnings)

`FramingChecker(size, players_per_side).lock(ref_frame, H)` once the court fit exists, then `check(frame, person_boxes)` →

| verdict (priority order) | when | hint |
|---|---|---|
| `camera_moved` | the court points visible in frame moved > 1% of the frame diagonal (≈7 px at 640×360) from the fit locked at setup, or the court can't be re-found | "phone moved: put it back or tap re-lock" |
| `court_cut_off` | a doubles-court corner is outside the frame (`cut.corners`, `cut.sides`, `cut.edges`) | left+right or top+bottom out → "move phone back (or switch to 0.5x)"; top → "tilt up"; bottom → "tilt down"; one side → "turn phone left/right" |
| `too_low_or_tilted` | horizon roll > 4°, or elevation seen at the far baseline < 3.5° | "level the phone (rotate N° …)" / "raise phone" |
| `far_team_missing` / `near_team_missing` | nobody stands in that half's play zone (court + 4 m sides, 6.5 m behind the baseline). If the half itself is mostly out of frame, this is reported as `court_cut_off` instead | "far players not in view …" |
| `ok` | none of the above | "looks good" |

`warnings` lists every active verdict. In live mode, team presence is judged over a 2 s window and a warning has to hold
for 3 checks (`shown`) before the UI shows it, so a player hidden for one frame doesn't make the screen blink.

### How it works (no learned model in the checker)
- **Geometry from the court fit H (court → image):** project the four corners, test them against the frame with a 0.5% margin. The roll is the angle of the ground plane's horizon, `H⁻ᵀ·(0,0,1)`, which is independent of where the phone points. The elevation comes from foreshortening at the far baseline: a 1 m ground patch looks sin(elevation) times shorter along the line of sight, so the test doesn't depend on resolution or zoom. DLT fits can come out with w < 0, so `normalise_H` fixes the sign.
- **Camera movement:** ORB features of the locked frame are matched to the current frame, with player boxes masked out. An 8-dof RANSAC homography G gives `H_now = G·H_lock`, and drift is the mean displacement of the in-frame court grid between `H_lock` and `H_now`. The similarity transfer already on main (`ball.geometry.transfer_homography`) is available as `MOTION="similarity"`. It scored the same on drift but was 2.5× slower here, so the homography is the default.
- **Players:** the feet point (box bottom centre) of each person box is mapped to court metres through H⁻¹ and counted per half inside the play zone. Spectators on benches fall outside the zone. Any detector works: Apple Vision on iPhone, RF-DETR on the Mac.
- **Reuse from main:** `pose.court` (the court frame), `robust.framing.side_visible_fraction` (half visibility), `ball.geometry.transfer_homography` (the similarity option), and the robust-camera thresholds as the starting point.

## Results: 17 Oct doubles (private frames, read-only, never committed)

Data: the 303 detbench frames (101 points × 3), downscaled to 640×360 gray, with the per-view court fits and person boxes
the Mac bench had already computed: RF-DETR Nano 384 (conf ≥ 0.5), and Apple Vision human rectangles with a far-court ROI pass.
The 4K frames stay on the Mac. The box copy is private and outside the repo.

Cases:
- `clean` (202): other frames of the same point against the point's first frame. Same camera, seconds apart.
- `real_move` (177): frames after a real phone move, checked against the previous view's lock.
- `synthetic` (606): one random warp per frame. Shift, rotate (≤ 10°), zoom-in (≤ 1.5×), zoom-out, tilt (vertical shift) and squash (a lower phone) at random magnitudes. The truth is exactly A·H.
- `team_removed` (606): the far or near players' boxes are dropped.

Drift cases within ×0.5–×2 of the threshold aren't scored (135).

| warning | precision | recall | notes |
|---|---|---|---|
| camera_moved | **0.997** | **1.000** | 602 TP / 2 FP / 0 FN / 246 TN. Real moves 177/177; no false alarms on the 200 same-point clean pairs. Misses none of the warps over 2× the threshold |
| court_cut_off | 0.999 | 0.999 | almost every case is a positive: the 17 Oct setup always had the near corners out of frame (see below). Zoom-out cases supply the negatives (34 TN, 1 FP, 2 FN) |
| corner_out (which corner) | 0.988 | 0.966 | per-corner; this is what the hint depends on |
| too_low_or_tilted | 1.000 | 0.678 | roll 68/68. "Too low" is exact from the setup fit, but while recording a sudden squash-type change is caught only 10/47 times (the ORB match fails and it reports `camera_moved` instead, which asks for a re-lock) |
| far_team_missing | 0.924 | 1.000 | false alarms are single-frame detector misses of far players (10 of 202 clean frames = 5%). The 2 s window + debounce in live mode is meant to remove these; not measured, because the bench frames aren't consecutive |
| near_team_missing | 0.987 | 1.000 | |

With Apple Vision boxes (full frame + far ROI), the iPhone-native detector: far_team_missing P 0.935 / R 1.0, near 0.984 / 1.0.
Everything else is identical, because the checker's geometry and motion don't depend on the detector.

**Latency on the box CPU** (x86-64 VM, 1 thread, 640×360 gray): full check with drift median **26 ms**; an earlier
unloaded run gave 18 ms. p95 was 150–180 ms while the box was heavily loaded (load average ~19). Geometry + players only: **0.3 ms**.

**Findings on Antony's 17 Oct setup**
- **The near-right corner was out of frame in every view, and both near corners in view 3.** The checker would have said "turn phone right" / "move phone back (or switch to 0.5x)" before the match.
- **The phone moved during the match, and the per-view court fits didn't capture it.** The drift scan against each view's first frame found:
  - view 0: a ~30 px jump at ~2298 s
  - view 1: a creep of ~15 px by ~3110 s, reaching 107 px later
  - view 3: up to 71 px from ~5185 s
  - in total, 135 of 303 frames were more than 1% of the diagonal away from their view's fit
- So engine numbers that use those per-view fits (ball gate, bounce in/out, player sides) were computed on stale geometry for part of the match. A follow-up is to refit per point with this tracker.
- Elevation at the far baseline was 5.3–5.6°, so the phone wasn't flagged as too low. The 3.5° threshold is provisional until it's tied to engine accuracy.

**Not measured or stubbed:**
- No automatic court-keypoint detector exists on main, so the court fit comes from the setup tap (4 corners, the existing N1 prompt) or any provided H. Auto court detection is a follow-up and the main gap.
- The live window/debounce false-alarm rate isn't measured; that needs a consecutive-frame clip.
- The person detector wasn't re-run on edited pixels. Team-missing positives drop the boxes rather than erasing the players.
- The guidance direction for roll ("clockwise") needs a check on a device.

## iPhone feasibility (Core ML / Vision)

| piece | iPhone implementation | cost estimate |
|---|---|---|
| frame | `AVCaptureVideoDataOutput`, downscale to 640×360 luma (vImage); check at 2–5 Hz, not every frame | <1 ms |
| person boxes | `VNDetectHumanRectanglesRequest` (system framework, no model to ship). Full frame alone missed far players on the Mac bench (1% far recall), so also run a far-court ROI crop (92% far recall, 0 false players in the ensemble). Alternative: RF-DETR Nano in Core ML (Apache-2.0, 97/93% recall), conversion not done yet | Vision ≈ 31 ms full + ROI ≈ 88 ms per call on the M2 Pro bench (including request overhead). On A15+ at 2 Hz the ANE keeps this off the CPU |
| drift | `VNHomographicImageRegistrationRequest` (built in, returns the 3×3 warp to the locked frame) in place of ORB; or OpenCV ORB (Apache-2.0) at 640×360 | registration ~5–15 ms (estimate); ORB ~15–30 ms on A14+ CPU (estimate from 18–26 ms on the box) |
| geometry, roll, elevation, counts | ~40 lines of Swift with simd | µs |

Estimated budget: ~25–40 ms of work per check at 2 Hz. That's well under 10% of one core plus brief ANE use, so it fits
next to 4K/60 recording on iPhone 12 and newer. Older phones can check at 1 Hz.

### SwiftUI overlay sketch (UNCOMPILED: never built or run, for shape only)

```swift
// UNCOMPILED SKETCH. FramingModel calls the engine at ~1 Hz on the capture queue and publishes vamos.framing.v1.
struct FramingCheck: Decodable { let status: String; let fix: String? }
struct FramingResult: Decodable {
    let status: String                       // "ok" | "warn"
    let fix: String?                         // the one plain-language fix to show now
    let checks: [String: FramingCheck]       // steady, baselines, lines, level, players
}

struct FramingOverlay: View {
    @ObservedObject var model: FramingModel  // .result: FramingResult?, .courtPath: Path (from the tracked fit), .isRecording
    private let order = ["steady", "baselines", "lines", "level", "players"]
    var body: some View {
        ZStack(alignment: .top) {
            model.courtPath.stroke(model.result?.status == "ok" ? Color.green : Color.red, lineWidth: 3)
            if let fix = model.result?.fix {
                Text(fix).font(.headline).padding(10)
                    .background(.ultraThinMaterial, in: Capsule()).padding(.top, 12)
            } else if !model.isRecording {
                Label("Looks good. Ready to record.", systemImage: "checkmark.circle.fill").padding(.top, 12)
            }
            HStack(spacing: 6) {
                ForEach(order, id: \.self) { name in
                    let ok = model.result?.checks[name]?.status != "warn"
                    Image(systemName: ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill")
                        .foregroundStyle(ok ? .green : .orange)
                }
            }
            .frame(maxHeight: .infinity, alignment: .bottom).padding(.bottom, 16)
        }
        .onChange(of: model.result?.checks["steady"]?.status) { s in
            if s == "warn" && model.isRecording { UINotificationFeedbackGenerator().notificationOccurred(.warning) }
        }
    }
}
// Setup: tap 4 corners -> session.setup. Record stays enabled ("Record anyway"), with the fix shown.
// Recording: steady=warn -> haptic + banner with a "Re-lock" button -> session.relock; the time is logged so the engine
// refits from there (no point dropped).
```

## Licences
No new dependencies. Uses numpy (BSD-3) and opencv-python (Apache-2.0), both already in `dev` / `reel` extras. The bench
reads detector outputs the Mac bench produced earlier (RF-DETR: Apache-2.0; Apple Vision: system framework). No AGPL
code is imported.

v2 adds no runtime dependency. The v2 bench runs RF-DETR Nano (`rfdetr`, Apache-2.0) from a separate box-only venv; it
is not imported by the package, and the weights aren't bundled.
