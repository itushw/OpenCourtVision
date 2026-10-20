# Record-screen framing check

Setup is the biggest adoption hurdle. Before recording, and live while recording, Vamos checks that every court line and
both teams are in frame, and warns when the phone moves, is tilted or is too low. Each check gives one verdict and one
short instruction.

Code: `opencourtvision/framing/` (`check.py` checker, `synth.py` failure synthesis). Tests: `tests/test_framing_check.py`.
Bench: `benchmarks/framing_check_17oct.py` → `benchmarks/results/framing_check_17oct*.json` (aggregate numbers only).

## What it outputs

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

### Swift UI sketch (not built)

```swift
struct FramingOverlay: View {
    @ObservedObject var check: FramingModel          // publishes Verdict at 2-5 Hz from the capture queue
    var body: some View {
        ZStack(alignment: .top) {
            CourtOutline(corners: check.cornersPx)   // drawn from H: green sides; cut sides red and dashed toward the edge
                .stroke(check.verdict == .ok ? .green : .red, lineWidth: 3)
            if let hint = check.shownHint {          // debounced: only after 3 checks in a row
                Label(hint, systemImage: check.icon) // e.g. "arrow.up.and.down" for tilt, "iphone.gen3.radiowaves..." for moved
                    .padding(10).background(.ultraThinMaterial, in: Capsule())
            }
            HStack { TeamChip("Far", ok: check.farOK); TeamChip("Near", ok: check.nearOK) }
                .frame(maxHeight: .infinity, alignment: .bottom)
        }
        .onChange(of: check.verdict) { v in if v == .cameraMoved && check.isRecording { Haptics.warning() } }
    }
}
// Setup: tap 4 corners -> lock(H). Record stays enabled ("Record anyway") but shows the hint.
// Recording: camera_moved -> haptic + banner "Phone moved: tap to re-lock"; the session logs the time so the engine
// refits from that point (no point dropped).
```

## Licences
No new dependencies. Uses numpy (BSD-3) and opencv-python (Apache-2.0), both already in `dev` / `reel` extras. The bench
reads detector outputs the Mac bench produced earlier (RF-DETR: Apache-2.0; Apple Vision: system framework). No AGPL
code is imported.
