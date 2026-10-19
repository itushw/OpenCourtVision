# 4-player ID tracker (doubles)

Goal: four stable identities (A1, A2 = the user's team; B1, B2 = opponents) across a whole match, from one camera,
without faces or biometrics. Code: `opencourtvision/players/`; Mac measurement tool: `tools/player_id/`.

## Pipeline

1. **Detect** people with RF-DETR Nano (pretrained COCO, 384 px) on the full frame plus native-resolution tiles over
   the far court (detbench `rfn384_tiles`: 98 % near / 95 % far). Tile boxes cut by the far-ROI bottom edge (near
   players at the net) are dropped in favour of the full-frame box (`geometry.merge_far`); box-in-box duplicates are
   removed by containment NMS.
2. **Court mask + in play.** Foot points go to court metres through the court homography; people outside the play zone
   (court + run-off) are dropped (benches, the next court). Per side the best two by an in-play score are kept: in
   court, human-sized, and close to someone who was in play in the previous frame ("stays in play from the serve").
   A learned alternative (per-match MLP on the same features) is ablated.
3. **Cues** per detection: clothing colour (CIELAB histograms of the shirt band and the shorts band, inside the Apple
   Vision person instance mask, bands from Vision body pose), OSNet re-ID embedding (body + outfit), a learned
   per-match metric head on top of OSNet + colour, and serve **roles** at the contact (server / receiver by position,
   or by the arm-up pose, or by a learned pose-role MLP). Pose is used for body bands and roles only: no limb
   lengths, no gait, no faces.
4. **Tracker** (`tracker.IDTracker`), point by point:
   - *motion*: detections are chained into tracklets per side by court position; any ambiguous step (partners
     crossing) cuts the tracklets, so motion never carries an identity through a crossing;
   - tracklets that overlap in time on a side are different people, so each side's tracklets form 2-colourable
     components with exactly two labellings;
   - *court*: the changeover schedule (from the score) says which team is on which side;
   - remaining cues are summed per component in cascade order and the cascade stops at margin `tau`; appearance cues
     are computed on at most 3 frames per tracklet;
   - *rules*: within a set the serve order and receiving sides are fixed, so the server / receiver at each serve
     contact are matched against a rotation memory learned during the match.
5. **Labelling** (`deduce.deduce_ids`): the user taps **two** players, ideally one per team (e.g. himself and one
   opponent). His partner is the other in-play person on his side; the remaining person is the other opponent.
   The app should ask for the taps on a frame where all four are visible (two per side); if a side does not show two
   people the deduction defers to the next such frame. Fewer taps: one tap (or two on the same team) names that team,
   opponents stay anonymous ("Opponent 1/2"); no taps: teams by side only. Side switches and the serve rotation then
   keep the names consistent.

## Evaluation (17 Oct doubles) and its truth

There are no hand identity labels, so the numbers are against a **proxy**, said plainly:

- **Serve-frame "rules truth"** (`truth.build_serve_truth`): at each serve contact the people are split by Antony's
  point labels (server team, deuce/ad, score) and the rules (server deep on the serving side, receiver on the
  diagonal, per-set fixed serve order and receiving sides, changeovers). Only a few binary links are left (which
  pair is which team per changeover block, which serve-order class is which receive-side class per team and set,
  set-to-set naming); each is decided by an appearance majority over many points, and its margin is reported. The
  team naming of the first block was checked by eye on the point-1 and point-11 frames (B serves from the far end
  in game 1, A in game 2).
- **Rally "motion-chain truth"** (`truth.motion_chain`): from the serve frame each side is followed by court position
  only and stops at the first ambiguous step. Motion is the truth source there, so the motion cue is not ablated on
  rally frames, and crossings are not covered.
- **Check set for Antony**: `check/gallery.jpg`, `check/serve_sheet_*.jpg` and `check/check_set.json` under the
  private run folder: 24 serve frames with the four crops and the id the truth gave each. Marking the wrong ones turns
  this into hand truth.

Learned models are trained on set 1 only and compared with the hand cues on set 2 ("later sets").

## Results

**Pending.** The measurement job (detect → Apple Vision → eval, nice 20, resumable per point) is running on the Mac;
this section gets the results table, per-cue ablation (accuracy gain vs ms), learned-vs-hand comparison, cascade
recommendation, 2-tap vs 4-tap accuracy and deduction failures from `report.json` (aggregate numbers only).

## Reproduce

```bash
STEPS="detect vision eval" bash tools/player_id/run_pid.sh        # OUT=~/VamosFootage/pid/run1 by default
PID_A_NEAR_FIRST_BLOCK=1 python tools/player_id/pid_run.py eval --out ~/VamosFootage/pid/run1
```

Outputs (crops, truth, per-match models, check set) stay in the private run folder and are never committed.
