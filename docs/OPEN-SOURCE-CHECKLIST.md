# Open-source checklist

Audit date: 2026-11-28. Repo: `voantony/OpenCourtVision` (private). Scanner: gitleaks 8.28.0, `gitleaks detect --log-opts=--all --redact` (322 commits, 2 hits, both false positives). A separate walk covered all 360 commits reachable from `origin` (`git rev-list --all`). Secret-shaped values below are cut to the first 4 characters. This file is the blocker list. It does not publish anything.

Nothing here is a legal opinion. Counsel still has to clear patents, the TrackNetV3 checkpoint licence, and the country table before a public launch.

## Route

Use a **new public repository seeded from a scrubbed snapshot of `main`**, not a history rewrite.

History rewrite would need a force-push of a repo that already has dozens of branches and an existing public mirror. This task forbids a force-push. A rewrite also breaks every open branch, and the public AGPL mirror (`voantony/opencourtvision-oss`, HEAD `422253f9285d0e25488bcbeadefbbf667dd791fd`) would still be AGPL unless it was replaced. Deleting a file on `main` does not remove it from older commits. `tests/fixtures/point_labels_17oct.json` was deleted from the main line in `bcc07db395d3001df975ed601d713eb3aab57ce4` and is still reachable from four branches, with team strings in the blob.

A fresh repo gets one commit of the scrubbed tree. Old blobs, author emails, and the label file are not in that history. Leave the AGPL mirror in place until counsel decides what to do with it. Do not force-push it. Do not flip this repo to public from this branch.

## What stays private, and how the public engine loads models

Stay in the private repo, or out of git entirely:

- Private match footage, frames, session dumps, `gold/`, and labels (`point_labels_*.json`, `*.labels.json`, 17 Oct and 19 Oct fixtures and the benchmark JSON derived from them).
- The teacher that writes pseudo-labels (`tools/ball_tracker/make_data.py`, `refresh_labels.py`, `train.py`, and the ball-track v2 teacher dumps). Those outputs are training data, not the open engine.
- Trained weights and the Premium managed model. Premium cloud backup, coach tools, club licences, and premium styles stay in the closed app (`opencourtvision/app/tiers.py`).
- `apps/Vamos` can stay private as the product shell. The open tree is the engine.
- `docs/engineering_notes.md` (legal diary, personal paths, the development note that AGPL tools are allowed internally).
- `deploy/` (web-beta env example, only on `feature/web-beta`).

The public engine loads models from `models/registry.yaml`. `opencourtvision.models.prepare` accepts a local file for a row whose `public_engine` bit is true and whose weights licence is not AGPL, GPL, unlicensed, research-only, or non-commercial. It does not download. AGPL rows (`yolo11-pose`, `boxmot`) and the research-only OSNet weights are refused. Callers set `OCV_TRACKNETV3_WEIGHTS`, `OCV_RFDETR_WEIGHTS`, `OCV_MEDIAPIPE_TASK`, or `OCV_WHISPER_MODEL`.

Line calls, automatic scoring, and ball speed stay behind `opencourtvision/policy.py`. US and unknown regions: off, and the stage function is not called. EU member states, Spain included: on by default. `outputs_3d` and `frame_push` stay off in every region. An override cannot turn those two on, and cannot turn manual score entry off. `scoring/region_config.py` (whole-match decoder) and `editloop/build.py` (storefront profiles) were not loosened. `tests/test_model_registry.py` and `tests/test_feature_policy.py` lock the bits.

## Exact exclude list for the public snapshot

Drop these paths when the snapshot is cut. Do not delete them on this private branch.

```
tests/fixtures/point_labels_17oct.json
tests/fixtures/sv_17oct_points.json
tests/fixtures/segments_17oct.csv
tests/fixtures/court_17oct_view0_manual.json
tests/fixtures/point_labels_*.json
*.labels.json
benchmarks/results/*17oct*
benchmarks/results/*19oct*
docs/figures/reliability_17oct.png
docs/engineering_notes.md
docs/screens/
gold/
session/
sessions/
frames/
calib/
labels/ball/*.csv
work/
exports/
deploy/
models/*
!models/registry.yaml
*.pt
*.pth
*.onnx
*.safetensors
*.task
*.ckpt
tools/point_winner/pw_tracks.py
tools/point_winner/pw_postpoint_tracks.py
tools/segnet/
tools/ball_tracker/train.py
tools/ball_tracker/make_data.py
tools/ball_tracker/refresh_labels.py
tools/ball_tracker/eval_heldout.py
apps/Vamos/
```

Also drop any blob that still contains `point_labels_17oct.json` (see findings). Rewrite new code so it does not default to `~/VamosFootage`, `/Users/...`, or `~/AI`. The snapshot's first commit should use a public contact (`anto…@mail.grokbot.com` is already the project address) and must not copy author emails from history (`anto…@me.com`, `luck…@gmail.com`).

`docs/screens/` is UI art, not footage. The sample frames (`home-1440.png`, `game-point.png` at `c2e5aac5681930cfb89282d38c2e8e56213ad772`) show a drawn court and no face. The footer of the homepage mock says AGPL-3.0 and names `gitlab.com/antonyvo/opencourtvision`. Exclude the screenshots until that caption matches MIT, or replace the caption. They are not on `main`.

## Licence statements

| Where | What it said before this branch | On this branch |
|---|---|---|
| `LICENSE` | Proprietary, all rights reserved | MIT, Copyright (c) 2026 Antony Vo |
| `pyproject.toml` `license` | `Proprietary`, classifier `Private :: Do Not Upload` | `MIT` |
| `README.md` licence section | Proprietary | MIT, and it points at the AGPL mirror as a mismatch |
| `CONTRIBUTING.md` | Private internal guide | GitHub, DCO, no AGPL, no private footage |
| `THIRD_PARTY_NOTICES.md` first line | "OpenCourtVision is proprietary" | MIT for this branch; third-party terms unchanged |
| `ROADMAP.md` constraints | "The project is proprietary, so no AGPL" | MIT engine; AGPL deps stay out |
| `NOTICE` | absent | Third-party list taken from `models/registry.yaml` |
| Vendored `ball/_vendor/tracknetv3/LICENSE` | MIT, Copyright (c) 2024 qaz812345 | unchanged |
| Vendored `players/_vendor/osnet/LICENSE` | MIT, Copyright (c) 2018 Kaiyang Zhou | unchanged |
| `ball/LICENSE.tennis-vision` | MIT, Copyright (c) 2026 Philipp Dubach | unchanged |
| Font `OFL-*.txt` | SIL OFL 1.1 | unchanged; not relicensed |
| Public mirror `voantony/opencourtvision-oss` `LICENSE` at `422253f9285d0e25488bcbeadefbbf667dd791fd` | AGPL-3.0-only, and `pyproject.toml` says `AGPL-3.0-only` | not modified |
| `docs/screens/home-1440.png` (branch only) | Image text says AGPL-3.0 | not on this branch |
| `docs/open_source_plan.md` at `99af22e6ca0953bd3bb94414a0d1d7560d6c5ffe` | Recommends AGPL-3.0-or-later | not on `main`; do not copy that recommendation into the MIT snapshot |
| `release/oss-v1` `NOTICE` | AGPL-3.0-only | not this branch |

No source file on `main` carried a per-file SPDX header. The project-level files above were the licence statements.

### Dependencies that cannot be shipped as MIT

| Item | Licence | Why it blocks an MIT redistribution |
|---|---|---|
| Ultralytics YOLO / YOLO11-pose | AGPL-3.0 | Copyleft covers a combined work. Imported by the research tools below. |
| BoxMOT | AGPL-3.0 | Not imported. Same copyleft if it is added. |
| yastrebksv TrackNet, TennisProject, TennisCourtDetector, RallyClip, RallyVision | no licence file | No grant to redistribute. |
| keypoint-MoSeq, MonoTrack | non-commercial | Cannot go into an MIT product. Ideas only today. |
| OSNet MSMT17 weights | research-only dataset | The MIT network code may stay. The weights may not. |
| WASB-SBDT tennis weights | code MIT; weights trained on unlicensed broadcast video | Do not bundle the weights. |
| TrackNetV3 checkpoints | MIT text names checkpoints; training-data licence unstated | Do not bundle. Bring-your-own only. |
| SIL OFL fonts | OFL 1.1 | Keep the OFL files beside MIT code. Do not relicense the fonts. |
| ffmpeg binary the user installs | LGPL or GPL, depending on the build | Separate program. Do not vendor a GPL build. |

numpy, scipy, PyTorch, scikit-learn, umap-learn (BSD-3-Clause), OpenCV, MediaPipe, rfdetr (Apache-2.0), mlx-whisper, openpyxl, gdown, pyobjc, pytest, ruff, jsonschema (MIT) can sit beside MIT code. They are not relicensed.

## Findings

Severity is what it would mean if this history were pushed to a public remote. "Fix" is the snapshot action. This branch does not delete the private files.

| Path | Commit | Severity | Fix |
|---|---|---|---|
| `tests/fixtures/point_labels_17oct.json` | `97792bf45bc32d6253f176185aa336eca1544f28` | high | 166 labelled points from a real match. `video.name` is 15 characters, `match.teams.A` is a 14-character two-word string, `match.teams.B` is 5 characters. No email and no face field. Deleted on the main line in `bcc07db395d3001df975ed601d713eb3aab57ce4`, still on `feature/family-accounts`, `feature/post-point-cues`, `feature/shared-training`, `feature/winner-calibration`. Exclude the blob. Do not print the team strings. |
| `tests/fixtures/sv_17oct_points.json` | `44efef37fac4659b5aedbce8b1d41cf9b1f379f0` | high | SwingVision-derived point table, still on `main` (`0488b216fea0ea6b1ae5cd4c72fc0fa675e06c24`). `_about` is 312 characters and starts with `17 O`. Exclude from the snapshot. Tests on the public tree use `examples/match_report_v2/`. |
| `tests/fixtures/segments_17oct.csv` | `97792bf45bc32d6253f176185aa336eca1544f28` | high | Point timings from the same match. Still on `main`. Exclude. |
| `tests/fixtures/court_17oct_view0_manual.json` | `3463592a46134e8f5a8f82dbd050b9aaa976b942` | medium | Manual court homography for that recording (corners and a matrix, no names). Still on `main`. Exclude with the other 17 Oct fixtures. |
| `benchmarks/results/*17oct*` and `*19oct*` | see appendix | medium | Aggregate numbers from the private match, not footage. Exclude the whole results set that carries those dates. |
| `docs/figures/reliability_17oct.png` | `23ebcf6deab33af376db248685f948eabd55d573` | medium | Chart of point-winner reliability on the 17 Oct hold-out. No faces. Exclude. |
| `tools/point_winner/pw_tracks.py` | `81b61a74f198496a2afd388b200a4041566c6848` | high | `from ultralytics import YOLO` (AGPL-3.0). On `main`. Drop this file from the snapshot. Product detection is RF-DETR (Apache-2.0), named in the registry and refused if someone points the loader at YOLO. |
| `tools/segnet/fullpass_pose.py` | `f13be42299087213a215fd917e59b61508be0257` | high | `from ultralytics import YOLO`. Not on `main` (segmentation branches). Exclude `tools/segnet/`. |
| `tools/point_winner/pw_postpoint_tracks.py` | `920ab1c0dad6493bde2b8340f84183ceb8ae9cc8` | high | `from ultralytics import YOLO`. Not on `main`. Exclude. |
| `docs/engineering_notes.md` legal list L3, L4, L9, L11, L12 | `c2d0b57da91b2493ddae40496c4614b776db2871` | high | Names AGPL and non-commercial research arms and says development may use them. There is no `RELEASE_BLOCKERS` file; this section is that list. Exclude the notes from the snapshot. The registry refuses those arms. |
| `opencourtvision/players/reid.py` (OSNet) | on `main` at `0488b216fea0ea6b1ae5cd4c72fc0fa675e06c24` | medium | Appearance embedding for player continuity, not a face embedding. Code and tests reject `face` / `embedding` keys (`opencourtvision/api/types.py`, `api/match_report.py`). MSMT17 weights are research-only and are not in git. Public loader refuses `osnet-x1-0`. |
| `apps/Vamos/Tests/VamosTests/PointJoinTests.swift` | `b1e7f86b792fc1a906219a5c673e46b0f8940755` | medium | Contains a `/Users/…` path. Exclude `apps/Vamos/` or rewrite to a relative path before a public app tree exists. |
| `docs/open_source_plan.md` | `99af22e6ca0953bd3bb94414a0d1d7560d6c5ffe` | low | Mentions a `/Users/…` path and recommends AGPL. Branch `docs/open-source-plan` only. Do not copy it into the MIT snapshot. |
| `apps/Vamos/Vamos/TestCopy.swift`, `opencourtvision/app/test_copy.py`, `tests/test_test_copy_guard.py`, `apps/Vamos/Tests/VamosTests/TestCopyTests.swift` | `55658839252ab2a4f201d49867c7b5db3ccdbfe0` | medium | Default `~/AI…` as a private test-copy root. Not on `main`. Keep the test-copy guard private. |
| `~/VamosFootage` defaults | appendix, 34 files | medium | A personal data-root convention, not footage. Still in many files on `main` (first ones at `eb92893be2dbb357958438a98d65f04d2bbd794a`). Snapshot should take the directory from `$OCV_DATA`. Do not commit the directory. |
| commit author `anto…@me.com` | `f042771726487aa051c3d3f064e6077ec682a490` (47 commits mention it) | medium | Personal email in commit metadata. A fresh snapshot does not carry it. Do not add it to docs. |
| commit author `luck…@gmail.com` | `53d4a133159fce0df9038a4542e4ea7158741d21` (18 commits, including merges on `main` such as `0488b216fea0ea6b1ae5cd4c72fc0fa675e06c24`) | medium | Same fix: fresh snapshot, do not copy the identity into the new history. |
| commit author `anto…@vamos.app` | `5dfc2130cbe3c428b2bfc0c0bcf649d6b5af9c47` | low | Project-shaped address in history. Fine to keep as a contact if it is intentional. It is not required for the MIT engine. |
| commit author `voan…@users.noreply.github.com` | `439ca89731f2ee7e239120b56323a3cb2dd77939` | low | GitHub noreply. Dropped by a fresh history. |
| commit author `anto…@mail.grokbot.com` | throughout, e.g. `158b808de4b94bf882e09c0a83181ced4fb89fed` | low | Already the published project contact in README, SECURITY, CONTRIBUTING. Keep that one. |
| `curs…@cursor.com`, `nore…@github.com` | merge commits, e.g. `0488b216fea0ea6b1ae5cd4c72fc0fa675e06c24` | low | Tool and GitHub addresses in history. Dropped by a fresh snapshot. |
| `back…@localhost` | `a53f7ecb5d6998919be3355e4bf2f6ae764e539f` | low | Recovery commit of PR #43. No secret in the address. Dropped by a fresh snapshot. |
| `tests/test_family_accounts.py` `FORM_KEY` | `f803b7da98754e7a61853d651253357dcb94fb57` | low | gitleaks generic-api-key. Value starts with `QUJD` and the comment says it is 32 test bytes, base64, never a real key. Not on `main`. Leave it out of the snapshot. |
| `tests/test_match_report_v2.py` line 207 | `f042771726487aa051c3d3f064e6077ec682a490` | low | gitleaks generic-api-key on the schema id `vamo…`. False positive. No rotation needed. |
| `deploy/.env.example` | `1f3654b842436797cc2585bd3d61fba77b8316c3` | low | Placeholders only (`beta…`, `you@…`, `repl…` which is 10 characters). Branch `feature/web-beta` only. Keep deploy config private. |
| `docs/screens/*.png` | `c2e5aac5681930cfb89282d38c2e8e56213ad772` (removed later in `0402a5e44fb32dc385df806043285e68b6aa47b7` on that line) | low | Drawn UI, no faces, no match video. AGPL caption. Branch `cursor/vamos-pages-homepage-31c6` only. |
| `gold/`, `session/`, `sessions/`, `frames/` | none | info | No such paths in any of the 360 commits. |
| weight files (`*.pt`, `*.onnx`, `*.safetensors`) | none | info | No weight blob in history. `.gitignore` already blocks them. |
| private keys, `AKIA…`, `ghp_…` | none | info | gitleaks and the blob walk found none. |

Example emails inside tests (`priv…@example.org`, `alex…@example.com`, and the other `*@example.com` / `*@example.org` addresses) are fixtures, not people's inboxes. They can stay.

### Appendix: `~/VamosFootage` files and the commit that introduced the string

| Path | Commit |
|---|---|
| `apps/Vamos/README.md` | `eb92893be2dbb357958438a98d65f04d2bbd794a` |
| `apps/Vamos/VamosShared/EngineBridge.swift` | `eb92893be2dbb357958438a98d65f04d2bbd794a` |
| `docs/engineering_notes.md` | `c2d0b57da91b2493ddae40496c4614b776db2871` |
| `docs/player_id.md` | `b16b1224e81e2f5f8e5e7031e2a16baaff07ce4b` |
| `tools/ball_tracker/make_data.py` | `d97379824e26c8108a6fb20eadb0b60f63371017` |
| `tools/ball_tracker/run_phase1.sh` | `d97379824e26c8108a6fb20eadb0b60f63371017` |
| `tools/bounce_marker/serve.py` | `220cb6ec96cde2b42972f8f7c42d62b2cd7bf461` |
| `tools/cc_footage/README.md` | `e6dbc0e873ec6952efc1f23c6bf38edbdd4f75c6` |
| `tools/cc_footage/cc_footage.py` | `e6dbc0e873ec6952efc1f23c6bf38edbdd4f75c6` |
| `tools/cc_footage/vamos_cc_footage.sh` | `e6dbc0e873ec6952efc1f23c6bf38edbdd4f75c6` |
| `tools/player_id/pid_run.py` | `b16b1224e81e2f5f8e5e7031e2a16baaff07ce4b` |
| `tools/player_id/run_pid.sh` | `b16b1224e81e2f5f8e5e7031e2a16baaff07ce4b` |
| `apps/Vamos/Tests/VamosSharedTests/LibraryCatalogTests.swift` | `f1fa62098e1dfb99f301b20324e5f0674f3150b6` |
| `apps/Vamos/Tests/VamosSharedTests/LibraryFolderTests.swift` | `6d52f04ac488a7884c298c446c60f7ca66a5e648` |
| `apps/Vamos/Tests/VamosSharedTests/LibraryHomeTests.swift` | `5fb7dc9585a6a922594fc282f7b956c21536c241` |
| `apps/Vamos/Tests/VamosSharedTests/VamosPathsTests.swift` | `b36c6f45f72eedc0395f6d77aa0a9782079fde0d` |
| `apps/Vamos/Tests/VamosTests/TestCopyTests.swift` | `55658839252ab2a4f201d49867c7b5db3ccdbfe0` |
| `apps/Vamos/Vamos/TestCopy.swift` | `55658839252ab2a4f201d49867c7b5db3ccdbfe0` |
| `apps/Vamos/VamosShared/LibraryPreferences.swift` | `6d52f04ac488a7884c298c446c60f7ca66a5e648` |
| `apps/Vamos/VamosShared/VamosPaths.swift` | `b36c6f45f72eedc0395f6d77aa0a9782079fde0d` |
| `opencourtvision/app/clips.py` | `4172d4052c3bacaab2e860ae005a32b6dccd34be` |
| `opencourtvision/app/test_copy.py` | `55658839252ab2a4f201d49867c7b5db3ccdbfe0` |
| `opencourtvision/paths.py` | `b36c6f45f72eedc0395f6d77aa0a9782079fde0d` |
| `scripts/vamos_paths.sh` | `b36c6f45f72eedc0395f6d77aa0a9782079fde0d` |
| `tests/test_footage.py` | `9a41fc188bb17485333927b00a3ccdf9a04942fb` |
| `tests/test_paths.py` | `b36c6f45f72eedc0395f6d77aa0a9782079fde0d` |
| `tests/test_test_copy_guard.py` | `55658839252ab2a4f201d49867c7b5db3ccdbfe0` |
| `benchmarks/eval_score_prior.py` | `99e63ea7cfedc8f876d961b0ddec6b7dd45e401c` |
| `docs/scoring_state.md` | `a4c9856dd80189ab178bfdd983813240b726d879` |
| `tools/point_winner/pw_last_hitter_eval.py` | `a4c9856dd80189ab178bfdd983813240b726d879` |
| `tools/segnet/fullpass_17oct.sh` | `f13be42299087213a215fd917e59b61508be0257` |
| `docs/shared_training.md` | `1fa85efa07a6a9995c13c713106f451540fc9028` |
| `scripts/shared_train_mac.sh` | `1fa85efa07a6a9995c13c713106f451540fc9028` |
| `docs/post_point_cues.md` | `8921585d355cff7772d57086128aa5b31aada3ac` |

Fix for every row: do not put that default into the public snapshot. Read `$OCV_DATA` instead. Severity for each row is medium.

### Appendix: private-match result files and the commit that added them

| Path | Commit |
|---|---|
| `benchmarks/results/ball_net_opt_19oct.json` | `fa41e7e43342eb00422dad047a268207b78ed887` |
| `benchmarks/results/ball_track_v2_19oct.json` | `c470d43af6033cbe4b38500c39672557c1433aae` |
| `benchmarks/results/ball_tracker_phase1_17oct.json` | `9a5638a0645a979b23e340f4bdcb4c36c6c6bd2f` |
| `benchmarks/results/framing_check_17oct.json` | `d8520f6c7b1752a1b17ad152e17d9deae6adb7c6` |
| `benchmarks/results/framing_check_17oct_vision.json` | `d8520f6c7b1752a1b17ad152e17d9deae6adb7c6` |
| `benchmarks/results/match_state_cues_17oct.json` | `dea40297f52f9b7169755a5d2203d1d1950953ff` |
| `benchmarks/results/match_state_cues_17oct_tiled.json` | `38e19916574fe2b7d412c4a22961f327f5027f8f` |
| `benchmarks/results/match_state_hmm_17oct.json` | `11796d90c6b57c25dbf77bbae3aa5d33fbad62e1` |
| `benchmarks/results/match_state_v1_17oct.json` | `6b93b89f6820b7077c7b4dbd0c75e2508423133f` |
| `benchmarks/results/matchstate_17oct.json` | `fa41e7e43342eb00422dad047a268207b78ed887` |
| `benchmarks/results/physics_ball_17oct.json` | `a2a3dba660bae9dd413ce86160d25bad352a1b91` |
| `benchmarks/results/point_winner_17oct_v2_diagnosis.json` | `58ebd285e4f2a628af6fb1b364841887e424d721` |
| `benchmarks/results/point_winner_ask_17oct.json` | `f00c21a2afc3b2ce99e40dc10e4e20704df0c7cd` |
| `benchmarks/results/point_winner_calibration_17oct.json` | `23ebcf6deab33af376db248685f948eabd55d573` |
| `benchmarks/results/point_winner_endpoint_17oct.json` | `2a61842569c15a025a62688480a5c85c82f444e0` |
| `benchmarks/results/point_winner_joint_17oct.json` | `0ed98057f99726066ac3330d11adff37d53f1296` |
| `benchmarks/results/point_winner_postpoint_17oct.json` | `8921585d355cff7772d57086128aa5b31aada3ac` |
| `benchmarks/results/point_winner_postpoint_key_17oct_gap6.json` | `d1da66eb36aa2624f29f0ec778d39a2107ac21cb` |
| `benchmarks/results/point_winner_postpoint_key_17oct_v2r.json` | `d1da66eb36aa2624f29f0ec778d39a2107ac21cb` |
| `benchmarks/results/point_winner_s6_v3_ownball_17oct.json` | `9a5638a0645a979b23e340f4bdcb4c36c6c6bd2f` |
| `benchmarks/results/point_winner_stages_17oct.json` | `c4f536930228dd6b49e72cbfbaea52883dd6339a` |
| `benchmarks/results/point_winner_stages_17oct_diag_sv_last_contact.json` | `c4f536930228dd6b49e72cbfbaea52883dd6339a` |
| `benchmarks/results/point_winner_stages_17oct_v2.json` | `7ae25c3d3f34d73f557d83e15fa5d923aef0bc34` |
| `benchmarks/results/point_winner_stages_17oct_v2r.json` | `58ebd285e4f2a628af6fb1b364841887e424d721` |
| `benchmarks/results/point_winner_stages_17oct_v2r_diag_sv_last_contact.json` | `58ebd285e4f2a628af6fb1b364841887e424d721` |
| `benchmarks/results/point_winner_stages_17oct_v2r_s6.json` | `3463592a46134e8f5a8f82dbd050b9aaa976b942` |
| `benchmarks/results/segmentation_v2_17oct.json` | `32ea37fa3fdfd865c1f113aa4f0ecba6839d6f98` |
| `benchmarks/results/segmentation_v2_tracks_17oct.json` | `1de96a6e8d9fe7cb0addd30309dbccad64982880` |
| `benchmarks/results/segmentation_v2_tracks_pose_17oct.json` | `6667cb72ff702be52bc1ceae1581f166621215aa` |
| `benchmarks/framing_check_17oct.py` | `b1eb6ef4ccc1d394099ca30e5c6259cba506a312` |
| `tools/matchstate/eval_17oct.py` | `fa41e7e43342eb00422dad047a268207b78ed887` |

Fix for every row: leave it in the private repo. Severity for each row is medium. The public benchmark is `benchmarks/run_eval.py` on synthetic clips, plus `examples/match_report_v2/`.

## Release checklist

- [ ] Counsel agrees the engine is MIT and the public AGPL mirror is either left as a historical snapshot or replaced later without a force-push from this task.
- [ ] Create an empty public repo. Seed it with one commit of a scrubbed tree. Do not push this private history.
- [ ] Apply the exclude list above. Confirm `git log --all -- tests/fixtures/point_labels_17oct.json` is empty in the new repo.
- [ ] `models/registry.yaml` and `NOTICE` match. `pytest tests/test_model_registry.py` passes. No weight file is in the tree.
- [ ] `policy.py` still has line calls, automatic scoring, and ball speed off for `US` and for `None`. `outputs_3d` and `frame_push` stay off. Do not edit those sets to make a demo look complete.
- [ ] Research imports of `ultralytics` are absent from the public tree.
- [ ] `make dev` passes on a machine that has no `~/VamosFootage` and no `tests/fixtures/*17oct*`.
- [ ] README, `LICENSE`, `pyproject.toml`, and `NOTICE` all say MIT. The OFL fonts still have their OFL files.
- [ ] `CONTRIBUTING.md` requires DCO (`git commit -s`), and the PR template asks for it.
- [ ] `CODE_OF_CONDUCT.md` is Contributor Covenant 2.1.
- [ ] Starter issues in `docs/good-first-issues.md` are filed by a person, not by this branch. Fifteen drafts, slices 1a–1h.
- [ ] Security contact stays antonyvo@mail.grokbot.com. No public issue for a vulnerability.
- [ ] Patents (ball tracking, line calling, the whole-match decoder) are reviewed before the public repo is announced. This checklist does not clear them.

## Clean-machine proof

`make dev` creates `.venv`, installs `.[dev]`, and runs only `tests/test_match_report_v2.py`, `tests/test_feature_policy.py`, and `tests/test_model_registry.py`. Those tests read `examples/match_report_v2/` (`video.synthetic` is true on every fixture) and do not read `tests/fixtures`. This VM's Python had no `ensurepip`, so `python3.12-venv` was installed first. The devcontainer image already includes venv. After that, a deleted `.venv` and `make dev` produced:

```
python3 -m venv .venv
.venv/bin/pip install -U pip
.venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q tests/test_match_report_v2.py tests/test_feature_policy.py tests/test_model_registry.py
...........................                                              [100%]
27 passed in 14.03s
```

The full tree, same venv, afterwards:

```
.venv/bin/ruff check .
All checks passed!
.venv/bin/python -m pytest -q
809 passed, 8 skipped in 222.25s
```
