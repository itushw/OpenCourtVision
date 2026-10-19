# Third-party notices

OpenCourtVision is proprietary. **No third-party source code is vendored in this repository.** The items below are
either optional runtime dependencies (installed by the user, not redistributed) or publications whose ideas were
reimplemented independently.

## Optional runtime dependencies

| Package / asset | Licence | Used by | Notes |
|---|---|---|---|
| numpy, scipy | BSD-3-Clause | core | |
| opencv-python | Apache-2.0 (OpenCV ≥ 4.5) | reel, `ocv-pose extract` | |
| mediapipe + Pose Landmarker .task models | Apache-2.0 | `ocv-pose extract --backend mediapipe` | model downloaded at runtime to `$OCV_CACHE`, never committed |
| Apple Vision (VNDetectHumanBodyPoseRequest) via pyobjc | macOS system framework; pyobjc MIT | `--backend apple-vision` | |
| umap-learn | BSD-3-Clause | optional syllable map | falls back to PCA |
| mlx-whisper | MIT | `--stt` | |
| torch | BSD-3-Clause | optional TrackNet | TrackNet weights are not shipped; check their licence before use |

**Deliberately excluded:** Ultralytics YOLO / YOLO-Pose (AGPL-3.0) and keypoint-MoSeq (Harvard non-commercial licence).

## Ideas reimplemented (no code or data copied)

- P. Wang & N. Christie, "Federer, Syllable by Syllable" (2026), https://pwang724.github.io/federer/. Code repository not publicly available, so no licence. Ideas only.
- C. J. Wei, "Automated Video-Based Analytics Framework for Tennis Doubles", arXiv:2507.02906. Repository github.com/jiaawe/tennis-prediction has no licence file. The taxonomy and labelling rules come from the paper text.
- C. Weinreb et al., "Keypoint-MoSeq", Nature Methods (2024), doi:10.1038/s41592-024-02318-2. Cited for the "syllable" concept only. Our segmenter is different (k-means + sticky Viterbi).
