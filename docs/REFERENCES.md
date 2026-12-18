# References

Cite these wherever code, configs, or docs use a method, number, or definition taken from them.
In code, use a short comment like `# Ref: [CADDIE] §3.3.1 (adaptive bbox interpolation)`.

## [CADDIE]
Changsoo Jung, Fan Yang, Nathaniel Blanchard, Hon Yung Wong.
*CADDIE: Compact Adaptive Detection-Driven Inference for Real-Time Golf Club Pose Estimation.*
CVPR 2026 Workshops (CVsports), pp. 9978–9987.
https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Jung_CADDIE_Compact_Adaptive_Detection-Driven_Inference_for_Real-Time_Golf_Club_Pose_CVPRW_2026_paper.pdf
Local copy: `CADDIE.pdf` (git-ignored). No code, weights or dataset publicly released as of 2026-12-18.

Used so far:
- Five-keypoint club schema definitions (§3.1, Fig. 5) → `docs/AUDIT_PHASE1.md` §6.3, `src/dataio/keypoints.py` (`ClubKpt`, `CLUB_SCHEMAS["caddie5"]`)
- Evidence that two-stage detect→crop→heatmap beats single-stage YOLO-pose on club keypoints (§4.1, Tables 2–3) → audit §5.1, §6.4
- Crop must contain the grip; YOLO two-stage lost the grip outside its crop (§4.2) → audit §6.4
- Temporal design: Kalman on box centre + EMA on box size; bbox interpolation with stride (§3.3, Tables 4–5) → audit §5.1, §6.5
- Their PCK@5 is in 360×360 crop space at 200–300 fps, so ours is reported in full-image pixels and shaft-relative instead (§3.1, §4) → `src/analysis/club_eval.py`, HANDOFF §3

## [GolfPose]
Ming-Han Lee, Yu-Chen Zhang, Kun-Ru Wu, Yu-Chee Tseng.
*GolfPose: From Regular Posture to Golf Swing Posture.* ICPR 2024, pp. 387–402.
https://github.com/MingHanLee/GolfPose · Dataset under a custom EULA (see repo `LICENSE`).

Used so far:
- Club keypoints `shaft, hosel, heel, toe_down, toe_up` (`configs/mmpose/_base_/datasets/golfswing_club.py`) → audit §6.3

## [Roboflow-GCK]
*Golf Club Keypoints* v9 (annotateathon), CC BY 4.0.
https://universe.roboflow.com/annotateathon/golf-club-keypoints — local export in `data/annotated_frames/`.
