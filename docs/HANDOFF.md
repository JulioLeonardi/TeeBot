# TeeBot modernization: handoff

Status as of 2026-12-18. Branch `modernization` (local, **not pushed**), 5 commits ahead of `main`.
Read [AUDIT_PHASE1.md](AUDIT_PHASE1.md) for the full audit and plan. This page covers only what is still open and the order to do it in.

**Next up: the Modal runs (Phases 2 and 4).** Everything that runs on CPU is built and tested. The remaining high-value work needs a GPU, and the GPU is on Modal.

---

## 1. Where things stand

| Phase | Status | Where |
|---|---|---|
| 1 Audit | ✅ | `docs/AUDIT_PHASE1.md`, `docs/REFERENCES.md` |
| 2 Model research & benchmarks | ⏳ **open: needs Modal** | §3 below |
| 3 Canonical keypoints, schema v2, VideoSource | ✅ | `src/dataio/keypoints.py`, `src/dataio/seq_v2.py`, `src/video/source.py` |
| 4 Club false positives / new club model | ⏳ **open: needs Modal** | §4 below |
| 5 Tracking, scene cuts, swing events | ✅ | `src/tracking/tracker.py`, `src/events/swing_events.py` |
| 6 Labelled 2D measurements, view-aware feedback | ✅ | `src/analysis/metrics.py` |
| 7 Long-session runner, model registry | ✅ | `src/session/`, `src/models/`, `scripts/bench_session.py` |
| 8 Evaluation & benchmarking tools | ⏳ open | §6 |
| 9 Remove superseded code | ⏳ open: do last | §6 |

The tests are 106 unit/integration tests and all pass on CPU (`.venv`, Python 3.12, torch CPU, ultralytics 8.4.x, scikit-learn 1.10). Every number in the audit's §8 table was measured. None are invented, and none come from a GPU.

**Two pipelines exist side by side:**
- **Per-clip (legacy, still the default):** `src/pipelines/score_video.py` → `extract.py`. It writes v1 JSON and, alongside it, a tracked v2 `.npz` with events and measurements. Its phase labels stay on the legacy detector unless `--phase_backend v2` is passed, because the isoforest model was trained on the legacy features.
- **Session (new):** `python -m src.session.runner`. It decodes once, resumes after interruption, and handles multiple swings. It's v2 end to end. It is **not yet wired into Modal or the web app**.

---

## 2. Modal prerequisites (do these first)

Do these before any Modal benchmark or training run. Each one is small.

1. **Fix [#3](https://github.com/JulioLeonardi/TeeBot/issues/3)**: `modal_app.py` still mounts `data/yolov8_club` and `data/yolo_pose`. Club weights are now in `data/models/YOLO/best.pt` (git-ignored). Pose weights aren't in the repo; let Ultralytics download `yolo11m-pose.pt` at image build. Also fix the 413 message (it says 150 MB, while the limit is 50 MB).
2. **Pin the Modal image.** It pins `torch==2.2.2` and `numpy<2`, but `ultralytics>=8.0.0` floats, and 8.4 deprecates `predict(half=...)`; see [#5](https://github.com/JulioLeonardi/TeeBot/issues/5). Pick one ultralytics version, use it locally and on Modal, and record it ([#4](https://github.com/JulioLeonardi/TeeBot/issues/4)). The code needs `psutil` (an ultralytics dependency) and `pyyaml` (already listed).
3. **Data to a private Modal Volume (owner action).** The Roboflow export (`data/annotated_frames/`), weights (`data/models/YOLO/`) and clips (`data/swing_videos/`) are git-ignored on purpose. Upload them to a **private** Volume. Never bake them into a public image or commit them. The owner runs `modal` auth and the upload, because the agent has no Modal credentials.
4. **Add a separate Modal entrypoint for benchmarks.** Something like `modal_bench.py`, so the public web app is not touched. It should run `src.session.runner.process_video` on the Volume clips with `device="cuda:0"`, and copy `session.json` (which holds per-stage timings, peak RSS and GPU peak memory) back to the Volume.

---

## 3. Phase 2 on Modal: benchmarks

Goal: real GPU numbers that decide the pose and club models. Report measured values only.

| # | Task | How | Output |
|---|---|---|---|
| 2.1 | **End-to-end GPU throughput** of the session runner with the current models (`yolo11m-pose` + club `best.pt`) on Swing1–5 | ✅ T4 done (measured 2026-12-18); a faster GPU is not yet run. See the notes below this table | Stage A runs at **58–60 fps** on 1080p clips. Per clip: decode 1.2–1.5 s, inference 5.6–7.3 s (about 80% of Stage A). GPU peak 450 MB. Peak host RSS 5.8 GB on GPU vs 1.1 GB on CPU for Swing5 (the difference is the CUDA runtime). Events are **identical to a CPU run** on Swing5 |
| 2.2 | **Pose model comparison** on DTL golf frames: `yolo11m-pose` vs `yolo11x-pose` vs RTMPose/RTMW via `rtmlib` (Halpe-26 gives real heel/toe points; COCO-17 has no feet) | New `KeypointModel` adapter per model in `src/models/` + `registry.register_kind`. The rest of the pipeline is unchanged. Halpe-26 needs a `BODY_SCHEMAS["halpe26"]` entry in `src/dataio/keypoints.py` | FPS and GPU memory per model. Accuracy needs labelled body keypoints, which don't exist yet; for now report wrist/elbow left/right swap rate (`tracking.stats.body.lr_swaps`), measured fraction, and event confidence |
| 2.3 | **Club model baseline on a leakage-free split** | ✅ tools + first numbers (§3.1). Clean baseline still needs a retrain on Modal | Baseline numbers for Phase 4 to beat |
| 2.4 | **GolfPose club checkpoints** (optional) | Download from the gofile links in the GolfPose README and mirror them privately (links are fragile). mmpose stack (py3.8) in its own image; run on our frames as an offline labeller for hosel/heel/toe | Is it useful as a teacher? Not for production (single indoor lab, 7-iron, ViTPose-H is heavy) |

**2.1 notes:**
- Swing1–4 give 2 swings each.
- Swing5 gives 3 on both CPU and GPU: one take is split at impact ([#7](https://github.com/JulioLeonardi/TeeBot/issues/7)).
- Swing3's top-of-backswing confidence is 0.01 / 0.13, because of the club false positive (§3.1).
- Results are in `data/outputs/modal_bench/` and on the Volume in `/data/bench/T4/`.

**Leakage-free split (required for 2.3 and Phase 4).** The current Roboflow train/valid/test split leaks: every source video is in all three splits (AUDIT §5.4). `frame_NNNN` images are frame NNNN of `Swing1/2/3.mp4`; the map is `data/annotated_frames/frame_source_map.json` (local only, git-ignored). Proposed split:
- train = Swing1 + Swing2 + Golf-Swing-Comp-1
- valid = Comp-2
- test = Swing3
- Swing4/5 have no labelled frames; use them for temporal checks and hard-negative mining.

Caveat: probably one session and one golfer, so this measures generalization across clips, not across people or places.

### 3.1 Results for 2.3 (measured 2026-12-18, CPU, conf 0.15, imgsz 640)

Tools:
- `scripts/make_club_split.py` writes `data/annotated_frames/club_split_v1/` (git-ignored) plus `split_manifest.json`. Valid and test keep one image per source frame; every copy of a frame has identical labels (checked).
- `scripts/eval_club.py` scores the model. Metrics live in `src/analysis/club_eval.py`.
- Swing3 is scored on native 1920×1080 video frames. Comp-2 has no video here, so it's scored on the stretched 1280×720 export.
- Results are in `data/outputs/club_eval/`.

| Model | Split (unique frames) | Detected | PCK@10 px | PCK@20 px | PCK@0.1·shaft | Median error |
|---|---|---|---|---|---|---|
| `best.pt` | test = Swing3 (194), native | 0.98 | 0.35 | 0.59 | 0.55 | 15.0 px |
| `best.pt` | valid = Comp-2 (114), export | 1.00 | 0.62 | 0.92 | 0.92 | 8.0 px |
| `best1.pt` | test = Swing3 (194), native | 0.64 | 0.18 | 0.48 | 0.49 | 14.2 px |
| `best1.pt` | valid = Comp-2 (114), export | 1.00 | 0.65 | 0.91 | 0.90 | 7.9 px |

**These numbers are not leakage-free.** `best.pt` (Roboflow v8) and `best1.pt` (v7) were trained on the old, leaky splits, so they have very likely seen these Swing3 and Comp-2 frames. The scores above are optimistic upper bounds. The clean Phase 4 baseline is the same recipe (YOLOv8n-pose, imgsz 640) **retrained on `club_split_v1/train`** and scored with the same command.

**Finding: Swing3 errors are one fixed false positive.**
- On 63 of 194 Swing3 frames (32%), the predicted heel is more than one shaft length from the true heel.
- Those detections are confident: median box confidence 0.48, vs 0.72 for correct frames.
- Visual check (frames 48, 111, 300, 390): the model locks onto the same thin vertical background object beside the golfer's trail leg. This happens when the real club is short or foreshortened (top of the backswing, early downswing).
- That's why PCK levels off at about 0.65 even at 40 px.
- It's the hard-negative case of Phase 4 §4.1. Native vs exported frames give the same shaft-relative PCK (0.546), so frame reading isn't the cause.

**False positives on footage with no club:**
- On `data/negative_videos/Cut nature trail.mp4` (5,558 frames, 1080p, trees and a trail), `best.pt` detects a club in **2,015 frames: 363 per 1000** (CPU, conf 0.15).
- `Nature trail.mp4` (about 65 min, 640×360) is the pool for mining hard negatives.
- Both videos are git-ignored and also stored on the Volume.

**Modal status:**
- The private Volume `teebot-data` holds `swing_videos/`, `models/YOLO/best.pt`, `negative_videos/` and `annotated_frames/`. The last includes `club_split_v1/`, `club_split_v1_neg/` and `negatives_v1/`.
- Training runs are in `/data/runs/club/<name>/`.
- GPU jobs need a payment method on the account; the account has one now. Usage draws from the plan's monthly credit first, and a spend limit is set.

### 3.2 Clean baseline: `v8n_baseline` (Modal T4, measured 2026-12-18)

`modal_train.py --name v8n_baseline` uses `best.pt`'s recipe: YOLOv8n-pose, 250 epochs, patience 100, imgsz 640, batch 16, seed 0. It trains on `club_split_v1`. Evaluation runs on GPU with FP16.

| Model | Split | Detected | PCK@20 px | PCK@40 px | PCK@0.1·shaft | Median error | False positives / 1000 (nature clip) |
|---|---|---|---|---|---|---|---|
| `best.pt` (leaky) | test = Swing3 | 0.98 | 0.59 | 0.65 | 0.55 | 15.0 px | 363 |
| **`v8n_baseline`** | test = Swing3 | 0.87 | 0.55 | **0.80** | **0.52** | 15.0 px | **361** |
| `best.pt` (leaky) | valid = Comp-2 | 1.00 | 0.92 | 0.99 | 0.92 | 8.0 px | |
| **`v8n_baseline`** | valid = Comp-2 | 0.92 | 0.64 | 0.83 | **0.61** | 14.3 px | |

- **Phase 4 must beat the bold numbers.**
- **Leakage inflated Comp-2 a lot:** 0.92 → 0.61.
- **Swing3:** the clean model has fewer gross errors (PCK@40 px 0.65 → 0.80) but detects a club on fewer frames.
- **False positives:** removing leakage doesn't change them.
- **Weakest keypoint:** the grip, at 0.43 PCK@0.1·shaft on Swing3.

### 3.3 A/B: hard negatives, `v8n_neg` vs `v8n_baseline` (Modal T4, measured 2026-12-18)

The recipe is the same in both runs. The only change is the 120 mined negatives in train (§4.1). Valid and test are byte-identical.

| Model | Swing3 detected | Swing3 PCK@0.1·shaft | Swing3 PCK@40 px | Swing3 median | Comp-2 PCK@0.1·shaft | **False positives / 1000 (nature clip)** |
|---|---|---|---|---|---|---|
| `v8n_baseline` | 0.87 | 0.52 | 0.80 | 15.0 px | 0.61 | 361 |
| `v8n_neg` | 0.74 | 0.56 | 0.73 | 11.9 px | 0.55 | **2.0** |

Swing3 frame by frame (CPU, conf 0.15). "Correct" means every labelled keypoint is within 0.2·shaft; "wrong object" means the heel is more than one shaft length off:

| Model | Correct | Near | Wrong object | Missed |
|---|---|---|---|---|
| `best.pt` (leaky) | 115 | 12 | 63 | 4 |
| `v8n_baseline` | 130 | 30 | 9 | 25 |
| `v8n_neg` | 134 | 10 | **0** | 50 |

**Reading:**
- Hard negatives remove the false positives. Nature-clip false positives drop about 180× (361 → 2 per 1000), and wrong-object detections on Swing3 go to zero, including the fixed background object from §3.1.
- The cost is recall: missed frames double, from 25 to 50.
- A lower threshold recovers only a little. With `v8n_neg` on CPU:
  - conf 0.10: detected 0.76, 5.2 false positives / 1000.
  - conf 0.05: detected 0.78, 11 false positives / 1000.
- So the misses aren't a threshold problem. They need better positives or a better model: §4 items 2–4, i.e. a bigger model, letterboxed data, or two-stage.
- Comp-2 drops 0.61 → 0.55. This is one seed per run, so differences of about 0.05 may be noise.

**Caveats:**
- The negatives and the false-positive test clip are **the same trail**. The frames don't overlap, but the scenery does, so 2.0 / 1000 is optimistic for other places. Negative footage from a different location (a driving range, a backyard) is needed for a fair number.
- A miss is cheaper than a wrong detection downstream: the tracker bridges short gaps, while wrong detections were what corrupted Swing3's events.

Weights: `/data/runs/club/<name>/weights/best.pt` on the Volume; local copies in `data/models/club_runs/` (git-ignored).

### 3.4 Two-stage club model (measured 2026-12-18)

Stage 2 is `kpt_atto_v1`: the CADDIE-style heatmap keypointer (`src/models/club_heatmap.py`), 120 epochs on `club_split_v1`, seed 0. Two Stage 1 options are compared:
- `det_v11n_neg`: a YOLO11n box detector, `best.pt` recipe, trained on `club_split_v1_neg`.
- `v8n_neg`: its boxes, reused as Stage 1.

| Model | Swing3 detected | PCK@5 px | PCK@10 px | PCK@0.1·shaft | Grip PCK@0.1·shaft | Median error | Comp-2 PCK@0.1·shaft | False positives / 1000 |
|---|---|---|---|---|---|---|---|---|
| `v8n_baseline` (single stage) | 0.87 | 0.08 | 0.22 | 0.52 | 0.43 | 15.0 px | 0.61 | 361 |
| `v8n_neg` (single stage) | 0.74 | 0.10 | 0.31 | 0.56 | 0.50 | 11.9 px | 0.55 | 2.0 |
| **`det_v11n_neg` → `kpt_atto_v1`** (GPU) | 0.81 | **0.60** | **0.70** | **0.72** | **0.70** | **3.0 px** | **0.81** | 24.6 |
| **`v8n_neg` → `kpt_atto_v1`** (CPU) | 0.74 | **0.60** | 0.68 | 0.71 | 0.66 | **2.7 px** | 0.77 | **2.0** |

Swing3 pixels are native 1920×1080.

**Reading:**
- **Stage 2 fixes localization.** On Swing3:
  - Median error drops 5×, from 12–15 px to about 3 px.
  - PCK@10 px rises from 0.22–0.31 to about 0.70.
  - The grip, the hardest keypoint, rises from 0.43–0.50 to 0.66–0.70.
  - Comp-2 rises from 0.55–0.61 to 0.77–0.81.
  - This matches CADDIE's finding that a heatmap Stage 2 is what makes the difference [CADDIE §4.1].
- **Stage 1 is now the limit.** With `v8n_neg` boxes, 95% of detected frames are correct within 0.1·shaft (0.71 of 0.74). PCK levels off at about the detection rate.
- **The Stage 1 choice is a trade-off:**
  - `det_v11n_neg`: more frames detected (0.81), but 24.6 false positives / 1000.
  - `v8n_neg`: fewer detected (0.74), but 2.0 / 1000.
- **Stage 1 box metrics** for `det_v11n_neg`:
  - Comp-2: P 0.91, R 0.78, mAP50 0.88.
  - Swing3: P 0.75, R 0.61, mAP50 0.60, mAP50-95 0.19. Boxes around the thin club fit loosely.
- **Stage 2 overfits after epoch 14.** Valid PCK@0.1·shaft with labelled boxes peaks at 0.84 at epoch 14 and ends at 0.78. `best.pt` is the epoch-14 checkpoint, selected on Comp-2. That makes the Comp-2 numbers slightly optimistic; Swing3 is unaffected. Shorter training or stronger augmentation is worth trying.
- **One seed per run**, so differences of about 0.03 may be noise.

**Next steps for Stage 1** (recall without false positives):
1. ~~When the detector misses, use a predicted box [CADDIE §3.3].~~ Done: see §3.5.
2. A larger detector (YOLO11s) with more varied negatives.
3. Negative footage from a second location, to get a fair false-positive number.

Weights: `/data/runs/club/{det_v11n_neg,kpt_atto_v1}` on the Volume; local copies in `data/models/club_runs/`. Results are in `data/outputs/club_train/` and `data/outputs/club_eval/v8nneg_atto_*.json`.

### 3.5 Box fallback when Stage 1 misses (measured 2026-12-18, CPU)

`TwoStageClubModel` (`src/models/two_stage.py`) now handles Stage 1 misses [CADDIE §3.3]:
- When the detector misses a frame, Stage 2 runs on a box predicted from the previous frames' keypoints. The box moves at constant velocity and is sized like a labelled box (1.36× keypoint extent).
- At most `fallback_frames` (5) misses in a row are filled. A result is kept only if the mean heatmap peak is ≥ `fallback_min_conf` (0.3).
- These detections have `box_conf = 0.0`, and they still pass through the tracker's gates in Stage B.
- The model expects consecutive frames. The session runner resets it at the start of each video.
- `scripts/eval_club.py --sequential` runs every video frame in order, as the runner does. Without that flag, the fallback is off.

Results with `v8n_neg` → `kpt_atto_v1`, Swing3 test (194 labelled frames, all 595 frames run in order):

| Fallback | Detected | PCK@5 px | PCK@10 px | PCK@0.1·shaft | Median error | False positives / 1000 (nature clip) |
|---|---|---|---|---|---|---|
| off | 0.74 | 0.60 | 0.68 | 0.71 | 2.7 px | 2.0 |
| 5 frames, conf ≥ 0.5 | 0.74 | 0.60 | 0.68 | 0.71 | 2.7 px | – |
| **5 frames, conf ≥ 0.3 (default)** | **0.81** | **0.64** | **0.73** | **0.76** | **2.8 px** | **2.0** |
| 5 frames, conf ≥ 0.2 | 0.82 | 0.64 | 0.74 | 0.77 | 2.8 px | – |
| 5 frames, conf ≥ 0.1 | 0.84 | 0.66 | 0.75 | 0.78 | 2.8 px | – |
| 5 frames, conf ≥ 0.0 | 0.85 | 0.66 | 0.75 | 0.78 | 2.8 px | 10.4 |

At conf ≥ 0.3, a fallback of 10 or 15 frames gives the same numbers as 5, because low confidence ends the gap first.

**Reading:**
- At the default setting, frames with a club rise from 0.74 to 0.81 and PCK@0.1·shaft from 0.71 to 0.76. False positives don't change (2.0 / 1000).
- Thresholds of 0.1–0.2 add about 0.02 PCK, but their false-positive rate wasn't measured. Thresholds near 0 multiply false positives by 5.
- **Full session on Swing3** (`yolo11m-pose` + two-stage, CPU; outputs in `data/outputs/fallback_session/`):
  - The fallback adds 28 club frames (436 → 464). The tracker rejects none of them as discontinuous; wrist-gate rejections stay at 32.
  - Swing 2's impact moves from frame 460 to frame **467**. The labelled clubhead is lowest at frame 468 (labels every 3 frames), so the error drops from 8 frames to 1.
  - Event confidences rise: swing 1 top 0.61 → 0.76 and impact 0.68 → 0.75; swing 2 impact 0.35 → 0.67. Swing 1's events don't move; its impact, frame 132, matches its labels.
  - Swing 2's top still says "club estimate disagrees with hands" (confidence 0.27).
- **Caveats:**
  - One test clip, one seed.
  - Comp-2 has no video locally, so the fallback can't be measured on it.
- **Settings:** `fallback_frames` and `fallback_min_conf` are `ModelSpec` fields, so they can be set in the session YAML, e.g. `club: {kind: club_two_stage, weights: "det.pt|kpt.pt", fallback_frames: 5}`. They are part of the resume key, and so is each file of a two-stage weights string.

**Evaluation details to keep fixed:**
- Report PCK in **full-image pixels** at 30 fps footage, and also normalized by shaft length.
- CADDIE's 88.5% PCK@5 is in 360×360 crop space at 200–300 fps, so it isn't comparable [CADDIE §3.1, §4].
- Report false positives per 1000 frames on footage with no club in it.

---

## 4. Phase 4 on Modal: club detection

In order of value per effort (AUDIT §6.4):

1. **Hard negatives.** In progress (2026-12-18):
   - `scripts/mine_negatives.py` mined `Nature trail.mp4`, skipping frames 0–6457. "Cut nature trail.mp4", the false-positive test clip, **is frames 0–5557 of the same video** (checked frame by frame), plus a 30-second margin.
   - `best.pt` fired on 6,991 of 22,015 scanned frames (318 per 1000).
   - The 120 most confident detections, at least 2 s apart, became `negatives_v1/`: trunks, railings, branches, shadows. That's 14% of train.
   - `club_split_v1_neg` = `club_split_v1` plus those images in train only.
   - The A/B run `v8n_neg` uses the same recipe as `v8n_baseline`.
   - Frames from Swing4/5 that the tracker rejects are **not** usable as backgrounds, because they contain a real club.

   Original plan, the dataset has **zero** background images. Mine false positives:
   - Run the current model over Swing4/5 and other footage.
   - Collect the detections the tracker rejects: `club.state == REJECTED`, reason `wrist_gate` in `tracking.stats.club.rejected`.
   - Add those frames plus tree/branch/fence/shadow frames as unlabelled backgrounds, about 10–20% of training images.
2. **Stop stretching images.** The export was resized to 1280×720 with "Stretch"; re-export with letterbox or no resize.
3. **Retrain the single-stage model** (YOLOv8n → YOLO11n/s-pose) on the leakage-free split as an A/B baseline.
4. **Two-stage model:** a box detector, then a heatmap keypointer on a padded square crop anchored so the **grip stays inside the crop** [CADDIE §3.2, §4.2]. CADDIE shows single-stage YOLO-pose under 30% PCK@5 vs 88.5% for two-stage on their data; verify on ours.
5. **Schema decision:** consider re-labelling to the CADDIE five points. Add `GRIP_BOTTOM` and `HOSEL`; the existing grip/heel/toe labels map to `GRIP_END`/`HEAD_HEEL`/`HEAD_TOE`. The canonical schema already supports it (`CLUB_SCHEMAS["caddie5"]`).
6. **Success criteria:** lower false positives per 1000 frames on negative-only footage; higher full-image PCK on the test video. On real clips, fewer `wrist_gate` rejections and higher event confidence, especially on Swing3, whose bad club detections currently make top/impact fall back to the hands (AUDIT §8 Phase 5 notes).

Cite CADDIE in code and docs wherever its ideas are used (`# Ref: [CADDIE] §x`), and add the usage to `docs/REFERENCES.md`.

---

## 5. Open GitHub issues

Standalone fixes, queued for agents. Each issue has its own acceptance criteria.

| Issue | What | Priority |
|---|---|---|
| [#3](https://github.com/JulioLeonardi/TeeBot/issues/3) | Modal weights paths + size message | **Blocks Modal**: do first |
| [#5](https://github.com/JulioLeonardi/TeeBot/issues/5) | `predict(half=...)` deprecated in ultralytics 8.4 | Before Modal (version pinning) |
| [#4](https://github.com/JulioLeonardi/TeeBot/issues/4) | `requirments.txt` typo, version bounds, dev requirements | Before Modal (same pinning pass) |
| [#6](https://github.com/JulioLeonardi/TeeBot/issues/6) | `isoforest_pipeline.joblib` won't load on scikit-learn 1.10 | Needed for anomaly scores; consider retraining on `--phase_backend v2` features |
| [#2](https://github.com/JulioLeonardi/TeeBot/issues/2) | Rules / anomaly model silently skipped (missing default paths); Modal passes `rules=[]` | Owner decides the rule thresholds; don't invent them |
| [#1](https://github.com/JulioLeonardi/TeeBot/issues/1) | Default MediaPipe backend crashes (`mp.solutions` removed) | Low: YOLO pose is the working backend |

New small, standalone problems go in GitHub issues, not in docs. The repo is **public**: no personal details or private data in issue text.

---

## 6. Still open from the plan (non-Modal)

**Phase 8: evaluation tools.** Build these as the Modal work produces data:
- **Event accuracy:** there are **no labelled events** yet, so event quality is a visual check only (impact within about 1 frame on 4/5 clips). Labelling the 7 events on Swing1–5 (both takes, about 10 swings) takes minutes and gives real frame-error numbers. Build a small labelling sheet + `scripts/eval_events.py`.
- **Club evaluation:** `scripts/eval_club.py` (PCK at several pixel thresholds, false positives per 1000 frames) for §3/§4.
- **Visual QA render** (AUDIT §7): frame, pose, club with measured vs estimated styling, trajectory, phase, confidences. The legacy `src/overlay/render.py` doesn't show v2 states yet.
- **Benchmarks:** `scripts/bench_session.py` already exists for the pipeline itself (stand-in model).

**Phase 9: remove superseded code.** Only after the comparisons above:
- `src/detect/phases.py` (legacy phase state machine, never emits Impact/Follow/Finish)
- the System C phase windows in `src/feedback/phase_assessment.py`
- `src/detect/swing_segments.py` (about 110 thresholds; replaced by `src/session/segment.py` for sessions)
- duplicate helpers and the v1 writers

Then switch `score_video` / Modal to the session runner and make `--phase_backend v2` the default once the anomaly model is retrained (#6).

**Known limitations:**
- **Swing window for legacy feedback:** the per-clip feedback still uses the legacy focus window, which can span a cut (Swing4: frames 101–532 across the cut at 204). The v2 measurements and session runner are unaffected.
- **Slow-motion footage:** all the provided clips are about 2.5–3× slow motion, so tempo durations are in video time. The ratio is unaffected. A `time_scale` setting would fix the durations; nothing in the file reveals the slow-down.
- **Stage B memory** grows by about 1.2 KB per frame (about 125 MB per hour at 30 fps). Stage A is flat. Fine for practice sessions; revisit for multi-hour 120 fps footage.
- **Duplicate-frame reuse** only catches *adjacent* repeats.
- **No golfer identity lock:** the extractors keep the top-confidence person per frame, so a bystander can swap in.
- **Events on poor club data are fragile:** Swing3's impact moves 5 frames with a 5% body-scale change. That's a club-detector problem (Phase 4).
- **Measurements aren't validated** against ground truth. The geometry is unit-tested; the real-clip values were only sanity-checked against tour-typical ranges.

---

## 7. Decisions already made (don't re-ask)

- Golfer is **right-handed** (configurable). Both views are in the data; **down-the-line is the primary use case**.
- **Club keypoints (Roboflow v9):** k0 = grip end, k1 = **heel of the clubface** (not the hosel), k2 "clubhead" = **toe**. The schema may change since models will be retrained.
- **Swing data storage:** v2 compressed `.npz` is accepted as the format. v1 JSON stays readable.
- **No local GPU:** GPU work runs on Modal.
- **CADDIE:** no public weights, code or dataset. Cite the paper (local `CADDIE.pdf`, git-ignored) wherever its ideas are used.
- **Weights and data stay private** (git-ignored); the repo is public.

---

## 8. How to run

```bash
# environment (Python 3.12; the system Python 3.14 lacks the stack)
py -3.12 -m venv .venv && .venv/Scripts/python.exe -m pip install numpy pandas scipy scikit-learn joblib pyyaml opencv-python-headless pytest ultralytics
# tests (the two excluded files are manual scripts that need weights)
.venv/Scripts/python.exe -m pytest tests -q --ignore=tests/club_extract_single.py --ignore=tests/keypoint_sanity.py
# one clip, legacy outputs + v2 npz
.venv/Scripts/python.exe -m src.pipelines.score_video --video data/swing_videos/Swing4.mp4 \
    --yolo_weights data/models/YOLO/best.pt --pose_backend yolo --pose_weights yolo11m-pose.pt --phase_backend v2
# a session (resumable, multi-swing)
.venv/Scripts/python.exe -m src.session.runner --video data/swing_videos/Swing4.mp4 --out out/swing4 \
    --pose_weights yolo11m-pose.pt --club_weights data/models/YOLO/best.pt --device auto
# pipeline benchmark without weights (stand-in model)
.venv/Scripts/python.exe scripts/bench_session.py --minutes 60 --out out/bench
```
