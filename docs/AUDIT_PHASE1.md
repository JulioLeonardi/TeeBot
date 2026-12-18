# TeeBot — Phase 1 Audit & Modernization Plan

Date: 2026-12-18 · Scope: whole repository at commit `39bb848` · Status: **audit only, no code changed**

---

## 0. What could and could not be verified

| Item | Status on this machine |
|---|---|
| Source code (all 67 tracked files) | Read in full or outlined |
| Unit tests | Run in a scratch Python 3.12 venv (CPU-only torch). Results in §9 |
| Club model weights | `data/models/YOLO/best.pt`, `best1.pt` (added 2026-12-18, git-ignored). Inspected in §5.4 |
| Pose weights (`data/yolo_pose/yolo11m-pose.pt`) | **Not present** (Ultralytics can download them) |
| Swing videos, interim seq JSONs | **Not present** |
| Roboflow dataset | `data/annotated_frames/…v9i.yolov8` (added 2026-12-18). Analysed in §5.4 |
| GPU | None on this device. **Benchmarks will run on Modal** |
| CADDIE paper | Read in full from the local `CADDIE.pdf` (git-ignored). No code or weights released |
| GolfPose | Repo README, configs, and ICPR 2024 paper read directly |

**This report contains no benchmark numbers.** I could not run any model end-to-end. Each claim about runtime behaviour below is either quoted from code (with a file reference) or labelled *"to verify"*.

---

## 1. Executive summary

TeeBot is a reasonably well-organized research codebase of about 8k lines. It already has a canonical per-frame schema (`SwingSeq`), a GPU-capable pose backend (YOLO11-pose), a club keypoint model (YOLOv8-pose, 3 keypoints), a constant-velocity Kalman + RTS smoother for the club, and a heavily tuned swing-window segmenter. Its feedback layer has confidence and evidence plumbing.

The main problems are structural rather than in any one algorithm:

1. **Three independent, mutually inconsistent phase systems.** One of them, `detect/phases.py`, never emits Impact, Follow or Finish, which silently corrupts several features (§4.6).
2. **Raw measurements are overwritten by the smoother.** Detection confidences are discarded at extraction. Downstream code cannot tell measured from estimated points, or weight them (§4.4, §4.5).
3. **Whole-video, two-pass, in-RAM processing.** The video is decoded twice. Every stream is materialized as nested Python lists, and each swing slice deep-copies the *entire session*. This does not scale to long sessions (§4.8).
4. **Club false positives are only filtered late.** The detector runs at `conf=0.15` and takes the top-confidence box with no body context. Wrist gating exists only inside segmentation, not at detection time (§4.3).
5. **2D image-plane angles are labelled as body rotations.** Examples are `shoulder_turn_change_deg` and `pelvis_tilt_change_deg` (§4.7).
6. **Silent configuration failures.** Default rules and anomaly-model paths don't exist, so the CLI and web app return no rule-based cues without warning (§4.10).
7. **The default pose backend is broken on a fresh install.** MediaPipe 1.4.0 removed `mp.solutions` (verified, §9).

**Recommendation:** keep the `SwingSeq` concept, the Kalman/RTS core and the feedback contract. Restructure around a versioned schema v2 that keeps raw and filtered streams plus confidences, a single streaming decode, one phase/event detector, and a model-adapter interface. Then attack club false positives with hard negatives, body-context gating and temporal track association before considering a model swap.

---

## 2. Architectural dependency map (current)

```
                       scripts/*.py (16 CLIs, several sys.path hacks)        modal_app.py (web + GPU job)
                                   │                                               │
                                   ▼                                               ▼
                    src/pipelines/score_video.py ──► src/pipelines/extract.py ◄────┘
                    src/pipelines/report.py                │
                           │                               ├─► detect/pose_mediapipe.py  (decode pass #1, CPU, legacy mp.solutions)
                           │                               ├─► detect/pose_yolo.py       (decode pass #1, COCO17 → fake 33-pt MediaPipe layout)
                           │                               ├─► detect/club_yolo.py       (decode pass #2, 3 kpts, conf dropped)
                           │                               ├─► detect/sync.py            (pad/truncate to N)
                           │                               ├─► detect/phases.py          (PHASE SYSTEM A: club-head state machine)
                           │                               ├─► detect/swing_segments.py  (PHASE-ish SYSTEM B: address/takeaway/top masks, 1.8k LOC)
                           │                               │      └─ + joblib window classifier (data/models/swing_window_classifier_v3)
                           │                               ├─► pipelines/postprocess.py  (Kalman+RTS, overwrites club_kpts_px in place)
                           │                               └─► features/compute.py
                           ▼
         pipelines/scoring_common.py ─► feedback/phase_assessment.py (PHASE SYSTEM C: wrist-speed anchors + focus window)
                           │          ─► features/compute.py  (called 2–3× per swing)
                           │          ─► isoforest anomaly (joblib)
                           ├─► rules/engine.py (YAML; default path missing)
                           ├─► feedback/contract.py + cue_scores.py (hard-coded thresholds)
                           └─► overlay/render.py (decode pass #3, mp4v writer)

  Shared data contract: dataio/schema.py::SwingSeq  (club N×3×2 px, pose N×33×4 normalized, phase[], extra{})
```

**Coupling hot-spots**

- `pipelines/extract.py` imports torch, ultralytics and mediapipe at module import (via `club_yolo` and `pose_yolo`). Any code that touches extraction helpers needs the full ML stack, and some tests do (§9).
- The MediaPipe 33-landmark *index layout* is the de-facto internal skeleton. Magic indices (`11, 12, 15, 16, 23, 24, 27–32`) are hard-coded in at least 5 modules.
- `CLUB_KPT_*` constants exist in `schema.py`, but `features/compute.py:187` and `detect/phases.py:64` use a literal `frm[2]`.

**Duplicated helpers:** `_isfinite` ×4 variants, `_diff` ×2, `_phase_bounds`/`phase_bounds` ×2, `_collect_series_xy` ×2 (different signatures), `_lm_xy_px` ×2, device resolvers ×4 (`club_yolo`, `pose_yolo`, `pose_mediapipe`, `extract._norm_device`). Pose-series extraction, forward/back fill and body-scale computation are re-implemented in `swing_segments.py`, `phase_assessment.py` and `compute.py`.

---

## 3. Inventory by concern

| Concern | Where | Current approach |
|---|---|---|
| Video decode | `club_yolo.py`, `pose_*.py`, `overlay/render.py`, `scripts/split_swings.py`, `test.py` | `cv2.VideoCapture`, sequential `read()`, one full pass per consumer |
| Human pose | `pose_yolo.py` (YOLO11m-pose, GPU), `pose_mediapipe.py` (BlazePose, CPU) | Per-frame top-box, mapped into a 33-slot MediaPipe layout |
| Club keypoints | `club_yolo.py` | YOLOv8-pose, 3 kpts (grip, heel, clubhead), `conf=0.15`, argmax box |
| Stream sync | `sync.py` | Pad/truncate lists to N. Time = `i / fps` |
| Temporal smoothing | `postprocess.py` | Per-coordinate 1D constant-velocity Kalman + RTS, innovation-gated |
| Swing segmentation | `swing_segments.py` + joblib classifier | ~110 hand-tuned thresholds, regime routing (single/cut/continuous) |
| Phase labels | `phases.py`, `phase_assessment.py`, segmentation masks | Three independent heuristics |
| Features | `features/compute.py`, `columns.py` | 29 scalar features, frozen column order |
| Scoring | isoforest + YAML rules + `cue_scores.py` | Anomaly z-scores, rule hits, hard-coded cue ranges |
| Rendering | `overlay/render.py` | Re-decodes video, draws, `mp4v` (Modal transcodes to H.264) |
| Persistence | JSON per seq (`indent=2`) | No caching key, no resume, NaN literals in JSON |
| Logging | `print()` everywhere | No `logging`, no timings, no memory metrics |
| Config | Python dataclasses + CLI args | No external config files, and the referenced `configs/` dir doesn't exist |
| Deployment | `modal_app.py` | T4, torch 2.2.2, numpy<2, single-swing only |

---

## 4. Findings

Severity: **H** = produces wrong results or will fail on realistic input · **M** = scalability or maintainability risk · **L** = hygiene.

### 4.1 Dependencies & deprecated APIs

- **M** `requirments.txt` (misspelled, so tooling won't find it). Everything is floor-pinned only (`ultralytics>=8.0.0`, `torch>=2.0`), with no lockfile. The Modal image pins a different set (torch 2.2.2, numpy<2) from local (this machine: Python 3.14, numpy 2.5).
- **H** `pose_mediapipe.py:69` uses the legacy `mp.solutions.pose` API, **which no longer exists in MediaPipe 1.4.0** (verified in §9). Because `requirments.txt` floor-pins `mediapipe>=0.10`, a fresh install breaks the default `--pose_backend mediapipe`. The supported path is the Tasks API (`PoseLandmarker`).
- **L** Docstrings reference a non-existent `golfai.*` package (`ingest.py:5`, `report.py:5`). `extract.py:40` contains a pasted `:contentReference[oaicite:1]` artefact.
- **L** `score_video.py:94` uses `Optional`/`Dict` without importing them. This only works because of `from __future__ import annotations`.
- **L** `tests/club_extract_single.py` and `tests/keypoint_sanity.py` are manual scripts that need local weights, not tests. `test.py` at the root is a scratch script.

### 4.2 Video ingestion

- **H** `club_yolo.py:68` / `pose_yolo.py:103` preallocate `out = [None] * CAP_PROP_FRAME_COUNT` and then index `out[frame_i]`. `CAP_PROP_FRAME_COUNT` is a container estimate. For phone and VFR files it can be lower than the decodable frame count, which would raise `IndexError`. MediaPipe's path appends instead, so the two backends can return different lengths for the same file. `sync.py` then silently pads or truncates. *(To verify with real phone footage.)*
- **H** Timestamps are synthesized as `i / fps` (`extract.py:239`). Variable-frame-rate video (most phone recordings) produces wrong velocities and tempo. `CAP_PROP_POS_MSEC` per frame is never read.
- **M** The video is decoded 2× for extraction (pose, club) plus 1× per overlay. Frames are never shared between models.
- **M** There's no handling of corrupted or dropped frames. `cap.read()` returning `False` ends the stream, so a single bad packet in the middle of a long session truncates everything after it.
- **L** Orientation and rotation metadata: `w`/`h` come from `CAP_PROP_FRAME_WIDTH/HEIGHT`. Whether they match decoded (auto-rotated) frames depends on the OpenCV build. *(To verify.)*

### 4.3 Club detection & keypoints

- **H** Confidences are discarded. Only `kpts.xy` is stored (`club_yolo.py:107-109`), while `boxes.conf` and `kpts.conf` are thrown away. Nothing downstream can weight, gate or report club reliability.
- **H** False-positive pathway: `conf=0.15` (`club_yolo.py:31`) plus `argmax(box conf)` with no spatial prior. A tree branch scoring 0.4 beats the real club at 0.35 in a blurred frame. The wrist-proximity gate (`swing_segments._hand_gate_mask`) runs only during segmentation and only on the grip. It doesn't reject detections from the stored stream, the smoother or the features.
- **M** There are no geometric plausibility checks: shaft length vs. body scale, frame-to-frame shaft-length consistency, or keypoint ordering (grip→heel→head roughly collinear).
- **M** The keypoint schema is 3 points (`grip, heel, clubhead`) and enforced only as `len == 3`. "Heel" vs. "hosel" semantics need confirmation against the Roboflow project (§6.3).
- **L** `torch.argmax(confs).detach().cpu().item()` per frame causes a GPU→CPU sync per frame. This is minor next to the decode cost.

### 4.4 Human pose

- **M** `pose_yolo._map_coco17_to_pose33` fabricates foot landmarks by copying ankles into foot slots 29–32 (`pose_yolo.py:58-60`). Anything that reads "feet" from YOLO pose is reading ankles. COCO-17 has no feet, eyes are dropped, and ears (3, 4) are not mapped, so head pose relies on the nose only.
- **M** Visibility thresholds are inconsistent. `features/compute.py` and `overlay` use `vis < 0.2`. `swing_segments.py` ignores visibility entirely, including in `_pose_bbox_diagonal_px`, which therefore includes zero-confidence YOLO points.
- **M** Person selection is the top box confidence per frame, with no identity tracking. A bystander or a second golfer in the bay can swap in for a frame.
- **M** Handedness is not modelled anywhere. Lead and trail arm are needed for nearly every coaching metric, and left/right is hard-coded.
- **L** Pose and club are in different coordinate systems in the same object (normalized vs. pixels). Every consumer converts, inconsistently.

### 4.5 Temporal tracking & smoothing

- **H** `postprocess.bayesian_interpolate_club` **overwrites** `club_kpts_px` (`postprocess.py:149`). The JSON written to disk carries only filtered points. The "provenance" stamp records parameters but not which frames were measured, interpolated or gated.
- **H** Gaps of any length are filled, since there's no maximum interpolation gap. A 40-frame dropout during the downswing becomes a constant-velocity straight line.
- **M** Measurement noise is estimated from the MAD of frame-to-frame *differences* (`postprocess.py:259-274`), which mixes true motion with noise. Fast swings get larger R and are smoothed *more*, which is exactly the "blunting genuine rapid club movement" failure you asked to avoid. A single fixed process variance can't cover both address (near-static) and the impact zone (very high acceleration).
- **M** x and y of each keypoint are filtered independently. There's no shaft rigidity, and no grip↔wrist or head↔shaft coupling.
- **M** Pose is not smoothed at all (`fill_missing_pose` is a stub).
- What works: the RTS smoother is correctly implemented, innovation gating is a sensible robustification, and the existing unit tests cover it.

### 4.6 Swing segmentation & phases

- **H** `detect/phases.py` is a 4-state machine (Address → Backswing → Top → Downswing) whose Downswing state is absorbing (`phases.py:94-97`). It never emits Impact, Follow-through or Finish. As a result:
  - `features.compute` uses `bounds.get("Impact", peak_speed)` and `span("Follow")`, so `frames_follow` is always 0.
  - `frames_downswing` contains the whole follow-through, so `tempo_ratio_bd` is systematically **underestimated**.
  - `PostprocessConfig.allowed_phases` lists labels that are never produced.
  - The isoforest model and its z-explanations were trained on these biased features.
- **H** Units are mixed in `PhaseConfig`. `dy_*` thresholds are px/frame, while `speed_*` is px/s (`phases.py:77`). Neither is normalized by resolution or body scale, so behaviour changes with camera distance and resolution. `speed_enter_top = 4.0 px/s` is effectively "stationary".
- **M** System C (`phase_assessment.estimate_phase_assessment`) defines impact as the global wrist-speed maximum and top as the min-y wrist before it. That's reasonable, but it's computed independently and its windows override System A's in the overlay (`render.py:83-96`). Users can therefore see different phases in the overlay vs. the features.
- **M** `swing_segments.py` has about 110 tuned thresholds and three regime-specific code paths. It's the most valuable module (it encodes a lot of empirical knowledge) and also the least maintainable. It recomputes `_body_scale_series` and `_pose_speed_px_s` (full-length Python loops) inside per-window functions, which is O(windows × N) on long sessions.
- **L** The window classifier exists in three versions (v1/v2/v3). Only v3 is referenced, and there's no record of how they differ apart from the meta JSONs.

### 4.7 Biomechanics & measurement honesty

- **H** `shoulder_turn_change_deg` / `pelvis_tilt_change_deg` are the change in the *2D image-plane angle of the line joining the two shoulders/hips* (`compute.py:353-399`). From a face-on camera, real shoulder rotation shows up mostly as foreshortening of shoulder width, not as a change in line angle. The values are reported as degrees of turn in cues and reports. They must be renamed or flagged as 2D projections, and turn should be estimated from width ratio or 3D lifting with explicit uncertainty.
- **M** Features are computed on smoothed club data, with no flag when large portions were interpolated.
- **M** There's no camera-view detection (face-on vs. down-the-line). Many metrics are only meaningful from one view.

### 4.8 Long-session reliability & memory

- **H** `slice_swingseq` starts with `copy.deepcopy(seq)` of the **full** session and *then* slices (`schema.py:211`). Each of k swings copies all N frames, so memory and time are O(k·N). `postprocess` deep-copies again, and `_filter_windows_with_classifier` slices again per candidate.
- **H** All streams are nested Python lists. A 33×4 pose frame is about 5 KB as Python objects, so roughly 1 GB per hour at 60 fps before the club stream. That's estimated, not measured. JSON is written with `indent=2` and stays in RAM during `json.dump`.
- **M** Models are re-instantiated on every call (`YOLO(weights)` inside the extract functions) and never explicitly released. There's no `torch.cuda.empty_cache()` between sessions. Within one process, processing many sessions reloads the weights each time.
- **M** There's no checkpointing or resume, no content hash or cache key (re-running re-infers every frame), and no per-stage timing or memory logging.
- **M** Modal: the whole upload is held in memory (`video_bytes`). The size message says 150 MB while the limit is 50 MB (`modal_app.py:16, 210`). The 600 s timeout is fine for single swings but not sessions. Rate limiting keys on the client-controlled `x-forwarded-for` header.

### 4.9 Rendering

- **M** Overlay re-decodes the source and writes `mp4v`, which needs a separate ffmpeg transcode for browsers. Club keypoints are labelled `k0..k2` with no measured/estimated distinction and no confidence.

### 4.10 Configuration & error handling

- **H** Defaults point to non-existent paths: `--rules configs/feedback_rules.yaml` (no `configs/` dir), `--model models/isoforest_pipeline.joblib` (the actual file is under `data/models/`). Both are skipped silently (`os.path.exists` checks in `scoring_common.py:62` and `score_video.py:49`). `modal_app.py:111` passes `rules=[]` explicitly. **Rule-based cues never fire in either entry point with default settings.**
- **M** Broad `except Exception: continue` in more than 30 places hides schema drift.
- **M** `ingest.py` swallows per-file exceptions as warnings by default.

### 4.11 What is working and should be preserved

- The `SwingSeq` concept as the single cross-stage contract, plus validation.
- The Kalman+RTS implementation and its tests.
- `swing_segments.py`'s empirical knowledge (address detection, hand gating, arc confirmation, regime routing). Port it rather than rewrite it.
- The feedback contract (`contract.py`, `cue_scores.py`): confidence, evidence summaries and "softened" cues are the right shape for honest coaching.
- The frozen `FEATURE_COLUMNS` discipline for model compatibility.
- Chunked/batched GPU inference in the YOLO extractors.

---

## 5. Research findings

### 5.1 CADDIE (CVPR 2026 Workshops, CVsports) — read from the paper [CADDIE]

Source: the full paper (`CADDIE.pdf`, git-ignored; citation in `docs/REFERENCES.md`). The project page `caddie-golf.github.io` returns 404, and the paper contains **no code, weights or dataset release statement**. The user checked the CADDIE repo and found no weights. **Integration of CADDIE weights is not possible.**

**Confirmed from the paper** (these are the authors' reported numbers, not reproduced by us):
- **Dataset (GolfClub):** 67 clips plus Pexels videos, 72,012 frames, 7 subjects, 6 locations (33 indoor / 34 outdoor clips), drivers (42 clips) / irons (13) / woods (9). Captured at **200–300 FPS** on Baumer, GoPro Hero 10/13 and iPhone 14 Pro Max cameras. The Pexels videos have boxes only. The split is by subject (train has 1 subject plus Pexels; test has 5 subjects and 6,123 frames, mostly indoor).
- **Keypoints (§3.1, Fig. 5):**
  - *grip*: top of the handle
  - *shaft*: junction between grip tape and shaft (not a midpoint)
  - *neck*: where the shaft meets the head, i.e. the hosel
  - *head-in*: closest point of the face to the player
  - *head-out*: farthest point of the face from the player
- **Architecture:**
  - Stage 1 is a RetinaNet + FPN on ConvNeXtV2-Atto, with a 640×360 input, 9.5M params and 8.4 ms. It uses EIoU loss for elongated boxes and initializes the head from a COCO ResNet50-FPN-v2 RetinaNet. Regularization is heavy: drop-path 0.4, backbone stages 0–2 frozen.
  - Stage 2 runs on the box expanded to a square 360×360 crop (padding 1.3). It uses ConvNeXtV2-Atto + FPN, 180×180 heatmaps (σ=3) plus an offset head, MSE + 0.1·L1 loss, 4.8M params and 4.0 ms.
  - The total is 14.3M params and 14.5 ms on an **RTX 3090**.
- **Results:** 88.52% PCK@5px, 97.11% PCK@10px, 3.87 px mean error. **PCK is measured in 360×360 GT-crop space, not full-image pixels.** Single-stage YOLO8m/YOLO26m-pose trained on the same data reach **< 30% PCK@5px**. A YOLO26 two-stage (detect → crop → pose) reaches 73%, but loses the grip because it falls outside the crop.
- **Temporal:** a constant-velocity Kalman on the box centre plus an EMA on box size. Per-frame smoothing gives only marginal gains (Table 5). Running the detector every N frames and interpolating boxes keeps PCK within 1% up to N=20 (Table 4). The authors note that smoothing is applied to boxes, not keypoint trajectories (§5).
- **Stated limitations:** single golfer, single club, 2D only.

**What this means for TeeBot:**
1. **Our current model is the architecture family the paper shows doing worst.** `best.pt` is a single-stage YOLOv8n-pose (§5.4). The paper's evidence for moving to detect → crop → heatmap is strong. This is the main lesson we take from CADDIE.
2. **Their numbers won't transfer to our footage as-is.** Their 200–300 FPS capture has far less blur per frame than 30/60 FPS phone video, and their PCK is measured on GT crops. Our evaluation must report full-image error at our frame rates.
3. **Crop design matters.** The crop must be padded or anchored on the wrists so the grip stays inside it.
4. **Stride-based box interpolation** is a cheap way to cut cost on long sessions, and it pairs well with our tracker (§6.5).
5. **Schema:** adopting the CADDIE five-keypoint schema costs re-annotation. It's the most complete published *club-only* schema and gives us hosel + heel + toe (§6.3).
6. **Optional:** you could still email the authors (Changsoo.Jung@colostate.edu) about weights or dataset access. That's your decision; nothing in the plan depends on it.

### 5.2 GolfPose (ICPR 2024, NYCU)

Verified from the paper and repo:
- Repo: https://github.com/MingHanLee/GolfPose. Built on mmpose 1.3.1 / mmdet 3.2.0 / mmcv 2.1.0, torch 1.12.1+cu113, **Python 3.8**, with a Linux-only conda env.
- Dataset (GolfSwing): **6 golfers, one indoor Vicon lab, 7-iron only, 17,738 frames** (13,782 train / 3,956 test). Ground truth comes from Vicon markers projected into 2 RGB cameras. Access requires emailing the authors.
- Club keypoints (5): `shaft, hosel, heel, toe_down, toe_up`. These are marker positions; there is **no grip-end keypoint**. Golfer keypoints are 17 H36M-style (root, spine, thorax, neck_base, head, limbs), not COCO-17.
- Checkpoints are hosted on gofile.me links listed in the README: Faster R-CNN / YOLOX detectors, HRNet-w48 / ViTPose-H / DEKR for golfer, club and golfer+club, plus MixSTE 3D lifters. The README reports club-only 2D AP of 0.857–0.870 (on their own indoor test set).
- License file is a **dataset EULA**. It permits research use and integrating models trained on the dataset into commercial products, and prohibits redistributing the data. There is no explicit code license.

**Assessment:** useful as a *secondary* candidate.
- **Pros:** downloadable weights today, a hosel/heel/toe definition that maps directly onto your clubhead-geometry wish-list, and a 3D lifter (MixSTE) for body+club.
- **Cons:** single indoor environment with one club type, so it's unlikely to help with outdoor trees/shadows false positives. ViTPose-H is heavy (about 630M params, far from real-time on a T4). The Py3.8/mmcv stack is painful to install and would need ONNX export to isolate it. gofile links are fragile, so mirror any checkpoint you adopt.
- **Best use:** an offline teacher or labeller for hosel/heel/toe on your frames, and as a 3D lifting experiment. It's not suitable as the production club model.

### 5.3 Open alternatives (to be benchmarked, not yet tested)

| Role | Candidate | Why | Risk |
|---|---|---|---|
| Club detector (stage 1) | Your existing YOLO, retrained as a **box-only** detector with hard negatives | Already in the stack. Detection is the stage that produces the tree/branch false positives | Needs negative mining |
| Club keypoints (stage 2) | Top-down heatmap/SimCC model on a crop: RTMPose-t/s (via `rtmlib`/ONNX) or YOLO-pose run on the crop | Crop-level models localize thin structures better than full-frame single-stage pose | Needs training infra |
| Club keypoints (single-stage, baseline) | YOLO11-pose retrained with hard negatives + wrist-context gate | Smallest change. This is the A/B baseline | Same failure modes, reduced |
| Human pose | YOLO11-pose (current) vs. **RTMPose/RTMW via `rtmlib`** (Halpe-26 adds feet: heel, big toe, small toe) vs. MediaPipe Tasks `PoseLandmarker` | Your requirements list "feet". COCO-17 can't provide them | rtmlib quality on blurred hands is to be measured |
| 3D (optional, later) | GolfPose-3D (MixSTE, 17+5) or MotionBERT | Only route to honest rotation metrics from one camera | Uncertainty is large and must be reported |

### 5.4 Our own data and weights (measured 2026-12-18)

**Weights** (`data/models/YOLO/`, git-ignored):

| File | Arch | Params | Keypoints | Trained on | Ultralytics |
|---|---|---|---|---|---|
| `best.pt` | YOLOv8n-pose | 3.08M | 3 (`kpt_shape [3,3]`), class `golf_club` | Roboflow **v8**, 250 epochs (best at 123), imgsz 640, fliplr 0.5, mosaic 1.0 | 8.3.163 (2025-07-30) |
| `best1.pt` | YOLOv8n-pose | 3.08M | 3 | Roboflow **v7**, 100 epochs | 8.3.163 (2025-07-18) |

`modal_app.py` expects `data/yolov8_club/best.pt`, so that path needs updating to `data/models/YOLO/best.pt`.

**Dataset:** `data/annotated_frames/Golf Club Keypoints.v9i.yolov8` (Roboflow export, CC BY 4.0).
- **Splits:** train 1,058 / valid 154 / test 76 images. That's 1,288 images from about **555 unique source frames**. Train images are augmented copies (brightness ±15%). Every image was **stretched** to 1280×720, which distorts portrait phone video.
- **Labels:** one object per image, 3 keypoints. Grip is occluded in 54 objects and clubhead in 11; heel is always visible.
- **Small target:** median box is 118×166 px, and the median grip→heel distance is only 144 px.
- **No negative images.** All 1,288 images contain a club, so the model has never been shown a tree, branch or shadow labelled as "no club". This is the most likely direct cause of the false positives.
- **Third keypoint "clubhead" = toe of the face** (confirmed by the user). This matches the label geometry: the median heel→clubhead distance is 0.116 × the grip→heel distance.
- **Split leakage:** filenames come from 3 groups: `Golf-Swing-Comp-1`, `Golf-Swing-Comp-2`, and `frame_NNNN`. **Every group appears in train, valid and test.** All Comp-video valid frames, and 20 of 22 test frames, sit within ±3 frames of a training frame. **Current valid/test metrics measure memorization of scenes, not generalization.**
- **Source mapping recovered:** `frame_NNNN` is frame index NNNN of `Swing1`/`Swing2`/`Swing3.mp4`. All 916 such images were matched unambiguously by comparing against the same frame index in each video (median correlation margin 0.17). The map is saved locally at `data/annotated_frames/frame_source_map.json` (git-ignored).

  | Source video | train | valid | test |
  |---|---|---|---|
  | Swing1 | 278 | 40 | 20 |
  | Swing2 | 204 | 29 | 15 |
  | Swing3 | 272 | 39 | 19 |
  | Golf-Swing-Comp-1 / -2 (videos not on this machine) | 304 | 46 | 22 |

  `Swing4.mp4` and `Swing5.mp4` contain **no labelled frames**, so they're clean held-out videos for temporal evaluation.

**Videos** (`data/swing_videos/`, git-ignored): Swing1–5. All are 1920×1080 landscape, **constant 30 fps** (every inter-frame interval exactly 33.33 ms), 15–20 s long, with header frame counts equal to decoded counts. So §4.2's VFR and frame-count risks don't affect *these* files, but they remain for other phone recordings. **At 30 fps the club moves a long way between frames near impact** (vs. CADDIE's 200–300 fps capture), so blur and large per-frame jumps are the expected regime. The tracker must not treat them as outliers.

**Re-split proposal (by video, the closest available proxy for session):** train = Swing1 + Swing2 + Comp-1, valid = Comp-2, test = Swing3. Swing4/5 are used for unlabelled temporal checks and hard-negative mining. Caveat: Swing1–5 were likely recorded in one session with one golfer, so this measures generalization across *clips*, not across people or places. New footage from other locations is the biggest data gap.

---

## 6. Proposed target architecture

### 6.1 Module layout (incremental, keeps `src/` package)

```
src/
  io/            video_source.py   # single streaming decoder: (frame_idx, pts_ms, frame) iterator, corrupt-frame skip, VFR timestamps
  models/        base.py           # Protocols: PoseEstimator, ClubDetector, ClubKeypointer (batch in → typed results out)
                 pose_yolo.py, pose_rtm.py, pose_mediapipe_tasks.py, club_yolo.py, club_topdown.py
                 registry.py       # name → adapter, lazy-loaded, cached per process
  schema/        keypoints.py      # canonical BODY + CLUB keypoint enums and model-native mappings
                 seq_v2.py         # columnar numpy arrays + measured/filtered/flags; v1 read/write compatibility
  tracking/      club_tracker.py   # association, gating, plausibility, adaptive Kalman/RTS, max-gap
                 pose_tracker.py   # golfer identity lock, L/R consistency, per-joint smoothing
  events/        swing_events.py   # ONE detector: address/takeaway/top/transition/impact/finish events with confidence
                 segment.py        # session → swing windows (ported from swing_segments.py)
  analysis/      metrics_2d.py     # metrics flagged {2d_projection, view_dependent, requires_3d}
  feedback/      (keep)
  render/        overlay.py
  session/       runner.py         # chunked pipeline, cache keys, resume, metrics/logging
configs/         default.yaml, models.yaml, tracking.yaml, segmentation.yaml
```

### 6.2 Schema v2 (core decision)

- Arrays are stored as numpy, persisted as `.npz` (or Parquet) plus a small JSON manifest. This replaces nested lists in indented JSON.
- `t_ms[N]` comes from decoder PTS, not `i/fps`.
- `body_xy[N, J, 2]` px, `body_conf[N, J]`, with `J` = canonical body set (nose, neck*, L/R shoulder, elbow, wrist, hip, knee, ankle, heel, toe). Points marked * are *derived* and flagged.
- `club_xy_raw[N, Kc, 2]`, `club_conf_raw[N, Kc]`, `club_box[N, 5]`
- `club_xy[N, Kc, 2]` (filtered), `club_cov[N, Kc, 2]`, and `club_state[N]` ∈ {measured, smoothed, interpolated, rejected, missing}
- `events`: list of {name, frame, t_ms, confidence, evidence}. `phase[N]` is derived from events.
- The v1 `SwingSeq` reader/writer stays so existing seq JSONs, features, isoforest and tests keep working during migration.

### 6.3 Canonical club keypoint mapping

The schema may change because we'll retrain. The **proposed** target is the CADDIE five-keypoint schema [CADDIE §3.1].

| Canonical (internal) | Your Roboflow v9 (3) | CADDIE (5) [CADDIE] | GolfPose (5) [GolfPose] | Kind |
|---|---|---|---|---|
| `GRIP_END` (top of handle) | k0 `grip` | grip | — | detected |
| `GRIP_BOTTOM` (grip tape → shaft junction) | — | shaft | ≈ shaft marker | detected (after re-labelling) |
| `HOSEL` (shaft enters head) | — | neck | hosel | detected (after re-labelling) / **derived** ≈ k1 today |
| `HEAD_HEEL` (face point nearest player) | k1 `heel` (**confirmed: heel of clubface**) | head-in | heel | detected |
| `HEAD_TOE` (face point farthest from player) | k2 `clubhead` (**confirmed: toe**) | head-out | toe_down / toe_up | detected |
| `HEAD_CENTER` | — | — | — | **derived** (heel–toe midpoint) |
| `SHAFT_AXIS` | derived grip→heel | derived grip→neck | derived | **derived** line |
| `SHAFT_MID` | — | — | — | **derived** (midpoint grip→hosel) |
| `LEADING_EDGE` | — | ≈ head-in→head-out line (in 2D) | — | **derived proxy only** |

Rules:
- Derived points carry `state=derived` and are never fed back into training labels or reported as measured.
- The v1 → canonical adapter maps today's `[grip, heel, clubhead]` to `[GRIP_END, HEAD_HEEL, HEAD_TOE]`. `HOSEL` is approximated by `HEAD_HEEL` (flagged as derived) until the data is re-labelled.
- Migrating to five keypoints means adding 2 points (`GRIP_BOTTOM`, `HOSEL`) to existing labels. The 3 existing points carry over.

### 6.4 Club false-positive strategy (ordered by expected value per effort)

1. **Keep all candidate boxes** (top-k) and choose using a cost that combines detector conf, distance from the grip to the nearest wrist (scaled by body), shaft-length consistency with the track, and motion-model prediction. This replaces `argmax(conf)`.
2. **Geometric plausibility:** shaft length within [a, b] × torso length; grip within r of the wrist hull except during detected occlusion; keypoint order and collinearity.
3. **Temporal continuity:** a detection must agree with the track's predicted position (Mahalanobis gate), or be confirmed by ≥2 consecutive frames before (re)initializing the track.
4. **Hard negatives.** The current dataset has *zero* background images (§5.4). Mine false positives by running the current model over swing videos and collecting high-confidence detections that fail the gates. Add them as background images (no labels), plus tree/branch/fence/shadow/alignment-stick frames. A starting target is about 10–20% of training images.
5. **Retrain** as a two-stage pipeline: a box-only detector, then a heatmap keypointer on a padded square crop anchored so the grip stays inside it [CADDIE §3.2, §4.2]. A/B it against a single-stage retrain on the identical, session-level split. Stop stretching images to 1280×720; letterbox instead.

### 6.5 Tracking

- A constant-acceleration or IMM (CV + CA) Kalman on the full club state (grip + hosel/head), with **confidence-scaled R**. Q is adapted by event context: low at address, high from transition to impact.
- Interpolation is allowed only for gaps ≤ `max_gap_ms` (config, e.g. about 50 ms). Longer gaps stay `missing`.
- The RTS backward pass is kept (offline analysis can use the future). Optional optical-flow assist (Lucas–Kanade on the shaft) for 1–3 frame blur dropouts, to be evaluated.
- Pose: golfer identity lock (IoU + body-scale continuity), an L/R swap check (shoulder/hip cross-over against track history), and a light per-joint smoother that keeps raw.

### 6.6 Swing events (one system)

Events are detected on *filtered* club + pose signals, normalized by body scale and expressed in ms:
- **Address:** stationary feet, wrists and club, with club down (ported from `_address_mask`)
- **Takeaway:** first sustained clubhead displacement from address beyond threshold × body scale
- **Top:** clubhead/hand direction reversal (sign change in the projected velocity along the swing arc) plus a shaft-angle extremum
- **Transition:** the interval from top until hands/clubhead acceleration turns sustained downward
- **Impact:** clubhead closest to its address position *after* top, near the speed maximum, refined by hands-in-front-of-lead-thigh
- **Follow-through / Finish:** speed decays below a fraction of peak and then stationary, with hands high

Each event carries a confidence built from signal SNR, visibility and agreement between club-based and pose-based estimates. Tempo is computed from event times, with no fixed timing assumptions. Validation is per-event frame error against manually labelled events (§7).

### 6.7 Metrics honesty

Each metric is tagged `{basis: 2d_image | 2d_normalized | 3d_estimate, view: face_on | dtl | any, reliability}`. Single-camera, defensible in 2D: shaft angle vs. lead forearm (in-plane), hand/clubhead relative position, clubhead path shape, head and pelvis sway (lateral in face-on), lead-arm bend proxy, tempo, and spine tilt in face-on. **Not** defensible without 3D: shoulder/pelvis rotation degrees, X-factor, true swing plane angle and club face orientation. Those should be reported as proxies with explicit caveats, or computed only via a 3D lifter with uncertainty.

---

## 7. Validation framework (to build in Phase 8, seeded early)

- **Split** the 800 Roboflow frames by *golfer × recording session*. Roboflow's random split leaks adjacent frames, so this needs source-video IDs (question below).
- **Club metrics:** box precision/recall/AP@0.5, false positives per 1000 frames on a dedicated **negatives-only** clip set (trees, branches, shadows, fence posts), and PCK@{2.5, 5, 10 px} *and* PCK normalized by shaft length per keypoint.
- **Temporal metrics** on labelled sequences: detection continuity (% frames tracked), ID switches, max jump vs. physical bound, and gap-recovery error (mask out k frames, compare the interpolation to the measurement).
- **Events:** per-event mean/median frame error and within-±N-frames accuracy, on a small set of fully labelled swings (≈ 30–50 swings is enough to start).
- **Performance:** decode FPS, inference FPS per model, end-to-end FPS, peak RSS, peak GPU memory, and RSS drift over 10 consecutive sessions (leak test).
- **Visual QA:** a side-by-side render of raw frame | pose | club (measured vs. estimated styling) | trajectory | event timeline | confidences.

---

## 8. Phased implementation plan

| Phase | Deliverable | Verification |
|---|---|---|
| 1 ✅ | This audit | — |
| 2 | Research follow-up: request CADDIE access (you), download and mirror GolfPose club checkpoints, bench YOLO11-pose vs. RTMPose (rtmlib) on your clips | FPS + PCK on your labelled frames, both measured |
| 3 ✅ | `src/dataio/keypoints.py` + `src/dataio/seq_v2.py` (schema v2, `.npz`, v1 adapters), `src/video/source.py` (streaming `VideoSource` with decoder timestamps), wired into the YOLO extractors | Round-trip tests v1↔v2. VFR synthetic-video test. Frame-count-mismatch test. *Done: 58 tests pass. Pipeline still persists v1 JSON; the Phase 5 tracker is the first v2 writer* |
| 4 | Club FP reduction (§6.4 steps 1–3 in code, 4–5 with your data). Keep confidences | FP/1000 frames and PCK before/after on the held-out split |
| 5 ✅ | Tracker (§6.5) + single event detector (§6.6). Deprecate `phases.py`/System C behind a flag | Event frame error. Synthetic-trajectory tests that verify fast motion is *not* attenuated (peak-speed preservation). *Done: `src/tracking/tracker.py`, `src/events/swing_events.py`, `--phase_backend v2` (default stays `legacy`). 79 tests pass. Synthetic swings at 30 fps: peak speed kept at >95% (v1 smoother: about 70%). Real clips Swing1–5: impact within 1 frame by visual check on 4/5, the 5th (poor club detections) correctly flagged low-confidence. No labelled events yet, so there are no quantitative event-error numbers* |
| 6 ✅ | Metric tagging + new 2D metrics. Rename misleading features (keep old columns for isoforest compatibility) | Unit tests on synthetic skeletons with known angles. *Done: `src/analysis/metrics.py`: view detection plus 18 labelled 2D measurements (each with basis, valid views, reliability and caveat), 6 rotation-type quantities explicitly "not measurable"; `shoulder_turn` cue reworded as a 2D image measurement and suppressed for down-the-line video; measurements in the `.npz`, v1 JSON, feedback JSON and report. 96 tests pass. Real Swing1–5 detected as down-the-line; lead-arm angle restricted to face-on after real data showed implausible foreshortened values* |
| 7 ✅ | Session runner: chunked processing, model registry/caching, resume, structured logging | 1-hour synthetic video: bounded RSS, flat over 10 runs. *Done: `src/models/` (adapter + process-wide registry), `src/session/` (single-decode Stage A with chunked resumable output, repeated-frame reuse, multi-swing Stage B), JSON-lines logs, per-stage perf, YAML config (`configs/session.example.yaml`), `scripts/bench_session.py`. Tracker vectorized and blocked (identical output). 106 tests pass. Synthetic 1 h (108k frames, stand-in model): 62 s, 956/956 swings, peak RSS 358 MB (Stage A memory flat; Stage B ~1.2 KB/frame of keypoints). 10 consecutive runs: RSS after each 226–230 MB (no leak). Cut-free 1 h tracking 315 s→24 s, +489 MB→+93 MB. Real clips: both takes found per video; first takes match the per-clip pipeline (4/5 exact; Swing3 differs via the added ear keypoints, see notes)* |
| 8 | Benchmark + eval CLIs (`eval_club.py`, `eval_events.py`, `bench_session.py`) | Reproducible reports |
| 9 | Remove superseded code (`phases.py`, duplicate helpers, v1 writers) only after parity checks | Full test suite + side-by-side outputs on reference videos |

Small, independent bug fixes are **not** part of the phases above. They're queued as GitHub issues #1–#4: MediaPipe default backend, silent missing rules/model paths, stale Modal weight paths, and the requirements file.

Three fixes that would otherwise be issues are **folded into Phase 3**, because schema v2 and `VideoSource` replace the code involved. Phase 3 must deliver all three:
- Output length driven by decoded frames (not `CAP_PROP_FRAME_COUNT`), plus decoder timestamps (§4.2)
- Persisted club box and keypoint confidences (§4.3)
- Swing slicing that doesn't deep-copy the whole session (§4.8, measured in §9)

---

## 9. Baseline test results (measured)

Environment: `TeeBot/.venv` (git-ignored), Python 3.12, CPU-only. Packages: torch 2.16.0+cpu, ultralytics 8.4.245, mediapipe 1.4.0, numpy 2.2.6, opencv 5.1.

**Unit tests:** `pytest tests --ignore=tests/club_extract_single.py --ignore=tests/keypoint_sanity.py` gives **25 passed in 9.1 s**. Both ignored files are manual scripts that need local weights.

**Claim checks** (script: synthetic inputs, no real footage):

| # | Check | Result |
|---|---|---|
| 1 | Default pose backend (`mediapipe`) on current MediaPipe | **Fails:** `AttributeError: module 'mediapipe' has no attribute 'solutions'`. MediaPipe 1.4.0 removed the legacy API. `extract.py` and `score_video.py` default to this backend, so a fresh install breaks unless `--pose_backend yolo` is passed. Upgrades §4.1 to **H**. |
| 2 | `detect_phases` on a synthetic full swing (address → top → downswing → follow → finish) | Emits only `Address, Backswing, Top, Downswing`. The finish frame is labelled `Downswing`. Confirms §4.6. |
| 3 | `slice_swingseq` extracting a 121-frame swing (pose only) | N=2,000 frames: 0.44 s, 12 MB peak. N=20,000 frames (≈5.5 min @ 60 fps): **4.66 s, 115 MB peak, per swing**. Linear in session length. Confirms §4.8. |

No model inference, FPS or accuracy numbers were measured (no weights, no GPU, no footage on this machine).

---

## 10. Decisions and open questions

**Decided (2026-12-18):**
- Club weights live in `data/models/YOLO/` (git-ignored). The Roboflow v9 export lives in `data/annotated_frames/`.
- k1 `heel` = heel of the clubface (not the hosel). **The schema may change** because we'll train new models.
- No local GPU: GPU benchmarks and training run on **Modal**. CPU-only work (schema, tracking, events, tests) runs locally.
- Both face-on and down-the-line views are in the data, and **down-the-line is the primary use case**. Golfer is **right-handed**, so lead = left, trail = right; this is a config value, not hard-coded.
- Persisted sequences move to compressed `.npz` + manifest. v1 JSON stays readable.
- CADDIE: no weights available. We cite [CADDIE] wherever we use its findings (`docs/REFERENCES.md`).

- k2 `clubhead` = **toe** of the face.
- Swing videos are in `data/swing_videos/` (git-ignored). `frame_NNNN` images were mapped back to Swing1–3 (§5.4). The Roboflow export is git-ignored.
- Small fixes are tracked as **GitHub issues** rather than in this doc. The phased plan stays here.

**Still open:**
1. The `Golf-Swing-Comp-1/-2` source videos aren't on this machine. Not blocking, since the re-split can treat each as a unit.
2. Additional footage from other locations or golfers would be the highest-value data addition (§5.4 caveat).
