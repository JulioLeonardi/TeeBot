# TeeBot modernization: handoff

Status as of 2026-12-19. Branch `modernization` is pushed and open as [PR #8](https://github.com/JulioLeonardi/TeeBot/pull/8).
Read [AUDIT_PHASE1.md](AUDIT_PHASE1.md) for the full audit and plan. This page covers what is done, what is still open, and the order to do it in.

**Where we are:**
- The Modal prerequisites, the clean club baseline, hard-negative mining and the two-stage club model (with box fallback) are done (§3.1–3.5).
- On Swing3, the club model went from 15 px median error and 361 false positives / 1000 to 2.8 px and 2.0 / 1000.
- The new club model and the session runner are **not yet used by the web app**. That is the next step (§0).
- The goal is now a **free portfolio demo** people can use. The product plan is in §9. What would have to change before charging for a premium version is in §10.

---

## 0. Next steps, in order

**Owner** = needs you (footage, labels, decisions or accounts). **Modal** = needs a GPU run. Everything else is CPU work an agent can do.

### A. Foundation

1. **Merge [PR #8](https://github.com/JulioLeonardi/TeeBot/pull/8).** Owner.
2. ✅ **Licence: Apache-2.0** (owner decision, 2026-12-25). `LICENSE` covers the code; weights, data and clips stay private and keep their own terms, listed in the README. Possible because Ultralytics is out of the app (steps 4 and 15, §9.4 option B).
3. ✅ **Label swing events (Phase 8, §6).** Every "use a smaller or cheaper model" decision below depends on these labels.
   - ✅ The labelling sheet (`scripts/build_event_label_sheet.py`) and scorer (`scripts/eval_events.py`) are built. Commands are in §8.
   - ✅ Labels done (2026-12-25): 10 swings on Swing1–5, in `data/annotated_frames/event_labels.json` (git-ignored).
   - Baseline below; step 3a fixed most of it.

   **Event baseline** (2026-12-25): `yolo11m-pose` + two-stage club model with fallback, CPU, `data/outputs/event_sessions/`; output in `data/outputs/event_eval/two_stage.json`. Errors are in video frames; the clips are about 2.5–3× slow motion.

   | Event | n | Median error | Bias (+ = late) | Within ±2 | Within ±5 |
   |---|---|---|---|---|---|
   | address | 8 | 0 | +5.8 | 0.88 | 0.88 |
   | takeaway | 10 | 16 | +22.1 | 0.10 | 0.10 |
   | backswing | 10 | 12.5 | −14.4 | 0.00 | 0.00 |
   | top | 10 | 12.5 | −12.0 | 0.30 | 0.30 |
   | downswing | 10 | 7.5 | +3.8 | 0.30 | 0.40 |
   | impact | 10 | 3 | −8.5 | 0.50 | 0.80 |
   | finish | 6 | 57 | −66.8 | 0.00 | 0.00 |

   - Swings: 10 labelled, 11 detected, none missed. The extra one is the Swing5 split ([#7](https://github.com/JulioLeonardi/TeeBot/issues/7)).
   - Most errors are one-directional, so they come from definitions and thresholds, not noise: takeaway is late, backswing and top are early, finish is very early. Top falls back to the hands, which peak before the club reverses.
   - Swing5's second swing is badly wrong (impact 70 frames early).
   - Event confidence barely separates good from bad detections yet.
3a. ✅ **Event detector fixed against the labels** (2026-12-25, `src/events/swing_events.py`). Same sessions and scorer as the baseline; output in `data/outputs/event_eval/two_stage_tuned.json`.

   | Event | Median error before → after | Bias after (+ = late) | Within ±5 after |
   |---|---|---|---|
   | address | 0 → 0 | +1.0 | 0.88 |
   | takeaway | 16 → 2 | +1.6 | 0.80 |
   | backswing | 12.5 → 1 | −0.1 | 0.90 |
   | top | 12.5 → 3 | −4.9 | 0.60 |
   | downswing | 7.5 → 2 | −0.8 | 0.90 |
   | impact | 3 → 1 | −2.2 | 0.80 |
   | finish | 57 → 35.5 | −40.7 | 0.00 |

   Swings: 10 labelled, 10 detected (the extra Swing5 window is now rejected; step 4 fixed the split itself).

   What changed, each kept only if it improved the scores:
   - **Downswing anchor:** downward hand speed over ±0.1 s instead of frame to frame. Lead-wrist jitter near the top had moved Swing5's second swing 70 frames early. A regression test covers this.
   - **Top:** the club's turning point is searched for only from the hands' highest point on, and the club is trusted when found. The club keeps setting after the hands stop, so the old fall-back to the hands was early.
   - **Takeaway:** the club passing 0.03 body heights confirms the swing has started, then the event walks back to where movement first passed 0.01.
   - **Still periods:** the "still" speed limit is also capped at 5% of the swing's own peak speed. Slow-motion takeaways otherwise counted as still.
   - **Backswing:** hands above waist height (40% of the way from hip joints to shoulders), not the hip joints.
   - **Downswing:** starts at 20% of peak downward hand speed after the top.
   - **Impact:** the club estimate is used even when the hands disagree. It was closer to the labels in all 3 disagreements.
   - **Finish:** first frame of the held finish pose (hands above shoulders, club and hands still for 0.2 s), else the last frame.

   Caveats:
   - **Overfitting:** the thresholds were chosen on the same 10 swings, from one golfer and one session, with no held-out set. Re-check on new footage (step 8) before trusting these numbers.
   - **Finish** is still 35.5 frames early (median). In 4 of the 6 finish labels the clip cuts away first, and the label is the last frame before the cut. In Swing1 the label waits until the club has stopped completely. Matching those labels would need the club almost motionless, which contradicts the "some sway allowed" definition. **Owner decision (2026-12-25): keep the forgiving rule**; judge finish by eye rather than by these labels.
   - **Top** is still early on 3 swings (8–14 frames). In a down-the-line view the clubhead moves mostly towards the camera near the top, so its image speed is lowest before it actually turns.
   - **Swing5's first swing** had impact 8 frames early because segmentation ended the window before impact ([#7](https://github.com/JulioLeonardi/TeeBot/issues/7)). Fixed in step 4; the table above is from before that fix.
   - **Right after a cut**, wrist jitter could delay the address. With MediaPipe this was its tracking carried across the cut; step 4 fixed it by resetting the model at cuts.

4. ✅ **Pose model comparison (2.2): MediaPipe Pose Landmarker Full vs `yolo11m-pose`** (2026-12-25). Same club model, labels and scorer as step 3a. Sessions are in `data/outputs/event_sessions/` and `data/outputs/event_sessions_mp/`; output in `data/outputs/event_eval/yolo11m_seg.json` and `mediapipe_full_seg.json`. The adapter is `src/models/mediapipe_pose.py` (registry kind `mediapipe`, Tasks API in VIDEO mode, weights in `data/models/mediapipe/`, git-ignored). RTMPose/RTMW and `yolo11x-pose` were not run.

   | Event | yolo11m median / mean error | MediaPipe Full, before | MediaPipe Full, reset at cuts |
   |---|---|---|---|
   | address | 0 / 1.0 | 2.5 / 8.9 | 0 / 0.1 |
   | takeaway | 2 / 3.0 | 5 / 8.4 | 1.5 / 2.4 |
   | backswing | 1 / 1.7 | 1 / 1.6 | 1.5 / 1.8 |
   | top | 3 / 4.9 | 3 / 4.9 | 3 / 4.9 |
   | downswing | 2 / 2.4 | 2 / 2.1 | 2 / 1.9 |
   | impact | 0.5 / 1.4 | 0.5 / 1.4 | 0.5 / 1.4 |
   | finish | 35.5 / 40.7 | 30.5 / 38.0 | 32 / 38.7 |

   | Measure | yolo11m | MediaPipe Full |
   |---|---|---|
   | Swings found (10 labelled) | 10, none extra | 10, none extra |
   | Tempo ratio error, median / max | 12% / 28% | 13% / 29% |
   | Left/right swaps, all frames | 74 | 36 |
   | Pose + club, CPU ms per frame | 200 | 87 |

   Keypoints from the two models agree to a median of 2–3% of body height.

   Reading:
   - **From backswing to impact the two models score the same.** The downswing, where the small models were expected to differ most, is no worse.
   - **Address and takeaway were worse with MediaPipe, until it was reset at scene cuts** (last column; `data/outputs/event_sessions_mp_cut/`, `event_eval/mediapipe_full_cut.json`). In VIDEO mode MediaPipe smooths landmarks and their visibility over time, and that ran across cuts. The lead wrist, hidden behind the trail hand at address in a down-the-line view, started the next swing at the last finish pose's visibility (0.84) and faded below the 0.3 cutoff over about 1 s, moving up to 0.18 body heights on the way. When it dropped out, the hands point (the mean of the valid wrists) stepped, and the address landed there (Swing4's second swing 22 frames late, Swing5's 28). A fresh landmarker gives that wrist about 0.04 from the first frame, as on each clip's first swing.
   - **The fix:** Stage A resets every model at a scene cut (`SessionConfig.cut_reset_mean_diff`, default 5: the mean grey-thumbnail change measured 8.8–24.3 at the 5 cuts and at most 2.5 elsewhere). It found exactly the tracker's cuts on Swing1–5. `yolo11m` scores are unchanged, since it has no frame-to-frame state (`event_eval/yolo11m_cut.json`).
   - **Bias:** every threshold in step 3a was tuned on `yolo11m` sessions, so this comparison favours it. Even so, MediaPipe with resets matches or beats it on every event except backswing (mean 1.8 vs 1.7 frames).
   - **Decision (owner, 2026-12-25): MediaPipe Full is the pose model.** It is Apache-2.0 (§9.4), more than twice as fast on CPU, swaps left and right half as often, and can run in the browser (step 12). `configs/session.example.yaml` uses it, and the runner's `--pose_weights` picks it for a `.task` file.

   The comparison also found a segmentation bug, now fixed: `find_swings` used frame-to-frame hand speed, so lead-wrist jitter near the top split slow swings. It now uses hand speed over ±0.1 s (`SegmentationConfig.hand_speed_half_span_s`), the same measure as the downswing anchor. This fixes [#7](https://github.com/JulioLeonardi/TeeBot/issues/7) for `yolo11m` too, and stops MediaPipe missing Swing5's second swing (it had been split into 3 rejected windows). A regression test covers it.

### B. Ship the demo

5. ✅ **Web app switched to the session runner** (2026-12-25; not redeployed, that is step 6).
   - `modal_app.analyze_swing` runs `src.app.result.analyze_video`: the session runner with MediaPipe Full (the `.task` file is downloaded at image build) and `club_two_stage` weights from the private Volume (since step 15: `/data/runs/club/frcnn_v2_neg/best.pth|/data/runs/club/kpt_atto_v1/best.pt`, box threshold 0.2; the image no longer installs Ultralytics). The result JSON (`teebot.app_result.v1`: per-frame keypoints with measured/estimated state, events, measurements with caveats, cues) goes to `/results/<job>.json`, served at `/result/<job>`.
   - `web/index.html` plays the user's own file and draws the skeleton, club and current event on a canvas, with jump-to-event buttons, a tab per swing, cues, every measurement with its reliability and caveat, and the "not measured" list. The server-side render, ffmpeg step, anomaly model and `data/models` in the image are gone.
   - **Cues** (`src/feedback/cues_v2.py`): only the two whose quantity is unchanged from v1, with v1's thresholds and texts: tempo balance (backswing/downswing ratio) and tracking quality (measured fraction of the swing's body points). No new thresholds (#2). None fire on Swing1–5, so the measurements carry the result.
   - **Checked:** a temporary Modal run on Swing4 (T4, 46 s including a cold start) gave the same events as the local CPU run; headless Chrome against a local stand-in server passed 14 checks (upload, tabs, event buttons land on the right frame, overlay drawn and aligned, no overflow). The Modal run found that MediaPipe needs `libegl1` and `libgles2` in the image.
   - **Limits:** the browser must be able to play the user's file (HEVC `.mov` from iPhones may not play outside Safari; the page says so and still shows the analysis). The overlay is hidden if the browser shows the video in a different orientation from the server's decode. `score_video` and the v1 feedback stay until Phase 9 (step 20).
6. **Make it safe to be public, then redeploy.** Redeploy needs your OK. Afterwards, check one clip end to end.
   - ✅ Controls in code (2026-12-25, `src/app/limits.py`, `modal_app.py`, §9.5): per-IP (5) and whole-app (60) daily caps; clips up to 30 s, 1,800 frames and 4K, checked on the server and the length also in the browser; generic error messages (details go to the Modal logs); results and job records deleted after 24 h by an hourly `cleanup` function; the page says what is stored, for how long, and what the app can't do. Function timeout cut to 300 s.
   - Checked with a temporary Modal app (not the deployed one): a 51 MB upload gets 413, a non-video gets the friendly error, Swing4 completes, and the job status no longer exposes its timestamp. `cleanup` was not run against the live storage; its first run after the deploy will delete the 7 legacy overlay videos (13.8 MB, all older than 24 h) on the `teebot-results` Volume.
   - **Owner, before the redeploy:** ✅ Modal limits are set (audit log: $5 net spend limit, 2026-12-18; $35 cycle budget, 2026-12-25). ✅ Licence settled (step 2). For step 7, a Claude API spend limit.
7. **LLM coaching text (§9.3).** Turns the pipeline's own cues into plain language. Provider: Claude API, Claude Haiku 5.5, on the owner's own account (2026-12-25; UF's LiteLLM credits were set aside because of their terms and their tie to enrollment).
   - In code (2026-12-25, not deployed): `src/feedback/coaching_text.py` writes 80–150 words per swing from the result JSON (cues, measurements with reliability and caveats, the not-measured list; no video, no events). Effort `low`, no sampling parameters. `swing["coaching"]` is None, and the page shows the cue text as before, if the call fails, is refused, stops early, or the text uses a number that isn't in the input. `modal_app._add_coaching` calls it after the analysis and never fails the job.
   - The page shows the text above the cues with "Written by Claude Haiku from the measurements below…", and the about text says the measurements go to Anthropic's API.
   - **Owner:** create an API key in the Claude Console, set a spend limit there, and store the key as the Modal secret `anthropic-api-key` (`ANTHROPIC_API_KEY`). The deploy fails until that secret exists.
   - ✅ Key in the Modal secret `anthropic-api-key` (owner, 2026-12-25).
   - **Trial (2026-12-25, on Modal with the secret):** Swing1–5's 10 swings plus one with both cues (from `swing_cues`).
     - First run: 2 of 11 fell back (one invented number, one `max_tokens` hit while thinking), and **5 texts said the head "rose" when it dropped**: Haiku misread negative values, and the description "Head rise…" outweighed a separate direction field.
     - Fix: signed metrics go to the model as finished sentences ("From address to impact the head moved down by 0.0426 body heights."), `max_tokens` 2048, and rules against praise and guessed causes.
     - Final run: 11 of 11 accepted, every direction matches the data, low-reliability readings are called uncertain, both cues explained with their severity. About 1,700 tokens in and 850 out (mostly thinking), so about $0.0006 per swing.
     - Left as is: occasional over-precision ("40.783 degrees") and caveats of two measurements merged into one sentence.
     - Live check (Swing4) found two wording slips; prompt and input tightened, then four more trial runs:
       - Calling a reliable reading "uncertain" (it applied the 0.3 bar itself): **fixed** by sending `"uncertain": true` only below 0.3 instead of the reliability number.
       - Turning a caveat into a claim about this swing ("so it rests on few frames"): rules added, but it still appears in about 1 text in 11, always the finish-speed caveat. Mild; a structural fix would be stating the caveat only when the swing has the "no held finish" note.
       - Number check bug found and fixed: "5,367 ms" was read as two numbers.
8. **Test on other golfers.** Owner: collect 10–20 consented swings from different people, places and phones. Report failures as well as successes, and fix the worst failure before promoting the app.
9. **Launch polish.** A sample swing that works without uploading, a shareable result, and a README with a demo link, architecture diagram and measured numbers.

### C. Cheaper and on-device

10. **Run pose first, then the club model only around each swing.** `find_swings` uses only the hands, but its windows (up to 10 s before and 8 s after) cover most of a short clip, so tighten them. Check that address and finish events don't move.
11. **Skip Stage 1 while tracking is confident.** `TwoStageClubModel` already predicts the next box for its fallback; use it on purpose and re-detect every 2–3 frames. CADDIE's 20-frame stride was measured at 200–300 fps, so it does not carry over to 30 fps [CADDIE §3.3, Table 4]. Accept only if Swing3 PCK and false positives hold.
12. **Move pose into the browser** (MediaPipe, chosen in step 4). Test on real phones. The club model stays on the server (§9.1).

### D. Better club model

13. **Fair false-positive number.** Owner: record 2–5 min of footage with no club from a **second location** (range, backyard). The current 2.0 / 1000 comes from the same trail the negatives were mined from (§3.3).
14. ✅ **Stop stretching images** (2026-12-25). The owner exported Roboflow v10 at native 1920×1080 (759 images, no augmentation). `scripts/map_frame_sources.py` matched each frame to its source video (min correlation 0.9998), giving `club_split_v2` / `club_split_v2_neg`: the same valid (Comp-2) and test (Swing3) frames as v1, and 451 training frames (§3.6).
15. ✅ **Stage 1 replaced** (2026-12-25, §3.6). torchvision Faster R-CNN (MobileNetV3-Large FPN, BSD-3 code), trained on `club_split_v2_neg` with `scripts/train_club_detector.py`. On Swing3 with the fallback, detected 0.81 → 0.90 and PCK@0.1·shaft 0.76 → 0.81, with 0.4 false positives / 1000 (was 2.0). The web app uses it, and no longer needs Ultralytics.
    - Still open: false positives from a second location (step 13); the current number comes from the clip the negatives were mined from, so it is optimistic.
16. **Stage 2 training (Modal).** It peaked at epoch 14 of 120 (§3.4).
    - Retrain for about 30 epochs, or with stronger augmentation. Run 3 seeds of the best recipe, so differences of about 0.03 can be told from noise.
    - Try a 256 px crop (Stage 2 is the slowest club stage on CPU) and a backbone whose weights allow commercial use (§10).
17. **Fallback threshold.** Measure false positives at `fallback_min_conf` 0.1 and 0.2 on the negative clips. If they stay about 2 / 1000, lower the default; that's worth about 0.02 PCK on Swing3 (§3.5).
18. **Club keypoint schema (owner decision).** Re-label to the five CADDIE points (add `GRIP_BOTTOM` and `HOSEL`), or keep grip/heel/toe (§4 item 5). Decide before any large new labelling effort.

### E. Clean up

19. **Remaining issues.** [#2](https://github.com/JulioLeonardi/TeeBot/issues/2): rule thresholds are the owner's call. [#6](https://github.com/JulioLeonardi/TeeBot/issues/6): the isoforest won't load; the plan is to retire the anomaly model rather than retrain it.
20. **Remove superseded code (Phase 9, §6).** Last, after step 5 has switched the app and the comparisons are done.

Optional:
- 2.1 on a faster GPU (L4/A10G), if T4 throughput (58–60 fps) isn't enough.
- 2.4 GolfPose checkpoints, as an offline labeller only.

---

## 1. Where things stand

| Phase | Status | Where |
|---|---|---|
| 1 Audit | ✅ | `docs/AUDIT_PHASE1.md`, `docs/REFERENCES.md` |
| 2 Model research & benchmarks | 🟡 2.1 (T4) and 2.3 done; 2.2 pose comparison open | §3 below |
| 3 Canonical keypoints, schema v2, VideoSource | ✅ | `src/dataio/keypoints.py`, `src/dataio/seq_v2.py`, `src/video/source.py` |
| 4 Club false positives / new club model | 🟡 two-stage model + fallback done; not yet in the web app | §3.2–3.5, §4 |
| 5 Tracking, scene cuts, swing events | ✅ | `src/tracking/tracker.py`, `src/events/swing_events.py` |
| 6 Labelled 2D measurements, view-aware feedback | ✅ | `src/analysis/metrics.py` |
| 7 Long-session runner, model registry | ✅ | `src/session/`, `src/models/`, `scripts/bench_session.py` |
| 8 Evaluation & benchmarking tools | 🟡 club eval done; event labels open | §6 |
| 9 Remove superseded code | ⏳ open: do last | §6 |

There are 159 unit/integration tests and all pass on CPU (`.venv`, Python 3.12, versions pinned in `requirements.txt`). Every number in this page and in the audit's §8 table was measured.

**Two pipelines exist side by side:**
- **Per-clip (legacy, still the default):** `src/pipelines/score_video.py` → `extract.py`. It writes v1 JSON and, alongside it, a tracked v2 `.npz` with events and measurements. Its phase labels stay on the legacy detector unless `--phase_backend v2` is passed, because the isoforest model was trained on the legacy features.
- **Session (new):** `python -m src.session.runner`. It decodes once, resumes after interruption, and handles multiple swings. It's v2 end to end and supports the two-stage club model. It is **not yet wired into the web app** (§0 step 5).

---

## 2. Modal prerequisites ✅ done

All four are done (2026-12-18):
- #3, #4 and #5 are closed.
- Pinned stack: Python 3.12, ultralytics 8.4.245, torch 2.16.0.
- The private Volume `teebot-data` holds the data and runs.
- Entrypoints: `modal_bench.py` (benchmarks) and `modal_train.py` (training).

Caveat: the `modal_app.py` fixes haven't been deployed yet (§0 step 6). The original list, for the record:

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
- Swing5 gave 3 on both CPU and GPU: one take was split at impact ([#7](https://github.com/JulioLeonardi/TeeBot/issues/7), fixed in §0 step 4).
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

### 3.6 Stage 1 without Ultralytics: `frcnn_v2_neg` (Modal T4, measured 2026-12-25)

**Why:** Ultralytics is AGPL-3.0, including models trained with it (§9.4). This replaces the YOLO box detector with permissively licensed code, so the app can keep its weights private.

**Data:** Roboflow v10 at native 1920×1080, no resize and no augmentation. `scripts/map_frame_sources.py` maps each `frame_NNNN` image to its video by correlating it with frame NNNN of each candidate clip (539 mapped, min correlation 0.9998, min margin 0.15; it stops if any match is weak). `club_split_v2_neg` keeps v1's valid (Comp-2, 114) and test (Swing3, 194) frames, has 451 training frames (Comp-1 106, Swing1 199, Swing2 146) and the 120 negatives of `negatives_v1`.

**Model:** `src/models/club_box.py`, torchvision `fasterrcnn_mobilenet_v3_large_fpn` fine-tuned from its COCO weights, one class, images resized to 576–1024 px. `scripts/train_club_detector.py`: 40 epochs, SGD with warmup and cosine decay, AMP; box-keeping crops (zoom 1–1.7×), flips, colour and motion blur. Checkpoint chosen by valid AP50 (0.923 at epoch 8; later epochs 0.85–0.87). About 22 s per epoch on a T4.

Two-stage with `kpt_atto_v1`, Swing3 test, every frame in order with the fallback (§3.5); false positives on the nature clip:

| Stage 1 | Box threshold | Detected | PCK@5 px | PCK@10 px | PCK@0.1·shaft | Median error | False positives / 1000 |
|---|---|---|---|---|---|---|---|
| `v8n_neg` (before) | 0.15 | 0.81 | 0.64 | 0.73 | 0.76 | 2.8 px | 2.0 |
| `frcnn_v2_neg` | 0.1 | 0.93 | 0.68 | 0.79 | 0.83 | 2.9 px | 1.3 |
| **`frcnn_v2_neg` (default)** | **0.2** | **0.90** | **0.66** | **0.78** | **0.81** | **2.7 px** | **0.4** |
| `frcnn_v2_neg` | 0.3 | 0.87 | 0.66 | 0.76 | 0.80 | 2.7 px | 0.0 |
| `frcnn_v2_neg` | 0.5 | 0.84 | 0.65 | 0.75 | 0.79 | 2.6 px | 0.0 |

**Reading:**
- At 0.2 the detector finds the club in 9 more Swing3 frames per 100 and is more accurate, with fewer false positives. 0.2 rather than 0.1 because the false-positive clip is the one the training negatives came from, so those numbers are optimistic (step 13).
- **Same data, YOLO** (`v8n_v2_neg`, single stage, conf 0.15): detected 0.79, PCK@0.1·shaft 0.61, but 46 false positives / 1000. The new data alone doesn't explain the gain.
- **Speed:** Stage 1 is slower on CPU, 178 ms per frame vs 32 ms for `v8n_neg`. That matters for steps 10–12, not for the T4 app.
- **Swing events** (session runner, MediaPipe Full, CPU, scored on the step 3 labels, 10 of 10 swings found), median / mean error in frames:

  | Event | `v8n_neg` | `frcnn_v2_neg` at 0.2 |
  |---|---|---|
  | address | 0 / 0.1 | 0 / 0.1 |
  | takeaway | 1.5 / 2.4 | 1.5 / 2.2 |
  | backswing | 1.5 / 1.8 | 1.5 / 1.8 |
  | top | 3 / 4.9 | 3 / 4.3 |
  | downswing | 2 / 1.9 | 2 / 1.9 |
  | impact | 0 / 0.4 | 0 / 0.6 |
  | finish | 32 / 38.7 | 36 / 40.5 |

  Both columns include the impact fix below. Finish is the held-finish rule's known weakness (step 3).
- **Event fix found on the way:** in blurred frames the new detector sometimes returns a clubhead that jumps by 100+ px per frame. Impact had to be "near peak clubhead speed", so those jumps raised the bar and pushed out the real impact frames (Swing1 swing 1: frame 120 instead of 108). Now the reference speed is measured only up to the hands' impact, and `impact_speed_frac` is 0.3 instead of 0.5 (the blurred head reads slow at impact). With the old detector, impact error goes from median 0.5 / mean 1.4 to 0 / 0.4 frames (max 6 → 2); other events don't move.
- **Caveats:** one seed; one test clip; the epoch-8 checkpoint was selected on Comp-2, so Comp-2 numbers are slightly optimistic.

Weights: `/data/runs/club/frcnn_v2_neg/` on the Volume, local copy in `data/models/club_runs/frcnn_v2_neg/`. Results: `data/outputs/club_train/frcnn_v2_neg*.json`, `v8n_v2_neg.json`; event scores in `data/outputs/event_eval/`.

---

## 4. Phase 4 on Modal: club detection

In order of value per effort (AUDIT §6.4):

1. **Hard negatives.** ✅ Done (2026-12-18; results in §3.3):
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
2. ⏳ **Stop stretching images.** The export was resized to 1280×720 with "Stretch"; re-export with letterbox or no resize.
3. ✅ (`v8n_baseline`, §3.2) **Retrain the single-stage model** (YOLOv8n → YOLO11n/s-pose) on the leakage-free split as an A/B baseline.
4. ✅ (§3.4–3.5: 0.76 PCK@0.1·shaft on Swing3, vs CADDIE's 88.5% PCK@5 in crop space, which isn't comparable) **Two-stage model:** a box detector, then a heatmap keypointer on a padded square crop anchored so the **grip stays inside the crop** [CADDIE §3.2, §4.2]. CADDIE shows single-stage YOLO-pose under 30% PCK@5 vs 88.5% for two-stage on their data; verify on ours.
5. ⏳ **Schema decision:** consider re-labelling to the CADDIE five points. Add `GRIP_BOTTOM` and `HOSEL`; the existing grip/heel/toe labels map to `GRIP_END`/`HEAD_HEEL`/`HEAD_TOE`. The canonical schema already supports it (`CLUB_SCHEMAS["caddie5"]`).
6. **Success criteria:** lower false positives per 1000 frames on negative-only footage; higher full-image PCK on the test video. On real clips, fewer `wrist_gate` rejections and higher event confidence, especially on Swing3, whose bad club detections currently make top/impact fall back to the hands (AUDIT §8 Phase 5 notes).

Cite CADDIE in code and docs wherever its ideas are used (`# Ref: [CADDIE] §x`), and add the usage to `docs/REFERENCES.md`.

---

## 5. Open GitHub issues

Standalone fixes, queued for agents. Each issue has its own acceptance criteria. #3, #4 and #5 are closed.

| Issue | What | Priority |
|---|---|---|
| [#6](https://github.com/JulioLeonardi/TeeBot/issues/6) | `isoforest_pipeline.joblib` won't load on scikit-learn 1.10 | Low: the plan is to retire the anomaly model (§0 step 19) |
| [#2](https://github.com/JulioLeonardi/TeeBot/issues/2) | Rules / anomaly model silently skipped (missing default paths); Modal passes `rules=[]` | Owner decides the rule thresholds; don't invent them |
| [#1](https://github.com/JulioLeonardi/TeeBot/issues/1) | Default MediaPipe backend crashes (`mp.solutions` removed) | Low: the new adapter `src/models/mediapipe_pose.py` replaces it in the session runner; only the legacy `src/detect/pose_mediapipe.py` still crashes, and Phase 9 removes it |

New small, standalone problems go in GitHub issues, not in docs. The repo is **public**: no personal details or private data in issue text.

---

## 6. Still open from the plan (non-Modal)

**Phase 8: evaluation tools.** Build these as the Modal work produces data:
- ✅ **Event accuracy:** 10 labelled swings on Swing1–5 and `scripts/eval_events.py` (§0 steps 3, 3a and 4). More labelled footage from other golfers is the open part (step 8).
- ✅ **Club evaluation:** `scripts/eval_club.py` (PCK in pixels and shaft-relative, false positives per 1000 frames, `--sequential` for temporal models).
- **Visual QA render** (AUDIT §7): frame, pose, club with measured vs estimated styling, trajectory, phase, confidences. The legacy `src/overlay/render.py` doesn't show v2 states yet.
- **Benchmarks:** `scripts/bench_session.py` already exists for the pipeline itself (stand-in model).

**Phase 9: remove superseded code.** Only after the comparisons above:
- `src/detect/phases.py` (legacy phase state machine, never emits Impact/Follow/Finish)
- the System C phase windows in `src/feedback/phase_assessment.py`
- `src/detect/swing_segments.py` (about 110 thresholds; replaced by `src/session/segment.py` for sessions)
- duplicate helpers and the v1 writers

Then switch `score_video` to the session runner (Modal already uses it, §0 step 5) and make `--phase_backend v2` the default once the anomaly model is retired (#6).

**Known limitations:**
- **Swing window for legacy feedback:** the per-clip feedback still uses the legacy focus window, which can span a cut (Swing4: frames 101–532 across the cut at 204). The v2 measurements and session runner are unaffected.
- **Slow-motion footage:** all the provided clips are about 2.5–3× slow motion, so tempo durations are in video time. The ratio is unaffected. A `time_scale` setting would fix the durations; nothing in the file reveals the slow-down.
- **Stage B memory** grows by about 1.2 KB per frame (about 125 MB per hour at 30 fps). Stage A is flat. Fine for practice sessions; revisit for multi-hour 120 fps footage.
- **Duplicate-frame reuse** only catches *adjacent* repeats.
- **No golfer identity lock:** the extractors keep the top-confidence person per frame, so a bystander can swap in.
- **Events on poor club data are fragile:** with the old club model, Swing3's impact moved 5 frames with a 5% body-scale change. With the two-stage model and fallback, swing 2's impact is 1 frame from the labels (§3.5). Swing 2's top still falls back to the hands; event labels (§0 step 3) are needed to measure this properly.
- **Measurements aren't validated** against ground truth. The geometry is unit-tested; the real-clip values were only sanity-checked against tour-typical ranges.

---

## 7. Decisions already made (don't re-ask)

- Golfer is **right-handed** (configurable). Both views are in the data; **down-the-line is the primary use case**.
- **Club keypoints (Roboflow v9):** k0 = grip end, k1 = **heel of the clubface** (not the hosel), k2 "clubhead" = **toe**. The schema may change since models will be retrained.
- **Swing data storage:** v2 compressed `.npz` is accepted as the format. v1 JSON stays readable.
- **No local GPU:** GPU work runs on Modal.
- **CADDIE:** no public weights, code or dataset. Cite the paper (local `CADDIE.pdf`, git-ignored) wherever its ideas are used.
- **Weights and data stay private** (git-ignored); the repo is public.
- **Pose model (2026-12-25):** MediaPipe Pose Landmarker Full, not `yolo11m-pose` (§0 step 4).
- **Finish event (2026-12-25):** the first frame of the held finish pose (follow-through complete, hands high, facing the target; some sway allowed), not the first fully still frame.
- **Licence (2026-12-25):** **Apache-2.0** for the code (`LICENSE`). Weights and data are not covered.
- **Club Stage 1 (2026-12-25):** torchvision Faster R-CNN `frcnn_v2_neg` at box threshold 0.2, not YOLO (§3.6).
- **Product (2026-12-19):** a **free portfolio demo** for now. The owner will absorb modest API and GPU costs. A paid version is only a possibility; §10 lists what it would require.

---

## 8. How to run

```bash
# environment (Python 3.12; the system Python 3.14 lacks the stack)
py -3.12 -m venv .venv && .venv/Scripts/python.exe -m pip install -r requirements.txt -r requirements-dev.txt
# tests
.venv/Scripts/python.exe -m pytest -q
# one clip, legacy outputs + v2 npz
.venv/Scripts/python.exe -m src.pipelines.score_video --video data/swing_videos/Swing4.mp4 \
    --yolo_weights data/models/YOLO/best.pt --pose_backend yolo --pose_weights yolo11m-pose.pt --phase_backend v2
# a session (resumable, multi-swing); a .task pose file means MediaPipe (configs/session.example.yaml has the download link)
.venv/Scripts/python.exe -m src.session.runner --video data/swing_videos/Swing4.mp4 --out out/swing4 \
    --pose_weights data/models/mediapipe/pose_landmarker_full.task --club_weights data/models/YOLO/best.pt --device auto
# a session with the two-stage club model: put this in club.yaml and pass --config club.yaml
#   club: {kind: club_two_stage, weights: "data/models/club_runs/frcnn_v2_neg/best.pth|data/models/club_runs/kpt_atto_v1/best.pt", conf: 0.2}
# club model evaluation, every frame in order (box fallback on)
.venv/Scripts/python.exe scripts/eval_club.py --kind club_two_stage --weights "<det.pt>|<heatmap.pt>" \
    --split_dir data/annotated_frames/club_split_v1 --split test --videos data/swing_videos --sequential \
    --negatives "data/negative_videos/Cut nature trail.mp4" --out data/outputs/club_eval/run.json
# swing events: build the labelling page, then score sessions against the saved labels
.venv/Scripts/python.exe scripts/build_event_label_sheet.py --videos "data/swing_videos/*.mp4" --out data/outputs/event_sheet
.venv/Scripts/python.exe scripts/eval_events.py --labels data/annotated_frames/event_labels.json \
    --sessions "data/outputs/event_sessions/*/session.json" --out data/outputs/event_eval/two_stage.json
# Modal: training and benchmarks (see the docstrings in modal_train.py / modal_bench.py)
#   modal run --detach modal_train.py::main --name <run> --model yolo11n.pt --split club_split_v1_neg
#   modal run --detach modal_train.py::heatmap --name <run> --det-run <detector run>
#   modal run --detach modal_train.py::detector --name frcnn_v2_neg --split club_split_v2_neg   # Stage 1, then two-stage eval per threshold
#   modal run modal_train.py::rescore --name frcnn_v2_neg --confs 0.1,0.2                        # more thresholds, no training
# pipeline benchmark without weights (stand-in model)
.venv/Scripts/python.exe scripts/bench_session.py --minutes 60 --out out/bench
```

---

## 9. Product plan: free portfolio demo

### 9.1 Target design

| Part | Runs on | Why |
|---|---|---|
| Pose | Server at first, browser later | It is the most expensive model, and MediaPipe already supports the web |
| Club model (two-stage) | Server (Modal) | Shipping it to the browser would let anyone download the weights |
| Tracking, events, measurements | Server, CPU | Already fast: 0.24 s for a 595-frame clip |
| Overlay | Browser canvas | No server-side render or transcode |
| Coaching text | Claude API, called from the server | Keeps the API key private |

### 9.2 Measurements behind the plan

**Speed and agreement** (2026-12-19, Ryzen 7 8840HS CPU, one frame at a time, 150 frames from Swing1/3/5, every 10th frame; Stage 2 on 60 of them with a fixed crop):

| Model | Median ms / frame | Median wrist gap vs `yolo11m` | 90th-percentile wrist gap |
|---|---|---|---|
| `yolo11m-pose` (current) | 147 | – | – |
| `yolo11s-pose` | 56 | 0.023 | 0.065 |
| `yolo11n-pose` | 30 | 0.031 | 0.107 |
| MediaPipe Full | 29 | 0.030 | 0.100 |
| MediaPipe Lite | 26 | 0.030 | 0.155 |
| Stage 1, `v8n_neg` | 29 | | |
| Stage 2, `kpt_atto_v1` (2.11M params) | 50 | | |

- Gaps are fractions of shoulder-to-ankle height. They measure **agreement with the current model, not accuracy**: no body keypoints are labelled.
- Pose is about 65% of CPU inference. Swapping to MediaPipe Full would cut the total from about 225 to 107 ms per inferred frame.
- Phone and browser speed has not been measured.
- The benchmark was a throwaway script and is not in the repo.

**Duplicate frames:** the session runner skipped 1,161 of 2,766 frames (42%) on Swing1–5. These are slow-motion clips; normal-speed video will save less.

**Cost per isolated swing** (estimate; Modal T4 at $0.00015/s):
- 8–10 s of Stage A costs about $0.0015.
- The default 60 s idle window costs about $0.009, so idle time is the larger part. Shortening `scaledown_window` saves money but causes more cold starts.
- That is about 1 cent, plus startup, CPU and memory. The Starter plan's $30 monthly credit covers very roughly 2,000 swings.
- **Saving compute is not the main reason to go on-device.** Speed, privacy and the engineering story are.

### 9.3 Coaching text

- Input: the pipeline's cues, measurements, confidences and caveats as JSON. No video or images.
- The model explains only cues the pipeline produced. It must not add faults or numbers, and must pass on low confidence and "not measurable" caveats.
- If the call fails or is refused, show the existing cue text.
- Cost at about 2,000 tokens in and 500 out (prices as of 2026-11-03): Claude Haiku 5.5 about $0.0005 per swing, Claude Opus 5.5 about $0.02. Thinking tokens bill as output and would add to this. Compare both on the same few swings, then choose.

### 9.4 Licensing for the free demo (owner decision)

This is a reading of the published licences, not legal advice.

- **Ultralytics YOLO is AGPL-3.0**, and Ultralytics says that covers models trained with it. It affected pose (`yolo11m-pose`) and Stage 1 (`v8n_neg`). **Both are replaced in the app code** (MediaPipe since step 4, Faster R-CNN since step 15), and the app image no longer installs `ultralytics`. Training scripts for the old YOLO runs still use it; they are not part of the app.
- **The Stage 2 backbone weights** (`convnextv2_atto.fcmae_ft_in1k`) are **CC-BY-NC 4.0**: non-commercial only. `kpt_atto_v1` was fine-tuned from them.

| Option | What it means | Catch |
|---|---|---|
| **A. Open-source the app under AGPL-3.0** | Add a `LICENSE` file and link the source from the app | On Ultralytics' reading, the trained YOLO weights are covered too, which conflicts with keeping weights private. Combining AGPL code with non-commercial weights is also unclear |
| **B. Replace YOLO first** | MediaPipe for pose and YOLOX for Stage 1 (both Apache-2.0) | Delays launch by one detector retrain. Weights can stay private, and half of §10 is done |

**Chosen: B, then Apache-2.0 for the code** (2026-12-25; step 2). Original recommendation: B, because the weights are meant to stay private (§7). Do steps 4 and 15 before step 6. If MediaPipe fails the step 4 comparison, use another permissively licensed pose model. Choose A only if you're willing to publish the YOLO-trained weights.

Either way, credit the Roboflow dataset (CC BY 4.0) and CADDIE in the app or README.

### 9.5 Controls before going public

In code since 2026-12-25 (§0 step 6); live after the redeploy:
- ✅ **Global daily cap** (60 analyses, about Modal's $30/month credit at ~1 cent each) and **per-IP cap** (5). The IP is `request.client.host`: Modal gives the caller's real address there and drops any `X-Forwarded-For` header (checked 2026-12-25), so clients can't fake it. The counters are read-then-write, so a burst can overshoot a cap by a few.
- ✅ **Clip length and resolution limits** (30 s, 1,800 frames, 4K) as well as file size (50 MB).
- ✅ **Results and job records deleted after 24 hours** by an hourly function. The upload itself is never saved by the app, but Modal keeps function inputs and outputs for up to 7 days ([Modal security](https://modal.com/docs/guide/security), "Data retention"); the page says so.
- ✅ **Generic error messages**; problems with the upload itself get a specific, safe message.
- ✅ **Says what it can't do:** single-camera 2D estimates, best from down-the-line, not a substitute for a coach.
- **Owner:** a Modal workspace spend limit, and a Claude API spend limit once step 7 adds coaching text. These are dashboard settings, not code.

### 9.6 What to measure for the resume

Cost per swing, upload-to-result time, event error in frames, club PCK and false positives, number of golfers tested, and number of real users. Aim for a claim such as "cut inference cost X% with event error under Y frames".

---

## 10. Cutover if a paid "premium" version happens

Nothing here is needed for the free demo. **All of §10.1 must be done before taking the first payment**, including through ads or donations, which may also count as commercial use.

### 10.1 Blocking: rights to use every component

| Component | Today | Needed for premium |
|---|---|---|
| Pose | MediaPipe Full, Apache-2.0 (in the web app code since step 5; the deployed app still runs `yolo11m-pose`, AGPL-3.0, until the step 6 redeploy) | Done once step 6 redeploys |
| Club Stage 1 | `frcnn_v2_neg`: torchvision Faster R-CNN (BSD-3 code), fine-tuned from torchvision's COCO weights (since step 15; the deployed app still runs `v8n_neg` until the redeploy) | Check the terms of the COCO-pretrained weights (COCO images are Flickr photos under various licences; the backbone was ImageNet-pretrained), or retrain from weights with clear commercial terms |
| Club Stage 2 | Fine-tuned from CC-BY-NC weights | **Retrain** from a backbone whose *weights* allow commercial use. Fine-tuning `kpt_atto_v1` further does not remove the restriction |
| `ultralytics` package | Not in the app image since step 15 (`modal_app.APP_REQUIREMENTS`); still imported lazily by `src/models/yolo.py` and the old training scripts | Done for the app; remove the YOLO code paths at step 20 |
| Roboflow club data | CC BY 4.0 | Commercial use allowed with credit. Confirm the uploaded images were the uploader's to license |
| Negative videos, swing clips | Source and permissions not recorded here | Record the source and permission of each, or replace with your own footage |
| User uploads | – | Separate, explicit consent before training on them |
| GolfPose | Not used | Check its dataset EULA before any use |

Rules for the retrain:
- Don't use old YOLO or `kpt_atto_v1` predictions as training labels until that has been cleared. It may carry the old restrictions over.
- The mined negatives were *selected* with `best.pt`. Re-select them by hand or with the new detector to keep the history clean.
- Keep a `MODEL_LICENSES.md`: for each model, the code licence, starting weights, training data and date.
- Accept the new models only if they match the current ones on Swing3 (PCK@0.1·shaft 0.76, detected 0.81, about 2 false positives / 1000) and on the step 3 event labels.
- If the app was released under AGPL (§9.4 option A), published versions stay AGPL. You can relicense code you own, but get agreement from any outside contributors first. Avoid merging outside code without a contributor agreement if premium is likely.

Have a lawyer confirm the licence position before launch.

### 10.2 Product and infrastructure

- **Accounts and payments:** sign-in, hosted checkout (so card data never touches the app), webhooks that set the user's plan, cancellation, refunds and sales tax.
- **Limits per account** instead of per IP, enforced on the server.
- **Durable storage:** a real database for users, plans and swing history. `modal.Dict` is fine for demo job status, not for customer records. Result URLs need an ownership check; today anyone with the job ID can open one.
- **Reliability:** separate staging and production, a job queue with retries, alerts, backups, and no charge for failed analyses.
- **Legal:** terms, privacy policy, data export and deletion, an age policy (swing videos may show minors), and an injury and coaching disclaimer.
- **Accuracy:** results on enough golfers, clubs, views and places to support whatever the marketing claims.

### 10.3 What to charge for

Keep one swing analysis free. Candidates for premium, all building on existing code:
- swing history and progress over time
- multi-swing practice sessions (the session runner already does this)
- side-by-side comparison of two swings
- longer coaching, or follow-up questions

Compute is about 1 cent per swing, so payment fees, support and user acquisition will matter more to the price. Recalculate from real usage first.

### 10.4 Cutover order

1. Confirm demand from demo usage, such as repeat users or a waitlist.
2. Finish §10.1 in staging and compare old and new models on the same clips.
3. Switch the **free** app to the new models first, with the old version kept for rollback.
4. Once stable, remove the old weights and `ultralytics` from the production image. From here, rolling back to them is no longer allowed in a paid app.
5. Add accounts, storage and legal pages, then payments in test mode.
6. Open premium to a small group, then everyone.

**Cheapest way to keep this option open:** choose option B in §9.4, and use a permissively licensed backbone in the Stage 2 retrain (§0 step 16). Then the model half of the cutover is already done.

**Licence and price sources (checked 2026-12-19):** [Ultralytics](https://www.ultralytics.com/license), [ConvNeXtV2-Atto weights](https://huggingface.co/timm/convnextv2_atto.fcmae_ft_in1k), [MediaPipe](https://github.com/google-ai-edge/mediapipe), [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [Modal pricing](https://modal.com/pricing), [Modal cold starts](https://modal.com/docs/guide/cold-start). Recheck before any paid launch.
