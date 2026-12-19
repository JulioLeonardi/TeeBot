"""
Pipeline: video -> SwingSeq JSON (pose + club, aligned)
Optionally:
- postprocess (Bayesian club interpolation) AFTER extraction (post-capture)
- phase labeling AFTER extraction (post-capture)

This keeps the per-frame loop minimal and avoids code bloat.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import List, Optional, Union
import joblib
import numpy as np

from src.dataio.schema import SwingSeq, VideoMeta, write_swingseq_json, slice_swingseq, swing_duration_s
from src.detect.pose_mediapipe import extract_pose_landmarks_from_video
from src.detect.pose_yolo import run_pose_model_yolo
from src.detect.club_yolo import run_club_model
from src.detect.sync import align_streams
from src.detect.phases import detect_phases, phase_bounds
from src.detect.swing_segments import find_swing_windows, SegmentConfig, drop_tail_pose_windows
from src.pipelines.postprocess import postprocess, PostprocessConfig
from src.features.compute import compute_features
from src.dataio.seq_v2 import from_v1, save_npz
from src.tracking.tracker import TrackerConfig, track
from src.events.swing_events import EventConfig, LEGACY_PHASE, detect_events, phase_labels
from src.analysis.metrics import compute_metrics, summary as metrics_summary


def _label_phases_inplace(seq: SwingSeq) -> None:
    phases = detect_phases(seq)
    seq.phase = phases

    extra = dict(seq.extra or {})
    extra["phase_bounds"] = {k: [int(v[0]), int(v[1])] for k, v in phase_bounds(phases).items()}
    extra["phase_detector"] = "detect.phases.detect_phases"
    extra["phase_detector_version"] = "v1"
    seq.extra = extra


def _label_phases_v2_inplace(seq: SwingSeq, events: dict) -> None:
    """v1 phase labels from v2 events, mapped to the legacy label names the feature code expects."""
    seq.phase = [LEGACY_PHASE.get(p, "") for p in phase_labels(events, seq.n_frames())]
    extra = dict(seq.extra or {})
    extra["phase_bounds"] = {k: [int(v[0]), int(v[1])] for k, v in phase_bounds(seq.phase).items() if k}
    extra["phase_detector"] = "events.swing_events.detect_events"
    extra["phase_detector_version"] = "v2"
    seq.extra = extra


def _track_and_detect_v2(
    raw_seq: SwingSeq,
    out_npz: Path,
    *,
    handedness: str,
    tracker_cfg: Optional[TrackerConfig],
    event_cfg: Optional[EventConfig],
) -> dict:
    """Raw v1 seq -> tracked SwingSeqV2 with events and measurements, saved to out_npz."""
    s2 = from_v1(raw_seq)
    s2.meta.handedness = handedness
    s2 = track(s2, tracker_cfg)
    events = detect_events(s2, event_cfg)
    s2.extra["events"] = events
    s2.extra["metrics"] = compute_metrics(s2, events)
    save_npz(s2, out_npz)
    return events, s2.extra["metrics"]


def _label_and_v2(
    seq: SwingSeq,
    out_json: Path,
    *,
    do_phase_label: bool,
    phase_backend: str,
    write_v2: bool,
    handedness: str,
    tracker_cfg: Optional[TrackerConfig],
    event_cfg: Optional[EventConfig],
) -> None:
    """Run v2 tracking/events on the RAW seq (before v1 smoothing) and label phases."""
    events = None
    if write_v2 or phase_backend == "v2":
        events, metrics = _track_and_detect_v2(
            seq, out_json.with_suffix(".npz"),
            handedness=handedness, tracker_cfg=tracker_cfg, event_cfg=event_cfg,
        )
        seq.extra = dict(seq.extra or {})
        seq.extra["metrics_v2"] = metrics_summary(metrics)
    if not do_phase_label:
        return
    if phase_backend == "v2":
        _label_phases_v2_inplace(seq, events)
    elif phase_backend == "legacy":
        _label_phases_inplace(seq)
    else:
        raise ValueError(f"Unsupported phase_backend: {phase_backend}")


def _postprocess_swing(seq: SwingSeq, cfg: Optional[PostprocessConfig]) -> SwingSeq:
    # postprocess returns a NEW seq; safe and clean :contentReference[oaicite:1]{index=1}
    return postprocess(seq, cfg=cfg or PostprocessConfig())


def _filter_windows_with_classifier(
    seq: SwingSeq,
    wins: List[tuple[int, int]],
    *,
    model_path: str | Path,
    meta_path: str | Path,
    threshold: float,
) -> tuple[List[tuple[int, int]], dict]:
    model = joblib.load(model_path)
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    feature_cols = list(meta.get("feature_columns") or [])
    if not feature_cols:
        raise ValueError("Classifier meta missing feature_columns.")

    kept: List[tuple[int, int]] = []
    scored = []
    for s, e in wins:
        sub = slice_swingseq(seq, s, e)
        club_visible_frac = 0.0
        if sub.club_kpts_px:
            valid = 0
            for frm in sub.club_kpts_px:
                if frm is None:
                    continue
                try:
                    head = frm[2]
                    if np.isfinite(float(head[0])) and np.isfinite(float(head[1])):
                        valid += 1
                except Exception:
                    continue
            club_visible_frac = float(valid) / float(max(1, len(sub.club_kpts_px)))

        if club_visible_frac < 0.05:
            kept.append((s, e))
            scored.append(
                {
                    "start": int(s),
                    "end": int(e),
                    "swing_prob": None,
                    "classifier_skipped": True,
                    "skip_reason": "insufficient_club_visibility",
                    "club_visible_frac": club_visible_frac,
                }
            )
            continue

        feats = compute_features(sub).feats
        x = np.asarray([[float(feats.get(col, np.nan)) for col in feature_cols]], dtype=float)
        if hasattr(model, "predict_proba"):
            prob = float(model.predict_proba(x)[0][1])
        elif hasattr(model, "decision_function"):
            score = float(model.decision_function(x)[0])
            prob = 1.0 / (1.0 + np.exp(-score))
        else:
            pred = int(model.predict(x)[0])
            prob = float(pred)
        scored.append(
            {
                "start": int(s),
                "end": int(e),
                "swing_prob": prob,
                "classifier_skipped": False,
                "club_visible_frac": club_visible_frac,
            }
        )
        if prob >= float(threshold):
            kept.append((s, e))

    return kept, {
        "model_path": str(model_path),
        "meta_path": str(meta_path),
        "threshold": float(threshold),
        "candidates_scored": scored,
    }

def _norm_device(d: int | str) -> str:
    # Accept common patterns: 0, 1, "cuda:0", "cuda", "cpu", -1
    if isinstance(d, int):
        return "cpu" if d < 0 else f"cuda:{d}"
    d = str(d).strip().lower()
    if d in {"cpu", "mps"}:
        return d
    if d == "cuda":
        return "cuda:0"
    if d == "auto":
        import torch
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return d  # e.g. "cuda:1"


def _norm_pose_device(d: int | str) -> str:
    dev = _norm_device(d)
    return "gpu" if dev.startswith("cuda") else dev


def _extract_pose_stream(
    video_path: str,
    *,
    pose_backend: str,
    pose_device: int | str,
    pose_weights_path: Optional[str],
):
    """Returns (fps, w, h, pose_lms, t_ms). t_ms is None when the backend has no decoder timestamps."""
    backend = str(pose_backend).strip().lower()
    if backend == "mediapipe":
        fps, w, h, pose_lms = extract_pose_landmarks_from_video(
            video_path,
            device=_norm_pose_device(pose_device),
        )
        return fps, w, h, pose_lms, None
    if backend == "yolo":
        if not pose_weights_path:
            raise ValueError("pose_backend='yolo' requires pose_weights_path.")
        s = run_pose_model_yolo(
            video_path,
            pose_weights_path=pose_weights_path,
            device=_norm_device(pose_device),
        )
        return s.info.fps, s.info.w, s.info.h, s.points, s.t_ms
    raise ValueError(f"Unsupported pose_backend: {pose_backend}")


def extract_swingseq(
    *,
    video_path: str | Path,
    out_seq_json: str | Path,
    yolo_weights_path: Optional[str] = None,
    pose_weights_path: Optional[str] = None,
    yolo_device: int | str = "auto",
    pose_device: int | str = "auto",
    pose_backend: str = "mediapipe",
    include_pose: bool = True,
    include_club: bool = True,

    # Default-on phase labeling
    do_phase_label: bool = True,

    # Optional segmentation (for compilations)
    segment: bool = False,
    segment_cfg: Optional[SegmentConfig] = None,
    segment_fallback_full: bool = True,
    segment_classifier_model: Optional[str | Path] = None,
    segment_classifier_meta: Optional[str | Path] = None,
    segment_classifier_threshold: float = 0.5,

    # Default-on postprocess (your smoothing)
    do_postprocess: bool = True,
    post_cfg: Optional[PostprocessConfig] = None,

    # v2 tracking + swing events, written as <seq>.npz next to each seq JSON.
    # phase_backend="v2" also uses the v2 events for the v1 phase labels.
    write_v2: bool = True,
    phase_backend: str = "legacy",
    handedness: str = "right",
    tracker_cfg: Optional[TrackerConfig] = None,
    event_cfg: Optional[EventConfig] = None,
) -> Union[Path, List[Path]]:
    """
    If segment=False:
      writes one seq json to out_seq_json and returns Path.

    If segment=True:
      writes a full seq json (out_seq_json with _full_seq.json)
      AND per-swing seq jsons (swing1, swing2, ...)
      returns list[Path] for the per-swing seq outputs (or [full] if fallback).
    """
    video_path = str(video_path)
    out_seq_json = Path(out_seq_json)
    out_seq_json.parent.mkdir(parents=True, exist_ok=True)

    fps = w = h = 0
    pose_lms = None
    club_kpts = None
    club_stream = None
    t_ms_candidates: List[List[float]] = []

    # 1) Pose
    if include_pose:
        fps_p, w_p, h_p, pose_lms, pose_t_ms = _extract_pose_stream(
            video_path,
            pose_backend=pose_backend,
            pose_device=pose_device,
            pose_weights_path=pose_weights_path,
        )
        fps, w, h = fps_p, w_p, h_p
        if pose_t_ms is not None:
            t_ms_candidates.append(pose_t_ms)

    # 2) Club (YOLO)
    if include_club:
        if not yolo_weights_path:
            raise ValueError("include_club=True requires yolo_weights_path.")
        club_stream = run_club_model(
            video_path,
            yolo_weights_path=yolo_weights_path,
            device=_norm_device(yolo_device),
        )
        club_kpts = club_stream.points
        t_ms_candidates.append(club_stream.t_ms)
        if fps == 0:
            fps, w, h = club_stream.info.fps, club_stream.info.w, club_stream.info.h

    # 3) Determine n_frames
    n_frames = 0
    if pose_lms is not None:
        n_frames = max(n_frames, len(pose_lms))
    if club_kpts is not None:
        n_frames = max(n_frames, len(club_kpts))
    if n_frames == 0:
        raise RuntimeError("No streams extracted (n_frames=0).")

    frame_idx = list(range(n_frames))
    # Prefer decoder timestamps (correct for variable-frame-rate video); else i / fps.
    t_ms = next((c for c in t_ms_candidates if len(c) == n_frames), None)
    if t_ms is not None:
        t = [float(x) / 1000.0 for x in t_ms]
    else:
        t = [i / float(fps) for i in frame_idx] if fps else None

    club_kpts, pose_lms, _, t = align_streams(
        n_frames=n_frames,
        club_kpts_px=club_kpts,
        pose_lms=pose_lms,
        phase=None,
        t=t,
    )

    # Raw full sequence (no smoothing yet; good for segmentation on compilations)
    full_seq = SwingSeq(
        meta=VideoMeta(fps=float(fps), w=int(w), h=int(h), src=video_path),
        frame_idx=frame_idx,
        t=t,
        club_kpts_px=club_kpts,
        pose_lms=pose_lms,
        phase=None,
        extra={
            "pose_backend": str(pose_backend),
            "pose_device": str(pose_device),
            "pose_weights_path": str(pose_weights_path) if pose_weights_path else None,
            "timestamps": "decoder" if t_ms is not None else "index_over_fps",
        },
    )
    if club_stream is not None:
        pad = [None] * (n_frames - len(club_stream.points))
        full_seq.extra["club_conf"] = {
            "box": list(club_stream.box_conf) + pad,
            "kpt": list(club_stream.kpt_conf) + pad,
        }

    # -------------------------
    # No segmentation path
    # -------------------------
    v2_kwargs = dict(
        do_phase_label=do_phase_label, phase_backend=phase_backend, write_v2=write_v2,
        handedness=handedness, tracker_cfg=tracker_cfg, event_cfg=event_cfg,
    )

    if not segment:
        _label_and_v2(full_seq, out_seq_json, **v2_kwargs)

        if do_postprocess:
            # If you ever set restrict_to_swing_phases=True, phases should already exist.
            full_seq = _postprocess_swing(full_seq, post_cfg)

        return write_swingseq_json(full_seq, out_seq_json)

    # -------------------------
    # Segmentation path
    # -------------------------

    # 4) Write full seq for audit/debug
    full_path = out_seq_json.with_name(out_seq_json.stem.replace("_seq", "") + "_full_seq.json")
    write_swingseq_json(full_seq, full_path)

    # 5) Segment using RAW extracted signals (avoid smoothing across multiple swings)
    if (segment_cfg or SegmentConfig()).require_address_takeaway and not full_seq.phase:
        _label_phases_inplace(full_seq)

    wins, seg_meta = find_swing_windows(full_seq, cfg=segment_cfg or SegmentConfig())
    wins = drop_tail_pose_windows(wins, full_seq, gap_frames=5, speed_thr=6.0)
    if segment_classifier_model and segment_classifier_meta and wins:
        wins, clf_meta = _filter_windows_with_classifier(
            full_seq,
            wins,
            model_path=segment_classifier_model,
            meta_path=segment_classifier_meta,
            threshold=segment_classifier_threshold,
        )
        seg_meta["window_classifier"] = clf_meta

    seg_meta["windows_filtered"] = [{"start": int(s), "end": int(e)} for s, e in wins]
    seg_meta["windows"] = seg_meta["windows_filtered"]

    # Attach segmentation metadata to the full seq file
    extra_full = dict(full_seq.extra or {})
    extra_full["segmentation"] = seg_meta
    full_seq.extra = extra_full
    write_swingseq_json(full_seq, full_path)

    if not wins:
        return [full_path] if segment_fallback_full else []

    base = out_seq_json.stem.replace("_seq", "")
    outs: List[Path] = []

    # 6) Slice each swing, then phase-label + postprocess per swing
    for idx, (s, e) in enumerate(wins, start=1):
        sub = slice_swingseq(full_seq, s, e)

        ex = dict(sub.extra or {})
        ex["swing_manager"] = {
            "swing_index": int(idx),
            "window_start": int(s),
            "window_end": int(e),
            "duration_s": float(swing_duration_s(sub)),
            "source_full_seq": str(full_path),
        }
        sub.extra = ex

        out_i = out_seq_json.with_name(f"{base}_swing{idx}_seq.json")
        _label_and_v2(sub, out_i, **v2_kwargs)

        if do_postprocess:
            sub = _postprocess_swing(sub, post_cfg)

        write_swingseq_json(sub, out_i)
        outs.append(out_i)

    return outs
