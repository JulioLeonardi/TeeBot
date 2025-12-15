"""
Pipeline: video -> SwingSeq JSON (pose + club, aligned)
Optionally:
- postprocess (Bayesian club interpolation) AFTER extraction (post-capture)
- phase labeling AFTER extraction (post-capture)

This keeps the per-frame loop minimal and avoids code bloat.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from io.schema import SwingSeq, VideoMeta, write_swingseq_json
from detect.pose_mediapipe import extract_pose_landmarks_from_video
from detect.club_yolo import extract_club_keypoints_from_video
from detect.sync import align_streams

from postprocess import postprocess, PostprocessConfig
from detect.phases import detect_phases, phase_bounds, PhaseConfig


def extract_swingseq(
    *,
    video_path: str | Path,
    out_seq_json: str | Path,
    yolo_weights_path: Optional[str] = None,
    yolo_device: int | str = 0,
    include_pose: bool = True,
    include_club: bool = True,
    # post-capture steps:
    do_postprocess: bool = True,
    post_cfg: Optional[PostprocessConfig] = None,
    do_phase_label: bool = False,
    phase_cfg: Optional[PhaseConfig] = None,
) -> Path:
    video_path = str(video_path)
    out_seq_json = Path(out_seq_json)

    fps = w = h = 0
    pose_lms = None
    club_kpts = None

    # Pose (MediaPipe)
    if include_pose:
        fps_p, w_p, h_p, pose_lms = extract_pose_landmarks_from_video(video_path)
        fps, w, h = fps_p, w_p, h_p

    # Club (YOLO)
    if include_club:
        if not yolo_weights_path:
            raise ValueError("include_club=True requires yolo_weights_path.")
        fps_c, w_c, h_c, club_kpts = extract_club_keypoints_from_video(
            video_path,
            yolo_weights_path=yolo_weights_path,
            device=yolo_device,
        )
        if fps == 0:
            fps, w, h = fps_c, w_c, h_c

    # Determine n_frames
    n_frames = 0
    if pose_lms is not None:
        n_frames = max(n_frames, len(pose_lms))
    if club_kpts is not None:
        n_frames = max(n_frames, len(club_kpts))
    if n_frames == 0:
        raise RuntimeError("No streams extracted (n_frames=0). Check include_pose/include_club and dependencies.")

    frame_idx = list(range(n_frames))
    t = [i / float(fps) for i in frame_idx] if fps else None

    club_kpts, pose_lms, phase, t = align_streams(
        n_frames=n_frames,
        club_kpts_px=club_kpts,
        pose_lms=pose_lms,
        phase=None,
        t=t,
    )

    seq = SwingSeq(
        meta=VideoMeta(fps=float(fps), w=int(w), h=int(h), src=video_path),
        frame_idx=frame_idx,
        t=t,
        club_kpts_px=club_kpts,
        pose_lms=pose_lms,
        phase=phase,
        extra={},
    )

    # Post-capture smoothing/interpolation (your preference)
    if do_postprocess:
        seq = postprocess(seq, cfg=post_cfg)

    # Optional phase labeling (also post-capture)
    if do_phase_label:
        phases = detect_phases(seq, cfg=phase_cfg)
        seq.phase = phases
        extra = dict(seq.extra or {})
        extra["phase_bounds"] = {k: [int(v[0]), int(v[1])] for k, v in phase_bounds(phases).items()}
        extra["phase_detector_version"] = "v0_minimal_club"
        seq.extra = extra

    return write_swingseq_json(seq, out_seq_json)
