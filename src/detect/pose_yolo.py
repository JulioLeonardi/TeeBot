"""
Ultralytics YOLO pose extraction.

This backend is intended as a GPU-friendly alternative to MediaPipe Pose.
It runs a COCO-style pose model on CUDA when available and maps the detected
17-keypoint skeleton into our canonical 33-landmark schema.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from src.detect.stream import DetectorStream
from src.video.source import VideoSource, iter_batches


COCO_TO_MEDIAPIPE = {
    0: 0,    # nose
    5: 11,   # left shoulder
    6: 12,   # right shoulder
    7: 13,   # left elbow
    8: 14,   # right elbow
    9: 15,   # left wrist
    10: 16,  # right wrist
    11: 23,  # left hip
    12: 24,  # right hip
    13: 25,  # left knee
    14: 26,  # right knee
    15: 27,  # left ankle
    16: 28,  # right ankle
}


def _resolve_pose_device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        return "cuda:0"
    return dev


def _blank_pose_frame() -> List[List[float]]:
    return [[float("nan"), float("nan"), 0.0, 0.0] for _ in range(33)]


def _map_coco17_to_pose33(points_xy, points_conf, w: int, h: int) -> List[List[float]]:
    frame33 = _blank_pose_frame()
    for coco_idx, mp_idx in COCO_TO_MEDIAPIPE.items():
        if coco_idx >= len(points_xy):
            continue
        x = float(points_xy[coco_idx][0])
        y = float(points_xy[coco_idx][1])
        conf = float(points_conf[coco_idx]) if coco_idx < len(points_conf) else 0.0
        frame33[mp_idx] = [x / max(float(w), 1.0), y / max(float(h), 1.0), 0.0, conf]

    # Duplicate ankle observations into foot slots so existing stationary-foot logic still works.
    for src_idx, dup_idxs in ((27, (29, 31)), (28, (30, 32))):
        for dup_idx in dup_idxs:
            frame33[dup_idx] = list(frame33[src_idx])

    return frame33


def run_pose_model_yolo(
    video_path: str,
    *,
    pose_weights_path: str,
    conf: float = 0.2,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = True,
    chunk_size: int = 16,
    frame_stride: int = 1,
) -> DetectorStream:
    """
    Run a COCO-17 YOLO pose model over every decoded frame.
    `points` holds, per decoded frame, 33 landmarks of [x,y,z,visibility] (v1 layout) or None.
    """
    from ultralytics import YOLO

    device = _resolve_pose_device(device)
    print(f"[Pose/YOLO] Requested device: {device}")
    print(f"[Pose/YOLO] torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[Pose/YOLO] CUDA device 0: {torch.cuda.get_device_name(0)}")

    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    half = bool(half and device.startswith("cuda"))

    model = YOLO(pose_weights_path)

    t_ms: List[float] = []
    out: List[Optional[List[List[float]]]] = []

    with VideoSource(video_path) as src:
        info = src.info
        w, h = info.w, info.h

        def _strided():
            for f in src:
                t_ms.append(f.t_ms)
                out.append(None)
                if (f.index % frame_stride) == 0:
                    yield f

        for batch in iter_batches(_strided(), chunk_size):
            results = model.predict(
                [f.image for f in batch],
                conf=conf,
                imgsz=imgsz,
                device=device,
                half=half,
                verbose=False,
                batch=len(batch),
            )
            for f, res in zip(batch, results):
                kpts = getattr(res, "keypoints", None)
                boxes = getattr(res, "boxes", None)
                if kpts is None or boxes is None or len(kpts) == 0 or len(boxes) == 0:
                    continue
                best_i = 0
                confs = boxes.conf
                if confs is not None and len(confs) > 1:
                    best_i = int(torch.argmax(confs).detach().cpu().item())
                xy = kpts.xy[best_i].detach().cpu().numpy()
                if getattr(kpts, "conf", None) is not None:
                    kp_conf = kpts.conf[best_i].detach().cpu().numpy()
                else:
                    kp_conf = [1.0] * len(xy)
                out[f.index] = _map_coco17_to_pose33(xy, kp_conf, w, h)

    return DetectorStream(info=info, t_ms=t_ms, points=out)


def extract_pose_landmarks_from_video_yolo(video_path: str, **kwargs) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Backward-compatible wrapper. Returns (fps, w, h, pose_lms) with one entry per decoded frame.
    Output schema matches the rest of the repo: 33 landmarks of [x,y,z,visibility].
    """
    s = run_pose_model_yolo(video_path, **kwargs)
    return s.info.fps, s.info.w, s.info.h, s.points
