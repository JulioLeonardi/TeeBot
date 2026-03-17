"""
YOLO club keypoint extraction.

Expected model: 3 keypoints per detection in repo order:
  k0 = grip start
  k1 = heel
  k2 = clubhead
Each keypoint is stored as (x,y) in pixels.
We store per-frame 3x2, or None if missing.
"""

from ultralytics import YOLO
import numpy as np
import cv2
import torch
from typing import List, Optional, Tuple


def _resolve_yolo_device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        return "cuda:0"
    return dev

def extract_club_keypoints_from_video(
    video_path: str,
    *,
    yolo_weights_path: str,
    conf: float = 0.15,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = True,
    chunk_size: int = 16,
    frame_stride: int = 1,    # Higher is cheaper
) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Returns (fps, w, h, club_kpts_px)

    club_kpts_px length == number of frames in the video.
    Frames skipped by stride are filled with None.
    """

    device = _resolve_yolo_device(device)
    print(f"[YOLO] Requested device: {device}")
    print(f"[YOLO] torch.cuda.is_available(): {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"[YOLO] CUDA device 0: {torch.cuda.get_device_name(0)}")

    # --- device safety ---
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    half = bool(half and device.startswith("cuda"))

    model = YOLO(yolo_weights_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # output aligned to original frame indices
    out: List[Optional[List[List[float]]]] = [None] * n_frames

    frames: List = []
    idxs: List[int] = []
    i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if (i % frame_stride) == 0:
            frames.append(frame)
            idxs.append(i)

            if len(frames) >= chunk_size:
                results = model.predict(
                    frames,
                    conf=conf,
                    imgsz=imgsz,
                    device=device,
                    half=half,
                    verbose=False,
                    batch=len(frames),
                )

                for frame_i, res in zip(idxs, results):
                    pts_out = None

                    kpts = getattr(res, "keypoints", None)
                    boxes = getattr(res, "boxes", None)

                    if kpts is not None and boxes is not None and len(kpts) > 0 and len(boxes) > 0:
                        # fastest path: assume first detection
                        best_i = 0
                        confs = boxes.conf
                        if confs is not None and len(confs) > 1:
                            best_i = int(torch.argmax(confs).detach().cpu().item())

                        k = kpts.xy[best_i].detach()  # stays on GPU
                        K = int(k.shape[0])
                        pts_out = [[float(k[j, 0]), float(k[j, 1])] for j in range(K)]

                    out[frame_i] = pts_out

                frames.clear()
                idxs.clear()

        i += 1

    # flush remaining frames
    if frames:
        results = model.predict(
            frames,
            conf=conf,
            imgsz=imgsz,
            device=device,
            half=half,
            verbose=False,
            batch=len(frames),
        )

        for frame_i, res in zip(idxs, results):
            pts_out = None
            kpts = getattr(res, "keypoints", None)
            boxes = getattr(res, "boxes", None)

            if kpts is not None and boxes is not None and len(kpts) > 0 and len(boxes) > 0:
                best_i = 0
                confs = boxes.conf
                if confs is not None and len(confs) > 1:
                    best_i = int(torch.argmax(confs).detach().cpu().item())

                k = kpts.xy[best_i].detach()
                K = int(k.shape[0])
                pts_out = [[float(k[j, 0]), float(k[j, 1])] for j in range(K)]

            out[frame_i] = pts_out

    cap.release()
    return fps, w, h, out
