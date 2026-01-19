"""
YOLO club keypoint extraction.

Expected model: 3 keypoints per detection (head, mid, grip), each (x,y) in pixels.
We store per-frame 3x2, or None if missing.
"""

from ultralytics import YOLO
import numpy as np
import cv2
import torch
from typing import List, Optional, Tuple

def extract_club_keypoints_from_video(
    video_path: str,
    *,
    yolo_weights_path: str,
    conf: float = 0.15,
    imgsz: int = 960,
    device: int | str = "cpu",
) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Returns (fps, w, h, club_kpts_px)

    club_kpts_px is length N frames, each entry is either:
      - None (no detection)
      - 3 x [x,y] pixels (float)
    """

    model = YOLO(yolo_weights_path)

    if device == 0 and (not torch.cuda.is_available()):
        device = "cpu"

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    out: List[Optional[List[List[float]]]] = []
    printed_err = False

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        try:
            res = model.predict(frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]

            if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
                out.append(None)
                continue

            confs = res.boxes.conf
            best_i = int(confs.argmax().item()) if confs is not None else 0

            k = res.keypoints.xy[best_i].cpu().numpy()  # (K,2)

            if k.shape[0] < 3:
                out.append(None)
                continue

            pts = [[float(k[0, 0]), float(k[0, 1])],
                   [float(k[1, 0]), float(k[1, 1])],
                   [float(k[2, 0]), float(k[2, 1])]]
            out.append(pts)

        except Exception as e:
            if not printed_err:
                print("[ERROR] YOLO inference/parsing failed:", repr(e))
                printed_err = True
            out.append(None)

    cap.release()
    return fps, w, h, out