"""
YOLO club keypoint extraction.

Expected model: 3 keypoints per detection (head, mid, grip), each (x,y) in pixels.
We store per-frame 3x2, or None if missing.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


def extract_club_keypoints_from_video(
    video_path: str,
    *,
    yolo_weights_path: str,
    conf: float = 0.15,
    imgsz: int = 960,
    device: int | str = 0,
) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Returns (fps, w, h, club_kpts_px)

    club_kpts_px is length N frames, each entry is either:
      - None (no detection)
      - 3 x [x,y] pixels (float)
    """
    if YOLO is None:
        raise RuntimeError("ultralytics is not installed or failed to import.")

    model = YOLO(yolo_weights_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    out: List[Optional[List[List[float]]]] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        try:
            res = model.predict(source=frame, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]
            if hasattr(res, "keypoints") and res.keypoints is not None and len(res.keypoints) > 0:
                k = res.keypoints[0].xy[0].cpu().numpy()  # (3,2)
                pts = [[float(k[0][0]), float(k[0][1])],
                       [float(k[1][0]), float(k[1][1])],
                       [float(k[2][0]), float(k[2][1])]]
                out.append(pts)
            else:
                out.append(None)
        except Exception:
            out.append(None)

    cap.release()
    return fps, w, h, out
