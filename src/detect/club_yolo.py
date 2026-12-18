"""
YOLO club keypoint extraction.

Expected model: 3 keypoints per detection in repo order:
  k0 = grip end
  k1 = heel of the clubface
  k2 = toe of the clubface (labelled "clubhead")
Each keypoint is stored as (x,y) in pixels.
We store per-frame 3x2, or None if missing, plus the box and keypoint confidences.
"""

from ultralytics import YOLO
import torch
from typing import List, Optional, Tuple

from src.detect.stream import DetectorStream
from src.video.source import VideoSource, iter_batches


def _resolve_yolo_device(device: str) -> str:
    dev = str(device).strip().lower()
    if dev == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if dev == "cuda":
        return "cuda:0"
    return dev


def run_club_model(
    video_path: str,
    *,
    yolo_weights_path: str,
    conf: float = 0.15,
    imgsz: int = 640,
    device: str = "auto",
    half: bool = True,
    chunk_size: int = 16,
    frame_stride: int = 1,    # Higher is cheaper
) -> DetectorStream:
    """
    Run the club model over every decoded frame. Output lists have one entry
    per decoded frame; frames skipped by stride are None.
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

    t_ms: List[float] = []
    points: List[Optional[List[List[float]]]] = []
    box_conf: List[Optional[float]] = []
    kpt_conf: List[Optional[List[float]]] = []

    with VideoSource(video_path) as src:
        info = src.info

        def _strided():
            for f in src:
                t_ms.append(f.t_ms)
                points.append(None)
                box_conf.append(None)
                kpt_conf.append(None)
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

                k = kpts.xy[best_i].detach().cpu()
                points[f.index] = [[float(k[j, 0]), float(k[j, 1])] for j in range(int(k.shape[0]))]
                if confs is not None and len(confs) > best_i:
                    box_conf[f.index] = float(confs[best_i])
                kc = getattr(kpts, "conf", None)
                if kc is not None:
                    kpt_conf[f.index] = [float(v) for v in kc[best_i].detach().cpu().tolist()]

    return DetectorStream(info=info, t_ms=t_ms, points=points, box_conf=box_conf, kpt_conf=kpt_conf)


def extract_club_keypoints_from_video(video_path: str, **kwargs) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Backward-compatible wrapper. Returns (fps, w, h, club_kpts_px) with one
    entry per decoded frame. Prefer `run_club_model` for timestamps/confidences.
    """
    s = run_club_model(video_path, **kwargs)
    return s.info.fps, s.info.w, s.info.h, s.points
