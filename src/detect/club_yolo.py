"""
YOLO club keypoint extraction.

Expected model: 3 keypoints per detection in repo order:
  k0 = grip end
  k1 = heel of the clubface
  k2 = toe of the clubface (labelled "clubhead")
Each keypoint is stored as (x,y) in pixels.
We store per-frame 3x2, or None if missing, plus the box and keypoint confidences.
"""

from typing import List, Optional, Tuple

from src.detect.stream import DetectorStream
from src.models.base import ModelSpec
from src.models.registry import get_model
from src.video.source import VideoSource, iter_batches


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
    per decoded frame; frames skipped by stride are None. The model is loaded
    once per process (src.models.registry) and reused.
    """
    model = get_model(ModelSpec("yolo", str(yolo_weights_path), "roboflow_v9", device=device, imgsz=imgsz, conf=conf, half=half))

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
            for f, det in zip(batch, model.predict([f.image for f in batch])):
                if det is None:
                    continue
                points[f.index] = det.xy.astype(float).tolist()
                box_conf[f.index] = det.box_conf
                kpt_conf[f.index] = det.conf.astype(float).tolist()

    return DetectorStream(info=info, t_ms=t_ms, points=points, box_conf=box_conf, kpt_conf=kpt_conf)


def extract_club_keypoints_from_video(video_path: str, **kwargs) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Backward-compatible wrapper. Returns (fps, w, h, club_kpts_px) with one
    entry per decoded frame. Prefer `run_club_model` for timestamps/confidences.
    """
    s = run_club_model(video_path, **kwargs)
    return s.info.fps, s.info.w, s.info.h, s.points
