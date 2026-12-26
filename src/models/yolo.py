"""Ultralytics YOLO pose-style keypoint model behind the common `KeypointModel` interface.

Legacy: Ultralytics is AGPL-3.0 and not installed by requirements.txt (pip install -r requirements-legacy.txt).
Kept to reproduce the documented YOLO results; the web app uses MediaPipe and Faster R-CNN.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.models.base import Detection, ModelSpec


def resolve_device(device: str) -> str:
    import torch

    dev = str(device).strip().lower()
    if dev == "auto":
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    elif dev == "cuda":
        dev = "cuda:0"
    if dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"
    return dev


def construct_yolo(weights: str):
    """Load the raw Ultralytics model (separate function so tests can replace it)."""
    from ultralytics import YOLO

    return YOLO(weights)


class YoloKeypointModel:
    def __init__(self, spec: ModelSpec, model=None):
        self.spec = spec
        self.device = resolve_device(spec.device)
        self.half = bool(spec.half and self.device.startswith("cuda"))
        self.model = model if model is not None else construct_yolo(spec.weights)

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]:
        results = self.model.predict(
            images, conf=self.spec.conf, imgsz=self.spec.imgsz, device=self.device,
            quantize=16 if self.half else None, verbose=False, batch=len(images),
        )
        return [_best(r) for r in results]

    def close(self) -> None:
        self.model = None


def _best(res) -> Optional[Detection]:
    kpts = getattr(res, "keypoints", None)
    boxes = getattr(res, "boxes", None)
    if kpts is None or boxes is None or len(kpts) == 0 or len(boxes) == 0:
        return None
    confs = boxes.conf
    i = 0
    if confs is not None and len(confs) > 1:
        i = int(confs.argmax().item())
    xy = kpts.xy[i].detach().cpu().numpy().astype(np.float32)
    kc = getattr(kpts, "conf", None)
    conf = kc[i].detach().cpu().numpy().astype(np.float32) if kc is not None else np.ones(len(xy), np.float32)
    box = float(confs[i]) if confs is not None and len(confs) > i else float("nan")
    return Detection(xy=xy, conf=conf, box_conf=box)
