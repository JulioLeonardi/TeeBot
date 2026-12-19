"""
Model interface shared by every keypoint model (pose or club).

A model takes a batch of BGR images and returns, per image, the single best
detection (or None). Downstream code only sees `Detection`, so swapping the
model implementation does not touch the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol

import numpy as np


@dataclass
class Detection:
    xy: np.ndarray        # float32 [K, 2] pixels, in the model's native keypoint order
    conf: np.ndarray      # float32 [K] per-keypoint confidence
    box_conf: float       # detection confidence


@dataclass(frozen=True)
class ModelSpec:
    """Everything that identifies a loaded model. Hashable: used as the registry key."""
    kind: str             # "yolo" (or a registered test/benchmark kind)
    weights: str
    schema: str           # native keypoint layout, e.g. "coco17", "roboflow_v9"
    device: str = "auto"
    imgsz: int = 640
    conf: float = 0.15
    half: bool = True
    # club_two_stage only: box fallback when Stage 1 misses (src/models/two_stage.py)
    fallback_frames: int = 5
    fallback_min_conf: float = 0.3


class KeypointModel(Protocol):
    spec: ModelSpec

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]: ...

    def close(self) -> None: ...
