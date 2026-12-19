"""
Synthetic session videos + a stand-in keypoint model, for testing and benchmarking
the session runner without real weights or a GPU.

The video encodes each frame's index in a row of black/white blocks. The
"synthetic" model reads that index back and returns the keypoints of a known
swing (tests/synthetic_swing.py), repeating every `period` frames. So the whole
pipeline (decode, dedupe, chunking, resume, tracking, segmentation, events,
metrics) runs on real files with known answers.
"""

from __future__ import annotations

from typing import List, Optional

import cv2
import numpy as np

from src.dataio.keypoints import BODY_SCHEMAS, CLUB_SCHEMAS
from src.models.base import Detection, ModelSpec
from tests.synthetic_swing import SwingTiming, make_swing

W, H = 160, 96
BITS, BLOCK = 20, 8


def encode(index: int) -> np.ndarray:
    img = np.full((H, W, 3), 90, np.uint8)
    for b in range(BITS):
        if (index >> b) & 1:
            img[0:BLOCK, b * BLOCK:(b + 1) * BLOCK] = 255
        else:
            img[0:BLOCK, b * BLOCK:(b + 1) * BLOCK] = 0
    x = index % W                                   # moving bar: consecutive frames clearly differ
    img[20:, max(0, x - 3):x + 3] = 230
    return img


def decode(img: np.ndarray) -> int:
    g = img[..., 0] if img.ndim == 3 else img
    v = 0
    for b in range(BITS):
        if g[2:BLOCK - 2, b * BLOCK + 2:(b + 1) * BLOCK - 2].mean() > 127:
            v |= 1 << b
    return v


def write_video(path: str, n_frames: int, *, fps: float = 30.0, repeat: int = 1) -> int:
    """Frames 0..n_frames-1, each written `repeat` times (repeat>1 mimics slow-motion duplicates)."""
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for i in range(n_frames):
        img = encode(i)
        for _ in range(repeat):
            wr.write(img)
    wr.release()
    return n_frames * repeat


class SyntheticSwingModel:
    """Stand-in KeypointModel. spec.weights is ignored; spec.schema picks pose (coco17) or club (roboflow_v9)."""

    calls = 0            # frames predicted, across all instances
    fail_after: Optional[int] = None   # raise once this many frames have been predicted (simulated crash)

    def __init__(self, spec: ModelSpec, fps: float = 30.0, timing: SwingTiming = SwingTiming()):
        self.spec = spec
        sw = make_swing(fps=fps, tm=timing, noise_px=1.0)
        self.period = len(sw["t"])
        if spec.schema == "coco17":
            canon, mapping, k = sw["body"], BODY_SCHEMAS["coco17"], 17
        else:
            canon, mapping, k = sw["club"], CLUB_SCHEMAS["roboflow_v9"], 3
        self.native = np.full((self.period, k, 2), np.nan, np.float32)
        for src, dst in mapping.items():
            self.native[:, src] = canon[:, int(dst)]
        self.truth = sw

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]:
        out = []
        for img in images:
            if SyntheticSwingModel.fail_after is not None and SyntheticSwingModel.calls >= SyntheticSwingModel.fail_after:
                raise RuntimeError("simulated crash")
            SyntheticSwingModel.calls += 1
            i = decode(img) % self.period
            xy = self.native[i]
            ok = np.isfinite(xy).all(-1)
            out.append(Detection(xy=xy.copy(), conf=np.where(ok, 0.9, 0.0).astype(np.float32), box_conf=0.9))
        return out

    def close(self) -> None:
        pass


def specs():
    return (ModelSpec("synthetic", "pose", "coco17"), ModelSpec("synthetic", "club", "roboflow_v9"))
