"""
Two-stage club model behind the common `KeypointModel` interface [CADDIE §3.2]:
Stage 1 = Ultralytics YOLO box detector on the full frame (our choice; CADDIE uses RetinaNet),
Stage 2 = heatmap keypointer on a padded square crop (src/models/club_heatmap.py).

ModelSpec("club_two_stage", "<detector.pt>|<heatmap.pt>", "roboflow_v9", ...): `conf`, `imgsz`
and `half` apply to Stage 1. Keypoint confidences are the Stage 2 heatmap peaks.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.models.base import Detection, ModelSpec
from src.models.yolo import construct_yolo, resolve_device

SEP = "|"


class TwoStageClubModel:
    def __init__(self, spec: ModelSpec, detector=None, keypointer=None):
        from src.models.club_heatmap import load_heatmap_model

        self.spec = spec
        self.device = resolve_device(spec.device)
        self.half = bool(spec.half and self.device.startswith("cuda"))
        det_w, kpt_w = spec.weights.split(SEP)
        self.detector = detector if detector is not None else construct_yolo(det_w)
        self.keypointer = keypointer if keypointer is not None else load_heatmap_model(kpt_w, self.device)

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]:
        from src.models.club_heatmap import predict_crops

        results = self.detector.predict(images, conf=self.spec.conf, imgsz=self.spec.imgsz, device=self.device,
                                        quantize=16 if self.half else None, verbose=False, batch=len(images))
        boxes = [_best_box(r) for r in results]
        items = [(img, b[0]) for img, b in zip(images, boxes) if b is not None]
        kpts = iter(predict_crops(self.keypointer, items, self.device))
        out: List[Optional[Detection]] = []
        for b in boxes:
            if b is None:
                out.append(None)
                continue
            xy, conf = next(kpts)
            out.append(Detection(xy=xy, conf=conf, box_conf=b[1]))
        return out

    def close(self) -> None:
        self.detector = self.keypointer = None


def _best_box(res):
    """((cx, cy, w, h), conf) of the most confident box, or None."""
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None
    i = int(boxes.conf.argmax().item())
    return tuple(float(v) for v in boxes.xywh[i].tolist()), float(boxes.conf[i])
