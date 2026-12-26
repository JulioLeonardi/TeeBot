"""
Two-stage club model behind the common `KeypointModel` interface [CADDIE §3.2]:
Stage 1 = box detector on the full frame: torchvision Faster R-CNN (`<detector>.pth`,
src/models/club_box.py) or the earlier Ultralytics YOLO detector (`.pt`); CADDIE uses RetinaNet.
Stage 2 = heatmap keypointer on a padded square crop (src/models/club_heatmap.py).

ModelSpec("club_two_stage", "<detector.pth|.pt>|<heatmap.pt>", "roboflow_v9", ...): `conf` applies
to Stage 1, and `imgsz` and `half` to a YOLO Stage 1; `fallback_frames` / `fallback_min_conf` set the box fallback. Keypoint confidences are the Stage 2 heatmap peaks.

Box fallback [CADDIE §3.3, box propagation between frames]: `predict` assumes its images are
CONSECUTIVE video frames (as in the session runner). When Stage 1 misses, Stage 2 runs on a box
predicted from the last frames' keypoints (constant velocity), for at most `fallback_frames`
frames in a row; the result is kept only if the mean heatmap peak is >= `fallback_min_conf`.
Such detections have box_conf = 0.0. Call `reset()` before a new video; use
`fallback_frames=0` when frames are not consecutive.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from src.models.base import Detection, ModelSpec
from src.models.yolo import resolve_device

SEP = "|"
BOX_PER_KPT_EXTENT = 1.36   # median labelled box side / keypoint extent (long side), club_split_v1 train


class TwoStageClubModel:
    def __init__(self, spec: ModelSpec, detector=None, keypointer=None):
        from src.models.club_heatmap import load_heatmap_model

        self.spec = spec
        self.device = resolve_device(spec.device)
        self.half = bool(spec.half and self.device.startswith("cuda"))
        det_w, kpt_w = spec.weights.split(SEP)
        if detector is None:
            detector = _load_detector(det_w, self.device)
        self.detector = detector if hasattr(detector, "best_boxes") else _YoloBoxes(detector, spec, self.half)
        self.keypointer = keypointer if keypointer is not None else load_heatmap_model(kpt_w, self.device)
        self.fallback_frames, self.fallback_min_conf = spec.fallback_frames, spec.fallback_min_conf
        self.reset()

    def reset(self) -> None:
        """Forget the previous frames (start of a new video)."""
        self._track: List[np.ndarray] = []   # keypoint boxes (cx, cy, side) of the last 2 frames, if consecutive
        self._misses = 0                       # consecutive frames without a Stage 1 box

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]:
        from src.models.club_heatmap import predict_crops

        boxes = self.detector.best_boxes(images, self.spec.conf)
        items = [(img, b[0]) for img, b in zip(images, boxes) if b is not None]
        kpts = iter(predict_crops(self.keypointer, items, self.device))
        out: List[Optional[Detection]] = []
        for img, b in zip(images, boxes):
            det = None
            if b is not None:
                xy, conf = next(kpts)
                det = Detection(xy=xy, conf=conf, box_conf=b[1])
                self._misses = 0
            elif self._track and self._misses < self.fallback_frames:
                self._misses += 1
                (xy, conf), = predict_crops(self.keypointer, [(img, self._predicted_box())], self.device)
                if float(np.mean(conf)) >= self.fallback_min_conf:
                    det = Detection(xy=xy, conf=conf, box_conf=0.0)
            out.append(det)
            self._track = [] if det is None else (self._track + [_kpt_box(det.xy)])[-2:]
        return out

    def _predicted_box(self):
        """(cx, cy, w, h) for the next frame: last keypoint box moved at the last frame-to-frame velocity."""
        last = self._track[-1]
        vel = last[:2] - self._track[-2][:2] if len(self._track) == 2 else np.zeros(2)
        cx, cy = last[:2] + vel
        return float(cx), float(cy), float(last[2]), float(last[2])

    def close(self) -> None:
        self.detector = self.keypointer = None


def _load_detector(weights: str, device: str):
    if weights.endswith(".pth"):
        from src.models.club_box import ClubBoxDetector

        return ClubBoxDetector(weights, device)
    from src.models.yolo import construct_yolo   # legacy `.pt` detector: needs requirements-legacy.txt

    return construct_yolo(weights)


class _YoloBoxes:
    """Ultralytics detector behind `best_boxes` (the earlier Stage 1)."""

    def __init__(self, yolo, spec: ModelSpec, half: bool):
        self.yolo, self.spec, self.half = yolo, spec, half

    def best_boxes(self, images: List[np.ndarray], conf: float):
        device = resolve_device(self.spec.device)
        results = self.yolo.predict(images, conf=conf, imgsz=self.spec.imgsz, device=device,
                                    quantize=16 if self.half else None, verbose=False, batch=len(images))
        return [_best_box(r) for r in results]


def _kpt_box(xy: np.ndarray) -> np.ndarray:
    """Square box (cx, cy, side) around the keypoints, sized like a labelled Stage 1 box."""
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    return np.array([*(lo + hi) / 2, max(BOX_PER_KPT_EXTENT * float((hi - lo).max()), 32.0)], np.float64)


def _best_box(res):
    """((cx, cy, w, h), conf) of the most confident box, or None."""
    boxes = getattr(res, "boxes", None)
    if boxes is None or len(boxes) == 0:
        return None
    i = int(boxes.conf.argmax().item())
    return tuple(float(v) for v in boxes.xywh[i].tolist()), float(boxes.conf[i])
