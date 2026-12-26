"""
Club box detector for Stage 1 of the two-stage club model: torchvision Faster R-CNN with a
MobileNetV3-Large FPN backbone (BSD-3 code), fine-tuned from its COCO weights on the club label
boxes (scripts/train_club_detector.py). Replaces the Ultralytics (AGPL-3.0) detector, HANDOFF §9.4.
CADDIE's Stage 1 is a box detector too, RetinaNet [CADDIE §3.2.1]; we use Faster R-CNN because
torchvision ships a light MobileNetV3 version of it.

Checkpoint (`.pth`): {"arch", "min_size", "max_size", "state_dict", ...training notes}.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np

ARCH = "fasterrcnn_mobilenet_v3_large_fpn"
Box = Tuple[Tuple[float, float, float, float], float]      # ((cx, cy, w, h), score)


def build_model(min_size: int, max_size: int, pretrained: bool):
    """Two classes (background, club). `min_size`/`max_size` set the internal resize of each frame."""
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if pretrained else None
    # weights_backbone=None, or torchvision downloads ImageNet weights that the checkpoint overwrites anyway.
    model = fasterrcnn_mobilenet_v3_large_fpn(weights=weights, weights_backbone=None, min_size=min_size, max_size=max_size,
                                              box_score_thresh=0.01, box_detections_per_img=10)
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


def to_tensor(image_bgr: np.ndarray):
    import torch

    rgb = np.ascontiguousarray(image_bgr[..., ::-1])
    return torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0)


class ClubBoxDetector:
    """`best_boxes(images, conf)`: the most confident club box per image, or None."""

    def __init__(self, weights: str, device: str):
        import torch

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        if ckpt.get("arch") != ARCH:
            raise ValueError(f"{weights}: not a {ARCH} checkpoint")
        self.model = build_model(ckpt["min_size"], ckpt["max_size"], pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.device = device
        self.model.to(device).eval()

    def best_boxes(self, images: List[np.ndarray], conf: float) -> List[Optional[Box]]:
        import torch

        with torch.inference_mode():
            outs = self.model([to_tensor(im).to(self.device) for im in images])
        return [_best(o, conf) for o in outs]


def _best(out, conf: float) -> Optional[Box]:
    scores = out["scores"]
    if len(scores) == 0 or float(scores.max()) < conf:
        return None
    i = int(scores.argmax())
    x0, y0, x1, y1 = (float(v) for v in out["boxes"][i])
    return ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0), float(scores[i])
