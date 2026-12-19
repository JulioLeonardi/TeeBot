"""
Stage 2 of the two-stage club model: a heatmap keypointer on a padded square crop.

Follows CADDIE's Stage 2 [CADDIE §3.2.2, Fig. 6]:
- 360x360 crop, ConvNeXtV2-Atto backbone (ImageNet-1K pretrained), FPN at three scales;
- the finest FPN level goes through a refinement head (two conv-BN-ReLU blocks, 2x bilinear
  upsample) to 128 channels at 180x180;
- 1x1 heads: K sigmoid heatmaps and K x 2 sub-pixel offsets;
- keypoint = (argmax + offset) * 360/180   (CADDIE Eq. 3);
- loss = 1.0 * MSE(heatmaps, Gaussian sigma=3) + 0.1 * L1(offsets), labelled keypoints only (Eq. 4).

Our choices where CADDIE is silent or different (not from the paper):
- K = 3 (Roboflow v9: grip end, heel of the face, toe), FPN width 160.
- Crop = square of side max(w, h) * (1 + pad) around the box centre, pad 0.3, so the grip stays
  inside (their YOLO two-stage baseline lost the grip outside its crop [CADDIE §4.2]).
- Heatmap MSE is summed over pixels (mean over keypoints), so it is not swamped by the offset term.
- Offsets are supervised on the 3x3 pixels around each target peak.
- Regularization borrows CADDIE's Stage 1 values (drop path 0.4, backbone lr 0.05x, weight decay
  0.08, batch 8) [CADDIE §3.2.1]; only the stem is frozen, because the stages used here are the
  only backbone layers.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

BACKBONE = "convnextv2_atto.fcmae_ft_in1k"
CROP = 360
HM = 180
K = 3
PAD = 0.3
SIGMA = 3.0
MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


# ---------------------------------------------------------------------------
# Crop geometry
# ---------------------------------------------------------------------------

def square_from_box(cx: float, cy: float, w: float, h: float, pad: float = PAD) -> Tuple[float, float, float]:
    """(centre x, centre y, side) of the padded square crop around a box."""
    return cx, cy, max(w, h) * (1.0 + pad)


def crop_affine(cx: float, cy: float, side: float, out: int = CROP, rot_deg: float = 0.0, flip: bool = False) -> np.ndarray:
    """2x3 matrix mapping image pixels into the out x out crop (optionally rotated / mirrored)."""
    s = out / side
    a = math.radians(rot_deg)
    c, si = math.cos(a) * s, math.sin(a) * s
    m = np.array([[c, si, 0.0], [-si, c, 0.0]])
    m[:, 2] = np.array([out / 2, out / 2]) - m[:, :2] @ np.array([cx, cy])
    if flip:
        m = np.array([[-1.0, 0.0, out], [0.0, 1.0, 0.0]]) @ np.vstack([m, [0, 0, 1]])
    return m.astype(np.float64)


def apply_affine(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return xy @ m[:, :2].T + m[:, 2]


def invert_affine(m: np.ndarray) -> np.ndarray:
    return cv2.invertAffineTransform(m)


def warp(img: np.ndarray, m: np.ndarray, out: int = CROP) -> np.ndarray:
    return cv2.warpAffine(img, m, (out, out), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def to_tensor(crops: Sequence[np.ndarray]) -> torch.Tensor:
    """BGR uint8 crops -> normalized RGB float tensor [N,3,H,W]."""
    x = np.stack([c[..., ::-1] for c in crops]).astype(np.float32)
    x = (x - MEAN) / STD
    return torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()


# ---------------------------------------------------------------------------
# Targets and decoding
# ---------------------------------------------------------------------------

def make_targets(kpts_crop: np.ndarray, vis: np.ndarray, hm: int = HM, crop: int = CROP, sigma: float = SIGMA):
    """Gaussian heatmaps [K,hm,hm], offset targets [K,2,hm,hm], offset mask [K,hm,hm], kpt mask [K]."""
    k = len(kpts_crop)
    p = kpts_crop * (hm / crop)
    ys, xs = np.mgrid[0:hm, 0:hm].astype(np.float32)
    heat = np.zeros((k, hm, hm), np.float32)
    off = np.zeros((k, 2, hm, hm), np.float32)
    omask = np.zeros((k, hm, hm), np.float32)
    kmask = np.zeros(k, np.float32)
    for i in range(k):
        x, y = p[i]
        if vis[i] <= 0 or not (0 <= x < hm and 0 <= y < hm):
            continue
        kmask[i] = 1.0
        heat[i] = np.exp(-((xs - x) ** 2 + (ys - y) ** 2) / (2 * sigma ** 2))
        ix, iy = int(round(x)), int(round(y))
        for yy in range(max(iy - 1, 0), min(iy + 2, hm)):
            for xx in range(max(ix - 1, 0), min(ix + 2, hm)):
                off[i, 0, yy, xx], off[i, 1, yy, xx] = x - xx, y - yy
                omask[i, yy, xx] = 1.0
    return heat, off, omask, kmask


def decode(heat: torch.Tensor, off: torch.Tensor, crop: int = CROP) -> Tuple[np.ndarray, np.ndarray]:
    """heat [N,K,H,W] (sigmoid), off [N,K,2,H,W] -> crop-pixel keypoints [N,K,2] and peak values [N,K]."""
    n, k, h, w = heat.shape
    flat = heat.reshape(n, k, -1)
    conf, idx = flat.max(-1)
    iy, ix = idx // w, idx % w
    o = off.reshape(n, k, 2, -1).gather(-1, idx[:, :, None, None].expand(n, k, 2, 1))[..., 0]
    xy = torch.stack([ix.float() + o[..., 0], iy.float() + o[..., 1]], -1) * (crop / h)
    return xy.cpu().numpy(), conf.cpu().numpy()


def heatmap_loss(heat, off, t_heat, t_off, omask, kmask, w_hm: float = 1.0, w_off: float = 0.1):
    """CADDIE Eq. 4 over labelled keypoints [CADDIE §3.2.2]."""
    nk = kmask.sum().clamp(min=1.0)
    l_hm = (((heat - t_heat) ** 2).sum((-1, -2)) * kmask).sum() / nk
    m = omask[:, :, None]
    l_off = ((off - t_off).abs() * m).sum() / m.sum().clamp(min=1.0)
    return w_hm * l_hm + w_off * l_off, l_hm.detach(), l_off.detach()


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------

def _cbr(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class ClubHeatmapNet(nn.Module):
    def __init__(self, k: int = K, pretrained: bool = True, drop_path: float = 0.4, fpn: int = 160):
        super().__init__()
        import timm

        self.backbone = timm.create_model(BACKBONE, pretrained=pretrained, features_only=True,
                                          out_indices=(0, 1, 2), drop_path_rate=drop_path)
        chans = self.backbone.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, fpn, 1) for c in chans)
        self.smooth = nn.Conv2d(fpn, fpn, 3, padding=1)
        self.refine = nn.Sequential(_cbr(fpn, 128), _cbr(128, 128))
        self.heat = nn.Conv2d(128, k, 1)
        self.off = nn.Conv2d(128, 2 * k, 1)
        nn.init.constant_(self.heat.bias, -4.0)   # start near zero heat (sigmoid)
        self.k = k

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self.backbone(x)
        p = self.lateral[-1](feats[-1])
        for i in range(len(feats) - 2, -1, -1):
            p = self.lateral[i](feats[i]) + F.interpolate(p, size=feats[i].shape[-2:], mode="nearest")
        p = self.refine(self.smooth(p))
        p = F.interpolate(p, scale_factor=2, mode="bilinear", align_corners=False)
        n, _, h, w = p.shape
        return torch.sigmoid(self.heat(p)), self.off(p).reshape(n, self.k, 2, h, w)


def load_heatmap_model(path: str, device: str) -> ClubHeatmapNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    net = ClubHeatmapNet(k=ckpt.get("k", K), pretrained=False, drop_path=0.0)
    net.load_state_dict(ckpt["model"])
    return net.to(device).eval()


@torch.no_grad()
def predict_crops(net: ClubHeatmapNet, items: Sequence[Tuple[np.ndarray, Tuple[float, float, float, float]]],
                  device: str, pad: float = PAD) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(image, (cx, cy, w, h) box) pairs -> (keypoints [K,2] in IMAGE pixels, peak values [K]) per pair."""
    if not items:
        return []
    mats = [crop_affine(*square_from_box(*box, pad=pad)) for _, box in items]
    heat, off = net(to_tensor([warp(img, m) for (img, _), m in zip(items, mats)]).to(device))
    xy, conf = decode(heat.float(), off.float())
    return [(apply_affine(invert_affine(m), xy[j]).astype(np.float32), conf[j].astype(np.float32))
            for j, m in enumerate(mats)]
