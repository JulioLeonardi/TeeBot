"""
Canonical keypoint definitions shared by every model and every downstream stage.

Models predict keypoints in their own "native" order. Each native layout is
mapped onto the canonical enums below at ingestion, so tracking, events,
metrics and rendering never depend on which model produced the points.

Directly detected points live in the canonical arrays. Derived points
(neck, pelvis, head centre, shaft midpoint, ...) are NOT stored; they are
computed on demand by `derived_point` and must be reported as derived.

Left/right always means the golfer's anatomical left/right, never image
left/right. Use `lead()` / `trail()` with the golfer's handedness for
swing-relative sides.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Dict, Tuple

import numpy as np


class BodyKpt(IntEnum):
    NOSE = 0
    L_EAR = 1
    R_EAR = 2
    L_SHOULDER = 3
    R_SHOULDER = 4
    L_ELBOW = 5
    R_ELBOW = 6
    L_WRIST = 7
    R_WRIST = 8
    L_HIP = 9
    R_HIP = 10
    L_KNEE = 11
    R_KNEE = 12
    L_ANKLE = 13
    R_ANKLE = 14
    L_HEEL = 15
    R_HEEL = 16
    L_TOE = 17
    R_TOE = 18


class ClubKpt(IntEnum):
    # Order and definitions follow the five-keypoint schema of [CADDIE] §3.1, Fig. 5.
    GRIP_END = 0     # top of the handle ("grip")
    GRIP_BOTTOM = 1  # junction of grip tape and shaft ("shaft")
    HOSEL = 2        # where the shaft enters the head ("neck")
    HEAD_HEEL = 3    # point of the face closest to the golfer ("head-in")
    HEAD_TOE = 4     # point of the face farthest from the golfer ("head-out")


N_BODY = len(BodyKpt)
N_CLUB = len(ClubKpt)

# ---------------------------------------------------------------------------
# Native layouts: native index -> canonical keypoint.
# Native indices not listed are dropped (e.g. COCO eyes).
# ---------------------------------------------------------------------------

BODY_SCHEMAS: Dict[str, Dict[int, BodyKpt]] = {
    # COCO-17 (YOLO-pose). Has no feet.
    "coco17": {
        0: BodyKpt.NOSE, 3: BodyKpt.L_EAR, 4: BodyKpt.R_EAR,
        5: BodyKpt.L_SHOULDER, 6: BodyKpt.R_SHOULDER,
        7: BodyKpt.L_ELBOW, 8: BodyKpt.R_ELBOW,
        9: BodyKpt.L_WRIST, 10: BodyKpt.R_WRIST,
        11: BodyKpt.L_HIP, 12: BodyKpt.R_HIP,
        13: BodyKpt.L_KNEE, 14: BodyKpt.R_KNEE,
        15: BodyKpt.L_ANKLE, 16: BodyKpt.R_ANKLE,
    },
    # MediaPipe Pose / BlazePose 33.
    "mediapipe33": {
        0: BodyKpt.NOSE, 7: BodyKpt.L_EAR, 8: BodyKpt.R_EAR,
        11: BodyKpt.L_SHOULDER, 12: BodyKpt.R_SHOULDER,
        13: BodyKpt.L_ELBOW, 14: BodyKpt.R_ELBOW,
        15: BodyKpt.L_WRIST, 16: BodyKpt.R_WRIST,
        23: BodyKpt.L_HIP, 24: BodyKpt.R_HIP,
        25: BodyKpt.L_KNEE, 26: BodyKpt.R_KNEE,
        27: BodyKpt.L_ANKLE, 28: BodyKpt.R_ANKLE,
        29: BodyKpt.L_HEEL, 30: BodyKpt.R_HEEL,
        31: BodyKpt.L_TOE, 32: BodyKpt.R_TOE,
    },
}

CLUB_SCHEMAS: Dict[str, Dict[int, ClubKpt]] = {
    # Roboflow "Golf Club Keypoints" v7-v9 (current YOLOv8n-pose weights):
    # k0 grip, k1 heel of the clubface, k2 "clubhead" = toe of the face.
    "roboflow_v9": {0: ClubKpt.GRIP_END, 1: ClubKpt.HEAD_HEEL, 2: ClubKpt.HEAD_TOE},
    # [CADDIE] §3.1: grip, shaft, neck, head-in, head-out.
    "caddie5": {0: ClubKpt.GRIP_END, 1: ClubKpt.GRIP_BOTTOM, 2: ClubKpt.HOSEL, 3: ClubKpt.HEAD_HEEL, 4: ClubKpt.HEAD_TOE},
}


# Number of keypoints each native layout outputs (including ones not mapped above).
NATIVE_K = {"coco17": 17, "mediapipe33": 33, "roboflow_v9": 3, "caddie5": 5}


def to_canonical(native_xy: np.ndarray, native_conf: np.ndarray, mapping: Dict[int, IntEnum], n_canonical: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Map native keypoints of shape [..., K_native, 2] / [..., K_native] onto
    canonical arrays [..., n_canonical, 2] / [..., n_canonical].
    Unmapped canonical points are NaN with confidence 0.
    """
    native_xy = np.asarray(native_xy, dtype=np.float32)
    native_conf = np.asarray(native_conf, dtype=np.float32)
    lead_shape = native_xy.shape[:-2]
    xy = np.full(lead_shape + (n_canonical, 2), np.nan, dtype=np.float32)
    conf = np.zeros(lead_shape + (n_canonical,), dtype=np.float32)
    for src, dst in mapping.items():
        if src < native_xy.shape[-2]:
            xy[..., int(dst), :] = native_xy[..., src, :]
            conf[..., int(dst)] = native_conf[..., src]
    return xy, conf


# ---------------------------------------------------------------------------
# Sides and derived points
# ---------------------------------------------------------------------------

_LEAD_IS_LEFT = {"right": True, "left": False}


def lead(handedness: str, joint: str) -> BodyKpt:
    """lead("right", "WRIST") -> BodyKpt.L_WRIST (a right-handed golfer leads with the left side)."""
    left = _LEAD_IS_LEFT[handedness]
    return BodyKpt[("L_" if left else "R_") + joint]


def trail(handedness: str, joint: str) -> BodyKpt:
    left = _LEAD_IS_LEFT[handedness]
    return BodyKpt[("R_" if left else "L_") + joint]


DERIVED_BODY = {
    "NECK": (BodyKpt.L_SHOULDER, BodyKpt.R_SHOULDER),
    "PELVIS": (BodyKpt.L_HIP, BodyKpt.R_HIP),
}
DERIVED_CLUB = {
    "HEAD_CENTER": (ClubKpt.HEAD_HEEL, ClubKpt.HEAD_TOE),
}


def derived_point(xy: np.ndarray, pair: Tuple[IntEnum, IntEnum]) -> np.ndarray:
    """Midpoint of two canonical keypoints; NaN if either is missing. xy: [..., K, 2]."""
    a, b = pair
    return 0.5 * (xy[..., int(a), :] + xy[..., int(b), :])
