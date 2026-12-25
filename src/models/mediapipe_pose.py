"""
MediaPipe Pose Landmarker (Tasks API) behind the common `KeypointModel` interface.

ModelSpec("mediapipe", "<pose_landmarker_*.task>", "mediapipe33", conf=0.5): `conf` sets the
detection, presence and tracking thresholds; `device` is ignored (CPU). Runs in VIDEO mode, as in a
browser: after the first detection it tracks the golfer from frame to frame, so `predict` assumes
consecutive frames of one video (as in the session runner). Call `reset()` before a new video and at a
scene cut, or its smoothing carries the last scene's landmarks over for ~1 s (the runner does both).
Keypoint confidence = landmark visibility; box confidence = mean landmark presence.
"""

from __future__ import annotations

from typing import Callable, List, Optional

import cv2
import numpy as np

from src.models.base import Detection, ModelSpec

FRAME_MS = 33   # VIDEO mode needs increasing timestamps; tracking does not use their spacing here


def _landmarker(spec: ModelSpec):
    from mediapipe.tasks.python import BaseOptions, vision

    opts = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=spec.weights),
        running_mode=vision.RunningMode.VIDEO, num_poses=1,
        min_pose_detection_confidence=spec.conf, min_pose_presence_confidence=spec.conf,
        min_tracking_confidence=spec.conf,
    )
    return vision.PoseLandmarker.create_from_options(opts)


class MediaPipePoseModel:
    def __init__(self, spec: ModelSpec, factory: Callable[[ModelSpec], object] = _landmarker):
        self.spec, self.device, self._factory = spec, "cpu", factory
        self._lm = None
        self.reset()

    def reset(self) -> None:
        """Forget the tracked golfer (start of a new video)."""
        self.close()
        self._lm, self._t_ms = self._factory(self.spec), 0

    def predict(self, images: List[np.ndarray]) -> List[Optional[Detection]]:
        import mediapipe as mp

        out = []
        for img in images:
            h, w = img.shape[:2]
            frame = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            res = self._lm.detect_for_video(frame, self._t_ms)
            self._t_ms += FRAME_MS
            out.append(_detection(res.pose_landmarks[0], w, h) if res.pose_landmarks else None)
        return out

    def close(self) -> None:
        if self._lm is not None:
            self._lm.close()
            self._lm = None


def _detection(landmarks, w: int, h: int) -> Detection:
    xy = np.array([[p.x * w, p.y * h] for p in landmarks], np.float32)
    conf = np.array([p.visibility or 0.0 for p in landmarks], np.float32)
    presence = float(np.mean([p.presence or 0.0 for p in landmarks]))
    return Detection(xy=xy, conf=conf, box_conf=presence)
