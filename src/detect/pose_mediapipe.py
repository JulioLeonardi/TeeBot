"""
MediaPipe Pose extraction.

Outputs per-frame landmarks in the canonical format:
- 33 landmarks each as [x, y, z, visibility] in normalized coordinates (MediaPipe output)

NOTE:
- We keep normalized coords in the SwingSeq (portable across resolutions).
- Convert to pixels only for overlays or features that explicitly want px.
"""

from __future__ import annotations

from typing import List, Optional, Tuple
import cv2

try:
    import mediapipe as mp
except Exception:
    mp = None


def extract_pose_landmarks_from_video(
    video_path: str,
    *,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
) -> Tuple[float, int, int, List[Optional[List[List[float]]]]]:
    """
    Returns (fps, w, h, pose_lms)
    where pose_lms is length N frames, each entry is either:
      - None (no pose detected)
      - 33 x [x,y,z,vis]
    """
    if mp is None:
        raise RuntimeError("mediapipe is not installed or failed to import.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    pose = mp.solutions.pose.Pose(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    )

    out: List[Optional[List[List[float]]]] = []

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose.process(rgb)

        if not res.pose_landmarks:
            out.append(None)
            continue

        lm = res.pose_landmarks.landmark
        frame33: List[List[float]] = []
        # MediaPipe Pose has 33 landmarks
        for i in range(33):
            p = lm[i]
            frame33.append([float(p.x), float(p.y), float(p.z), float(getattr(p, "visibility", 0.0))])

        out.append(frame33)

    cap.release()
    pose.close()
    return fps, w, h, out
