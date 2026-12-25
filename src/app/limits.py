"""
Public-demo controls for the web app (HANDOFF §9.5), kept free of Modal so they can be tested.

- Daily caps per client IP and for the whole app (the global cap bounds GPU spend).
- Upload checks: clip length, frame count and resolution, read from the video itself.
- Retention: which stored results, job records and counters are old enough to delete.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, MutableMapping, Optional, Tuple


@dataclass(frozen=True)
class Limits:
    per_ip_daily: int = 5
    # ~1 cent per swing on a T4 (HANDOFF §9.2): 60 a day stays near Modal's $30/month Starter credit.
    global_daily: int = 60
    max_bytes: int = 50 * 1024 * 1024    # stay under Modal's ~60 MB request limit
    max_seconds: float = 30.0
    max_frames: int = 1800               # 30 s at 60 fps
    max_side_px: int = 3840              # 4K phone video is fine; larger is not
    retention_hours: float = 24.0


class InputError(Exception):
    """A problem with the upload itself; the message is safe to show to the user."""


def take_quota(counts: MutableMapping[str, int], ip: str, day: str, limits: Limits) -> Optional[str]:
    """Count one analysis for `ip` on `day`, or return why it is refused (nothing is counted then)."""
    g_key, ip_key = f"global:{day}", f"ip:{ip}:{day}"
    if counts.get(g_key, 0) >= limits.global_daily:
        return "The demo has reached today's analysis limit. Please try again tomorrow."
    if counts.get(ip_key, 0) >= limits.per_ip_daily:
        return f"Daily limit of {limits.per_ip_daily} analyses reached. Try again tomorrow."
    counts[g_key] = counts.get(g_key, 0) + 1
    counts[ip_key] = counts.get(ip_key, 0) + 1
    return None


def stale_count_keys(keys: Iterable[str], day: str) -> List[str]:
    """Counter keys from earlier days (and any not in the current format)."""
    return [k for k in keys if not str(k).endswith(f":{day}")]


def check_video(path: str, limits: Limits) -> Tuple[float, int]:
    """Raise InputError unless the file is a readable video within the limits. Returns (seconds, frames)."""
    import cv2                            # here, so the web container (no OpenCV) can import this module

    cap = cv2.VideoCapture(path)
    try:
        ok, _ = cap.read()
        if not cap.isOpened() or not ok:
            raise InputError("This file couldn't be read as a video. Try an MP4 or MOV recorded on a phone.")
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()
    seconds = frames / fps if fps > 0 else 0.0
    if fps <= 0 or frames <= 0:
        raise InputError("This video's length couldn't be read. Try re-saving it as an MP4.")
    if seconds > limits.max_seconds or frames > limits.max_frames:
        raise InputError(f"Please trim the video to {limits.max_seconds:.0f} seconds or less around the swing "
                         f"(this one is {seconds:.0f} s).")
    if max(w, h) > limits.max_side_px:
        raise InputError(f"Video resolution is too high ({w}x{h}). Please use 4K or lower.")
    return seconds, frames


def expired(created_s: Optional[float], now_s: float, limits: Limits) -> bool:
    """True when a record made at `created_s` (unix seconds; None = unknown age) should be deleted."""
    return created_s is None or now_s - created_s > limits.retention_hours * 3600
