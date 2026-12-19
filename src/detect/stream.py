"""
Per-video output of a detector run, aligned to decoded frames.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional

from src.video.source import VideoInfo


@dataclass
class DetectorStream:
    info: VideoInfo
    t_ms: List[float]                          # one entry per decoded frame
    points: List[Optional[Any]]                # per-frame detector output (None = no detection)
    box_conf: Optional[List[Optional[float]]] = None
    kpt_conf: Optional[List[Optional[List[float]]]] = None
