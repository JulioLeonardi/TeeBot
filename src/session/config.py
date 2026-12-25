"""
Session settings. Defaults live in the dataclasses; a YAML file can override any
subset, e.g.

    pose:  {kind: mediapipe, weights: data/models/mediapipe/pose_landmarker_full.task, schema: mediapipe33}
    club:  {weights: data/models/YOLO/best.pt, conf: 0.25}
    chunk_frames: 1800
    tracker: {max_gap_ms: 80}
    segmentation: {min_gap_s: 3.0}

Unknown keys are an error, so typos do not silently fall back to defaults.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

from src.analysis.metrics import MetricsConfig
from src.events.swing_events import EventConfig
from src.models.base import ModelSpec
from src.tracking.tracker import TrackerConfig


@dataclass
class SegmentationConfig:
    ref_quantile: float = 0.995   # session reference = this quantile of downward hand speed
    peak_frac: float = 0.4        # a swing peak must reach this fraction of the reference...
    min_peak_bh_s: float = 0.5    # ...and at least this absolute speed (body heights / s)
    min_gap_s: float = 2.0        # two swings are at least this far apart
    # Windows reach back/forward to the midpoint between neighbouring swings (or a cut),
    # capped at these durations. Generous because slow-motion footage stretches a swing.
    pre_s: float = 10.0
    post_s: float = 8.0
    min_backswing_s: float = 0.25 # accepted swings need a real backswing (video time)
    hand_speed_half_span_s: float = 0.1  # downward hand speed is measured over +-this span


@dataclass
class SessionConfig:
    pose: Optional[ModelSpec] = None
    club: Optional[ModelSpec] = None
    batch_size: int = 16
    chunk_frames: int = 900                  # frames per on-disk chunk (resume granularity)
    dedupe: bool = True                      # reuse results for repeated (identical) frames
    # A frame is a repeat when NO pixel of a 320x180 grey thumbnail changed by more than this.
    # (A mean-difference test is wrong: a moving golfer is a small part of the image.)
    dedupe_max_diff: int = 8
    # A scene cut resets the models' frame-to-frame state (MediaPipe's tracking and smoothing would
    # otherwise carry the last swing's landmarks into the next one for ~1 s). A frame is a cut when the
    # MEAN grey-thumbnail change exceeds this: cuts measured 8.8-24.3, swing motion at most 2.5. 0 = off.
    cut_reset_mean_diff: float = 5.0
    handedness: str = "right"
    release_models: bool = False             # free models (and GPU cache) after the session
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    events: EventConfig = field(default_factory=EventConfig)
    metrics: MetricsConfig = field(default_factory=MetricsConfig)
    segmentation: SegmentationConfig = field(default_factory=SegmentationConfig)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SessionConfig":
        cfg = SessionConfig()
        for key, val in (d or {}).items():
            if key in ("pose", "club"):
                setattr(cfg, key, None if val is None else ModelSpec(**{"kind": "yolo", "schema": _default_schema(key), **val}))
            elif key in ("tracker", "events", "metrics", "segmentation"):
                setattr(cfg, key, _override(getattr(cfg, key), val))
            elif key in {f.name for f in dataclasses.fields(cfg)}:
                setattr(cfg, key, val)
            else:
                raise ValueError(f"Unknown session config key: {key!r}")
        return cfg

    @staticmethod
    def from_yaml(path: Union[str, Path]) -> "SessionConfig":
        return SessionConfig.from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})

    def inference_key(self) -> str:
        """Hash of everything that changes Stage A output (models, dedupe, cut resets), for resume safety."""
        payload = {
            "pose": None if self.pose is None else {**dataclasses.asdict(self.pose), "weights_sha": weights_digest(self.pose.weights)},
            "club": None if self.club is None else {**dataclasses.asdict(self.club), "weights_sha": weights_digest(self.club.weights)},
            "dedupe": self.dedupe, "dedupe_max_diff": self.dedupe_max_diff,
            "cut_reset_mean_diff": self.cut_reset_mean_diff,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)


def _default_schema(key: str) -> str:
    return "coco17" if key == "pose" else "roboflow_v9"


def _override(obj, values: Dict[str, Any]):
    names = {f.name for f in dataclasses.fields(obj)}
    bad = set(values) - names
    if bad:
        raise ValueError(f"Unknown {type(obj).__name__} keys: {sorted(bad)}")
    return dataclasses.replace(obj, **values)


def weights_digest(weights: str) -> str:
    """file_digest of each file in a weights string ('a.pt', or 'det.pt|heatmap.pt' for club_two_stage)."""
    return "|".join(file_digest(w) for w in weights.split("|"))


def file_digest(path: Union[str, Path], *, edge_bytes: int = 1 << 20) -> str:
    """Cheap content key: size + mtime + sha256 of the first and last MiB. 'missing' if absent."""
    p = Path(path)
    if not p.is_file():
        return "missing"
    st = p.stat()
    h = hashlib.sha256(f"{st.st_size}:{st.st_mtime_ns}".encode())
    with open(p, "rb") as f:
        h.update(f.read(edge_bytes))
        if st.st_size > edge_bytes:
            f.seek(max(edge_bytes, st.st_size - edge_bytes))
            h.update(f.read(edge_bytes))
    return h.hexdigest()[:16]
