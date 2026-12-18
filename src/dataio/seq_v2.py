"""
Sequence schema v2: columnar numpy arrays, persisted as compressed .npz.

Differences from v1 (`src.dataio.schema.SwingSeq`):
- Keypoints are stored in the canonical order of `src.dataio.keypoints`, in pixels,
  whichever model produced them.
- Raw measurements (`xy`, `conf`) are never overwritten. Smoothed or interpolated
  output goes in `xy_filt`, with a per-point `state` saying what each value is.
- Timestamps are real decoder times in ms (`t_ms`), and `frame_idx` keeps the
  source video frame index (slices are not re-zeroed).
- Club box confidence is kept.

`from_v1` / `to_v1` convert to and from the v1 SwingSeq so existing features,
segmentation and models keep working during migration.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, Optional, Union

import numpy as np

from src.dataio.keypoints import (
    BODY_SCHEMAS, CLUB_SCHEMAS, N_BODY, N_CLUB, BodyKpt, ClubKpt, to_canonical,
)

FORMAT = "teebot.seq_v2"
VERSION = 1


class PointState(IntEnum):
    MISSING = 0       # no measurement and no estimate
    MEASURED = 1      # value backed by a detection in this frame
    SMOOTHED = 2      # filtered value backed by a detection in this frame
    INTERPOLATED = 3  # estimate with no detection in this frame
    REJECTED = 4      # detection existed but was rejected (gating/plausibility)


@dataclass
class PointTrack:
    """Per-frame keypoints for one entity (body or club), canonical order."""
    xy: np.ndarray                         # float32 [N, K, 2] px, NaN = missing (raw)
    conf: np.ndarray                       # float32 [N, K], NaN = unknown
    state: np.ndarray                      # uint8   [N, K] PointState
    xy_filt: Optional[np.ndarray] = None   # float32 [N, K, 2] px, filtered output

    @staticmethod
    def empty(n: int, k: int) -> "PointTrack":
        return PointTrack(
            xy=np.full((n, k, 2), np.nan, np.float32),
            conf=np.full((n, k), np.nan, np.float32),
            state=np.zeros((n, k), np.uint8),
        )

    def best_xy(self) -> np.ndarray:
        """Filtered positions when available, otherwise raw measurements."""
        return self.xy if self.xy_filt is None else self.xy_filt

    def _slice(self, sl: slice) -> "PointTrack":
        return PointTrack(
            xy=self.xy[sl].copy(),
            conf=self.conf[sl].copy(),
            state=self.state[sl].copy(),
            xy_filt=None if self.xy_filt is None else self.xy_filt[sl].copy(),
        )


@dataclass
class SeqMeta:
    fps: float
    w: int
    h: int
    src: Optional[str] = None
    handedness: str = "right"
    body_source: Optional[str] = None  # native schema the body came from, e.g. "coco17"
    club_source: Optional[str] = None  # native schema the club came from, e.g. "roboflow_v9"


@dataclass
class SwingSeqV2:
    meta: SeqMeta
    frame_idx: np.ndarray                 # int64 [N] source video frame index
    t_ms: np.ndarray                      # float64 [N] decoder timestamps
    body: Optional[PointTrack] = None     # K = N_BODY
    club: Optional[PointTrack] = None     # K = N_CLUB
    club_box_conf: Optional[np.ndarray] = None  # float32 [N], NaN = no detection
    extra: Dict[str, Any] = field(default_factory=dict)  # JSON-serializable

    def n_frames(self) -> int:
        return int(self.frame_idx.shape[0])

    def validate(self) -> None:
        n = self.n_frames()
        if self.t_ms.shape != (n,):
            raise ValueError(f"t_ms shape {self.t_ms.shape} != ({n},)")
        if n > 1 and not np.all(np.diff(self.t_ms) > 0):
            raise ValueError("t_ms must be strictly increasing")
        for name, track, k in (("body", self.body, N_BODY), ("club", self.club, N_CLUB)):
            if track is None:
                continue
            if track.xy.shape != (n, k, 2):
                raise ValueError(f"{name}.xy shape {track.xy.shape} != {(n, k, 2)}")
            if track.conf.shape != (n, k) or track.state.shape != (n, k):
                raise ValueError(f"{name}.conf/state shape mismatch for N={n}, K={k}")
            if track.xy_filt is not None and track.xy_filt.shape != (n, k, 2):
                raise ValueError(f"{name}.xy_filt shape {track.xy_filt.shape} != {(n, k, 2)}")
        if self.club_box_conf is not None and self.club_box_conf.shape != (n,):
            raise ValueError(f"club_box_conf shape {self.club_box_conf.shape} != ({n},)")
        if not (math.isfinite(self.meta.fps) and self.meta.fps > 0 and self.meta.w > 0 and self.meta.h > 0):
            raise ValueError(f"Invalid meta: {self.meta}")

    def slice(self, start: int, end: int) -> "SwingSeqV2":
        """Frames [start, end] inclusive, as positions in this sequence. Copies only the window."""
        n = self.n_frames()
        start, end = max(0, int(start)), min(n - 1, int(end))
        if start > end:
            raise ValueError(f"invalid slice bounds start={start}, end={end}, n={n}")
        sl = slice(start, end + 1)
        return SwingSeqV2(
            meta=replace(self.meta),
            frame_idx=self.frame_idx[sl].copy(),
            t_ms=self.t_ms[sl].copy(),
            body=None if self.body is None else self.body._slice(sl),
            club=None if self.club is None else self.club._slice(sl),
            club_box_conf=None if self.club_box_conf is None else self.club_box_conf[sl].copy(),
            extra=json.loads(json.dumps(self.extra)),
        )


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_npz(seq: SwingSeqV2, path: Union[str, Path]) -> Path:
    seq.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {"frame_idx": seq.frame_idx, "t_ms": seq.t_ms}
    for name, track in (("body", seq.body), ("club", seq.club)):
        if track is None:
            continue
        arrays[f"{name}_xy"] = track.xy
        arrays[f"{name}_conf"] = track.conf
        arrays[f"{name}_state"] = track.state
        if track.xy_filt is not None:
            arrays[f"{name}_xy_filt"] = track.xy_filt
    if seq.club_box_conf is not None:
        arrays["club_box_conf"] = seq.club_box_conf
    manifest = {
        "format": FORMAT,
        "version": VERSION,
        "meta": seq.meta.__dict__,
        "body_keypoints": [k.name for k in BodyKpt],
        "club_keypoints": [k.name for k in ClubKpt],
        "extra": seq.extra,
    }
    arrays["manifest"] = np.array(json.dumps(manifest))
    with open(path, "wb") as f:  # avoid np.savez appending ".npz" to other suffixes
        np.savez_compressed(f, **arrays)
    return path


def load_npz(path: Union[str, Path]) -> SwingSeqV2:
    with np.load(Path(path), allow_pickle=False) as z:
        manifest = json.loads(str(z["manifest"]))
        if manifest.get("format") != FORMAT:
            raise ValueError(f"{path}: not a {FORMAT} file")
        if manifest.get("version") != VERSION:
            raise ValueError(f"{path}: unsupported version {manifest.get('version')}")
        if manifest["body_keypoints"] != [k.name for k in BodyKpt] or manifest["club_keypoints"] != [k.name for k in ClubKpt]:
            raise ValueError(f"{path}: keypoint definitions differ from this code version")

        def track(name: str) -> Optional[PointTrack]:
            if f"{name}_xy" not in z:
                return None
            return PointTrack(
                xy=z[f"{name}_xy"], conf=z[f"{name}_conf"], state=z[f"{name}_state"],
                xy_filt=z[f"{name}_xy_filt"] if f"{name}_xy_filt" in z else None,
            )

        seq = SwingSeqV2(
            meta=SeqMeta(**manifest["meta"]),
            frame_idx=z["frame_idx"], t_ms=z["t_ms"],
            body=track("body"), club=track("club"),
            club_box_conf=z["club_box_conf"] if "club_box_conf" in z else None,
            extra=manifest.get("extra") or {},
        )
    seq.validate()
    return seq


# ---------------------------------------------------------------------------
# v1 <-> v2 adapters
# ---------------------------------------------------------------------------

V1_CLUB_SCHEMA = "roboflow_v9"  # v1 club_kpts_px is always [grip, heel, toe]
_V1_POSE_SLOTS = 33


def from_v1(seq) -> SwingSeqV2:
    """
    Convert a v1 `SwingSeq`. Honest about what v1 lost:
    - If v1 was post-processed, its club points are already smoothed, so they go
      into `club.xy_filt` with state SMOOTHED and raw `club.xy` stays NaN.
    - The v1 YOLO pose path copied ankles into the MediaPipe foot slots, so for
      `extra["pose_backend"] == "yolo"` heel/toe are left MISSING, not measured.
    """
    seq.validate(strict=True)
    n, w, h, fps = seq.n_frames(), int(seq.meta.w), int(seq.meta.h), float(seq.meta.fps)
    extra = dict(seq.extra or {})
    pose_backend = str(extra.get("pose_backend", "mediapipe")).lower()

    if seq.t is not None and all(t is not None for t in seq.t):
        t_ms = np.asarray(seq.t, dtype=np.float64) * 1000.0
    else:
        t_ms = np.arange(n, dtype=np.float64) * (1000.0 / fps)

    start = int((extra.get("slice") or {}).get("start", 0))
    out = SwingSeqV2(
        meta=SeqMeta(fps=fps, w=w, h=h, src=seq.meta.src),
        frame_idx=np.arange(start, start + n, dtype=np.int64),
        t_ms=t_ms,
    )

    if seq.pose_lms is not None:
        raw = np.full((n, _V1_POSE_SLOTS, 4), np.nan, np.float32)
        for i, frm in enumerate(seq.pose_lms):
            if frm is not None:
                raw[i] = np.asarray(frm, dtype=np.float32)
        native_xy = raw[..., :2] * np.array([w, h], np.float32)
        xy, conf = to_canonical(native_xy, raw[..., 3], BODY_SCHEMAS["mediapipe33"], N_BODY)
        if pose_backend == "yolo":
            for k in (BodyKpt.L_HEEL, BodyKpt.R_HEEL, BodyKpt.L_TOE, BodyKpt.R_TOE):
                xy[:, k] = np.nan
                conf[:, k] = 0.0
        body = PointTrack(xy=xy, conf=conf, state=_state_from(xy, PointState.MEASURED))
        out.body = body
        out.meta.body_source = "coco17" if pose_backend == "yolo" else "mediapipe33"

    if seq.club_kpts_px is not None:
        native = np.full((n, 3, 2), np.nan, np.float32)
        for i, frm in enumerate(seq.club_kpts_px):
            if frm is not None:
                native[i] = np.asarray(frm, dtype=np.float32)
        conf_native = np.full((n, 3), np.nan, np.float32)
        box_conf = np.full(n, np.nan, np.float32)
        cc = extra.pop("club_conf", None)
        if cc:
            for i, (b, k) in enumerate(zip(cc.get("box") or [], cc.get("kpt") or [])):
                if b is not None:
                    box_conf[i] = b
                if k is not None:
                    conf_native[i] = np.asarray(k, dtype=np.float32)
        xy, conf = to_canonical(native, conf_native, CLUB_SCHEMAS[V1_CLUB_SCHEMA], N_CLUB)
        conf[np.isnan(xy[..., 0])] = np.nan  # unmapped / missing -> unknown
        smoothed = bool((extra.get("postprocess") or {}).get("club_bayes_enabled"))
        if smoothed:
            club = PointTrack(xy=np.full_like(xy, np.nan), conf=conf, state=_state_from(xy, PointState.SMOOTHED), xy_filt=xy)
        else:
            club = PointTrack(xy=xy, conf=conf, state=_state_from(xy, PointState.MEASURED))
        out.club = club
        out.club_box_conf = box_conf
        out.meta.club_source = V1_CLUB_SCHEMA

    out.extra = json.loads(json.dumps(extra, default=str))
    out.validate()
    return out


def to_v1(seq2: SwingSeqV2):
    """
    Convert to a v1 `SwingSeq` for the existing features / segmentation / scoring code.
    Club uses `best_xy()` (filtered if present). Canonical points v1 cannot
    represent (club GRIP_BOTTOM / HOSEL) are dropped.
    """
    from src.dataio.schema import SwingSeq, VideoMeta

    seq2.validate()
    n, w, h = seq2.n_frames(), seq2.meta.w, seq2.meta.h
    extra = json.loads(json.dumps(seq2.extra))

    pose_lms = None
    if seq2.body is not None:
        canon_to_mp = {int(dst): src for src, dst in BODY_SCHEMAS["mediapipe33"].items()}
        xy, conf = seq2.body.best_xy(), seq2.body.conf
        pose_lms = []
        for i in range(n):
            frame = [[float("nan"), float("nan"), 0.0, 0.0] for _ in range(_V1_POSE_SLOTS)]
            for c, slot in canon_to_mp.items():
                x, y = float(xy[i, c, 0]), float(xy[i, c, 1])
                if math.isfinite(x) and math.isfinite(y):
                    cf = float(conf[i, c])
                    frame[slot] = [x / w, y / h, 0.0, cf if math.isfinite(cf) else 0.0]
            pose_lms.append(frame if any(math.isfinite(lm[0]) for lm in frame) else None)

    club_kpts = None
    if seq2.club is not None:
        canon_order = [CLUB_SCHEMAS[V1_CLUB_SCHEMA][j] for j in range(3)]
        xy = seq2.club.best_xy()
        club_kpts = []
        for i in range(n):
            pts = [[float(xy[i, int(c), 0]), float(xy[i, int(c), 1])] for c in canon_order]
            club_kpts.append(pts if any(math.isfinite(p[0]) for p in pts) else None)
        if seq2.club_box_conf is not None:
            kc = seq2.club.conf[:, [int(c) for c in canon_order]]
            extra["club_conf"] = {
                "box": [None if not math.isfinite(b) else float(b) for b in seq2.club_box_conf],
                "kpt": [None if not np.isfinite(r).any() else [float(v) for v in r] for r in kc],
            }

    return SwingSeq(
        meta=VideoMeta(fps=float(seq2.meta.fps), w=int(w), h=int(h), src=seq2.meta.src),
        frame_idx=list(range(n)),
        t=[float(t) / 1000.0 for t in (seq2.t_ms - seq2.t_ms[0])] if n else [],
        club_kpts_px=club_kpts,
        pose_lms=pose_lms,
        phase=None,
        extra=extra,
    )


def _state_from(xy: np.ndarray, present: PointState) -> np.ndarray:
    finite = np.isfinite(xy).all(axis=-1)
    return np.where(finite, np.uint8(present), np.uint8(PointState.MISSING)).astype(np.uint8)
