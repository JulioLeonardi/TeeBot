"""
Canonical swing sequence schema.

Goal:
- One stable on-disk format (JSON) that can store BOTH:
  (1) MediaPipe Pose landmarks (per-frame)
  (2) Club keypoints (per-frame, 3 points)

Everything downstream (features/rules/models/overlay) should read this object.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import math
import copy


Number = Union[int, float]

CLUB_KPT_GRIP = 0
CLUB_KPT_HEEL = 1
CLUB_KPT_HEAD = 2


def _isfinite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


@dataclass
class VideoMeta:
    fps: float
    w: int
    h: int
    src: Optional[str] = None  # original video path (optional, for traceability)


@dataclass
class SwingSeq:
    """
    Canonical per-swing / per-video sequence.

    Time axis:
      - frame_idx: [0..N-1]
      - t: optional timestamps in seconds (len N). If missing, downstream can derive via fps.

    Streams:
      - club_kpts_px: N x 3 x 2 (pixel coords). Use None for missing frames.
      - pose_lms: N x 33 x 4 (MediaPipe normalized coords: x,y,z,visibility). Use None for missing frames.

    Optional:
      - phase: per-frame labels
      - extra: dict for anything else (hip_y, handedness, club type, model versions, etc.)
    """
    meta: VideoMeta
    frame_idx: List[int]

    # time
    t: Optional[List[float]] = None

    # streams
    club_kpts_px: Optional[List[Optional[List[List[Number]]]]] = None
    pose_lms: Optional[List[Optional[List[List[Number]]]]] = None

    # labels
    phase: Optional[List[str]] = None

    # free-form metadata
    extra: Optional[Dict[str, Any]] = None

    def n_frames(self) -> int:
        return len(self.frame_idx)

    def validate(self, *, strict: bool = True) -> None:
        """
        Validate lengths + basic shape sanity.
        strict=True raises ValueError on issues; strict=False best-effort.
        """
        n = self.n_frames()

        def _fail(msg: str):
            if strict:
                raise ValueError(msg)

        if n == 0:
            _fail("SwingSeq has 0 frames.")
            return

        if self.t is not None and len(self.t) != n:
            _fail(f"t length {len(self.t)} != n_frames {n}")

        if self.phase is not None and len(self.phase) != n:
            _fail(f"phase length {len(self.phase)} != n_frames {n}")

        # club_kpts_px: N x 3 x 2
        if self.club_kpts_px is not None:
            if len(self.club_kpts_px) != n:
                _fail(f"club_kpts_px length {len(self.club_kpts_px)} != n_frames {n}")
            else:
                for i, frm in enumerate(self.club_kpts_px):
                    if frm is None:
                        continue
                    if not (isinstance(frm, list) and len(frm) == 3):
                        _fail(f"club_kpts_px[{i}] expected 3 keypoints, got {type(frm)} len={getattr(frm,'__len__',None)}")
                        break
                    for j, pt in enumerate(frm):
                        if not (isinstance(pt, list) and len(pt) == 2):
                            _fail(f"club_kpts_px[{i}][{j}] expected [x,y], got {pt}")
                            break

        # pose_lms: N x 33 x 4
        if self.pose_lms is not None:
            if len(self.pose_lms) != n:
                _fail(f"pose_lms length {len(self.pose_lms)} != n_frames {n}")
            else:
                for i, frm in enumerate(self.pose_lms):
                    if frm is None:
                        continue
                    if not (isinstance(frm, list) and len(frm) == 33):
                        _fail(f"pose_lms[{i}] expected 33 landmarks, got {type(frm)} len={getattr(frm,'__len__',None)}")
                        break
                    for j, lm in enumerate(frm):
                        if not (isinstance(lm, list) and len(lm) == 4):
                            _fail(f"pose_lms[{i}][{j}] expected [x,y,z,vis], got {lm}")
                            break

        # meta sanity
        if not _isfinite(self.meta.fps) or self.meta.fps <= 0:
            _fail(f"Invalid fps: {self.meta.fps}")
        if not isinstance(self.meta.w, int) or self.meta.w <= 0:
            _fail(f"Invalid w: {self.meta.w}")
        if not isinstance(self.meta.h, int) or self.meta.h <= 0:
            _fail(f"Invalid h: {self.meta.h}")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        # dataclasses nested become dict already via asdict
        return d

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "SwingSeq":
        meta = d.get("meta") or {}
        obj = SwingSeq(
            meta=VideoMeta(
                fps=float(meta.get("fps", 0)),
                w=int(meta.get("w", 0)),
                h=int(meta.get("h", 0)),
                src=meta.get("src"),
            ),
            frame_idx=list(d.get("frame_idx") or []),
            t=d.get("t"),
            club_kpts_px=d.get("club_kpts_px"),
            pose_lms=d.get("pose_lms"),
            phase=d.get("phase"),
            extra=d.get("extra"),
        )
        return obj


def write_swingseq_json(seq: SwingSeq, path: Union[str, Path], *, indent: int = 2) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    seq.validate(strict=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(seq.to_dict(), f, ensure_ascii=False, indent=indent)
    return path


def read_swingseq_json(path: Union[str, Path], *, strict: bool = True) -> SwingSeq:
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    seq = SwingSeq.from_dict(d)
    seq.validate(strict=strict)
    return seq


# Convenience helpers: MediaPipe -> pixels (for overlays/features that want px)
def pose_landmarks_to_px(pose_frame_33x4: List[List[Number]], w: int, h: int) -> List[List[float]]:
    """
    Convert a single frame of MediaPipe normalized landmarks to pixel coords.
    Input: 33 x [x,y,z,vis] where x,y are normalized in [0,1] (typically).
    Output: 33 x [x_px, y_px] floats
    """
    out: List[List[float]] = []
    for lm in pose_frame_33x4:
        x, y = float(lm[0]), float(lm[1])
        out.append([x * float(w), y * float(h)])
    return out


def slice_swingseq(seq: "SwingSeq", start: int, end: int) -> "SwingSeq":
    """
    Return a NEW SwingSeq corresponding to frames [start, end] inclusive.
    Time is re-zeroed so t[0] = 0.0 (when t exists).
    """
    seq.validate(strict=True)

    n = seq.n_frames()
    start = max(0, int(start))
    end = min(n - 1, int(end))
    if start > end:
        raise ValueError(f"slice_swingseq invalid bounds: start={start}, end={end}, n={n}")

    sl = slice(start, end + 1)

    # Slice first, then copy only the window (copying the whole session per swing is O(swings x N)).
    def _win(x):
        return None if x is None else copy.deepcopy(x[sl])

    extra = {k: v for k, v in (seq.extra or {}).items() if k != "club_conf"}
    extra = copy.deepcopy(extra)
    club_conf = (seq.extra or {}).get("club_conf")
    if club_conf is not None:
        extra["club_conf"] = {k: _win(v) for k, v in club_conf.items()}
    extra["slice"] = {"start": int(start), "end": int(end)}

    t = None
    if seq.t is not None:
        t = list(seq.t[sl])
        if t and t[0] is not None:
            t0 = float(t[0])
            t = [None if x is None else float(x) - t0 for x in t]

    out = SwingSeq(
        meta=copy.deepcopy(seq.meta),
        frame_idx=list(range(end - start + 1)),
        t=t,
        club_kpts_px=_win(seq.club_kpts_px),
        pose_lms=_win(seq.pose_lms),
        phase=_win(seq.phase),
        extra=extra,
    )

    out.validate(strict=True)
    return out


def swing_duration_s(seq: "SwingSeq") -> float:
    n = seq.n_frames()
    if n <= 1:
        return 0.0
    if seq.t is not None and len(seq.t) == n and seq.t[0] is not None and seq.t[-1] is not None:
        return float(seq.t[-1]) - float(seq.t[0])
    fps = float(seq.meta.fps or 0.0)
    return float(n - 1) / fps if fps > 0 else float(n - 1)
