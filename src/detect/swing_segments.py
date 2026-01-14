from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from io.schema import SwingSeq


@dataclass
class SegmentConfig:
    """
    Post-capture swing segmentation (runs AFTER full extraction).

    It finds "active motion" windows using clubhead speed. This is intentionally simple and fast,
    and is good enough to:
      - strip dead time
      - split compilations into multiple swings
      - enable duration-aware normalization later
    """
    # Thresholding
    speed_quantile: float = 0.72        # robust threshold based on speed distribution
    speed_floor_px_s: float = 60.0      # never go below this threshold in px/s

    # Window shaping
    pad_frames: int = 8                 # expand each detected run a bit
    merge_gap_frames: int = 15          # merge windows that are close in time

    # Validity constraints
    min_swing_frames: int = 25          # discard windows shorter than this
    min_club_visible_frac: float = 0.25 # require enough club detections

    # Optional guardrails (useful once you start filtering slow-mo or weird clips)
    min_duration_s: float = 0.0         # set later (e.g., 0.6)
    max_duration_s: float = 1e9         # set later (e.g., 2.5)


def _clubhead_xy(seq: SwingSeq) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    vis = np.zeros(n, dtype=bool)

    if not seq.club_kpts_px:
        return xs, ys, vis

    for i in range(n):
        frm = seq.club_kpts_px[i]
        if frm is None:
            continue
        try:
            head = frm[0]
            x, y = float(head[0]), float(head[1])
            if np.isfinite(x) and np.isfinite(y):
                xs[i], ys[i] = x, y
                vis[i] = True
        except Exception:
            continue

    return xs, ys, vis


def _speed_px_s(xs: np.ndarray, ys: np.ndarray, fps: float) -> np.ndarray:
    n = xs.size
    if n == 0:
        return np.zeros(0, dtype=float)

    x = xs.copy()
    y = ys.copy()

    # simple forward/back fill so NaNs don't destroy derivatives
    for i in range(1, n):
        if not np.isfinite(x[i]) and np.isfinite(x[i - 1]):
            x[i] = x[i - 1]
        if not np.isfinite(y[i]) and np.isfinite(y[i - 1]):
            y[i] = y[i - 1]
    for i in range(n - 2, -1, -1):
        if not np.isfinite(x[i]) and np.isfinite(x[i + 1]):
            x[i] = x[i + 1]
        if not np.isfinite(y[i]) and np.isfinite(y[i + 1]):
            y[i] = y[i + 1]

    dx = np.diff(x, prepend=x[0])
    dy = np.diff(y, prepend=y[0])
    sp = np.hypot(dx, dy) * float(fps if fps > 0 else 1.0)
    sp[~np.isfinite(sp)] = 0.0
    return sp


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    n = mask.size
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        s = i
        while i + 1 < n and mask[i + 1]:
            i += 1
        e = i
        out.append((s, e))
        i += 1
    return out


def _merge(wins: List[Tuple[int, int]], gap: int) -> List[Tuple[int, int]]:
    if not wins:
        return []
    wins = sorted(wins)
    out = [wins[0]]
    for s, e in wins[1:]:
        ps, pe = out[-1]
        if s <= pe + gap:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def find_swing_windows(seq: SwingSeq, cfg: Optional[SegmentConfig] = None) -> Tuple[List[Tuple[int, int]], Dict]:
    """
    Returns:
      windows: list of (start,end) inclusive frame bounds
      meta: segmentation metadata for logging
    """
    cfg = cfg or SegmentConfig()
    seq.validate(strict=True)

    n = seq.n_frames()
    if n == 0:
        return [], {"reason": "empty"}

    xs, ys, vis = _clubhead_xy(seq)
    vis_frac = float(np.mean(vis)) if n else 0.0
    if vis_frac < cfg.min_club_visible_frac:
        return [], {"reason": "insufficient_club_detections", "club_visible_frac": vis_frac}

    fps = float(seq.meta.fps or 0.0) or 30.0
    sp = _speed_px_s(xs, ys, fps)

    q = float(np.quantile(sp, cfg.speed_quantile)) if sp.size else 0.0
    thr = max(q, cfg.speed_floor_px_s)

    active = sp >= thr
    wins = _merge(_runs(active), cfg.merge_gap_frames)

    padded: List[Tuple[int, int]] = []
    for s, e in wins:
        s2 = max(0, s - cfg.pad_frames)
        e2 = min(n - 1, e + cfg.pad_frames)
        if (e2 - s2 + 1) >= cfg.min_swing_frames:
            # duration filter (optional)
            dur = float(e2 - s2) / float(fps)
            if dur < cfg.min_duration_s or dur > cfg.max_duration_s:
                continue
            padded.append((s2, e2))

    meta = {
        "club_visible_frac": vis_frac,
        "threshold_px_s": float(thr),
        "speed_quantile": cfg.speed_quantile,
        "speed_floor_px_s": cfg.speed_floor_px_s,
        "windows": [{"start": int(s), "end": int(e)} for s, e in padded],
    }
    return padded, meta
