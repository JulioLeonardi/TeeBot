from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from src.dataio.schema import SwingSeq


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

    min_duration_s: float = 0.6
    max_duration_s: float = 2.5

    min_peak_speed_px_s: float = 700.0
    require_address_takeaway: bool = True
    address_min_run: int = 6              # frames of Address near the start
    takeaway_max_delay: int = 25          # must leave Address within this many frames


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
            head = frm[0]  # keypoint 0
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


def _passes_address_takeaway(seq: "SwingSeq", s2: int, e2: int, cfg: "SegmentConfig") -> bool:
    """
    Returns True iff this candidate window starts with a stable Address run and
    then leaves Address shortly after (i.e., a real takeaway).
    """
    # If phases are not present, we can't apply this gate
    if not getattr(seq, "phase", None):
        return True  # or False, depending on your preference; True keeps behavior unchanged

    early_end = min(e2, s2 + cfg.takeaway_max_delay)
    early_phases = seq.phase[s2:early_end + 1]
    if not early_phases:
        return False

    # require Address at the start (run-length)
    addr_run = 0
    for p in early_phases:
        if p == "Address":
            addr_run += 1
        else:
            break

    if addr_run < cfg.address_min_run:
        return False

    # require leaving Address soon after
    left_address = any(p != "Address" for p in early_phases[addr_run:])
    return left_address


def find_swing_windows(
    seq: "SwingSeq",
    cfg: Optional["SegmentConfig"] = None
) -> Tuple[List[Tuple[int, int]], Dict]:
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

        if (e2 - s2 + 1) < cfg.min_swing_frames:
            continue

        dur = float(e2 - s2) / float(fps)
        if dur < cfg.min_duration_s or dur > cfg.max_duration_s:
            continue

        if cfg.require_address_takeaway and getattr(seq, "phase", None):
            if not _passes_address_takeaway(seq, s2, e2, cfg):
                continue

        peak = float(np.max(sp[s2:e2 + 1])) if sp.size else 0.0
        if peak < cfg.min_peak_speed_px_s:
            continue

        print("[SEG DBG] window", s2, e2, "dur_s", dur, "peak_px_s", peak)
        padded.append((s2, e2))

    meta = {
        "club_visible_frac": vis_frac,
        "threshold_px_s": float(thr),
        "speed_quantile": cfg.speed_quantile,
        "speed_floor_px_s": cfg.speed_floor_px_s,
        "windows": [{"start": int(s), "end": int(e)} for s, e in padded],
    }
    return padded, meta


def window_motion_score(club_kpts_px, s, e, kp_idx=0):
    """
    club_kpts_px: list[None | [[x,y],[x,y],[x,y]]]
    Use one keypoint (kp_idx) as a proxy (or average all 3 if you want).
    Returns median per-frame speed in pixels/frame.
    """
    pts = []
    for f in range(s, e):
        k = club_kpts_px[f]
        if k is None:
            continue
        pts.append(k[kp_idx] if len(k) > kp_idx else k[-1])# [x,y]
    if len(pts) < 5:
        return 0.0
    pts = np.array(pts, dtype=np.float32)
    d = np.linalg.norm(pts[1:] - pts[:-1], axis=1)  # px/frame
    return float(np.median(d))

def drop_tail_pose_windows(wins, club_kpts_px, gap_frames=2, speed_thr=6.0):
    """
    speed_thr in px/frame: tune per resolution.
    Start with 6–10 for 1080x1920 portrait.
    """
    # normalize dicts -> tuples
    norm = []
    for w in wins:
        if isinstance(w, dict):
            norm.append((int(w["start"]), int(w["end"])))
        else:
            norm.append((int(w[0]), int(w[1])))

    norm.sort(key=lambda x: x[0])
    if not norm:
        return norm

    kept = [norm[0]]
    for s, e in norm[1:]:
        ps, pe = kept[-1]
        gap = s - pe
        score = window_motion_score(club_kpts_px, s, e)
        # If it starts right after and motion is low, it's likely just pose/recoil
        if gap <= gap_frames and score < speed_thr:
            continue
        kept.append((s, e))
    return kept