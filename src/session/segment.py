"""
Split a tracked session into single-swing windows.

A swing has one dominant downswing: a peak of *downward* hand speed. Peaks are
taken relative to the session's own fast motion (a quantile of downward hand
speed), so slow-motion playback and camera distance do not change the threshold.
Windows never cross a scene cut. Each window is then confirmed (or rejected,
with a reason) by the event detector in the runner.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from src.dataio.keypoints import BodyKpt
from src.dataio.seq_v2 import SwingSeqV2
from src.events.swing_events import span_velocity
from src.session.config import SegmentationConfig
from src.tracking.tracker import body_height_px


def downward_hand_speed(seq: SwingSeqV2, half_span_s: float) -> np.ndarray:
    """Per-frame downward hand speed (body heights / s); 0 when moving up; NaN when unknown. Never crosses a cut."""
    n = seq.n_frames()
    out = np.full(n, np.nan)
    if seq.body is None:
        return out
    xy = seq.body.best_xy().astype(np.float64)
    hands = np.nanmean(xy[:, [BodyKpt.L_WRIST, BodyKpt.R_WRIST]], axis=1) if n else np.zeros((0, 2))
    t = seq.t_ms / 1000.0
    bh = body_height_px(seq)
    for a, b in _segments(seq):
        if b - a < 3:
            continue
        # Downward speed over +-half_span_s, not frame to frame, so wrist jitter near the top
        # does not look like a downswing (same measure as the event detector's anchor).
        vy = span_velocity(hands[a:b, 1], t[a:b], half_span_s) / bh
        out[a:b] = np.where(vy > 0, vy, 0.0)
    return out


def find_swings(seq: SwingSeqV2, cfg: SegmentationConfig) -> List[Tuple[int, int]]:
    """Inclusive (start, end) frame windows, one per candidate swing, in time order."""
    sp = downward_hand_speed(seq, cfg.hand_speed_half_span_s)
    finite = sp[np.isfinite(sp) & (sp > 0)]
    if finite.size == 0:
        return []
    thr = max(cfg.min_peak_bh_s, cfg.peak_frac * float(np.quantile(finite, cfg.ref_quantile)))
    s = np.nan_to_num(sp)
    n = len(s)
    is_peak = np.zeros(n, bool)
    is_peak[1:-1] = (s[1:-1] >= thr) & (s[1:-1] >= s[:-2]) & (s[1:-1] >= s[2:])
    t = seq.t_ms / 1000.0

    accepted: List[int] = []
    for i in sorted(np.flatnonzero(is_peak), key=lambda i: -s[i]):   # strongest first
        if all(abs(t[i] - t[j]) >= cfg.min_gap_s for j in accepted):
            accepted.append(int(i))
    accepted.sort()

    seg_of = np.zeros(n, int)
    segs = _segments(seq)
    for k, (a, b) in enumerate(segs):
        seg_of[a:b] = k

    windows: List[Tuple[int, int]] = []
    for k, p in enumerate(accepted):
        # extends to the midpoint with neighbouring swings / the segment edges, capped by pre_s / post_s
        a_seg, b_seg = segs[seg_of[p]]
        a = max(a_seg, int(np.searchsorted(t, t[p] - cfg.pre_s)))
        b = min(b_seg - 1, int(np.searchsorted(t, t[p] + cfg.post_s, side="right")) - 1)
        if k > 0 and seg_of[accepted[k - 1]] == seg_of[p]:
            a = max(a, (accepted[k - 1] + p) // 2 + 1)      # split overlap at the midpoint
        if k + 1 < len(accepted) and seg_of[accepted[k + 1]] == seg_of[p]:
            b = min(b, (p + accepted[k + 1]) // 2)
        if b - a >= 5:
            windows.append((a, b))
    return windows


def _segments(seq: SwingSeqV2) -> List[Tuple[int, int]]:
    n = seq.n_frames()
    cuts = list(((seq.extra.get("tracking") or {}).get("stats") or {}).get("cuts") or [])
    return list(zip([0] + cuts, cuts + [n]))
