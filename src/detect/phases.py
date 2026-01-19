"""
Swing phase detection.

Design rule:
- Phase detection runs AFTER extraction (post-capture) if you want to keep the
  frame loop minimal. It can also run during extraction, but this module is written
  so you can do it later without changing schema/features.

This file provides a clean interface:
  phases = detect_phases(seq)
  seq.phase = phases
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

from src.dataio.schema import SwingSeq


@dataclass
class PhaseConfig:
    # thresholds similar to your legacy state machine
    min_frames: int = 20
    speed_enter_backswing: float = 2.0
    dy_enter_backswing: float = -2.0
    speed_enter_top: float = 4.0
    dy_enter_top: float = -1.0
    dy_enter_downswing: float = 2.0


def detect_phases(seq: SwingSeq, cfg: Optional[PhaseConfig] = None) -> List[str]:
    """
    Returns a per-frame phase label list of length N.

    Current implementation (minimal, robust):
    - Uses CLUB HEAD motion if available.
    - Falls back to "Address" if club data missing.

    You can later upgrade this to use pose signals (hips/shoulders) for better accuracy
    without changing callers.
    """
    cfg = cfg or PhaseConfig()
    n = seq.n_frames()
    if n == 0:
        return []

    # default
    phases = ["Address"] * n

    # Need club head trajectory
    if not seq.club_kpts_px:
        return phases

    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    for i in range(n):
        frm = seq.club_kpts_px[i]
        if frm is None:
            continue
        try:
            head = frm[0]
            xs[i], ys[i] = float(head[0]), float(head[1])
        except Exception:
            continue

    finite = np.isfinite(xs) & np.isfinite(ys)
    if finite.sum() < max(5, cfg.min_frames):
        return phases

    # crude velocity estimates
    dx = np.diff(np.where(np.isfinite(xs), xs, np.nan), prepend=np.nan)
    dy = np.diff(np.where(np.isfinite(ys), ys, np.nan), prepend=np.nan)
    fps = float(seq.meta.fps or 0.0) or 30.0
    speed = np.sqrt(dx * dx + dy * dy) * fps
    speed[~np.isfinite(speed)] = 0.0
    dy[~np.isfinite(dy)] = 0.0

    # state machine
    state = "Address"
    for i in range(n):
        if state == "Address":
            if dy[i] < cfg.dy_enter_backswing and speed[i] > cfg.speed_enter_backswing:
                state = "Backswing"
        elif state == "Backswing":
            # top: moving slows and y is relatively high
            if speed[i] < cfg.speed_enter_top and dy[i] > cfg.dy_enter_top:
                state = "Top"
        elif state == "Top":
            if dy[i] > cfg.dy_enter_downswing and speed[i] > cfg.speed_enter_backswing:
                state = "Downswing"
        elif state == "Downswing":
            # crude: impact near max speed
            # (a better version will use hips/wrists/clubhead vertical crossing)
            state = "Downswing"
        phases[i] = state

    return phases


def phase_bounds(phases: List[str]) -> dict:
    """
    Compute bounds dict: phase -> (start,end)
    """
    bounds = {}
    if not phases:
        return bounds
    cur = phases[0]
    start = 0
    for i, p in enumerate(phases + [None]):
        if p != cur:
            bounds[cur] = (start, i - 1)
            if p is None:
                break
            start = i
            cur = p
    return bounds
