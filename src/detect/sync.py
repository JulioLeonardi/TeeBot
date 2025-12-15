"""
Utilities to ensure pose + club streams align on the same frame axis.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple


def _pad_to_n(lst: Optional[List[Any]], n: int, pad_value=None) -> Optional[List[Any]]:
    if lst is None:
        return None
    if len(lst) >= n:
        return lst[:n]
    return lst + [pad_value] * (n - len(lst))


def align_streams(
    *,
    n_frames: int,
    club_kpts_px: Optional[List[Any]],
    pose_lms: Optional[List[Any]],
    phase: Optional[List[str]],
    t: Optional[List[float]],
) -> Tuple[Optional[List[Any]], Optional[List[Any]], Optional[List[str]], Optional[List[float]]]:
    """
    Best-effort padding/truncation so all arrays match n_frames.
    Use None for missing frame entries.
    """
    club_kpts_px = _pad_to_n(club_kpts_px, n_frames, pad_value=None)
    pose_lms = _pad_to_n(pose_lms, n_frames, pad_value=None)
    phase = _pad_to_n(phase, n_frames, pad_value="")  # empty label if missing
    t = _pad_to_n(t, n_frames, pad_value=None)
    return club_kpts_px, pose_lms, phase, t
