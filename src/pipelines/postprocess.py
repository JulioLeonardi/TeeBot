"""
Post-capture postprocessing transforms.

Key design rule (per your request):
- Bayesian interpolation / smoothing happens AFTER we have collected ALL keypoints
  for a given swing (i.e., after extraction), to avoid bloating the per-frame loop.

This module is intentionally "pipeline-level" (not detect-level):
- detect/* should stay focused on raw extraction
- postprocess/* applies optional transforms to a completed SwingSeq

Typical flow:
  seq = extract_swingseq(...)
  seq2 = postprocess(seq, cfg=...)
  write(seq2)

Nothing here should depend on OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import copy
import numpy as np

from src.dataio.schema import SwingSeq


# -----------------------------
# Config / knobs
# -----------------------------
@dataclass
class PostprocessConfig:
    enable_club_bayes: bool = True
    enable_pose_fill: bool = False  # optional later
    keep_provenance: bool = True

    # which club keypoints to smooth: 0=head, 1=mid, 2=grip
    club_kpt_indices: Tuple[int, ...] = (0, 1, 2)

    # If True, we’ll only smooth inside a detected swing window (when phase exists).
    # If False, smooth the entire seq (works even without phases).
    restrict_to_swing_phases: bool = False
    allowed_phases: Tuple[str, ...] = ("Backswing", "Top", "Downswing", "Impact", "Follow", "Follow-through", "Finish")


# -----------------------------
# Public API
# -----------------------------
def postprocess(seq: SwingSeq, cfg: Optional[PostprocessConfig] = None) -> SwingSeq:
    """
    Apply enabled post-capture transforms and return a NEW SwingSeq.
    """
    cfg = cfg or PostprocessConfig()

    # make a deep-ish copy (lists can be mutated)
    out = copy.deepcopy(seq)

    # Determine which frames to operate on
    frame_mask = _select_frame_mask(out, cfg)

    if cfg.enable_club_bayes and out.club_kpts_px is not None:
        out = bayesian_interpolate_club(out, frame_mask=frame_mask, cfg=cfg)

    if cfg.enable_pose_fill and out.pose_lms is not None:
        out = fill_missing_pose(out, frame_mask=frame_mask, cfg=cfg)

    if cfg.keep_provenance:
        _stamp_provenance(out, cfg)

    out.validate(strict=True)
    return out


# -----------------------------
# Frame selection
# -----------------------------
def _select_frame_mask(seq: SwingSeq, cfg: PostprocessConfig) -> np.ndarray:
    """
    Return boolean mask length N indicating which frames are eligible for smoothing/filling.
    """
    n = seq.n_frames()
    if n == 0:
        return np.zeros(0, dtype=bool)

    if not cfg.restrict_to_swing_phases:
        return np.ones(n, dtype=bool)

    # Restrict to allowed phases if phase labels exist; otherwise smooth all.
    if not seq.phase or len(seq.phase) != n:
        return np.ones(n, dtype=bool)

    allowed = set(p.lower() for p in cfg.allowed_phases)
    mask = np.array([(p or "").lower() in allowed for p in seq.phase], dtype=bool)
    # If mask is empty (no allowed phases found), fall back to all
    return mask if mask.any() else np.ones(n, dtype=bool)


# -----------------------------
# Club Bayesian interpolation (stub + clean interface)
# -----------------------------
def bayesian_interpolate_club(seq: SwingSeq, *, frame_mask: np.ndarray, cfg: PostprocessConfig) -> SwingSeq:
    """
    Bayesian interpolation/smoothing for club keypoints.

    Contract:
    - Input: completed SwingSeq with club_kpts_px possibly containing None frames.
    - Output: same seq with club_kpts_px filled/smoothed for frames in frame_mask.
    - Does NOT require running inside the video loop.

    Implementation note:
    - This is currently a clean stub with a minimal "good default" fallback:
      linear interpolation + light smoothing, so the pipeline works end-to-end.
    - You can later replace `_bayes_smooth_1d` with your full Bayesian model
      (e.g., Kalman RTS smoother, Bayesian spline, etc.) without touching callers.
    """
    n = seq.n_frames()
    if n == 0 or seq.club_kpts_px is None:
        return seq

    # Convert to arrays: N x 3 x 2 with NaNs for missing
    arr = np.full((n, 3, 2), np.nan, dtype=float)
    for i in range(n):
        frm = seq.club_kpts_px[i]
        if frm is None:
            continue
        if isinstance(frm, list) and len(frm) == 3:
            for k in range(3):
                try:
                    arr[i, k, 0] = float(frm[k][0])
                    arr[i, k, 1] = float(frm[k][1])
                except Exception:
                    continue

    # Apply smoothing only on selected frames
    idxs = np.where(frame_mask)[0]
    if idxs.size == 0:
        return seq

    # For each keypoint and coordinate, fill/smooth
    for k in cfg.club_kpt_indices:
        for d in (0, 1):  # x, y
            series = arr[:, k, d]
            sm = _bayes_smooth_1d(series, frame_mask=frame_mask)
            arr[:, k, d] = sm

    # Write back into list-of-lists format; keep original None outside mask if you prefer
    out_list: List[Optional[List[List[float]]]] = []
    for i in range(n):
        if not frame_mask[i]:
            # preserve original
            out_list.append(seq.club_kpts_px[i])
            continue

        pts = [[float(arr[i, 0, 0]), float(arr[i, 0, 1])],
               [float(arr[i, 1, 0]), float(arr[i, 1, 1])],
               [float(arr[i, 2, 0]), float(arr[i, 2, 1])]]

        # If still NaN (e.g., totally missing), preserve original frame
        if not np.isfinite(arr[i]).all():
            out_list.append(seq.club_kpts_px[i])
        else:
            out_list.append(pts)

    seq.club_kpts_px = out_list
    return seq


def _bayes_smooth_1d(series: np.ndarray, *, frame_mask: np.ndarray) -> np.ndarray:
    """
    Minimal placeholder for Bayesian interpolation.

    Today: linear interpolation over NaNs + very light moving-average smoothing.
    Later: swap with your Bayesian approach (e.g., Kalman smoother / RTS).

    Important: operates on the FULL series but only changes values where frame_mask=True.
    """
    x = series.copy()
    n = x.size
    if n == 0:
        return x

    # Only consider masked indices as eligible
    eligible = frame_mask & np.isfinite(frame_mask)

    # If nothing finite in eligible region, return unchanged
    finite = np.isfinite(x) & eligible
    if finite.sum() < 2:
        return x

    # Linear interpolation within eligible region:
    idx = np.arange(n)
    known_idx = idx[finite]
    known_val = x[finite]
    interp = np.interp(idx, known_idx, known_val)

    # Light smoothing (moving average) within eligible region
    win = 3
    kernel = np.ones(win, dtype=float) / float(win)
    smooth = np.convolve(interp, kernel, mode="same")

    # Only write back where eligible
    x[eligible] = smooth[eligible]
    return x


# -----------------------------
# Pose filling (stub)
# -----------------------------
def fill_missing_pose(seq: SwingSeq, *, frame_mask: np.ndarray, cfg: PostprocessConfig) -> SwingSeq:
    """
    Optional: fill missing pose frames post-capture.
    Typically you might NOT want to hallucinate pose; you might only smooth noisy pose.
    Kept as a stub for future.
    """
    return seq


# -----------------------------
# Provenance stamping
# -----------------------------
def _stamp_provenance(seq: SwingSeq, cfg: PostprocessConfig) -> None:
    extra: Dict[str, Any] = dict(seq.extra or {})
    pp = dict(extra.get("postprocess") or {})
    pp["club_bayes_enabled"] = bool(cfg.enable_club_bayes)
    pp["pose_fill_enabled"] = bool(cfg.enable_pose_fill)
    pp["restrict_to_swing_phases"] = bool(cfg.restrict_to_swing_phases)
    pp["club_kpt_indices"] = list(cfg.club_kpt_indices)
    pp["version"] = "v0_stub_linear+ma"  # bump when you replace with true Bayesian smoother
    extra["postprocess"] = pp
    seq.extra = extra
