"""
Post-capture postprocessing transforms.

Key design rule:
- Bayesian interpolation / smoothing happens AFTER we have collected ALL keypoints
  for a given swing, to avoid bloating the per-frame loop.

This module is intentionally pipeline-level:
- detect/* stays focused on raw extraction
- postprocess/* applies optional transforms to a completed SwingSeq
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.dataio.schema import CLUB_KPT_GRIP, CLUB_KPT_HEAD, CLUB_KPT_HEEL, SwingSeq


@dataclass
class PostprocessConfig:
    enable_club_bayes: bool = True
    enable_pose_fill: bool = False
    keep_provenance: bool = True

    # Which club keypoints to smooth: 0=grip, 1=heel, 2=clubhead.
    club_kpt_indices: Tuple[int, ...] = (CLUB_KPT_GRIP, CLUB_KPT_HEEL, CLUB_KPT_HEAD)

    # If True, only smooth inside detected swing phases when labels exist.
    restrict_to_swing_phases: bool = False
    allowed_phases: Tuple[str, ...] = (
        "Backswing",
        "Top",
        "Downswing",
        "Impact",
        "Follow",
        "Follow-through",
        "Finish",
    )

    # Bayesian smoother knobs.
    club_bayes_min_obs: int = 2
    club_bayes_process_var: float = 25.0
    club_bayes_measurement_var: Optional[float] = None
    club_bayes_init_var: float = 10_000.0
    club_bayes_gating_sigma: float = 4.0


def postprocess(seq: SwingSeq, cfg: Optional[PostprocessConfig] = None) -> SwingSeq:
    """
    Apply enabled post-capture transforms and return a NEW SwingSeq.
    """
    cfg = cfg or PostprocessConfig()
    out = copy.deepcopy(seq)

    frame_mask = _select_frame_mask(out, cfg)

    if cfg.enable_club_bayes and out.club_kpts_px is not None:
        out = bayesian_interpolate_club(out, frame_mask=frame_mask, cfg=cfg)

    if cfg.enable_pose_fill and out.pose_lms is not None:
        out = fill_missing_pose(out, frame_mask=frame_mask, cfg=cfg)

    if cfg.keep_provenance:
        _stamp_provenance(out, cfg)

    out.validate(strict=True)
    return out


def _select_frame_mask(seq: SwingSeq, cfg: PostprocessConfig) -> np.ndarray:
    """
    Return boolean mask length N indicating which frames are eligible for smoothing/filling.
    """
    n = seq.n_frames()
    if n == 0:
        return np.zeros(0, dtype=bool)

    if not cfg.restrict_to_swing_phases:
        return np.ones(n, dtype=bool)

    if not seq.phase or len(seq.phase) != n:
        return np.ones(n, dtype=bool)

    allowed = set(p.lower() for p in cfg.allowed_phases)
    mask = np.array([(p or "").lower() in allowed for p in seq.phase], dtype=bool)
    return mask if mask.any() else np.ones(n, dtype=bool)


def bayesian_interpolate_club(
    seq: SwingSeq,
    *,
    frame_mask: np.ndarray,
    cfg: PostprocessConfig,
) -> SwingSeq:
    """
    Bayesian interpolation/smoothing for club keypoints.

    The current implementation uses a constant-velocity Kalman filter and
    Rauch-Tung-Striebel backward smoother on each contiguous eligible segment.
    Missing detections are handled as latent states instead of being linearly filled.
    """
    n = seq.n_frames()
    if n == 0 or seq.club_kpts_px is None:
        return seq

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

    if not np.any(frame_mask):
        return seq

    for k in cfg.club_kpt_indices:
        for d in (0, 1):
            arr[:, k, d] = _bayes_smooth_1d(arr[:, k, d], frame_mask=frame_mask, cfg=cfg)

    out_list: List[Optional[List[List[float]]]] = []
    for i in range(n):
        if not frame_mask[i]:
            out_list.append(seq.club_kpts_px[i])
            continue

        if not np.isfinite(arr[i]).all():
            out_list.append(seq.club_kpts_px[i])
            continue

        out_list.append(
            [
                [float(arr[i, 0, 0]), float(arr[i, 0, 1])],
                [float(arr[i, 1, 0]), float(arr[i, 1, 1])],
                [float(arr[i, 2, 0]), float(arr[i, 2, 1])],
            ]
        )

    seq.club_kpts_px = out_list
    return seq


def _bayes_smooth_1d(
    series: np.ndarray,
    *,
    frame_mask: np.ndarray,
    cfg: PostprocessConfig,
) -> np.ndarray:
    """
    Smooth a 1D coordinate series with a Bayesian state-space model.

    The full array is preserved, but only positions inside frame_mask may be replaced.
    """
    x = np.asarray(series, dtype=float).copy()
    eligible = np.asarray(frame_mask, dtype=bool)
    if x.size == 0 or not eligible.any():
        return x

    for start, end in _contiguous_true_runs(eligible):
        smoothed = _kalman_rts_smooth_segment(x[start : end + 1], cfg=cfg)
        if smoothed is not None:
            x[start : end + 1] = smoothed

    return x


def _contiguous_true_runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for i, flag in enumerate(np.asarray(mask, dtype=bool).tolist()):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i - 1))
            start = None
    if start is not None:
        runs.append((start, len(mask) - 1))
    return runs


def _kalman_rts_smooth_segment(
    series: np.ndarray,
    *,
    cfg: PostprocessConfig,
) -> Optional[np.ndarray]:
    obs = np.asarray(series, dtype=float)
    finite = np.isfinite(obs)
    if int(finite.sum()) < int(cfg.club_bayes_min_obs):
        return None

    meas_var = _estimate_measurement_var(obs[finite], cfg)
    process_var = max(float(cfg.club_bayes_process_var), 1e-6)
    init_var = max(float(cfg.club_bayes_init_var), 1.0)
    gate_sigma = max(float(cfg.club_bayes_gating_sigma), 0.0)

    F = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=float)
    H = np.array([[1.0, 0.0]], dtype=float)
    Q = process_var * np.array([[0.25, 0.5], [0.5, 1.0]], dtype=float)
    I = np.eye(2, dtype=float)

    first_idx = int(np.flatnonzero(finite)[0])
    x_filt = np.array([obs[first_idx], 0.0], dtype=float)
    P_filt = np.diag([init_var, init_var]).astype(float)

    xs_filt: List[np.ndarray] = []
    Ps_filt: List[np.ndarray] = []
    xs_pred: List[np.ndarray] = []
    Ps_pred: List[np.ndarray] = []

    for z in obs:
        x_pred = F @ x_filt
        P_pred = F @ P_filt @ F.T + Q

        if np.isfinite(z):
            innovation = float(z - (H @ x_pred)[0])
            proj_var = float((H @ P_pred @ H.T)[0, 0])
            gate_scale = gate_sigma * np.sqrt(max(proj_var + meas_var, 1e-9))
            if gate_sigma > 0.0 and abs(innovation) > gate_scale:
                inflate = max(abs(innovation) / max(gate_scale, 1e-9), 1.0) ** 2
                r_eff = meas_var * inflate
            else:
                r_eff = meas_var

            S = proj_var + r_eff
            K = (P_pred @ H.T) / S
            x_filt = x_pred + K[:, 0] * innovation
            P_filt = (I - K @ H) @ P_pred
            P_filt = 0.5 * (P_filt + P_filt.T)
        else:
            x_filt = x_pred
            P_filt = P_pred

        xs_pred.append(x_pred)
        Ps_pred.append(P_pred)
        xs_filt.append(x_filt.copy())
        Ps_filt.append(P_filt.copy())

    xs_smooth = [xs.copy() for xs in xs_filt]
    Ps_smooth = [Ps.copy() for Ps in Ps_filt]

    for t in range(len(obs) - 2, -1, -1):
        C = Ps_filt[t] @ F.T @ np.linalg.pinv(Ps_pred[t + 1])
        xs_smooth[t] = xs_filt[t] + C @ (xs_smooth[t + 1] - xs_pred[t + 1])
        Ps_smooth[t] = Ps_filt[t] + C @ (Ps_smooth[t + 1] - Ps_pred[t + 1]) @ C.T

    return np.asarray([state[0] for state in xs_smooth], dtype=float)


def _estimate_measurement_var(observed: np.ndarray, cfg: PostprocessConfig) -> float:
    if cfg.club_bayes_measurement_var is not None:
        return max(float(cfg.club_bayes_measurement_var), 1e-6)

    vals = np.asarray(observed, dtype=float)
    if vals.size < 2:
        return 25.0

    diffs = np.diff(vals)
    if diffs.size == 0:
        return 25.0

    mad = np.median(np.abs(diffs - np.median(diffs)))
    sigma = 1.4826 * mad if mad > 0 else float(np.std(diffs))
    sigma = max(sigma, 1.0)
    return max(0.5 * sigma * sigma, 1e-6)


def fill_missing_pose(seq: SwingSeq, *, frame_mask: np.ndarray, cfg: PostprocessConfig) -> SwingSeq:
    """
    Optional placeholder for future pose filling.
    """
    return seq


def _stamp_provenance(seq: SwingSeq, cfg: PostprocessConfig) -> None:
    extra: Dict[str, Any] = dict(seq.extra or {})
    pp = dict(extra.get("postprocess") or {})
    pp["club_bayes_enabled"] = bool(cfg.enable_club_bayes)
    pp["pose_fill_enabled"] = bool(cfg.enable_pose_fill)
    pp["restrict_to_swing_phases"] = bool(cfg.restrict_to_swing_phases)
    pp["club_kpt_indices"] = list(cfg.club_kpt_indices)
    pp["bayes_model"] = "constant_velocity_kalman_rts"
    pp["club_bayes_process_var"] = float(cfg.club_bayes_process_var)
    pp["club_bayes_measurement_var"] = (
        None if cfg.club_bayes_measurement_var is None else float(cfg.club_bayes_measurement_var)
    )
    pp["club_bayes_min_obs"] = int(cfg.club_bayes_min_obs)
    pp["club_bayes_gating_sigma"] = float(cfg.club_bayes_gating_sigma)
    pp["version"] = "v1_kalman_rts"
    extra["postprocess"] = pp
    seq.extra = extra
