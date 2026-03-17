"""
Compute features from a canonical SwingSeq.

Design goals:
- Single source of truth for train/serve.
- Robust to missing detections (club or pose), returning NaNs where appropriate.
- Backwards compatible with your legacy club-head features.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math

import numpy as np

from src.dataio.schema import SwingSeq

PHASES = ["Address", "Backswing", "Top", "Downswing", "Impact", "Follow", "Finish"]


@dataclass
class FeatureBundle:
    feats: Dict[str, float]
    indices: Dict[str, object]


# -------------------------
# Small helpers
# -------------------------
def _diff(a: np.ndarray) -> np.ndarray:
    if a.size < 2:
        return np.zeros_like(a)
    d = np.empty_like(a)
    d[0] = 0
    d[1:] = a[1:] - a[:-1]
    return d


def _phase_bounds(phase: List[str]) -> Dict[str, Tuple[int, int]]:
    bounds: Dict[str, Tuple[int, int]] = {}
    if not phase:
        return bounds
    cur = phase[0]
    start = 0
    for i, p in enumerate(phase + [None]):
        if p != cur:
            bounds[cur] = (start, i - 1)
            if p is None:
                break
            start = i
            cur = p
    return bounds


def _circ_std(radians: np.ndarray) -> float:
    if radians.size == 0:
        return 0.0
    sin_sum = np.sum(np.sin(radians))
    cos_sum = np.sum(np.cos(radians))
    R = math.sqrt(sin_sum**2 + cos_sum**2) / float(radians.size)
    if R <= 0:
        return math.pi / math.sqrt(3)
    return math.sqrt(-2.0 * math.log(R))


def _nan() -> float:
    return float("nan")


def _safe_mean(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.mean(x)) if x.size else _nan()


def _safe_std(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(np.std(x)) if x.size else _nan()


def _deg(rad: float) -> float:
    return float(rad) * 180.0 / math.pi


def _angle_of_line(p1: np.ndarray, p2: np.ndarray) -> float:
    """
    Angle of vector p1->p2 in radians, in image space (x right, y down).
    """
    dx = float(p2[0] - p1[0])
    dy = float(p2[1] - p1[1])
    return float(math.atan2(dy, dx))


def _pick_phase_index(bounds: Dict[str, Tuple[int, int]], name: str, fallback: int) -> int:
    if name in bounds:
        s, e = bounds[name]
        # pick midpoint of the phase for stability
        return int((s + e) // 2)
    return int(fallback)


def _valid_frame_pose(pose_frame) -> bool:
    return pose_frame is not None and isinstance(pose_frame, list) and len(pose_frame) == 33


def _lm_xy_px(pose_frame_33x4: List[List[float]], idx: int, w: int, h: int) -> Optional[np.ndarray]:
    """
    Return landmark idx as pixel xy (float), or None.
    """
    if not _valid_frame_pose(pose_frame_33x4):
        return None
    try:
        lm = pose_frame_33x4[idx]
        x, y, vis = float(lm[0]), float(lm[1]), float(lm[3])
        # treat very low visibility as missing
        if not np.isfinite(x) or not np.isfinite(y) or vis < 0.2:
            return None
        return np.array([x * float(w), y * float(h)], dtype=float)
    except Exception:
        return None


def _collect_series_xy(seq: SwingSeq, lm_idx: int) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Collect (x_px, y_px) time series for a given landmark index across frames.
    Missing -> NaN.
    Returns (xs, ys, visible_frac).
    """
    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    vis_ct = 0
    for i in range(n):
        frm = seq.pose_lms[i] if seq.pose_lms else None
        p = _lm_xy_px(frm, lm_idx, seq.meta.w, seq.meta.h)
        if p is None:
            continue
        xs[i], ys[i] = float(p[0]), float(p[1])
        vis_ct += 1
    frac = float(vis_ct) / float(max(1, n))
    return xs, ys, frac


# -------------------------
# Main feature computation
# -------------------------
def compute_features(seq: SwingSeq) -> FeatureBundle:
    """
    Compute:
    - legacy club-head path features (normalized by height for scale invariance)
    - pose-derived stability + angle-change proxies
    """
    seq.validate(strict=True)

    w = int(seq.meta.w)
    h = int(seq.meta.h)
    fps = float(seq.meta.fps)

    n = seq.n_frames()
    feats: Dict[str, float] = {"w": float(w), "h": float(h), "fps": float(fps), "frames": float(n)}

    if n == 0:
        return FeatureBundle(feats=feats, indices={})

    # -------- time axis --------
    if seq.t is not None and len(seq.t) == n and all(t is not None for t in seq.t):
        t = np.asarray(seq.t, dtype=float)
    else:
        t = np.asarray([i / fps for i in range(n)], dtype=float) if fps else np.arange(n, dtype=float)

    # -------- phases --------
    phase = list(seq.phase) if seq.phase else []
    bounds = _phase_bounds(phase) if phase else {}

    # -------- club head series (legacy-compatible) --------
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)

    if seq.club_kpts_px is not None:
        for i in range(n):
            frm = seq.club_kpts_px[i]
            if frm is None:
                continue
            # expected: 3 x [x,y]; clubhead = index 2
            try:
                head = frm[2]
                x, y = float(head[0]), float(head[1])
                if np.isfinite(x) and np.isfinite(y):
                    xs[i], ys[i] = x, y
            except Exception:
                continue

    # If club is mostly missing, leave legacy features as NaN (but keep frames/fps/w/h)
    club_visible = np.isfinite(xs) & np.isfinite(ys)
    club_visible_frac = float(np.mean(club_visible)) if n else 0.0

    # Defaults in case club is missing
    duration_s = float(t[-1] - t[0]) if n > 1 else 0.0
    feats.update(
        {
            "duration_s": duration_s,
            "total_path_h": _nan(),
            "horiz_range_h": _nan(),
            "vert_range_h": _nan(),
            "apex_height_h": _nan(),
            "mean_speed_hps": _nan(),
            "peak_speed_hps": _nan(),
            "speed_bias_peak_over_mean": _nan(),
            "exit_heading_std_postimpact": _nan(),
            "frames_address": float(0),
            "frames_backswing": float(0),
            "frames_top": float(0),
            "frames_downswing": float(0),
            "frames_follow": float(0),
            "tempo_ratio_bd": _nan(),
            "pause_top_s": _nan(),
        }
    )

    indices: Dict[str, object] = {"phase_bounds": bounds}

    if club_visible_frac > 0.2:
        # Use only finite segments for many computations, but indices computed on full arrays.
        # Fill missing values with forward-fill then backward-fill for stable diffs.
        xs_f = xs.copy()
        ys_f = ys.copy()

        # forward fill
        for i in range(1, n):
            if not np.isfinite(xs_f[i]) and np.isfinite(xs_f[i - 1]):
                xs_f[i] = xs_f[i - 1]
            if not np.isfinite(ys_f[i]) and np.isfinite(ys_f[i - 1]):
                ys_f[i] = ys_f[i - 1]
        # backward fill
        for i in range(n - 2, -1, -1):
            if not np.isfinite(xs_f[i]) and np.isfinite(xs_f[i + 1]):
                xs_f[i] = xs_f[i + 1]
            if not np.isfinite(ys_f[i]) and np.isfinite(ys_f[i + 1]):
                ys_f[i] = ys_f[i + 1]

        # speeds and headings
        dt = np.maximum(_diff(t), 1.0 / fps if fps else 1.0)
        dx = _diff(xs_f)
        dy = _diff(ys_f)
        speed = np.hypot(dx, dy) / dt
        heading = np.arctan2(dy, dx)

        apex_idx = int(np.nanargmin(ys_f)) if np.isfinite(ys_f).any() else 0
        peak_speed_idx = int(np.nanargmax(speed)) if np.isfinite(speed).any() else 0

        duration_s = float(t[-1] - t[0]) if n > 1 else 0.0
        horiz_range_h = float((np.nanmax(xs_f) - np.nanmin(xs_f)) / float(h or 1))
        vert_range_h = float((np.nanmax(ys_f) - np.nanmin(ys_f)) / float(h or 1))
        total_path_h = float(np.nansum(np.hypot(dx, dy)) / float(h or 1))

        apex_height_h = float((ys_f[apex_idx] - ys_f[0]) / float(h or 1)) if n else _nan()

        mean_speed_hps = float(np.nanmean(speed) / float(h or 1)) if np.isfinite(speed).any() else _nan()
        peak_speed_hps = float(np.nanmax(speed) / float(h or 1)) if np.isfinite(speed).any() else _nan()

        speed_bias_peak_over_mean = _nan()
        if np.isfinite(mean_speed_hps) and mean_speed_hps > 0:
            speed_bias_peak_over_mean = float(peak_speed_hps / mean_speed_hps)

        def span(p: str) -> int:
            s, e = bounds.get(p, (0, -1))
            return max(0, e - s + 1)

        frames_address = span("Address")
        frames_backswing = span("Backswing")
        frames_top = span("Top")
        frames_downswing = span("Downswing")
        frames_follow = span("Follow") or span("Follow-through")  # tolerate either label

        tempo_ratio_bd = _nan()
        if frames_backswing and frames_downswing:
            tempo_ratio_bd = float(frames_backswing / max(1, frames_downswing))

        # impact index proxy: phase bounds if present, else peak speed index
        imp_idx = bounds.get("Impact", (peak_speed_idx, peak_speed_idx))[0]
        post = heading[min(n - 1, imp_idx + 1) : min(n - 1, imp_idx + 6)]
        exit_heading_std_postimpact = float(_circ_std(post)) if post.size else _nan()

        pause_top_s = _nan()
        if fps > 0 and frames_top > 0:
            pause_top_s = float(frames_top) / float(fps)

        feats.update(
            {
                "duration_s": duration_s,
                "total_path_h": total_path_h,
                "horiz_range_h": horiz_range_h,
                "vert_range_h": vert_range_h,
                "apex_height_h": apex_height_h,
                "mean_speed_hps": mean_speed_hps,
                "peak_speed_hps": peak_speed_hps,
                "speed_bias_peak_over_mean": speed_bias_peak_over_mean,
                "exit_heading_std_postimpact": exit_heading_std_postimpact,
                "frames_address": float(frames_address),
                "frames_backswing": float(frames_backswing),
                "frames_top": float(frames_top),
                "frames_downswing": float(frames_downswing),
                "frames_follow": float(frames_follow),
                "tempo_ratio_bd": tempo_ratio_bd,
                "pause_top_s": pause_top_s,
            }
        )

        indices.update(
            {
                "apex_idx": int(apex_idx),
                "peak_speed_idx": int(peak_speed_idx),
            }
        )

    # -------- pose-derived features (MediaPipe) --------
    # If pose stream is missing, return NaNs for pose features.
    pose_visible_frac = 0.0
    if seq.pose_lms is not None:
        # hip center = avg(left_hip=23, right_hip=24)
        lhip_x, lhip_y, frac_lhip = _collect_series_xy(seq, 23)
        rhip_x, rhip_y, frac_rhip = _collect_series_xy(seq, 24)
        hip_x = (lhip_x + rhip_x) / 2.0
        hip_y = (lhip_y + rhip_y) / 2.0

        # shoulder center = avg(left_shoulder=11, right_shoulder=12)
        lsh_x, lsh_y, frac_lsh = _collect_series_xy(seq, 11)
        rsh_x, rsh_y, frac_rsh = _collect_series_xy(seq, 12)
        sh_x = (lsh_x + rsh_x) / 2.0
        sh_y = (lsh_y + rsh_y) / 2.0

        # nose for head stability
        nose_x, nose_y, frac_nose = _collect_series_xy(seq, 0)

        pose_visible_frac = float(
            np.mean(
                np.isfinite(hip_x) & np.isfinite(hip_y)
            )
        )

        hip_sway_x_w = _safe_std(hip_x) / float(w or 1)
        hip_sway_y_h = _safe_std(hip_y) / float(h or 1)
        shoulder_sway_x_w = _safe_std(sh_x) / float(w or 1)

        head_stability_x_w = _safe_std(nose_x) / float(w or 1)
        head_stability_y_h = _safe_std(nose_y) / float(h or 1)

        # Angle-change proxies Address -> Impact:
        # pelvis line angle: left_hip -> right_hip
        # shoulder line angle: left_shoulder -> right_shoulder
        # spine angle: hip_center -> shoulder_center relative to vertical
        def _frame_angle_pelvis(i: int) -> float:
            frm = seq.pose_lms[i] if seq.pose_lms else None
            a = _lm_xy_px(frm, 23, w, h)
            b = _lm_xy_px(frm, 24, w, h)
            if a is None or b is None:
                return _nan()
            return _angle_of_line(a, b)

        def _frame_angle_shoulders(i: int) -> float:
            frm = seq.pose_lms[i] if seq.pose_lms else None
            a = _lm_xy_px(frm, 11, w, h)
            b = _lm_xy_px(frm, 12, w, h)
            if a is None or b is None:
                return _nan()
            return _angle_of_line(a, b)

        def _frame_spine_angle(i: int) -> float:
            # angle of vector hip_center -> shoulder_center vs vertical (0 means straight down/up)
            if not (np.isfinite(hip_x[i]) and np.isfinite(hip_y[i]) and np.isfinite(sh_x[i]) and np.isfinite(sh_y[i])):
                return _nan()
            v = np.array([sh_x[i] - hip_x[i], sh_y[i] - hip_y[i]], dtype=float)
            # angle vs vertical axis: atan2(dx, -dy) gives 0 when v points straight up
            return float(math.atan2(float(v[0]), float(-v[1])))

        # choose indices using phase bounds if present, else use first/middle-ish peak proxies
        # If phases aren't present, we approximate Address=0, Impact ~ peak speed idx (if computed) else mid.
        peak_idx = int(indices.get("peak_speed_idx", n // 2))
        idx_address = _pick_phase_index(bounds, "Address", 0)
        idx_impact = _pick_phase_index(bounds, "Impact", peak_idx)

        pelvis_a = _frame_angle_pelvis(idx_address)
        pelvis_i = _frame_angle_pelvis(idx_impact)
        shoulders_a = _frame_angle_shoulders(idx_address)
        shoulders_i = _frame_angle_shoulders(idx_impact)
        spine_a = _frame_spine_angle(idx_address)
        spine_i = _frame_spine_angle(idx_impact)

        pelvis_tilt_change_deg = _nan()
        shoulder_turn_change_deg = _nan()
        spine_angle_change_deg = _nan()

        if np.isfinite(pelvis_a) and np.isfinite(pelvis_i):
            pelvis_tilt_change_deg = _deg(pelvis_i - pelvis_a)
        if np.isfinite(shoulders_a) and np.isfinite(shoulders_i):
            shoulder_turn_change_deg = _deg(shoulders_i - shoulders_a)
        if np.isfinite(spine_a) and np.isfinite(spine_i):
            spine_angle_change_deg = _deg(spine_i - spine_a)

        feats.update(
            {
                "pose_visible_frac": float(pose_visible_frac),
                "hip_sway_x_w": float(hip_sway_x_w),
                "hip_sway_y_h": float(hip_sway_y_h),
                "shoulder_sway_x_w": float(shoulder_sway_x_w),
                "spine_angle_change_deg": float(spine_angle_change_deg),
                "pelvis_tilt_change_deg": float(pelvis_tilt_change_deg),
                "shoulder_turn_change_deg": float(shoulder_turn_change_deg),
                "head_stability_x_w": float(head_stability_x_w),
                "head_stability_y_h": float(head_stability_y_h),
            }
        )
    else:
        feats.update(
            {
                "pose_visible_frac": float(0.0),
                "hip_sway_x_w": _nan(),
                "hip_sway_y_h": _nan(),
                "shoulder_sway_x_w": _nan(),
                "spine_angle_change_deg": _nan(),
                "pelvis_tilt_change_deg": _nan(),
                "shoulder_turn_change_deg": _nan(),
                "head_stability_x_w": _nan(),
                "head_stability_y_h": _nan(),
            }
        )

    return FeatureBundle(feats=feats, indices=indices)
