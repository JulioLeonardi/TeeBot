from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.dataio.schema import CLUB_KPT_GRIP, CLUB_KPT_HEAD, SwingSeq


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
    primary_signal: str = "hybrid"      # "hybrid" or "pose"

    # Pose-based segmentation (new)
    use_pose_motion: bool = True        # incorporate pose motion for better segmentation
    pose_speed_quantile: float = 0.75   # quantile for pose speed threshold
    pose_speed_floor_px_s: float = 50.0 # floor for pose speed
    require_grip_near_hands: bool = True
    grip_kpt_index: int = CLUB_KPT_GRIP
    hand_gate_radius_scale: float = 0.18
    hand_gate_min_radius_px: float = 45.0
    same_swing_cooldown_frames: int = 75
    min_window_score: float = 900.0
    require_arc_confirmation: bool = True
    min_heading_span_deg: float = 40.0
    min_path_to_chord_ratio: float = 1.01
    min_arc_path_body_scale: float = 0.14

    # Window shaping
    pad_frames: int = 8                 # expand each detected run a bit
    merge_gap_frames: int = 10          # merge windows that are close in time
    min_gap_between_swings_frames: int = 30  # minimum frames between swing starts

    # Validity constraints
    min_swing_frames: int = 25          # discard windows shorter than this
    min_club_visible_frac: float = 0.25 # require enough club detections

    min_duration_s: float = 0.6
    max_duration_s: float = 2.5

    min_peak_speed_px_s: float = 700.0
    min_peak_pose_speed_px_s: float = 180.0
    require_address_setup: bool = True
    require_address_takeaway: bool = True
    address_min_run: int = 6              # frames of Address near the start
    address_merge_gap_frames: int = 3
    takeaway_max_delay: int = 25          # must leave Address within this many frames
    address_lookback_frames: int = 45
    address_ankle_disp_norm_max: float = 0.018
    address_wrist_disp_norm_max: float = 0.03
    address_club_disp_norm_max: float = 0.045
    address_require_club_down: bool = True
    address_min_downshaft_frac: float = 0.55
    address_head_below_wrists_norm_min: float = -0.02
    require_follow_cooldown: bool = False
    follow_cooldown_run: int = 6
    follow_motion_disp_norm_max: float = 0.035
    require_followthrough_signature: bool = False
    followthrough_run: int = 4
    followthrough_slow_speed_frac: float = 0.55
    followthrough_downward_disp_norm_min: float = 0.0025
    followthrough_below_shoulders_norm_min: float = 0.02
    require_post_top_motion: bool = True
    min_post_top_frames: int = 6
    min_post_top_path_body_scale: float = 0.05
    require_swing_progression: bool = True
    min_pre_top_frames: int = 4
    min_pre_top_path_body_scale: float = 0.06
    min_top_to_peak_frames: int = 2
    min_top_to_peak_path_body_scale: float = 0.04
    min_post_peak_frames: int = 4
    min_post_peak_path_body_scale: float = 0.05
    min_post_peak_slow_frac: float = 0.35
    pose_takeaway_disp_norm_min: float = 0.05
    pose_top_rise_norm_min: float = 0.08
    pose_top_search_frames: int = 45
    pose_follow_path_body_scale: float = 0.08
    pose_dense_enabled: bool = True
    pose_dense_speed_quantile: float = 0.84
    pose_dense_speed_floor_px_s: float = 180.0
    pose_dense_min_active_frames: int = 1
    pose_dense_merge_gap_frames: int = 10
    pose_dense_low_speed_frac: float = 0.40
    pose_dense_cooldown_run: int = 5
    pose_dense_pre_top_scale: float = 0.7
    pose_dense_top_rise_scale: float = 0.6
    pose_dense_min_swing_frames: int = 10
    pose_dense_min_duration_s: float = 0.35
    pose_dense_dedupe_enabled: bool = True
    pose_dense_dedupe_iou: float = 0.25
    pose_dense_dedupe_overlap_frac: float = 0.60
    pose_adaptive_routing: bool = True
    single_swing_max_duration_s: float = 20.0
    cut_jump_norm_thr: float = 0.16
    cut_jump_per_min_thr: float = 80.0
    cut_jump_q95_thr: float = 0.16
    cut_jump_secondary_per_min_thr: float = 120.0
    continuous_peak_quantile: float = 0.99
    continuous_peak_floor_px_s: float = 700.0
    continuous_peak_min_gap_s: float = 0.9
    continuous_low_speed_frac: float = 0.35
    continuous_cooldown_run: int = 5
    continuous_min_swing_frames: int = 18
    continuous_min_duration_s: float = 0.55
    continuous_anchor_to_address: bool = True
    continuous_busy_jump_per_min_thr: float = 40.0
    continuous_busy_peak_quantile: float = 0.985


def _clubhead_xy(
    seq: SwingSeq,
    *,
    valid_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    vis = np.zeros(n, dtype=bool)

    if not seq.club_kpts_px:
        return xs, ys, vis

    for i in range(n):
        if valid_mask is not None and not bool(valid_mask[i]):
            continue
        frm = seq.club_kpts_px[i]
        if frm is None:
            continue
        try:
            head = frm[CLUB_KPT_HEAD]  # clubhead keypoint
            x, y = float(head[0]), float(head[1])
            if np.isfinite(x) and np.isfinite(y):
                xs[i], ys[i] = x, y
                vis[i] = True
        except Exception:
            continue

    return xs, ys, vis


def _pose_bbox_diagonal_px(seq: SwingSeq, frame_idx: int) -> float:
    if not seq.pose_lms or frame_idx >= len(seq.pose_lms):
        return 0.0

    frm = seq.pose_lms[frame_idx]
    if frm is None:
        return 0.0

    pts = []
    for lm in frm:
        if len(lm) < 2 or not _isfinite(lm[0]) or not _isfinite(lm[1]):
            continue
        pts.append((float(lm[0]) * seq.meta.w, float(lm[1]) * seq.meta.h))

    if len(pts) < 4:
        return 0.0

    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    return float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min()))


def _hand_gate_mask(seq: SwingSeq, cfg: SegmentConfig) -> np.ndarray:
    n = seq.n_frames()
    mask = np.ones(n, dtype=bool)
    if not cfg.require_grip_near_hands or not seq.club_kpts_px or not seq.pose_lms:
        return mask

    wrist_indices = (15, 16)  # left/right wrist in MediaPipe Pose

    for i in range(n):
        club_frm = seq.club_kpts_px[i] if i < len(seq.club_kpts_px) else None
        pose_frm = seq.pose_lms[i] if i < len(seq.pose_lms) else None
        if club_frm is None or pose_frm is None:
            continue
        if cfg.grip_kpt_index >= len(club_frm):
            continue

        try:
            grip_x = float(club_frm[cfg.grip_kpt_index][0])
            grip_y = float(club_frm[cfg.grip_kpt_index][1])
        except Exception:
            continue
        if not (np.isfinite(grip_x) and np.isfinite(grip_y)):
            continue

        wrists = []
        for wrist_idx in wrist_indices:
            if wrist_idx >= len(pose_frm):
                continue
            wrist = pose_frm[wrist_idx]
            if len(wrist) < 2 or not _isfinite(wrist[0]) or not _isfinite(wrist[1]):
                continue
            wrists.append((float(wrist[0]) * seq.meta.w, float(wrist[1]) * seq.meta.h))

        if not wrists:
            continue

        body_diag = _pose_bbox_diagonal_px(seq, i)
        radius = max(float(cfg.hand_gate_min_radius_px), body_diag * float(cfg.hand_gate_radius_scale))
        min_dist = min(float(np.hypot(grip_x - wx, grip_y - wy)) for wx, wy in wrists)
        if min_dist > radius:
            mask[i] = False

    return mask


def _window_pose_excursion_norm(seq: SwingSeq, s: int, e: int) -> float:
    if not seq.pose_lms:
        return 0.0

    wrist_indices = (15, 16)
    body_scales: List[float] = []
    wrist_ranges: List[float] = []

    for wrist_idx in wrist_indices:
        xs: List[float] = []
        ys: List[float] = []
        for i in range(s, e + 1):
            if i >= len(seq.pose_lms):
                continue
            frm = seq.pose_lms[i]
            if frm is None or wrist_idx >= len(frm):
                continue
            wrist = frm[wrist_idx]
            if len(wrist) < 2 or not _isfinite(wrist[0]) or not _isfinite(wrist[1]):
                continue
            xs.append(float(wrist[0]) * seq.meta.w)
            ys.append(float(wrist[1]) * seq.meta.h)
            body_diag = _pose_bbox_diagonal_px(seq, i)
            if body_diag > 0:
                body_scales.append(body_diag)

        if xs and ys:
            wrist_ranges.append(float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))))

    if not wrist_ranges or not body_scales:
        return 0.0

    scale = float(np.median(np.asarray(body_scales, dtype=float)))
    if scale <= 0:
        return 0.0
    return max(wrist_ranges) / scale


def _window_score(seq: SwingSeq, s: int, e: int, club_sp: np.ndarray) -> float:
    peak = float(np.max(club_sp[s:e + 1])) if club_sp.size else 0.0
    pose_exc = _window_pose_excursion_norm(seq, s, e)
    return peak * (1.0 + pose_exc)


def _infer_pose_video_regime(seq: SwingSeq, cfg: SegmentConfig) -> Tuple[str, Dict[str, float]]:
    fps = float(seq.meta.fps or 30.0)
    dur_s = float(seq.n_frames()) / max(fps, 1e-6)
    metrics: Dict[str, float] = {"duration_s": dur_s}

    if dur_s <= float(cfg.single_swing_max_duration_s):
        metrics["jump_per_min"] = 0.0
        metrics["jump_q95"] = 0.0
        return "single", metrics

    wrist_x, wrist_y, wrist_vis = _wrist_centroid_xy(seq)
    body_scale = _body_scale_series(seq)
    dx = np.diff(wrist_x)
    dy = np.diff(wrist_y)
    jump = np.hypot(dx, dy) / np.maximum(body_scale[1:], 1.0)
    valid = np.isfinite(jump)
    if wrist_vis.size > 1:
        valid = valid & wrist_vis[1:] & wrist_vis[:-1]
    jump = jump[valid]
    if jump.size == 0:
        metrics["jump_per_min"] = 0.0
        metrics["jump_q95"] = 0.0
        return "continuous", metrics

    primary_jumps = float(np.sum(jump >= float(cfg.cut_jump_norm_thr)))
    primary_per_min = primary_jumps / max(dur_s / 60.0, 1e-6)
    secondary_jumps = float(np.sum(jump >= 0.12))
    secondary_per_min = secondary_jumps / max(dur_s / 60.0, 1e-6)
    jump_q95 = float(np.quantile(jump, 0.95))

    metrics["jump_per_min"] = primary_per_min
    metrics["jump_q95"] = jump_q95
    metrics["jump_per_min_secondary"] = secondary_per_min

    if (
        primary_per_min >= float(cfg.cut_jump_per_min_thr)
        or (
            jump_q95 >= float(cfg.cut_jump_q95_thr)
            and secondary_per_min >= float(cfg.cut_jump_secondary_per_min_thr)
        )
    ):
        return "cut", metrics
    return "continuous", metrics


def _median_body_scale(seq: SwingSeq, s: int, e: int) -> float:
    vals = [_pose_bbox_diagonal_px(seq, i) for i in range(s, e + 1)]
    vals = [v for v in vals if v > 0]
    if vals:
        return float(np.median(np.asarray(vals, dtype=float)))
    return max(float(seq.meta.w), float(seq.meta.h), 1.0)


def _window_arc_metrics(xs: np.ndarray, ys: np.ndarray, body_scale: float) -> Dict[str, float]:
    finite = np.isfinite(xs) & np.isfinite(ys)
    pts = np.column_stack([xs[finite], ys[finite]]) if finite.any() else np.zeros((0, 2), dtype=float)
    if len(pts) < 5:
        return {
            "n_pts": float(len(pts)),
            "heading_span_deg": 0.0,
            "path_to_chord_ratio": 0.0,
            "path_body_scale": 0.0,
        }

    diffs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)
    path_len = float(np.sum(seg_len))
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    headings = np.unwrap(np.arctan2(diffs[:, 1], diffs[:, 0]))
    heading_span_deg = float(np.degrees(np.max(headings) - np.min(headings))) if len(headings) else 0.0
    ratio = path_len / max(chord, 1.0)
    return {
        "n_pts": float(len(pts)),
        "heading_span_deg": heading_span_deg,
        "path_to_chord_ratio": float(ratio),
        "path_body_scale": float(path_len / max(body_scale, 1.0)),
    }


def _passes_arc_confirmation(seq: SwingSeq, s: int, e: int, cfg: SegmentConfig) -> bool:
    if not cfg.require_arc_confirmation:
        return True

    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    if not seq.club_kpts_px:
        return False

    for i in range(s, e + 1):
        if i >= len(seq.club_kpts_px):
            continue
        frm = seq.club_kpts_px[i]
        if frm is None or not frm:
            continue
        try:
            head = frm[CLUB_KPT_HEAD]
            xs[i] = float(head[0])
            ys[i] = float(head[1])
        except Exception:
            continue

    body_scale = _median_body_scale(seq, s, e)
    metrics = _window_arc_metrics(xs[s:e + 1], ys[s:e + 1], body_scale)
    return (
        metrics["heading_span_deg"] >= float(cfg.min_heading_span_deg)
        and metrics["path_to_chord_ratio"] >= float(cfg.min_path_to_chord_ratio)
        and metrics["path_body_scale"] >= float(cfg.min_arc_path_body_scale)
    )


def _collapse_nearby_windows(
    wins: List[Tuple[int, int]],
    scores: List[float],
    cooldown: int,
) -> List[Tuple[int, int]]:
    if not wins:
        return []

    kept_wins: List[Tuple[int, int]] = [wins[0]]
    kept_scores: List[float] = [scores[0]]

    for (s, e), score in zip(wins[1:], scores[1:]):
        prev_s, prev_e = kept_wins[-1]
        prev_score = kept_scores[-1]

        if cooldown > 0 and s - prev_e <= cooldown:
            if score > prev_score:
                kept_wins[-1] = (s, e)
                kept_scores[-1] = score
            continue

        kept_wins.append((s, e))
        kept_scores.append(score)

    return kept_wins


def _window_overlap_metrics(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[int, float, float]:
    a_s, a_e = a
    b_s, b_e = b
    overlap = min(a_e, b_e) - max(a_s, b_s) + 1
    if overlap <= 0:
        return 0, 0.0, 0.0
    a_len = max(a_e - a_s + 1, 1)
    b_len = max(b_e - b_s + 1, 1)
    union = max(a_e, b_e) - min(a_s, b_s) + 1
    iou = float(overlap) / float(max(union, 1))
    overlap_frac = float(overlap) / float(max(min(a_len, b_len), 1))
    return overlap, iou, overlap_frac


def _dedupe_overlapping_windows(
    wins: List[Tuple[int, int]],
    scores: List[float],
    cfg: SegmentConfig,
) -> Tuple[List[Tuple[int, int]], List[float]]:
    if not wins or not cfg.pose_dense_dedupe_enabled:
        return wins, scores

    ordered = sorted(zip(wins, scores), key=lambda x: (x[0][0], x[0][1]))
    clusters: List[List[Tuple[Tuple[int, int], float]]] = []

    for win, score in ordered:
        if not clusters:
            clusters.append([(win, score)])
            continue

        cluster = clusters[-1]
        should_merge = False
        for prev_win, _ in cluster:
            overlap, iou, overlap_frac = _window_overlap_metrics(prev_win, win)
            if overlap > 0 and (
                iou >= float(cfg.pose_dense_dedupe_iou)
                or overlap_frac >= float(cfg.pose_dense_dedupe_overlap_frac)
            ):
                should_merge = True
                break

        if should_merge:
            cluster.append((win, score))
        else:
            clusters.append([(win, score)])

    kept_wins: List[Tuple[int, int]] = []
    kept_scores: List[float] = []
    for cluster in clusters:
        best_win, best_score = max(
            cluster,
            key=lambda item: (
                float(item[1]),
                item[0][1] - item[0][0],
                -item[0][0],
            ),
        )
        kept_wins.append(best_win)
        kept_scores.append(float(best_score))

    return kept_wins, kept_scores


def _speed_px_s(xs: np.ndarray, ys: np.ndarray, fps: float) -> np.ndarray:
    """
    Per-frame clubhead speed in pixels/second.

    Missing samples are forward/backward filled so short detection gaps do not
    zero out the motion signal used by the swing segmenter.
    """
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    n = xs.size
    if n == 0:
        return np.zeros(0, dtype=float)

    if not np.isfinite(xs).any() or not np.isfinite(ys).any():
        return np.zeros(n, dtype=float)

    xs_filled = pd.Series(xs).ffill().bfill().to_numpy()
    ys_filled = pd.Series(ys).ffill().bfill().to_numpy()

    dx = np.diff(xs_filled, prepend=xs_filled[0])
    dy = np.diff(ys_filled, prepend=ys_filled[0])
    return np.hypot(dx, dy) * float(fps or 30.0)


def _landmark_group_speed_px_s(seq: SwingSeq, key_indices: List[int]) -> np.ndarray:
    n = seq.n_frames()
    if n == 0 or not seq.pose_lms:
        return np.zeros(n, dtype=float)

    speeds = np.zeros(n, dtype=float)
    for idx in key_indices:
        xs = np.full(n, np.nan, dtype=float)
        ys = np.full(n, np.nan, dtype=float)
        for i in range(n):
            frm = seq.pose_lms[i]
            if frm is None or idx >= len(frm):
                continue
            lm = frm[idx]
            if len(lm) >= 2 and _isfinite(lm[0]) and _isfinite(lm[1]):
                # Convert normalized coords to pixels
                x = lm[0] * seq.meta.w
                y = lm[1] * seq.meta.h
                xs[i], ys[i] = x, y

        # Fill NaNs
        xs = pd.Series(xs).ffill().bfill().to_numpy()
        ys = pd.Series(ys).ffill().bfill().to_numpy()

        dx = np.diff(xs, prepend=xs[0])
        dy = np.diff(ys, prepend=ys[0])
        sp = np.hypot(dx, dy) * float(seq.meta.fps or 30.0)
        speeds += sp

    return speeds / len(key_indices) if key_indices else speeds


def _pose_speed_px_s(seq: SwingSeq) -> np.ndarray:
    """
    Compute average speed of key pose landmarks (wrists, shoulders, hips) in pixels per second.
    """
    return _landmark_group_speed_px_s(seq, [11, 12, 15, 16, 23, 24])


def _wrist_centroid_xy(seq: SwingSeq) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    vis = np.zeros(n, dtype=bool)
    if not seq.pose_lms:
        return xs, ys, vis

    for i in range(n):
        frm = seq.pose_lms[i]
        if frm is None:
            continue
        pts = []
        for idx in (15, 16):
            if idx >= len(frm):
                continue
            lm = frm[idx]
            if len(lm) >= 2 and _isfinite(lm[0]) and _isfinite(lm[1]):
                pts.append((float(lm[0]) * seq.meta.w, float(lm[1]) * seq.meta.h))
        if pts:
            arr = np.asarray(pts, dtype=float)
            xs[i] = float(np.mean(arr[:, 0]))
            ys[i] = float(np.mean(arr[:, 1]))
            vis[i] = True
    return xs, ys, vis


def _isfinite(x):
    return isinstance(x, (int, float)) and np.isfinite(x)


def _body_scale_series(seq: SwingSeq) -> np.ndarray:
    n = seq.n_frames()
    scales = np.array([_pose_bbox_diagonal_px(seq, i) for i in range(n)], dtype=float)
    scales[~np.isfinite(scales)] = np.nan
    if np.isfinite(scales).any():
        return pd.Series(scales).ffill().bfill().fillna(max(float(seq.meta.w), float(seq.meta.h), 1.0)).to_numpy()
    return np.full(n, max(float(seq.meta.w), float(seq.meta.h), 1.0), dtype=float)


def _speed_to_disp_norm(speed_px_s: np.ndarray, fps: float, body_scale: np.ndarray) -> np.ndarray:
    disp = np.asarray(speed_px_s, dtype=float) / max(float(fps or 30.0), 1e-6)
    return disp / np.maximum(np.asarray(body_scale, dtype=float), 1.0)


def _club_down_address_mask(seq: SwingSeq, cfg: SegmentConfig, body_scale: np.ndarray) -> np.ndarray:
    n = seq.n_frames()
    mask = np.ones(n, dtype=bool)
    if n == 0 or not cfg.address_require_club_down or not seq.club_kpts_px:
        return mask

    for i in range(n):
        frm = seq.club_kpts_px[i] if i < len(seq.club_kpts_px) else None
        if frm is None or len(frm) < 3:
            continue
        try:
            grip = np.asarray(frm[CLUB_KPT_GRIP], dtype=float)
            head = np.asarray(frm[CLUB_KPT_HEAD], dtype=float)
        except Exception:
            continue
        if not np.all(np.isfinite(head)) or not np.all(np.isfinite(grip)):
            continue

        shaft = head - grip
        shaft_len = float(np.linalg.norm(shaft))
        if shaft_len <= 1.0:
            continue

        down_frac = float(shaft[1] / shaft_len)
        head_below_wrists = True
        if seq.pose_lms and i < len(seq.pose_lms):
            pose_frm = seq.pose_lms[i]
            if pose_frm is not None:
                wrist_ys = []
                for wrist_idx in (15, 16):
                    if wrist_idx >= len(pose_frm):
                        continue
                    wrist = pose_frm[wrist_idx]
                    if len(wrist) >= 2 and _isfinite(wrist[1]):
                        wrist_ys.append(float(wrist[1]) * seq.meta.h)
                if wrist_ys:
                    wrist_y = float(np.mean(wrist_ys))
                    head_below_wrists = (float(head[1]) - wrist_y) / max(float(body_scale[i]), 1.0) >= float(cfg.address_head_below_wrists_norm_min)

        mask[i] = down_frac >= float(cfg.address_min_downshaft_frac) and head_below_wrists

    return mask


def _close_bool_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    out = np.asarray(mask, dtype=bool).copy()
    if max_gap <= 0 or out.size == 0:
        return out

    i = 0
    n = out.size
    while i < n:
        if out[i]:
            i += 1
            continue
        s = i
        while i < n and not out[i]:
            i += 1
        e = i - 1
        if s > 0 and i < n and (e - s + 1) <= max_gap and out[s - 1] and out[i]:
            out[s : e + 1] = True
    return out


def _address_mask(seq: SwingSeq, cfg: SegmentConfig, club_sp: np.ndarray, hand_gate: np.ndarray) -> np.ndarray:
    n = seq.n_frames()
    if n == 0:
        return np.zeros(0, dtype=bool)

    body_scale = _body_scale_series(seq)
    ankle_sp = _landmark_group_speed_px_s(seq, [27, 28, 29, 30, 31, 32])
    wrist_sp = _landmark_group_speed_px_s(seq, [15, 16])

    ankle_norm = _speed_to_disp_norm(ankle_sp, seq.meta.fps, body_scale)
    wrist_norm = _speed_to_disp_norm(wrist_sp, seq.meta.fps, body_scale)
    club_norm = _speed_to_disp_norm(club_sp, seq.meta.fps, body_scale)

    stationary = (
        (ankle_norm <= float(cfg.address_ankle_disp_norm_max))
        & (wrist_norm <= float(cfg.address_wrist_disp_norm_max))
        & (club_norm <= float(cfg.address_club_disp_norm_max))
    )
    club_down = _club_down_address_mask(seq, cfg, body_scale)
    mask = stationary & np.asarray(hand_gate, dtype=bool) & club_down
    return _close_bool_gaps(mask, int(cfg.address_merge_gap_frames))


def _recent_address_run_start(address_mask: np.ndarray, start_idx: int, cfg: SegmentConfig) -> Optional[int]:
    for s, e in reversed(_runs(np.asarray(address_mask, dtype=bool))):
        if e > start_idx:
            continue
        if (e - s + 1) < int(cfg.address_min_run):
            continue
        if (start_idx - e) <= int(cfg.address_lookback_frames):
            return s
        break
    return None


def _trim_to_follow_cooldown(
    seq: SwingSeq,
    s: int,
    e: int,
    club_sp: np.ndarray,
    cfg: SegmentConfig,
) -> Optional[Tuple[int, int]]:
    body_scale = _body_scale_series(seq)[s : e + 1]
    pose_sp = _pose_speed_px_s(seq)[s : e + 1]
    club_norm = _speed_to_disp_norm(club_sp[s : e + 1], seq.meta.fps, body_scale)
    pose_norm = _speed_to_disp_norm(pose_sp, seq.meta.fps, body_scale)
    combined = np.maximum(club_norm, pose_norm)
    head_y = np.full(e - s + 1, np.nan, dtype=float)
    shoulder_y = np.full(e - s + 1, np.nan, dtype=float)

    for local_idx, frame_idx in enumerate(range(s, e + 1)):
        if seq.club_kpts_px and frame_idx < len(seq.club_kpts_px):
            frm = seq.club_kpts_px[frame_idx]
            if frm:
                try:
                    head_y[local_idx] = float(frm[CLUB_KPT_HEAD][1])
                except Exception:
                    pass
        if seq.pose_lms and frame_idx < len(seq.pose_lms):
            frm = seq.pose_lms[frame_idx]
            if frm is not None and len(frm) > 12:
                vals = []
                for idx in (11, 12):
                    lm = frm[idx]
                    if len(lm) >= 2 and _isfinite(lm[1]):
                        vals.append(float(lm[1]) * seq.meta.h)
                if vals:
                    shoulder_y[local_idx] = float(np.mean(vals))

    peak_local = int(np.argmax(club_sp[s : e + 1]))
    slow = club_sp[s : e + 1] <= float(cfg.followthrough_slow_speed_frac) * max(float(np.max(club_sp[s : e + 1])), 1.0)
    dy = np.diff(pd.Series(head_y).ffill().bfill().to_numpy(), prepend=head_y[0])
    downward = (dy / np.maximum(body_scale, 1.0)) >= float(cfg.followthrough_downward_disp_norm_min)

    below_shoulders = np.ones_like(slow, dtype=bool)
    if np.isfinite(shoulder_y).any():
        shoulder_series = pd.Series(shoulder_y).ffill().bfill().to_numpy()
        below_shoulders = head_y >= (shoulder_series + float(cfg.followthrough_below_shoulders_norm_min) * body_scale)

    if cfg.require_followthrough_signature:
        follow_sig = slow & downward & below_shoulders
        for rs, re in _runs(follow_sig):
            if rs <= peak_local:
                continue
            if (re - rs + 1) < int(cfg.followthrough_run):
                continue
            sig_start = rs
            break
        else:
            return None
    else:
        sig_start = peak_local

    if not cfg.require_follow_cooldown:
        return (s, e)

    low = combined <= float(cfg.follow_motion_disp_norm_max)
    runs = _runs(low)
    for rs, re in runs:
        if rs < sig_start:
            continue
        if (re - rs + 1) < int(cfg.follow_cooldown_run):
            continue
        trimmed_end = s + rs + max(int(cfg.pad_frames // 2), 1)
        trimmed_end = min(trimmed_end, e)
        return (s, trimmed_end)

    return (s, e) if cfg.require_followthrough_signature else None


def _takeaway_start_idx(
    club_sp: np.ndarray,
    pose_sp: np.ndarray,
    vis: np.ndarray,
    address_end: int,
    next_address_start: int,
    cfg: SegmentConfig,
) -> Optional[int]:
    search_end = min(int(next_address_start), int(address_end + max(cfg.address_lookback_frames, 75)))
    if search_end <= address_end:
        return None

    club_thr = max(
        float(cfg.speed_floor_px_s),
        float(np.quantile(club_sp, cfg.speed_quantile)) if club_sp.size else 0.0,
    )
    pose_thr = max(
        float(cfg.pose_speed_floor_px_s),
        float(np.quantile(pose_sp, cfg.pose_speed_quantile)) if pose_sp.size else 0.0,
    ) if pose_sp.size else 0.0

    start = max(0, int(address_end) + 1)
    for idx in range(start, search_end + 1):
        club_active = bool(club_sp[idx] >= club_thr)
        pose_active = bool(pose_sp[idx] >= pose_thr) if pose_sp.size else False
        if (club_active or pose_active) and bool(vis[idx]):
            return idx
    return None


def _followthrough_score(
    seq: SwingSeq,
    s: int,
    e: int,
    club_sp: np.ndarray,
    cfg: SegmentConfig,
) -> float:
    if e <= s or not seq.club_kpts_px:
        return 0.0

    local_club = np.asarray(club_sp[s : e + 1], dtype=float)
    if local_club.size < 4 or not np.isfinite(local_club).any():
        return 0.0

    peak_local = int(np.argmax(local_club))
    if peak_local >= local_club.size - 2:
        return 0.0

    body_scale = _body_scale_series(seq)[s : e + 1]
    head_y = np.full(local_club.size, np.nan, dtype=float)
    shoulder_y = np.full(local_club.size, np.nan, dtype=float)

    for local_idx, frame_idx in enumerate(range(s, e + 1)):
        if frame_idx < len(seq.club_kpts_px):
            frm = seq.club_kpts_px[frame_idx]
            if frm:
                try:
                    head_y[local_idx] = float(frm[CLUB_KPT_HEAD][1])
                except Exception:
                    pass
        if seq.pose_lms and frame_idx < len(seq.pose_lms):
            pose_frm = seq.pose_lms[frame_idx]
            if pose_frm is None:
                continue
            vals = []
            for idx in (11, 12):
                if idx >= len(pose_frm):
                    continue
                lm = pose_frm[idx]
                if len(lm) >= 2 and _isfinite(lm[1]):
                    vals.append(float(lm[1]) * seq.meta.h)
            if vals:
                shoulder_y[local_idx] = float(np.mean(vals))

    slow_frac = float(np.mean(local_club[peak_local + 1 :] <= float(cfg.followthrough_slow_speed_frac) * max(float(np.max(local_club)), 1.0)))
    y_filled = pd.Series(head_y).ffill().bfill().to_numpy()
    dy = np.diff(y_filled, prepend=y_filled[0])
    downward_frac = float(np.mean((dy[peak_local + 1 :] / np.maximum(body_scale[peak_local + 1 :], 1.0)) >= float(cfg.followthrough_downward_disp_norm_min)))

    below_frac = 0.0
    if np.isfinite(shoulder_y).any():
        shoulder_filled = pd.Series(shoulder_y).ffill().bfill().to_numpy()
        below = y_filled >= (shoulder_filled + float(cfg.followthrough_below_shoulders_norm_min) * body_scale)
        below_frac = float(np.mean(below[peak_local + 1 :]))

    return 0.45 * slow_frac + 0.35 * downward_frac + 0.20 * below_frac


def _swing_progression_metrics(
    seq: SwingSeq,
    s: int,
    e: int,
    club_sp: np.ndarray,
) -> Optional[Dict[str, float]]:
    if not seq.club_kpts_px or e <= s:
        return None

    head_x = np.full(e - s + 1, np.nan, dtype=float)
    head_y = np.full(e - s + 1, np.nan, dtype=float)
    for local_idx, frame_idx in enumerate(range(s, e + 1)):
        if frame_idx >= len(seq.club_kpts_px):
            continue
        frm = seq.club_kpts_px[frame_idx]
        if not frm:
            continue
        try:
            head_x[local_idx] = float(frm[CLUB_KPT_HEAD][0])
            head_y[local_idx] = float(frm[CLUB_KPT_HEAD][1])
        except Exception:
            continue

    finite = np.isfinite(head_x) & np.isfinite(head_y)
    if finite.sum() < 8:
        return None

    body_scale = max(_median_body_scale(seq, s, e), 1.0)
    xs = pd.Series(head_x).ffill().bfill().to_numpy()
    ys = pd.Series(head_y).ffill().bfill().to_numpy()
    pts = np.column_stack([xs, ys])
    diffs = np.diff(pts, axis=0)
    seg_len = np.linalg.norm(diffs, axis=1)

    local_club = np.asarray(club_sp[s : e + 1], dtype=float)
    if local_club.size < 8 or not np.isfinite(local_club).any():
        return None

    top_local = int(np.argmin(ys))
    peak_local = int(np.argmax(local_club))

    def _path_scale(start_idx: int, end_idx: int) -> float:
        if end_idx <= start_idx:
            return 0.0
        return float(np.sum(seg_len[start_idx:end_idx])) / body_scale

    pre_top_path = _path_scale(0, top_local)
    top_to_peak_path = _path_scale(top_local, peak_local)
    post_peak_path = _path_scale(peak_local, len(pts) - 1)

    peak_speed = float(np.max(local_club))
    post_peak = local_club[peak_local + 1 :]
    post_peak_slow_frac = 0.0
    if post_peak.size:
        post_peak_slow_frac = float(np.mean(post_peak <= float(0.6) * max(peak_speed, 1.0)))

    return {
        "top_local": float(top_local),
        "peak_local": float(peak_local),
        "pre_top_frames": float(top_local),
        "top_to_peak_frames": float(max(peak_local - top_local, 0)),
        "post_peak_frames": float(max(len(pts) - 1 - peak_local, 0)),
        "pre_top_path_body_scale": float(pre_top_path),
        "top_to_peak_path_body_scale": float(top_to_peak_path),
        "post_peak_path_body_scale": float(post_peak_path),
        "post_peak_slow_frac": float(post_peak_slow_frac),
    }


def _passes_swing_progression(
    seq: SwingSeq,
    s: int,
    e: int,
    club_sp: np.ndarray,
    cfg: SegmentConfig,
) -> Tuple[bool, Dict[str, float]]:
    metrics = _swing_progression_metrics(seq, s, e, club_sp)
    if metrics is None:
        return False, {}
    if not cfg.require_swing_progression:
        return True, metrics

    ok = (
        metrics["pre_top_frames"] >= float(cfg.min_pre_top_frames)
        and metrics["pre_top_path_body_scale"] >= float(cfg.min_pre_top_path_body_scale)
        and metrics["top_to_peak_frames"] >= float(cfg.min_top_to_peak_frames)
        and metrics["top_to_peak_path_body_scale"] >= float(cfg.min_top_to_peak_path_body_scale)
        and metrics["post_peak_frames"] >= float(cfg.min_post_peak_frames)
        and metrics["post_peak_path_body_scale"] >= float(cfg.min_post_peak_path_body_scale)
        and metrics["post_peak_slow_frac"] >= float(cfg.min_post_peak_slow_frac)
    )
    return ok, metrics


def _find_recent_address_run(
    address_runs: List[Tuple[int, int]],
    active_start: int,
    cfg: SegmentConfig,
) -> Optional[Tuple[int, int]]:
    for addr_s, addr_e in reversed(address_runs):
        if addr_e > active_start:
            continue
        if (active_start - addr_e) <= int(max(cfg.address_lookback_frames, cfg.pose_top_search_frames)):
            return (addr_s, addr_e)
        break
    return None


def _pose_dense_window(
    seq: SwingSeq,
    active_s: int,
    active_e: int,
    search_end: int,
    wrist_x: np.ndarray,
    wrist_y: np.ndarray,
    wrist_sp: np.ndarray,
    body_scale: np.ndarray,
    cfg: SegmentConfig,
    *,
    recent_address: Optional[Tuple[int, int]] = None,
) -> Optional[Tuple[int, int, float]]:
    if active_e <= active_s or active_s >= len(wrist_sp):
        return None

    fps = float(seq.meta.fps or 30.0)
    peak_pose = float(np.max(wrist_sp[active_s : active_e + 1])) if wrist_sp.size else 0.0
    low_thr = max(float(cfg.pose_speed_floor_px_s), peak_pose * float(cfg.pose_dense_low_speed_frac))

    pre_s = active_s
    cooldown = 0
    for idx in range(active_s - 1, -1, -1):
        if wrist_sp[idx] <= low_thr:
            cooldown += 1
            if cooldown >= int(max(cfg.pose_dense_cooldown_run, 3)):
                pre_s = idx + cooldown
                break
        else:
            cooldown = 0
            pre_s = idx

    if recent_address is not None:
        pre_s = min(pre_s, int(recent_address[0]))

    follow_end = min(int(search_end), len(wrist_sp) - 1)
    cooldown = 0
    for idx in range(active_e + 1, follow_end + 1):
        if wrist_sp[idx] <= low_thr:
            cooldown += 1
            if cooldown >= int(max(cfg.pose_dense_cooldown_run, 3)):
                follow_end = idx - cooldown + 1
                break
        else:
            cooldown = 0

    s = max(0, int(pre_s) - int(cfg.pad_frames))
    e = min(len(wrist_sp) - 1, int(follow_end) + int(max(cfg.pad_frames // 2, 2)))
    dur = float(e - s) / max(fps, 1e-6)
    min_duration_s = min(float(cfg.min_duration_s), float(cfg.pose_dense_min_duration_s))
    min_swing_frames = min(int(cfg.min_swing_frames), int(cfg.pose_dense_min_swing_frames))
    if dur < min_duration_s or dur > float(cfg.max_duration_s):
        return None
    if (e - s + 1) < min_swing_frames:
        return None
    if peak_pose < float(cfg.min_peak_pose_speed_px_s):
        return None

    xs = np.asarray(wrist_x[s : e + 1], dtype=float)
    ys = np.asarray(wrist_y[s : e + 1], dtype=float)
    finite = np.isfinite(xs) & np.isfinite(ys)
    if finite.sum() < int(max(cfg.pose_dense_min_active_frames + 2, 5)):
        return None
    scale = max(float(np.nanmedian(body_scale[s : e + 1])), 1.0)
    excursion = float(np.hypot(np.nanmax(xs) - np.nanmin(xs), np.nanmax(ys) - np.nanmin(ys))) / scale
    if excursion < float(cfg.pose_takeaway_disp_norm_min):
        return None

    score = peak_pose * (1.0 + excursion)
    return (s, e, score)


def _pose_dense_windows(
    seq: SwingSeq,
    wrist_x: np.ndarray,
    wrist_y: np.ndarray,
    wrist_sp: np.ndarray,
    body_scale: np.ndarray,
    address_runs: List[Tuple[int, int]],
    cfg: SegmentConfig,
) -> List[Tuple[int, int, float]]:
    if not cfg.pose_dense_enabled or wrist_sp.size == 0:
        return []

    dense_thr = max(
        float(cfg.pose_dense_speed_floor_px_s),
        float(np.quantile(wrist_sp, cfg.pose_dense_speed_quantile)) if wrist_sp.size else 0.0,
    )
    active = wrist_sp >= dense_thr
    runs = [(s, e) for s, e in _runs(active) if (e - s + 1) >= int(cfg.pose_dense_min_active_frames)]
    runs = _merge(runs, int(cfg.pose_dense_merge_gap_frames))

    out: List[Tuple[int, int, float]] = []
    for run_idx, (active_s, active_e) in enumerate(runs):
        search_end = runs[run_idx + 1][0] - 1 if run_idx + 1 < len(runs) else (len(wrist_sp) - 1)
        recent_address = _find_recent_address_run(address_runs, active_s, cfg)
        finalized = _pose_dense_window(
            seq=seq,
            active_s=active_s,
            active_e=active_e,
            search_end=search_end,
            wrist_x=wrist_x,
            wrist_y=wrist_y,
            wrist_sp=wrist_sp,
            body_scale=body_scale,
            cfg=cfg,
            recent_address=recent_address,
        )
        if finalized is not None:
            out.append(finalized)
    return out


def _pose_continuous_peak_windows(
    seq: SwingSeq,
    wrist_x: np.ndarray,
    wrist_y: np.ndarray,
    wrist_sp: np.ndarray,
    body_scale: np.ndarray,
    address_runs: List[Tuple[int, int]],
    cfg: SegmentConfig,
    *,
    peak_quantile_override: Optional[float] = None,
) -> List[Tuple[int, int, float]]:
    if wrist_sp.size < 3:
        return []

    fps = float(seq.meta.fps or 30.0)
    peak_quantile = float(cfg.continuous_peak_quantile if peak_quantile_override is None else peak_quantile_override)
    peak_thr = max(
        float(cfg.continuous_peak_floor_px_s),
        float(np.quantile(wrist_sp, peak_quantile)) if wrist_sp.size else 0.0,
    )
    min_gap_frames = max(int(round(float(cfg.continuous_peak_min_gap_s) * fps)), 1)

    candidates: List[int] = []
    for idx in range(1, len(wrist_sp) - 1):
        val = float(wrist_sp[idx])
        if val < peak_thr:
            continue
        if val >= float(wrist_sp[idx - 1]) and val >= float(wrist_sp[idx + 1]):
            candidates.append(idx)

    peaks: List[int] = []
    for idx in candidates:
        if not peaks or idx - peaks[-1] >= min_gap_frames:
            peaks.append(idx)
        elif wrist_sp[idx] > wrist_sp[peaks[-1]]:
            peaks[-1] = idx

    out: List[Tuple[int, int, float]] = []
    for peak_idx in peaks:
        low_thr = max(float(cfg.pose_speed_floor_px_s), float(wrist_sp[peak_idx]) * float(cfg.continuous_low_speed_frac))
        start = peak_idx
        cooldown = 0
        while start > 0:
            start -= 1
            if wrist_sp[start] <= low_thr:
                cooldown += 1
                if cooldown >= int(max(cfg.continuous_cooldown_run, 3)):
                    start += cooldown
                    break
            else:
                cooldown = 0

        end = peak_idx
        cooldown = 0
        while end + 1 < len(wrist_sp):
            end += 1
            if wrist_sp[end] <= low_thr:
                cooldown += 1
                if cooldown >= int(max(cfg.continuous_cooldown_run, 3)):
                    end -= cooldown
                    break
            else:
                cooldown = 0

        if cfg.continuous_anchor_to_address:
            recent_address = _find_recent_address_run(address_runs, start, cfg)
            if recent_address is not None:
                start = min(start, int(recent_address[0]))

        s = max(0, int(start) - int(cfg.pad_frames))
        e = min(len(wrist_sp) - 1, int(end) + int(max(cfg.pad_frames // 2, 2)))
        dur = float(e - s) / max(fps, 1e-6)
        if dur < float(cfg.continuous_min_duration_s) or dur > float(cfg.max_duration_s):
            continue
        if (e - s + 1) < int(cfg.continuous_min_swing_frames):
            continue

        xs = np.asarray(wrist_x[s : e + 1], dtype=float)
        ys = np.asarray(wrist_y[s : e + 1], dtype=float)
        finite = np.isfinite(xs) & np.isfinite(ys)
        if finite.sum() < 5:
            continue
        scale = max(float(np.nanmedian(body_scale[s : e + 1])), 1.0)
        excursion = float(np.hypot(np.nanmax(xs) - np.nanmin(xs), np.nanmax(ys) - np.nanmin(ys))) / scale
        if excursion < float(cfg.pose_takeaway_disp_norm_min):
            continue

        score = float(wrist_sp[peak_idx]) * (1.0 + excursion)
        out.append((s, e, score))

    return out


def _pose_progression_window(
    seq: SwingSeq,
    addr_s: int,
    addr_e: int,
    next_addr_s: int,
    wrist_x: np.ndarray,
    wrist_y: np.ndarray,
    wrist_sp: np.ndarray,
    body_scale: np.ndarray,
    cfg: SegmentConfig,
) -> Optional[Tuple[int, int, float]]:
    fps = float(seq.meta.fps or 30.0)
    if addr_e + 1 >= len(wrist_sp):
        return None

    search_end = min(next_addr_s, len(wrist_sp) - 1)
    if search_end <= addr_e + 1:
        return None

    addr_x_slice = np.asarray(wrist_x[addr_s : addr_e + 1], dtype=float)
    addr_y_slice = np.asarray(wrist_y[addr_s : addr_e + 1], dtype=float)
    finite_addr = np.isfinite(addr_x_slice) & np.isfinite(addr_y_slice)
    if not finite_addr.any():
        return None
    addr_x = float(np.nanmedian(addr_x_slice[finite_addr]))
    addr_y = float(np.nanmedian(addr_y_slice[finite_addr]))
    if not (np.isfinite(addr_x) and np.isfinite(addr_y)):
        return None

    pose_thr = max(
        float(cfg.pose_speed_floor_px_s),
        float(np.quantile(wrist_sp, cfg.pose_speed_quantile)) if wrist_sp.size else 0.0,
    )
    takeaway_speed_thr = max(float(cfg.pose_speed_floor_px_s), pose_thr * 0.75)

    takeaway_idx = None
    for idx in range(addr_e + 1, search_end + 1):
        disp = float(np.hypot(wrist_x[idx] - addr_x, wrist_y[idx] - addr_y)) / max(float(body_scale[idx]), 1.0)
        rise = (addr_y - float(wrist_y[idx])) / max(float(body_scale[idx]), 1.0)
        if disp >= float(cfg.pose_takeaway_disp_norm_min) and rise >= 0.0 and wrist_sp[idx] >= takeaway_speed_thr:
            takeaway_idx = idx
            break
    if takeaway_idx is None:
        return None

    top_search_end = min(search_end, takeaway_idx + int(cfg.pose_top_search_frames))
    top_local = int(np.argmin(wrist_y[takeaway_idx : top_search_end + 1])) + takeaway_idx
    top_rise = (addr_y - float(wrist_y[top_local])) / max(float(body_scale[top_local]), 1.0)
    if top_rise < float(cfg.pose_top_rise_norm_min):
        return None

    peak_idx = int(np.argmax(wrist_sp[top_local : search_end + 1])) + top_local
    if peak_idx <= top_local:
        return None

    pre_top_path = float(
        np.nansum(
            np.hypot(
                np.diff(wrist_x[addr_s : top_local + 1]),
                np.diff(wrist_y[addr_s : top_local + 1]),
            )
        )
    ) / max(float(np.nanmedian(body_scale[addr_s : top_local + 1])), 1.0)
    top_to_peak_path = float(
        np.nansum(
            np.hypot(
                np.diff(wrist_x[top_local : peak_idx + 1]),
                np.diff(wrist_y[top_local : peak_idx + 1]),
            )
        )
    ) / max(float(np.nanmedian(body_scale[top_local : peak_idx + 1])), 1.0)
    if pre_top_path < float(cfg.min_pre_top_path_body_scale):
        return None
    if (peak_idx - top_local) < int(cfg.min_top_to_peak_frames) or top_to_peak_path < float(cfg.min_top_to_peak_path_body_scale):
        return None

    low_thr = max(float(cfg.pose_speed_floor_px_s), float(np.max(wrist_sp[top_local : search_end + 1])) * 0.4)
    follow_end = search_end
    cooldown_run = 0
    for idx in range(peak_idx + 1, search_end + 1):
        if wrist_sp[idx] <= low_thr:
            cooldown_run += 1
            if cooldown_run >= int(max(cfg.follow_cooldown_run, 4)):
                follow_end = idx - cooldown_run + 1
                break
        else:
            cooldown_run = 0

    post_peak_path = 0.0
    if follow_end > peak_idx:
        post_peak_path = float(
            np.nansum(
                np.hypot(
                    np.diff(wrist_x[peak_idx : follow_end + 1]),
                    np.diff(wrist_y[peak_idx : follow_end + 1]),
                )
            )
        ) / max(float(np.nanmedian(body_scale[peak_idx : follow_end + 1])), 1.0)
    if (follow_end - peak_idx) < int(cfg.min_post_peak_frames):
        return None
    if post_peak_path < float(cfg.pose_follow_path_body_scale):
        return None

    post_peak = wrist_sp[peak_idx + 1 : follow_end + 1]
    slow_frac = float(np.mean(post_peak <= 0.6 * max(float(wrist_sp[peak_idx]), 1.0))) if post_peak.size else 0.0
    if slow_frac < float(cfg.min_post_peak_slow_frac):
        return None

    s = max(0, int(addr_s) - int(cfg.pad_frames))
    e = min(len(wrist_sp) - 1, int(follow_end) + int(max(cfg.pad_frames // 2, 2)))
    dur = float(e - s) / max(fps, 1e-6)
    if dur < float(cfg.min_duration_s) or dur > float(cfg.max_duration_s):
        return None
    if (e - s + 1) < int(cfg.min_swing_frames):
        return None
    peak_pose = float(np.max(wrist_sp[s : e + 1])) if wrist_sp.size else 0.0
    if peak_pose < float(cfg.min_peak_pose_speed_px_s):
        return None

    score = peak_pose * (1.0 + pre_top_path + top_to_peak_path + post_peak_path)
    return (s, e, score)


def _finalize_swing_window(
    seq: SwingSeq,
    start: int,
    peak_idx: int,
    stop_idx: int,
    club_sp: np.ndarray,
    pose_sp: np.ndarray,
    vis: np.ndarray,
    cfg: SegmentConfig,
) -> Optional[Tuple[int, int, float]]:
    n = seq.n_frames()
    s = max(0, int(start) - int(cfg.pad_frames))
    e = min(n - 1, int(stop_idx) + int(max(cfg.pad_frames // 2, 2)))
    if e <= s:
        return None

    fps = float(seq.meta.fps or 30.0)
    dur = float(e - s) / max(fps, 1e-6)
    if dur < float(cfg.min_duration_s) or dur > float(cfg.max_duration_s):
        return None
    if (e - s + 1) < int(cfg.min_swing_frames):
        return None

    peak = float(np.max(club_sp[s : e + 1])) if club_sp.size else 0.0
    if peak < float(cfg.min_peak_speed_px_s):
        return None

    vis_frac = float(np.mean(vis[s : e + 1])) if vis.size else 0.0
    if vis_frac < float(max(cfg.min_club_visible_frac * 0.7, 0.12)):
        return None

    if not _passes_arc_confirmation(seq, s, e, cfg):
        return None

    progression_ok, progression_metrics = _passes_swing_progression(seq, s, e, club_sp, cfg)
    if not progression_ok:
        return None

    if cfg.require_post_top_motion and seq.club_kpts_px:
        head_y = np.full(e - s + 1, np.nan, dtype=float)
        head_x = np.full(e - s + 1, np.nan, dtype=float)
        for local_idx, frame_idx in enumerate(range(s, e + 1)):
            if frame_idx >= len(seq.club_kpts_px):
                continue
            frm = seq.club_kpts_px[frame_idx]
            if not frm:
                continue
            try:
                head_x[local_idx] = float(frm[CLUB_KPT_HEAD][0])
                head_y[local_idx] = float(frm[CLUB_KPT_HEAD][1])
            except Exception:
                continue

        finite = np.isfinite(head_x) & np.isfinite(head_y)
        if finite.sum() >= 5:
            pts = np.column_stack([head_x[finite], head_y[finite]])
            finite_idx = np.flatnonzero(finite)
            top_pos = int(np.argmin(pts[:, 1]))
            top_local = int(finite_idx[top_pos])
            if top_local >= (len(head_y) - int(cfg.min_post_top_frames)):
                return None
            post_pts = pts[top_pos:]
            if len(post_pts) >= 2:
                post_path = float(np.sum(np.linalg.norm(np.diff(post_pts, axis=0), axis=1)))
                if post_path / max(_median_body_scale(seq, s, e), 1.0) < float(cfg.min_post_top_path_body_scale):
                    return None

    follow_score = _followthrough_score(seq, s, e, club_sp, cfg)
    motion_score = float(np.max(np.maximum(club_sp[s : e + 1], pose_sp[s : e + 1] if pose_sp.size else 0.0)))
    score = _window_score(seq, s, e, club_sp)
    progression_score = min(
        progression_metrics.get("post_peak_path_body_scale", 0.0) + progression_metrics.get("top_to_peak_path_body_scale", 0.0),
        0.6,
    )
    score *= 0.7 + 0.45 * follow_score + 0.35 * progression_score
    score += 0.05 * motion_score

    if score < float(cfg.min_window_score * 0.55):
        return None

    return (s, e, score)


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

    use_pose_primary = str(cfg.primary_signal).strip().lower() == "pose"
    pose_regime = "unknown"
    pose_regime_metrics: Dict[str, float] = {}
    if use_pose_primary and cfg.pose_adaptive_routing:
        pose_regime, pose_regime_metrics = _infer_pose_video_regime(seq, cfg)

    hand_gate = _hand_gate_mask(seq, cfg)
    xs, ys, vis = _clubhead_xy(seq, valid_mask=hand_gate)
    vis_frac = float(np.mean(vis)) if n else 0.0
    if not use_pose_primary and vis_frac < cfg.min_club_visible_frac:
        return [], {
            "reason": "insufficient_club_detections",
            "club_visible_frac": vis_frac,
            "hand_gate_keep_frac": float(np.mean(hand_gate)) if hand_gate.size else 0.0,
        }

    fps = float(seq.meta.fps or 0.0) or 30.0
    club_sp = _speed_px_s(xs, ys, fps)
    address_mask = _address_mask(seq, cfg, club_sp, hand_gate)
    pose_sp = _pose_speed_px_s(seq) if (cfg.use_pose_motion and seq.pose_lms) else np.zeros(n, dtype=float)
    thr = max(
        float(cfg.speed_floor_px_s),
        float(np.quantile(club_sp, cfg.speed_quantile)) if club_sp.size else 0.0,
    )
    pose_thr = max(
        float(cfg.pose_speed_floor_px_s),
        float(np.quantile(pose_sp, cfg.pose_speed_quantile)) if pose_sp.size else 0.0,
    ) if pose_sp.size else 0.0

    address_runs = [(s, e) for s, e in _runs(address_mask) if (e - s + 1) >= int(cfg.address_min_run)]
    padded: List[Tuple[int, int]] = []
    padded_scores: List[float] = []

    if use_pose_primary:
        wrist_x, wrist_y, wrist_vis = _wrist_centroid_xy(seq)
        wrist_sp = _speed_px_s(wrist_x, wrist_y, fps)
        body_scale = _body_scale_series(seq)
        for run_idx, (addr_s, addr_e) in enumerate(address_runs):
            next_addr_s = address_runs[run_idx + 1][0] if run_idx + 1 < len(address_runs) else (n - 1)
            finalized = _pose_progression_window(
                seq=seq,
                addr_s=addr_s,
                addr_e=addr_e,
                next_addr_s=next_addr_s,
                wrist_x=wrist_x,
                wrist_y=wrist_y,
                wrist_sp=wrist_sp,
                body_scale=body_scale,
                cfg=cfg,
            )
            if finalized is None:
                continue
            s2, e2, score = finalized
            padded.append((s2, e2))
            padded_scores.append(score)

        allow_dense_pose = bool(cfg.pose_dense_enabled)
        if cfg.pose_adaptive_routing:
            if pose_regime == "single":
                allow_dense_pose = not padded
            elif pose_regime == "cut":
                allow_dense_pose = True
            elif pose_regime == "continuous":
                allow_dense_pose = False
        if pose_regime == "continuous" and cfg.pose_adaptive_routing:
            continuous_peak_quantile = float(cfg.continuous_peak_quantile)
            if float(pose_regime_metrics.get("jump_per_min", 0.0)) >= float(cfg.continuous_busy_jump_per_min_thr):
                continuous_peak_quantile = float(cfg.continuous_busy_peak_quantile)
            for s2, e2, score in _pose_continuous_peak_windows(
                seq=seq,
                wrist_x=wrist_x,
                wrist_y=wrist_y,
                wrist_sp=wrist_sp,
                body_scale=body_scale,
                address_runs=address_runs,
                cfg=cfg,
                peak_quantile_override=continuous_peak_quantile,
            ):
                padded.append((s2, e2))
                padded_scores.append(score)
        elif allow_dense_pose:
            for s2, e2, score in _pose_dense_windows(
                seq=seq,
                wrist_x=wrist_x,
                wrist_y=wrist_y,
                wrist_sp=wrist_sp,
                body_scale=body_scale,
                address_runs=address_runs,
                cfg=cfg,
            ):
                padded.append((s2, e2))
                padded_scores.append(score)

        if not padded:
            return [], {
                "reason": "no_pose_windows",
                "club_visible_frac": vis_frac,
                "hand_gate_keep_frac": float(np.mean(hand_gate)) if hand_gate.size else 0.0,
                "address_keep_frac": float(np.mean(address_mask)) if address_mask.size else 0.0,
            }
    elif address_runs:
        for run_idx, (addr_s, addr_e) in enumerate(address_runs):
            next_addr_s = address_runs[run_idx + 1][0] if run_idx + 1 < len(address_runs) else (n - 1)
            takeaway_idx = _takeaway_start_idx(club_sp, pose_sp, vis, addr_e, next_addr_s, cfg)
            if takeaway_idx is None:
                continue

            low_motion_thr = max(thr * 0.35, float(cfg.speed_floor_px_s) * 0.65)

            peak_idx = takeaway_idx
            stop_idx = min(n - 1, max(takeaway_idx + int(cfg.min_swing_frames), addr_e + int(cfg.address_lookback_frames)))
            cooldown_run = 0

            for idx in range(takeaway_idx, min(next_addr_s, n - 1) + 1):
                if club_sp[idx] >= club_sp[peak_idx]:
                    peak_idx = idx
                active_now = bool(club_sp[idx] >= low_motion_thr)
                if pose_sp.size:
                    active_now = active_now or bool(pose_sp[idx] >= max(pose_thr * 0.55, float(cfg.pose_speed_floor_px_s)))
                if idx <= peak_idx + 2:
                    cooldown_run = 0
                    stop_idx = idx
                    continue
                if active_now:
                    cooldown_run = 0
                    stop_idx = idx
                else:
                    cooldown_run += 1
                    if cooldown_run >= int(max(cfg.follow_cooldown_run, 5)):
                        stop_idx = idx - cooldown_run + 1
                        break
                    stop_idx = idx

            finalized = _finalize_swing_window(
                seq=seq,
                start=addr_s,
                peak_idx=peak_idx,
                stop_idx=stop_idx,
                club_sp=club_sp,
                pose_sp=pose_sp,
                vis=vis,
                cfg=cfg,
            )
            if finalized is None:
                continue
            s2, e2, score = finalized
            padded.append((s2, e2))
            padded_scores.append(score)
    else:
        active = club_sp >= thr
        if pose_sp.size:
            active = active | (pose_sp >= pose_thr)

        wins = _merge(_runs(active), cfg.merge_gap_frames)
        for s, e in wins:
            finalized = _finalize_swing_window(
                seq=seq,
                start=s,
                peak_idx=int(np.argmax(club_sp[s : e + 1])) + s,
                stop_idx=e,
                club_sp=club_sp,
                pose_sp=pose_sp,
                vis=vis,
                cfg=cfg,
            )
            if finalized is None:
                continue
            s2, e2, score = finalized
            padded.append((s2, e2))
            padded_scores.append(score)

    dense_pose_mode = bool(
        use_pose_primary
        and cfg.pose_dense_enabled
        and vis_frac < float(cfg.min_club_visible_frac)
        and (not cfg.pose_adaptive_routing or pose_regime == "cut")
    )
    collapse_cooldown = 0 if dense_pose_mode else int(cfg.same_swing_cooldown_frames)
    min_gap_frames = 0 if dense_pose_mode else int(cfg.min_gap_between_swings_frames)

    if padded_scores:
        if dense_pose_mode:
            padded, padded_scores = _dedupe_overlapping_windows(padded, padded_scores, cfg)
        padded = _collapse_nearby_windows(padded, padded_scores, collapse_cooldown)
        padded_scores = [_window_score(seq, s, e, club_sp) for s, e in padded]

    if min_gap_frames > 0:
        filtered: List[Tuple[int, int]] = []
        filtered_scores: List[float] = []
        for (s, e), score in sorted(zip(padded, padded_scores), key=lambda x: x[0][0]):
            if not filtered or s - filtered[-1][1] >= min_gap_frames:
                filtered.append((s, e))
                filtered_scores.append(score)
            elif score > filtered_scores[-1]:
                filtered[-1] = (s, e)
                filtered_scores[-1] = score
        padded = filtered
        padded_scores = filtered_scores

    if collapse_cooldown > 0:
        padded = _collapse_nearby_windows(padded, padded_scores, collapse_cooldown)

    meta = {
        "primary_signal": cfg.primary_signal,
        "club_visible_frac": vis_frac,
        "threshold_px_s": float(thr),
        "speed_quantile": cfg.speed_quantile,
        "speed_floor_px_s": cfg.speed_floor_px_s,
        "use_pose_motion": cfg.use_pose_motion,
        "pose_speed_quantile": cfg.pose_speed_quantile,
        "pose_speed_floor_px_s": cfg.pose_speed_floor_px_s,
        "min_peak_pose_speed_px_s": cfg.min_peak_pose_speed_px_s,
        "require_grip_near_hands": cfg.require_grip_near_hands,
        "grip_kpt_index": cfg.grip_kpt_index,
        "hand_gate_radius_scale": cfg.hand_gate_radius_scale,
        "hand_gate_min_radius_px": cfg.hand_gate_min_radius_px,
        "hand_gate_keep_frac": float(np.mean(hand_gate)) if hand_gate.size else 0.0,
        "address_keep_frac": float(np.mean(address_mask)) if address_mask.size else 0.0,
        "min_gap_between_swings_frames": cfg.min_gap_between_swings_frames,
        "same_swing_cooldown_frames": cfg.same_swing_cooldown_frames,
        "min_window_score": cfg.min_window_score,
        "require_arc_confirmation": cfg.require_arc_confirmation,
        "min_heading_span_deg": cfg.min_heading_span_deg,
        "min_path_to_chord_ratio": cfg.min_path_to_chord_ratio,
        "min_arc_path_body_scale": cfg.min_arc_path_body_scale,
        "require_address_setup": cfg.require_address_setup,
        "address_min_run": cfg.address_min_run,
        "address_merge_gap_frames": cfg.address_merge_gap_frames,
        "address_lookback_frames": cfg.address_lookback_frames,
        "address_ankle_disp_norm_max": cfg.address_ankle_disp_norm_max,
        "address_wrist_disp_norm_max": cfg.address_wrist_disp_norm_max,
        "address_club_disp_norm_max": cfg.address_club_disp_norm_max,
        "address_require_club_down": cfg.address_require_club_down,
        "address_min_downshaft_frac": cfg.address_min_downshaft_frac,
        "address_head_below_wrists_norm_min": cfg.address_head_below_wrists_norm_min,
        "require_follow_cooldown": cfg.require_follow_cooldown,
        "follow_cooldown_run": cfg.follow_cooldown_run,
        "follow_motion_disp_norm_max": cfg.follow_motion_disp_norm_max,
        "require_followthrough_signature": cfg.require_followthrough_signature,
        "followthrough_run": cfg.followthrough_run,
        "followthrough_slow_speed_frac": cfg.followthrough_slow_speed_frac,
        "followthrough_downward_disp_norm_min": cfg.followthrough_downward_disp_norm_min,
        "followthrough_below_shoulders_norm_min": cfg.followthrough_below_shoulders_norm_min,
        "require_post_top_motion": cfg.require_post_top_motion,
        "min_post_top_frames": cfg.min_post_top_frames,
        "min_post_top_path_body_scale": cfg.min_post_top_path_body_scale,
        "require_swing_progression": cfg.require_swing_progression,
        "min_pre_top_frames": cfg.min_pre_top_frames,
        "min_pre_top_path_body_scale": cfg.min_pre_top_path_body_scale,
        "min_top_to_peak_frames": cfg.min_top_to_peak_frames,
        "min_top_to_peak_path_body_scale": cfg.min_top_to_peak_path_body_scale,
        "min_post_peak_frames": cfg.min_post_peak_frames,
        "min_post_peak_path_body_scale": cfg.min_post_peak_path_body_scale,
        "min_post_peak_slow_frac": cfg.min_post_peak_slow_frac,
        "pose_takeaway_disp_norm_min": cfg.pose_takeaway_disp_norm_min,
        "pose_top_rise_norm_min": cfg.pose_top_rise_norm_min,
        "pose_top_search_frames": cfg.pose_top_search_frames,
        "pose_follow_path_body_scale": cfg.pose_follow_path_body_scale,
        "pose_dense_enabled": cfg.pose_dense_enabled,
        "pose_dense_speed_quantile": cfg.pose_dense_speed_quantile,
        "pose_dense_speed_floor_px_s": cfg.pose_dense_speed_floor_px_s,
        "pose_dense_min_active_frames": cfg.pose_dense_min_active_frames,
        "pose_dense_merge_gap_frames": cfg.pose_dense_merge_gap_frames,
        "pose_dense_low_speed_frac": cfg.pose_dense_low_speed_frac,
        "pose_dense_cooldown_run": cfg.pose_dense_cooldown_run,
        "pose_dense_min_swing_frames": cfg.pose_dense_min_swing_frames,
        "pose_dense_min_duration_s": cfg.pose_dense_min_duration_s,
        "pose_dense_dedupe_enabled": cfg.pose_dense_dedupe_enabled,
        "pose_dense_dedupe_iou": cfg.pose_dense_dedupe_iou,
        "pose_dense_dedupe_overlap_frac": cfg.pose_dense_dedupe_overlap_frac,
        "pose_adaptive_routing": cfg.pose_adaptive_routing,
        "pose_video_regime": pose_regime,
        "pose_regime_metrics": pose_regime_metrics,
        "continuous_peak_quantile": cfg.continuous_peak_quantile,
        "continuous_peak_floor_px_s": cfg.continuous_peak_floor_px_s,
        "continuous_peak_min_gap_s": cfg.continuous_peak_min_gap_s,
        "continuous_low_speed_frac": cfg.continuous_low_speed_frac,
        "continuous_cooldown_run": cfg.continuous_cooldown_run,
        "continuous_min_swing_frames": cfg.continuous_min_swing_frames,
        "continuous_min_duration_s": cfg.continuous_min_duration_s,
        "continuous_anchor_to_address": cfg.continuous_anchor_to_address,
        "continuous_busy_jump_per_min_thr": cfg.continuous_busy_jump_per_min_thr,
        "continuous_busy_peak_quantile": cfg.continuous_busy_peak_quantile,
        "dense_pose_mode": dense_pose_mode,
        "windows": [{"start": int(s), "end": int(e)} for s, e in padded],
    }
    return padded, meta


def window_motion_score(club_kpts_px, s, e, kp_idx=0):
    """
    club_kpts_px: list[None | [[x,y],[x,y],[x,y]]]
    Use one keypoint (kp_idx) as a proxy (or average all 3 if you want).
    Returns median per-frame speed in pixels/frame.
    """
    if not club_kpts_px:
        return 0.0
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

def drop_tail_pose_windows(wins, seq, gap_frames=2, speed_thr=6.0):
    """
    speed_thr in px/frame: tune per resolution.
    Start with 6–10 for 1080x1920 portrait.
    Now also considers pose motion.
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
        club_score = window_motion_score(seq.club_kpts_px, s, e)
        pose_score = 0.0
        if seq.pose_lms:
            pose_sp = _pose_speed_px_s(seq)
            pose_score = float(np.mean(pose_sp[s:e+1])) if e+1 <= len(pose_sp) else 0.0
        # If it starts right after and both club and pose motion are low, it's likely just pose/recoil
        if gap <= gap_frames and club_score < speed_thr and pose_score < speed_thr:
            continue
        kept.append((s, e))
    return kept
