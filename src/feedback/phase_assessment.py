from __future__ import annotations

from typing import Any, Dict, List, Optional
import math

import numpy as np

from src.dataio.schema import SwingSeq, slice_swingseq


def _is_finite(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


def _safe_float(x: Any) -> Optional[float]:
    return float(x) if _is_finite(x) else None


def _safe_std(x: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return float(np.std(x))


def _safe_median(x: np.ndarray) -> Optional[float]:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    return float(np.median(x))


def _diff(x: np.ndarray) -> np.ndarray:
    if x.size < 2:
        return np.zeros_like(x)
    out = np.empty_like(x)
    out[0] = 0.0
    out[1:] = x[1:] - x[:-1]
    return out


def _smooth(x: np.ndarray, win: int = 5) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if x.size == 0 or win <= 1:
        return x
    win = min(int(win), int(x.size))
    if win <= 1:
        return x
    kernel = np.ones(win, dtype=float) / float(win)
    return np.convolve(x, kernel, mode="same")


def _valid_pose_frame(frame: Any) -> bool:
    return frame is not None and isinstance(frame, list) and len(frame) == 33


def _lm_xy_px(frame: Any, idx: int, w: int, h: int, vis_thr: float = 0.2) -> Optional[np.ndarray]:
    if not _valid_pose_frame(frame):
        return None
    try:
        lm = frame[idx]
        x, y, vis = float(lm[0]), float(lm[1]), float(lm[3])
        if not np.isfinite(x) or not np.isfinite(y) or vis < float(vis_thr):
            return None
        return np.array([x * float(w), y * float(h)], dtype=float)
    except Exception:
        return None


def _collect_series_xy(seq: SwingSeq, idxs: List[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    good = np.zeros(n, dtype=bool)
    for i in range(n):
        frame = seq.pose_lms[i] if seq.pose_lms else None
        pts = []
        for idx in idxs:
            p = _lm_xy_px(frame, idx, seq.meta.w, seq.meta.h)
            if p is not None:
                pts.append(p)
        if not pts:
            continue
        arr = np.asarray(pts, dtype=float)
        xs[i] = float(np.mean(arr[:, 0]))
        ys[i] = float(np.mean(arr[:, 1]))
        good[i] = True
    return xs, ys, good


def _collect_line_angle(seq: SwingSeq, a_idx: int, b_idx: int) -> np.ndarray:
    n = seq.n_frames()
    out = np.full(n, np.nan, dtype=float)
    for i in range(n):
        frame = seq.pose_lms[i] if seq.pose_lms else None
        a = _lm_xy_px(frame, a_idx, seq.meta.w, seq.meta.h)
        b = _lm_xy_px(frame, b_idx, seq.meta.w, seq.meta.h)
        if a is None or b is None:
            continue
        out[i] = float(math.atan2(float(b[1] - a[1]), float(b[0] - a[0])))
    return out


def _span(start: int, end: int, n: int) -> Optional[Dict[str, int]]:
    start = max(0, min(int(start), n - 1))
    end = max(0, min(int(end), n - 1))
    if start > end:
        return None
    return {"start": int(start), "end": int(end)}


def _slice_visible_frac(mask: np.ndarray, start: int, end: int) -> float:
    if mask.size == 0:
        return 0.0
    start = max(0, min(int(start), len(mask) - 1))
    end = max(0, min(int(end), len(mask) - 1))
    if start > end:
        return 0.0
    return float(np.mean(mask[start : end + 1]))


def estimate_phase_assessment(seq: SwingSeq, feats: Dict[str, Any]) -> Dict[str, Any]:
    n = seq.n_frames()
    out: Dict[str, Any] = {
        "available": False,
        "confidence": None,
        "anchors": {},
        "windows": {},
        "measurements": {},
    }
    if n < 6 or not seq.pose_lms:
        return out

    wrist_x, wrist_y, wrist_ok = _collect_series_xy(seq, [15, 16])
    nose_x, nose_y, nose_ok = _collect_series_xy(seq, [0])
    hip_x, hip_y, hip_ok = _collect_series_xy(seq, [23, 24])
    shoulder_angle = _collect_line_angle(seq, 11, 12)
    lsh_x, _, lsh_ok = _collect_series_xy(seq, [11])
    rsh_x, _, rsh_ok = _collect_series_xy(seq, [12])
    shoulder_width = np.abs(rsh_x - lsh_x)
    body_scale = _safe_median(shoulder_width)

    if body_scale is None or body_scale <= 1.0:
        body_scale = float(min(seq.meta.w, seq.meta.h) * 0.15)
    if body_scale <= 1.0:
        return out

    wrist_x_f = wrist_x.copy()
    wrist_y_f = wrist_y.copy()
    for i in range(1, n):
        if not np.isfinite(wrist_x_f[i]) and np.isfinite(wrist_x_f[i - 1]):
            wrist_x_f[i] = wrist_x_f[i - 1]
        if not np.isfinite(wrist_y_f[i]) and np.isfinite(wrist_y_f[i - 1]):
            wrist_y_f[i] = wrist_y_f[i - 1]
    for i in range(n - 2, -1, -1):
        if not np.isfinite(wrist_x_f[i]) and np.isfinite(wrist_x_f[i + 1]):
            wrist_x_f[i] = wrist_x_f[i + 1]
        if not np.isfinite(wrist_y_f[i]) and np.isfinite(wrist_y_f[i + 1]):
            wrist_y_f[i] = wrist_y_f[i + 1]

    if not np.isfinite(wrist_x_f).any() or not np.isfinite(wrist_y_f).any():
        return out

    fps = float(seq.meta.fps or 30.0)
    dt = max(1.0 / max(fps, 1.0), 1e-3)
    speed = np.hypot(_diff(wrist_x_f), _diff(wrist_y_f)) / dt
    speed = _smooth(speed, win=5)
    speed_norm = speed / max(float(body_scale), 1.0)

    peak_speed = float(np.nanmax(speed_norm)) if np.isfinite(speed_norm).any() else 0.0
    if peak_speed <= 0.0:
        return out

    impact_idx = int(np.nanargmax(speed_norm))
    top_idx = int(np.nanargmin(wrist_y_f[: impact_idx + 1])) if impact_idx > 0 else 0
    move_thr = max(peak_speed * 0.22, 1.2)
    takeaway_idx = 0
    for i in range(0, max(top_idx, 1)):
        if speed_norm[i] >= move_thr:
            takeaway_idx = i
            break

    finish_idx = n - 1
    settle_thr = max(peak_speed * 0.18, 0.8)
    for i in range(n - 1, impact_idx, -1):
        if speed_norm[i] >= settle_thr:
            finish_idx = min(n - 1, i + 2)
            break

    if not (0 <= takeaway_idx <= top_idx <= impact_idx <= finish_idx < n):
        return out

    address_win = _span(0, max(0, takeaway_idx - 1), n)
    backswing_win = _span(takeaway_idx, top_idx, n)
    downswing_win = _span(min(top_idx + 1, impact_idx), impact_idx, n)
    follow_win = _span(min(impact_idx + 1, finish_idx), finish_idx, n)

    pose_visible = float(feats.get("pose_visible_frac", 0.0) or 0.0)
    anchor_conf = 1.0
    if top_idx <= takeaway_idx:
        anchor_conf *= 0.6
    if impact_idx <= top_idx:
        anchor_conf *= 0.6
    anchor_conf *= max(0.0, min(1.0, peak_speed / 6.0))

    window_masks = [wrist_ok | nose_ok | hip_ok, wrist_ok | lsh_ok | rsh_ok, wrist_ok | nose_ok | hip_ok, wrist_ok | nose_ok | hip_ok]
    windows = {}
    vis_fracs = []
    for name, win, mask in (
        ("address", address_win, window_masks[0]),
        ("backswing", backswing_win, window_masks[1]),
        ("downswing", downswing_win, window_masks[2]),
        ("follow", follow_win, window_masks[3]),
    ):
        if not win:
            continue
        vis = _slice_visible_frac(mask, win["start"], win["end"])
        vis_fracs.append(vis)
        windows[name] = {"start": win["start"], "end": win["end"], "confidence": round(float(vis), 4)}

    phase_conf = None
    if vis_fracs:
        phase_conf = round(float(np.mean(vis_fracs) * anchor_conf * max(0.4, pose_visible)), 4)

    def _win_slice(win: Optional[Dict[str, int]]) -> slice:
        if not win:
            return slice(0, 0)
        return slice(win["start"], win["end"] + 1)

    addr_sl = _win_slice(address_win)
    back_sl = _win_slice(backswing_win)
    down_sl = _win_slice(downswing_win)
    follow_sl = _win_slice(follow_win)

    baseline_shoulder = _safe_median(shoulder_angle[addr_sl])
    backswing_turn = None
    if baseline_shoulder is not None:
        back_angles = shoulder_angle[back_sl]
        back_angles = back_angles[np.isfinite(back_angles)]
        if back_angles.size:
            backswing_turn = float(np.max(np.abs(back_angles - baseline_shoulder)) * 180.0 / math.pi)

    downswing_head_x = _safe_std(nose_x[down_sl])
    downswing_head_y = _safe_std(nose_y[down_sl])
    downswing_hip_x = _safe_std(hip_x[down_sl])

    if downswing_head_x is not None:
        downswing_head_x /= float(seq.meta.w or 1)
    if downswing_head_y is not None:
        downswing_head_y /= float(seq.meta.h or 1)
    if downswing_hip_x is not None:
        downswing_hip_x /= float(seq.meta.w or 1)

    backswing_frames = None
    downswing_frames = None
    if backswing_win:
        backswing_frames = float(backswing_win["end"] - backswing_win["start"] + 1)
    if downswing_win:
        downswing_frames = float(downswing_win["end"] - downswing_win["start"] + 1)

    tempo_ratio = None
    if backswing_frames and downswing_frames:
        tempo_ratio = float(backswing_frames / max(downswing_frames, 1.0))

    completeness_parts = [
        1.0 if address_win else 0.0,
        1.0 if backswing_win else 0.0,
        1.0 if downswing_win else 0.0,
        1.0 if follow_win else 0.0,
    ]
    phase_completeness = float(np.mean(completeness_parts)) if completeness_parts else 0.0

    out["available"] = True
    out["confidence"] = phase_conf
    out["anchors"] = {
        "takeaway_idx": int(takeaway_idx),
        "top_idx": int(top_idx),
        "impact_idx": int(impact_idx),
        "finish_idx": int(finish_idx),
    }
    out["windows"] = windows
    out["measurements"] = {
        "backswing_frames": _safe_float(backswing_frames),
        "downswing_frames": _safe_float(downswing_frames),
        "tempo_ratio_bd_soft": _safe_float(tempo_ratio),
        "backswing_shoulder_turn_deg": _safe_float(backswing_turn),
        "downswing_head_stability_x_w": _safe_float(downswing_head_x),
        "downswing_head_stability_y_h": _safe_float(downswing_head_y),
        "downswing_hip_sway_x_w": _safe_float(downswing_hip_x),
        "phase_completeness": _safe_float(phase_completeness),
    }
    return out


def suggest_swing_focus_window(
    seq: SwingSeq,
    feats: Dict[str, Any],
    *,
    phase_assessment: Optional[Dict[str, Any]] = None,
    pad_pre_frames: int = 12,
    pad_post_frames: int = 12,
    min_trim_frames: int = 10,
    min_window_frames: int = 24,
) -> Optional[Dict[str, int]]:
    phase_assessment = phase_assessment or estimate_phase_assessment(seq, feats)
    if not phase_assessment.get("available"):
        return None

    windows = dict(phase_assessment.get("windows") or {})
    n = seq.n_frames()
    backswing = windows.get("backswing")
    follow = windows.get("follow")
    if not backswing or not follow:
        return None

    start = max(0, int(backswing["start"]) - int(pad_pre_frames))
    end = min(n - 1, int(follow["end"]) + int(pad_post_frames))
    if end <= start:
        return None

    if (end - start + 1) < int(min_window_frames):
        deficit = int(min_window_frames) - (end - start + 1)
        grow_pre = deficit // 2
        grow_post = deficit - grow_pre
        start = max(0, start - grow_pre)
        end = min(n - 1, end + grow_post)

    trim_front = int(start)
    trim_back = int((n - 1) - end)
    if max(trim_front, trim_back) < int(min_trim_frames):
        return None

    return {"start": int(start), "end": int(end)}


def focus_swing_seq(
    seq: SwingSeq,
    feats: Dict[str, Any],
    *,
    phase_assessment: Optional[Dict[str, Any]] = None,
    pad_pre_frames: int = 12,
    pad_post_frames: int = 12,
    min_trim_frames: int = 10,
    min_window_frames: int = 24,
) -> tuple[SwingSeq, Optional[Dict[str, int]]]:
    focus = suggest_swing_focus_window(
        seq,
        feats,
        phase_assessment=phase_assessment,
        pad_pre_frames=pad_pre_frames,
        pad_post_frames=pad_post_frames,
        min_trim_frames=min_trim_frames,
        min_window_frames=min_window_frames,
    )
    if not focus:
        return seq, None

    start = int(focus["start"])
    end = int(focus["end"])
    focused = slice_swingseq(seq, start, end)
    extra = dict(focused.extra or {})
    swing_mgr = dict(extra.get("swing_manager") or {})
    swing_mgr["window_start"] = start
    swing_mgr["window_end"] = end
    swing_mgr["focus_source"] = "feedback.phase_assessment"
    extra["swing_manager"] = swing_mgr
    focused.extra = extra
    return focused, {"start": start, "end": end}
