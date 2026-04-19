"""
Overlay rendering for SwingSeq + computed indices.

Supports:
- phase bars
- swing window bars
- club keypoints
- pose keypoints + simple skeleton
- frame labels
- feedback summary panel
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional

import cv2
import numpy as np

from src.dataio.schema import SwingSeq

COLOR = (255, 255, 255)
CLUB_COLORS = [
    (0, 128, 255),
    (0, 200, 0),
    (0, 255, 255),
]
POSE_COLOR = (255, 180, 0)
POSE_LINK_COLOR = (120, 220, 255)

POSE_CONNECTIONS = [
    (11, 12),
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 23),
    (12, 24),
    (23, 24),
    (23, 25),
    (25, 27),
    (24, 26),
    (26, 28),
]


def _draw_swing_window_bar(img, frame_idx: int, windows: List[Tuple[int, int]]):
    if not windows:
        return
    h, w = img.shape[:2]
    y0, bar_h = 28, 6
    inside = any(s <= frame_idx <= e for (s, e) in windows)
    if inside:
        x0, x1 = 10, w - 10
        cv2.rectangle(img, (x0, y0), (x1, y0 + bar_h), COLOR, -1)
        cv2.putText(img, "SWING", (x0, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _get_windows_from_seq(seq: SwingSeq) -> List[Tuple[int, int]]:
    seg = (seq.extra or {}).get("segmentation") or {}
    wins = seg.get("windows") or []
    out: List[Tuple[int, int]] = []
    for w in wins:
        try:
            out.append((int(w["start"]), int(w["end"])))
        except Exception:
            pass
    return out


def _draw_phase_bars(img, frame_idx: int, phase_bounds: Dict[str, Tuple[int, int]]):
    h, w = img.shape[:2]
    y0, bar_h = 10, 6
    for name, (s, e) in phase_bounds.items():
        if s <= frame_idx <= e:
            x0 = 10
            x1 = w - 10
            cv2.rectangle(img, (x0, y0), (x1, y0 + bar_h), COLOR, -1)
            cv2.putText(img, name, (x0, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
            break


def _overlay_phase_bounds(seq: SwingSeq) -> Dict[str, Tuple[int, int]]:
    extra = dict(seq.extra or {})
    overlay_windows = dict(extra.get("overlay_phase_windows") or {})
    if overlay_windows:
        out: Dict[str, Tuple[int, int]] = {}
        for name, win in overlay_windows.items():
            try:
                out[str(name).title()] = (int(win["start"]), int(win["end"]))
            except Exception:
                continue
        if out:
            return out
    phase_bounds = extra.get("phase_bounds", {}) or {}
    return {k: (int(v[0]), int(v[1])) for k, v in phase_bounds.items()} if phase_bounds else {}


def _draw_apex_dot(img, xs, ys, apex_idx: int, frame_idx: int):
    if 0 <= apex_idx < len(xs) and frame_idx == apex_idx:
        x = int(xs[apex_idx])
        y = int(ys[apex_idx])
        cv2.circle(img, (x, y), 6, COLOR, 2)
        cv2.putText(img, "Apex", (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _draw_path_cone(img, xs, ys, peak_idx: int, frame_idx: int, cone_rad_std: float):
    if not (0 <= peak_idx < len(xs)):
        return
    if frame_idx < peak_idx:
        return
    x0 = int(xs[peak_idx])
    y0 = int(ys[peak_idx])
    j = min(len(xs) - 1, peak_idx + 3)
    vx = float(xs[j] - xs[peak_idx])
    vy = float(ys[j] - ys[peak_idx])
    base_ang = np.arctan2(vy, vx) if (vx or vy) else 0.0
    ang = float(cone_rad_std or 0.4)
    L = 80
    for sign in (-1, +1):
        ax = int(x0 + L * np.cos(base_ang + sign * ang))
        ay = int(y0 + L * np.sin(base_ang + sign * ang))
        cv2.line(img, (x0, y0), (ax, ay), COLOR, 1, cv2.LINE_AA)


def _draw_club_keypoints(img, seq: SwingSeq, frame_idx: int):
    y_text = 46
    x_text = max(10, img.shape[1] - 180)
    if not seq.club_kpts_px or frame_idx >= len(seq.club_kpts_px):
        cv2.putText(img, "club: unavailable", (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
        return
    frm = seq.club_kpts_px[frame_idx]
    if not frm:
        cv2.putText(img, "club: none", (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
        return
    pts = []
    for i, pt in enumerate(frm):
        try:
            x = int(round(float(pt[0])))
            y = int(round(float(pt[1])))
        except Exception:
            continue
        color = CLUB_COLORS[i % len(CLUB_COLORS)]
        cv2.circle(img, (x, y), 5, color, -1)
        cv2.putText(img, f"k{i}", (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        pts.append((x, y))
    if len(pts) >= 2:
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(img, a, b, COLOR, 1, cv2.LINE_AA)
    cv2.putText(img, "club: detected", (x_text, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _draw_pose_keypoints(img, seq: SwingSeq, frame_idx: int):
    if not seq.pose_lms or frame_idx >= len(seq.pose_lms):
        return
    frm = seq.pose_lms[frame_idx]
    if not frm or not isinstance(frm, list) or len(frm) != 33:
        return

    h, w = img.shape[:2]
    pts: Dict[int, Tuple[int, int]] = {}
    for idx, lm in enumerate(frm):
        try:
            x = float(lm[0]) * float(w)
            y = float(lm[1]) * float(h)
            vis = float(lm[3])
        except Exception:
            continue
        if not np.isfinite(x) or not np.isfinite(y) or vis < 0.2:
            continue
        px = int(round(x))
        py = int(round(y))
        pts[idx] = (px, py)
        cv2.circle(img, (px, py), 3, POSE_COLOR, -1)

    for a, b in POSE_CONNECTIONS:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], POSE_LINK_COLOR, 1, cv2.LINE_AA)


def _draw_frame_label(img, local_frame_idx: int, source_frame_idx: int):
    x_text = max(10, img.shape[1] - 180)
    cv2.putText(img, f"frame {source_frame_idx}", (x_text, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
    cv2.putText(img, f"local {local_frame_idx}", (x_text, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _wrap_feedback_lines(lines: List[str], max_chars: int = 42, max_lines: int = 6) -> List[str]:
    wrapped: List[str] = []
    for line in lines:
        remaining = (line or "").strip()
        if not remaining:
            continue
        while remaining:
            if len(remaining) <= max_chars:
                wrapped.append(remaining)
                break
            split_at = remaining.rfind(" ", 0, max_chars + 1)
            if split_at <= 0:
                split_at = max_chars
            wrapped.append(remaining[:split_at].rstrip())
            remaining = remaining[split_at:].lstrip()
            if len(wrapped) >= max_lines:
                return wrapped[:max_lines]
        if len(wrapped) >= max_lines:
            return wrapped[:max_lines]
    return wrapped[:max_lines]


def _draw_feedback_panel(img, feedback_lines: List[str]):
    if not feedback_lines:
        return
    feedback_lines = _wrap_feedback_lines(feedback_lines)
    if not feedback_lines:
        return
    pad = 10
    line_h = 18
    panel_w = min(img.shape[1] - 20, max(260, int(img.shape[1] * 0.84)))
    panel_h = pad * 2 + line_h * len(feedback_lines)
    x0 = (img.shape[1] - panel_w) // 2
    y0 = img.shape[0] - panel_h - 14
    overlay = img.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.62, img, 0.38, 0, img)
    y = y0 + pad + 14
    for line in feedback_lines:
        cv2.putText(img, line, (x0 + pad, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR, 1, cv2.LINE_AA)
        y += line_h


def _resolve_frame_range(seq: SwingSeq, cap: cv2.VideoCapture) -> Tuple[int, int]:
    n = seq.n_frames()
    extra = dict(seq.extra or {})
    swing_mgr = dict(extra.get("swing_manager") or {})
    slice_meta = dict(extra.get("slice") or {})

    start = 0
    end = max(n - 1, 0)
    if "start" in slice_meta and "end" in slice_meta:
        start = int(slice_meta["start"])
        end = int(slice_meta["end"])
    elif "window_start" in swing_mgr and "window_end" in swing_mgr:
        start = int(swing_mgr["window_start"])
        end = int(swing_mgr["window_end"])

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames > 0:
        start = max(0, min(start, total_frames - 1))
        end = max(start, min(end, total_frames - 1))
    return start, end


def render_overlay_from_seq(
    seq: SwingSeq,
    indices: Dict,
    overlay_markers: List[str],
    out_path: str,
    *,
    video_path: Optional[str] = None,
    feedback_lines: Optional[List[str]] = None,
):
    video_path = video_path or seq.meta.src
    if not video_path:
        raise ValueError("render_overlay_from_seq requires video_path (or seq.meta.src).")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or float(seq.meta.fps or 30)
    src_start, src_end = _resolve_frame_range(seq, cap)
    cap.set(cv2.CAP_PROP_POS_FRAMES, float(src_start))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    n = seq.n_frames()
    xs = np.full(n, np.nan, dtype=float)
    ys = np.full(n, np.nan, dtype=float)
    if seq.club_kpts_px:
        for i in range(min(n, len(seq.club_kpts_px))):
            frm = seq.club_kpts_px[i]
            if frm is None:
                continue
            try:
                head = frm[2]
                xs[i] = float(head[0])
                ys[i] = float(head[1])
            except Exception:
                continue

    apex_idx = int(indices.get("apex_idx", -1))
    peak_idx = int(indices.get("peak_speed_idx", -1))
    phase_bounds = _overlay_phase_bounds(seq)
    if not phase_bounds:
        phase_bounds = indices.get("phase_bounds")
    cone_std = float((seq.extra or {}).get("exit_heading_std_postimpact", 0.5) or 0.5)

    local_frame_idx = 0
    source_frame_idx = int(src_start)
    while source_frame_idx <= src_end and local_frame_idx < n:
        ok, frame = cap.read()
        if not ok:
            break

        if "phase_bars" in overlay_markers and phase_bounds:
            pb = {k: (int(v[0]), int(v[1])) for k, v in phase_bounds.items()}
            _draw_phase_bars(frame, local_frame_idx, pb)
        if "apex_dot" in overlay_markers:
            _draw_apex_dot(frame, xs, ys, apex_idx, local_frame_idx)
        if "path_cone" in overlay_markers:
            _draw_path_cone(frame, xs, ys, peak_idx, local_frame_idx, cone_std)
        if "swing_windows" in overlay_markers:
            windows = _get_windows_from_seq(seq)
            _draw_swing_window_bar(frame, local_frame_idx, windows)
        if "pose_keypoints" in overlay_markers:
            _draw_pose_keypoints(frame, seq, local_frame_idx)
        if "club_keypoints" in overlay_markers:
            _draw_club_keypoints(frame, seq, local_frame_idx)
        if "frame_label" in overlay_markers:
            _draw_frame_label(frame, local_frame_idx, source_frame_idx)
        if "feedback_panel" in overlay_markers:
            _draw_feedback_panel(frame, feedback_lines or [])

        out.write(frame)
        local_frame_idx += 1
        source_frame_idx += 1

    cap.release()
    out.release()
