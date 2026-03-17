"""
Overlay rendering for SwingSeq + computed indices.

Minimal version:
- phase bars (if indices/extra has phase_bounds)
- apex dot (if indices has apex_idx)
- path cone (if indices has peak_speed_idx + seq.extra['exit_heading_std_postimpact'] if present)

You can extend this later to draw:
- hip/shoulder lines from pose
- spine angle annotations
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Optional
import cv2
import numpy as np

from src.dataio.schema import SwingSeq

COLOR = (255, 255, 255)
CLUB_COLORS = [
    (0, 128, 255),   # grip
    (0, 200, 0),     # heel
    (0, 255, 255),   # clubhead
]

def _draw_swing_window_bar(img, frame_idx: int, windows: List[Tuple[int, int]]):
    """
    Draws a top bar when frame_idx is inside any (start,end) window.
    """
    if not windows:
        return
    h, w = img.shape[:2]
    y0, bar_h = 28, 6  # below phase bar if you show both
    inside = False
    for (s, e) in windows:
        if s <= frame_idx <= e:
            inside = True
            break
    if inside:
        x0, x1 = 10, w - 10
        cv2.rectangle(img, (x0, y0), (x1, y0 + bar_h), COLOR, -1)
        cv2.putText(img, "SWING", (x0, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _get_windows_from_seq(seq: SwingSeq) -> List[Tuple[int, int]]:
    """
    Reads segmentation windows from seq.extra['segmentation']['windows'] if present.
    Expected format: {"windows":[{"start":int,"end":int},...]}
    """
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
    if not seq.club_kpts_px or frame_idx >= len(seq.club_kpts_px):
        return

    frm = seq.club_kpts_px[frame_idx]
    if not frm:
        cv2.putText(img, "club: none", (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)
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
    cv2.putText(img, "club: detected", (10, img.shape[0] - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _draw_frame_label(img, frame_idx: int):
    cv2.putText(img, f"frame {frame_idx}", (10, img.shape[0] - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def render_overlay_from_seq(
    seq: SwingSeq,
    indices: Dict,
    overlay_markers: List[str],
    out_path: str,
    *,
    video_path: Optional[str] = None,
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

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    # Build clubhead xs/ys from SwingSeq club_kpts_px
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

    # phase bounds: prefer indices, else seq.extra if present
    phase_bounds = indices.get("phase_bounds")
    if not phase_bounds:
        phase_bounds = (seq.extra or {}).get("phase_bounds", {}) or {}

    cone_std = float((seq.extra or {}).get("exit_heading_std_postimpact", 0.5) or 0.5)

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        if "phase_bars" in overlay_markers and phase_bounds:
            # normalize tuple/list values
            pb = {k: (int(v[0]), int(v[1])) for k, v in phase_bounds.items()}
            _draw_phase_bars(frame, frame_idx, pb)

        if "apex_dot" in overlay_markers:
            _draw_apex_dot(frame, xs, ys, apex_idx, frame_idx)

        if "path_cone" in overlay_markers:
            _draw_path_cone(frame, xs, ys, peak_idx, frame_idx, cone_std)

        if "swing_windows" in overlay_markers:
            windows = _get_windows_from_seq(seq)
            _draw_swing_window_bar(frame, frame_idx, windows)

        if "club_keypoints" in overlay_markers:
            _draw_club_keypoints(frame, seq, frame_idx)

        if "frame_label" in overlay_markers:
            _draw_frame_label(frame, frame_idx)

        out.write(frame)
        frame_idx += 1

    cap.release()
    out.release()
