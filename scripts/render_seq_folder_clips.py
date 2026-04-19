from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import cv2
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json


COLOR = (255, 255, 255)
POSE_COLOR = (255, 255, 255)
POSE_KEYS = (11, 12, 15, 16, 23, 24, 27, 28)
POSE_EDGES = ((11, 12), (11, 23), (12, 24), (23, 24), (11, 15), (12, 16), (23, 27), (24, 28))


def _draw_frame_label(img, frame_idx: int) -> None:
    cv2.putText(img, f"frame {frame_idx}", (10, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _draw_pose_keypoints(img, seq, local_idx: int) -> None:
    if not seq.pose_lms or local_idx >= len(seq.pose_lms):
        return
    frm = seq.pose_lms[local_idx]
    if not frm:
        return

    pts: Dict[int, Tuple[int, int]] = {}
    for idx in POSE_KEYS:
        if idx >= len(frm):
            continue
        lm = frm[idx]
        try:
            x = int(round(float(lm[0]) * seq.meta.w))
            y = int(round(float(lm[1]) * seq.meta.h))
        except Exception:
            continue
        pts[idx] = (x, y)
        cv2.circle(img, (x, y), 4, POSE_COLOR, -1)

    for a, b in POSE_EDGES:
        if a in pts and b in pts:
            cv2.line(img, pts[a], pts[b], POSE_COLOR, 1, cv2.LINE_AA)


def _render_seq_clip(seq, video_path: Path, out_path: Path, markers: list[str]) -> None:
    slice_meta = (seq.extra or {}).get("slice") or {}
    start = int(slice_meta.get("start", 0))
    end = int(slice_meta.get("end", seq.n_frames() - 1))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or seq.meta.fps or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or seq.meta.w)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or seq.meta.h)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    source_idx = start
    local_idx = 0
    while source_idx <= end:
        ok, frame = cap.read()
        if not ok:
            break
        if "pose" in markers:
            _draw_pose_keypoints(frame, seq, local_idx)
        if "frame_label" in markers:
            _draw_frame_label(frame, source_idx)
        writer.write(frame)
        source_idx += 1
        local_idx += 1

    cap.release()
    writer.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pattern", default="*_seq.json")
    ap.add_argument("--markers", nargs="+", default=["frame_label", "pose"])
    args = ap.parse_args()

    seq_dir = Path(args.seq_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_paths = sorted(seq_dir.glob(args.pattern))
    if not seq_paths:
        raise SystemExit(f"[FATAL] No seq json files found in {seq_dir} matching {args.pattern}")

    for seq_path in seq_paths:
        seq = read_swingseq_json(seq_path, strict=True)
        out_path = out_dir / f"{seq_path.stem}.mp4"
        _render_seq_clip(seq, Path(args.video), out_path, args.markers)
        print(f"[OK] Overlay: {out_path}")


if __name__ == "__main__":
    main()
