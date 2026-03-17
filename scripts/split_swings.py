from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2

# Add project root to sys.path for module imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json


Window = Tuple[int, int]

COLOR = (255, 255, 255)
CLUB_COLORS = [
    (0, 128, 255),  # grip
    (0, 200, 0),    # heel
    (0, 255, 255),  # clubhead
]
POSE_COLOR = (255, 255, 255)
POSE_KEYS = (11, 12, 15, 16, 23, 24, 27, 28)
POSE_EDGES = ((11, 12), (11, 23), (12, 24), (23, 24), (11, 15), (12, 16), (23, 27), (24, 28))


def _load_windows(full_seq_json: Path) -> List[Window]:
    obj = json.loads(full_seq_json.read_text(encoding="utf-8"))
    seg = ((obj.get("extra") or {}).get("segmentation") or {})

    windows = None
    for key in ("windows_filtered", "windows", "wins", "frame_windows", "swing_windows"):
        if key in seg:
            windows = seg[key]
            break

    if windows is None:
        raise RuntimeError(
            f"Could not find segmentation windows in {full_seq_json}. "
            f"Available keys: {sorted(seg.keys())}"
        )

    out: List[Window] = []
    for item in windows:
        if isinstance(item, dict):
            out.append((int(item["start"]), int(item["end"])))
        else:
            out.append((int(item[0]), int(item[1])))
    return out


def _iter_selected(windows: Sequence[Window], only: Iterable[int] | None) -> List[Tuple[int, Window]]:
    indexed = list(enumerate(windows, start=1))
    if not only:
        return indexed
    wanted = set(int(x) for x in only)
    return [(idx, win) for idx, win in indexed if idx in wanted]


def split_video_by_windows(
    *,
    video_path: Path,
    windows: Sequence[Window],
    out_dir: Path,
    seq_json: Path | None = None,
    prefix: str = "swing",
    only: Iterable[int] | None = None,
    overlay_club: bool = False,
    overlay_pose: bool = False,
    overlay_frame_label: bool = False,
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    seq = read_swingseq_json(seq_json, strict=True) if seq_json is not None else None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    written: List[Path] = []
    for swing_idx, (start, end) in _iter_selected(windows, only):
        start = int(start)
        end = int(end)
        if end < start:
            continue

        out_path = out_dir / f"{prefix}_{swing_idx:03d}_frames_{start}_{end}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))

        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        frame_idx = start
        while frame_idx <= end:
            ok, frame = cap.read()
            if not ok:
                break
            if overlay_club and seq is not None:
                _draw_club_keypoints(frame, seq, frame_idx)
            if overlay_pose and seq is not None:
                _draw_pose_keypoints(frame, seq, frame_idx)
            if overlay_frame_label:
                _draw_frame_label(frame, frame_idx)
            writer.write(frame)
            frame_idx += 1

        writer.release()
        written.append(out_path)
        print(f"[OK] Wrote {out_path}")

    cap.release()
    return written


def _draw_club_keypoints(img, seq, frame_idx: int) -> None:
    if not seq.club_kpts_px or frame_idx >= len(seq.club_kpts_px):
        return

    frm = seq.club_kpts_px[frame_idx]
    if not frm:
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

    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(img, a, b, COLOR, 1, cv2.LINE_AA)


def _draw_frame_label(img, frame_idx: int) -> None:
    cv2.putText(img, f"frame {frame_idx}", (10, img.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR, 1, cv2.LINE_AA)


def _draw_pose_keypoints(img, seq, frame_idx: int) -> None:
    if not seq.pose_lms or frame_idx >= len(seq.pose_lms):
        return
    frm = seq.pose_lms[frame_idx]
    if not frm:
        return

    pts = {}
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Source video path")
    ap.add_argument("--full_seq_json", required=True, help="Full-sequence JSON with segmentation windows")
    ap.add_argument("--out_dir", required=True, help="Folder to write per-swing clips into")
    ap.add_argument("--prefix", default="swing", help="Output filename prefix")
    ap.add_argument("--only", nargs="*", type=int, help="Optional swing indices to export, e.g. --only 1 2 3")
    ap.add_argument("--overlay-club", action="store_true", help="Draw club keypoints into each exported clip")
    ap.add_argument("--overlay-pose", action="store_true", help="Draw pose landmarks into each exported clip")
    ap.add_argument("--overlay-frame-label", action="store_true", help="Draw source frame index into each exported clip")
    args = ap.parse_args()

    video_path = Path(args.video)
    full_seq_json = Path(args.full_seq_json)
    out_dir = Path(args.out_dir)

    if not video_path.exists():
        raise SystemExit(f"[FATAL] Video not found: {video_path}")
    if not full_seq_json.exists():
        raise SystemExit(f"[FATAL] Full-seq JSON not found: {full_seq_json}")

    windows = _load_windows(full_seq_json)
    print(f"[INFO] Loaded {len(windows)} windows from {full_seq_json}")
    split_video_by_windows(
        video_path=video_path,
        windows=windows,
        out_dir=out_dir,
        seq_json=full_seq_json,
        prefix=args.prefix,
        only=args.only,
        overlay_club=args.overlay_club,
        overlay_pose=args.overlay_pose,
        overlay_frame_label=args.overlay_frame_label,
    )


if __name__ == "__main__":
    main()
