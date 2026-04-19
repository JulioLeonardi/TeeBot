from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Add project root to sys.path for module imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json
from src.detect.swing_segments import SegmentConfig, find_swing_windows, drop_tail_pose_windows, _window_overlap_metrics
from src.pipelines.extract import extract_swingseq


Window = Tuple[int, int]


DEFAULT_EXPECTED_COUNTS: Dict[str, int] = {
    "Compilation Eddie - Cut.mp4": 37,
    "Swing - Cam.mp4": 1,
    "Swing - Adam.mp4": 1,
}


def _safe_stem(path: Path) -> str:
    stem = path.stem.strip()
    bad = '<>:"/\\|?*'
    for ch in bad:
        stem = stem.replace(ch, "_")
    return stem.rstrip(". ") or "video"


def _summarize_windows(wins: Sequence[Window]) -> Dict[str, object]:
    durations = [e - s + 1 for s, e in wins]
    overlap_pairs = 0
    strong_overlap_pairs = 0
    max_iou = 0.0
    max_overlap_frac = 0.0
    gap_values: List[int] = []

    for idx in range(1, len(wins)):
        prev = wins[idx - 1]
        curr = wins[idx]
        gap_values.append(curr[0] - prev[1])
        overlap, iou, overlap_frac = _window_overlap_metrics(prev, curr)
        if overlap > 0:
            overlap_pairs += 1
            max_iou = max(max_iou, iou)
            max_overlap_frac = max(max_overlap_frac, overlap_frac)
            if iou >= 0.25 or overlap_frac >= 0.60:
                strong_overlap_pairs += 1

    return {
        "count": len(wins),
        "min_frames": min(durations) if durations else None,
        "max_frames": max(durations) if durations else None,
        "avg_frames": round(sum(durations) / max(len(durations), 1), 3) if durations else None,
        "overlap_pairs": overlap_pairs,
        "strong_overlap_pairs": strong_overlap_pairs,
        "max_iou": round(max_iou, 3),
        "max_overlap_frac": round(max_overlap_frac, 3),
        "min_gap": min(gap_values) if gap_values else None,
        "avg_gap": round(sum(gap_values) / max(len(gap_values), 1), 3) if gap_values else None,
    }


def _load_windows(full_seq_json: Path) -> tuple[list[Window], dict]:
    seq = read_swingseq_json(full_seq_json, strict=True)
    wins, meta = find_swing_windows(seq, cfg=SegmentConfig(primary_signal="pose"))
    wins = drop_tail_pose_windows(wins, seq, gap_frames=5, speed_thr=6.0)
    return wins, meta


def _run_one(
    *,
    video_path: Path,
    out_root: Path,
    pose_weights: Path,
    pose_device: str,
    refresh: bool,
) -> Dict[str, object]:
    safe_stem = _safe_stem(video_path)
    out_dir = out_root / safe_stem
    out_dir.mkdir(parents=True, exist_ok=True)
    base_seq = out_dir / f"{safe_stem}_posebench_seq.json"
    full_seq = out_dir / f"{safe_stem}_posebench_full_seq.json"

    if refresh or not full_seq.exists():
        extract_swingseq(
            video_path=video_path,
            out_seq_json=base_seq,
            pose_backend="yolo",
            pose_weights_path=pose_weights,
            pose_device=pose_device,
            include_pose=True,
            include_club=False,
            segment=True,
            segment_cfg=SegmentConfig(primary_signal="pose"),
            segment_fallback_full=True,
            segment_classifier_model=r"data/models/swing_window_classifier_v3.joblib",
            segment_classifier_meta=r"data/models/swing_window_classifier_v3_meta.json",
            segment_classifier_threshold=0.5,
            do_phase_label=True,
            do_postprocess=False,
        )

    wins, meta = _load_windows(full_seq)
    summary = _summarize_windows(wins)
    expected = DEFAULT_EXPECTED_COUNTS.get(video_path.name)
    count_error = None if expected is None else int(summary["count"]) - int(expected)

    return {
        "video": video_path.name,
        "full_seq_json": str(full_seq),
        "expected_count": expected,
        "count_error": count_error,
        "dense_pose_mode": bool(meta.get("dense_pose_mode")),
        **summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--videos",
        nargs="+",
        default=[
            "data/swing_videos/Compilation Eddie - Cut.mp4",
            "data/swing_videos/Swing - Cam.mp4",
            "data/swing_videos/Swing - Adam.mp4",
            "data/swing_videos/Compilation - Eddie .mp4",
            "data/swing_videos/Compilation - Xander.mp4",
        ],
    )
    ap.add_argument("--out_root", default="data/interim/segmentation_benchmark")
    ap.add_argument("--pose_weights", default="data/yolo_pose/yolo11m-pose.pt")
    ap.add_argument("--pose_device", default="cpu")
    ap.add_argument("--refresh", action="store_true", help="Re-run extraction even if cached full-seq JSON exists")
    ap.add_argument("--out_csv", default="data/outputs/tables/pose_segmentation_benchmark.csv")
    ap.add_argument("--out_json", default="data/outputs/tables/pose_segmentation_benchmark.json")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for raw_video in args.videos:
        video_path = Path(raw_video)
        if not video_path.exists():
            raise SystemExit(f"[FATAL] Video not found: {video_path}")
        print(f"[INFO] Benchmarking {video_path}")
        row = _run_one(
            video_path=video_path,
            out_root=out_root,
            pose_weights=Path(args.pose_weights),
            pose_device=args.pose_device,
            refresh=bool(args.refresh),
        )
        print(f"[OK] {video_path.name} count={row['count']} overlaps={row['overlap_pairs']} strong_overlaps={row['strong_overlap_pairs']}")
        rows.append(row)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "video",
        "expected_count",
        "count",
        "count_error",
        "overlap_pairs",
        "strong_overlap_pairs",
        "max_iou",
        "max_overlap_frac",
        "min_gap",
        "avg_gap",
        "min_frames",
        "max_frames",
        "avg_frames",
        "dense_pose_mode",
        "full_seq_json",
    ]
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    out_json = Path(args.out_json)
    out_json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"[OK] Wrote {out_csv}")
    print(f"[OK] Wrote {out_json}")


if __name__ == "__main__":
    main()
