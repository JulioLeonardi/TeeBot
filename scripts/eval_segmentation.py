from __future__ import annotations

import argparse
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from statistics import mean
from typing import Iterable, List, Sequence, Tuple

# Add project root to sys.path for module imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json
from src.detect.swing_segments import SegmentConfig, drop_tail_pose_windows, find_swing_windows


Window = Tuple[int, int]


def _parse_configs(values: Sequence[str]) -> List[SegmentConfig]:
    configs: List[SegmentConfig] = []
    for raw in values:
        raw_path = Path(raw)
        if raw_path.exists():
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
        else:
            payload = json.loads(raw)
        configs.append(SegmentConfig(**payload))
    return configs


def _load_expected_windows(seq_path: Path) -> List[Window]:
    seq = read_swingseq_json(seq_path, strict=True)
    seg = ((seq.extra or {}).get("segmentation") or {})
    wins = seg.get("windows") or []
    return [(int(w["start"]), int(w["end"])) for w in wins]


def _summarize_windows(wins: Sequence[Window]) -> dict:
    if not wins:
        return {
            "count": 0,
            "min_frames": None,
            "max_frames": None,
            "avg_frames": None,
            "min_gap": None,
            "avg_gap": None,
        }

    durations = [e - s + 1 for s, e in wins]
    gaps = [wins[i][0] - wins[i - 1][1] for i in range(1, len(wins))]
    return {
        "count": len(wins),
        "min_frames": min(durations),
        "max_frames": max(durations),
        "avg_frames": round(mean(durations), 3),
        "min_gap": min(gaps) if gaps else None,
        "avg_gap": round(mean(gaps), 3) if gaps else None,
    }


def _match_score(expected: Sequence[Window], actual: Sequence[Window]) -> dict:
    expected_set = set(expected)
    actual_set = set(actual)
    exact_matches = len(expected_set & actual_set)
    return {
        "expected_count": len(expected),
        "actual_count": len(actual),
        "exact_matches": exact_matches,
        "precision": round(exact_matches / len(actual), 3) if actual else None,
        "recall": round(exact_matches / len(expected), 3) if expected else None,
        "added": len(actual_set - expected_set),
        "removed": len(expected_set - actual_set),
    }


def _evaluate_one(seq_path: Path, cfg: SegmentConfig) -> tuple[list[Window], dict]:
    seq = read_swingseq_json(seq_path, strict=True)
    with redirect_stdout(io.StringIO()):
        wins, _ = find_swing_windows(seq, cfg=cfg)
        wins = drop_tail_pose_windows(wins, seq, gap_frames=5, speed_thr=6.0)
    return wins, _summarize_windows(wins)


def _iter_seq_paths(patterns: Iterable[str]) -> List[Path]:
    out: List[Path] = []
    for pattern in patterns:
        matched = sorted(Path().glob(pattern))
        out.extend(p for p in matched if p.is_file())
    seen = set()
    uniq: List[Path] = []
    for path in out:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            uniq.append(path)
    return uniq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--seq",
        nargs="+",
        default=["data/interim/seq/*_full_seq.json"],
        help="Glob(s) for full-sequence JSON files to evaluate.",
    )
    ap.add_argument(
        "--config",
        action="append",
        default=[],
        help='JSON dict overriding SegmentConfig, e.g. \'{"merge_gap_frames": 10}\'',
    )
    ap.add_argument("--show-diffs", action="store_true", help="Print added/removed windows for each config.")
    args = ap.parse_args()

    seq_paths = _iter_seq_paths(args.seq)
    if not seq_paths:
        raise SystemExit("[FATAL] No full-sequence JSON files matched the provided patterns.")

    configs = _parse_configs(args.config) if args.config else [SegmentConfig()]

    for seq_path in seq_paths:
        expected = _load_expected_windows(seq_path)
        print(f"SEQ {seq_path}")
        print(f"EXPECTED {len(expected)}")

        for idx, cfg in enumerate(configs, start=1):
            wins, summary = _evaluate_one(seq_path, cfg)
            score = _match_score(expected, wins)
            cfg_payload = {
                "merge_gap_frames": cfg.merge_gap_frames,
                "speed_quantile": cfg.speed_quantile,
                "speed_floor_px_s": cfg.speed_floor_px_s,
                "pose_speed_quantile": cfg.pose_speed_quantile,
                "pose_speed_floor_px_s": cfg.pose_speed_floor_px_s,
                "min_peak_speed_px_s": cfg.min_peak_speed_px_s,
                "min_duration_s": cfg.min_duration_s,
                "max_duration_s": cfg.max_duration_s,
                "min_gap_between_swings_frames": cfg.min_gap_between_swings_frames,
                "use_pose_motion": cfg.use_pose_motion,
            }
            print(f"CONFIG {idx} {json.dumps(cfg_payload, sort_keys=True)}")
            print(f"SUMMARY {json.dumps(summary, sort_keys=True)}")
            print(f"MATCH {json.dumps(score, sort_keys=True)}")

            if args.show_diffs:
                expected_set = set(expected)
                actual_set = set(wins)
                print(f"ADDED {sorted(actual_set - expected_set)[:20]}")
                print(f"REMOVED {sorted(expected_set - actual_set)[:20]}")

        print("---")


if __name__ == "__main__":
    main()
