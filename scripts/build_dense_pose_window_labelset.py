from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable, List

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json, slice_swingseq, swing_duration_s, write_swingseq_json


def _window_starts(n_frames: int, window_frames: int, stride: int) -> List[int]:
    if n_frames <= 0:
        return []
    if window_frames <= 0:
        raise ValueError("window_frames must be > 0")
    if stride <= 0:
        raise ValueError("stride must be > 0")

    if n_frames <= window_frames:
        return [0]

    starts = list(range(0, n_frames - window_frames + 1, stride))
    last = n_frames - window_frames
    if not starts or starts[-1] != last:
        starts.append(last)
    return sorted(set(int(s) for s in starts))


def _even_sample(values: List[int], max_items: int) -> List[int]:
    if max_items <= 0 or len(values) <= max_items:
        return values
    if max_items == 1:
        return [values[len(values) // 2]]

    chosen: List[int] = []
    last_idx = len(values) - 1
    for i in range(max_items):
        pos = round(i * last_idx / (max_items - 1))
        chosen.append(values[int(pos)])
    return sorted(set(chosen))


def _clean_slug(name: str) -> str:
    out = []
    for ch in name:
        out.append(ch if ch.isalnum() else "_")
    return "".join(out).strip("_")


def _iter_rows(
    *,
    full_seq_json: Path,
    out_seq_dir: Path,
    clip_dir: Path | None,
    prefix: str,
    window_frames: int,
    stride: int,
    max_windows: int,
) -> Iterable[dict]:
    seq = read_swingseq_json(full_seq_json, strict=True)
    starts = _window_starts(seq.n_frames(), window_frames, stride)
    starts = _even_sample(starts, max_windows)

    for i, start in enumerate(starts, start=1):
        end = min(seq.n_frames() - 1, int(start + window_frames - 1))
        sub = slice_swingseq(seq, start, end)
        extra = dict(sub.extra or {})
        extra["dense_window"] = {
            "window_index": int(i),
            "window_start": int(start),
            "window_end": int(end),
            "window_frames": int(end - start + 1),
            "stride": int(stride),
            "source_full_seq": str(full_seq_json),
        }
        sub.extra = extra

        stem = f"{prefix}_win{i:04d}_frames_{start}_{end}"
        out_path = out_seq_dir / f"{stem}_seq.json"
        write_swingseq_json(sub, out_path)

        yield {
            "candidate_id": stem,
            "label": "",
            "notes": "",
            "seq_json": str(out_path),
            "clip_path": str((clip_dir / f"{stem}_seq.mp4") if clip_dir else ""),
            "window_index": int(i),
            "window_start": int(start),
            "window_end": int(end),
            "duration_s": float(swing_duration_s(sub)),
            "source_full_seq": str(full_seq_json),
            "label_schema": "full_swing|practice_swing|non_swing",
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full_seq_json", required=True)
    ap.add_argument("--out_seq_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--clip_dir", default="")
    ap.add_argument("--window_frames", type=int, default=64)
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--max_windows", type=int, default=0, help="0 means keep all windows.")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()

    full_seq_json = Path(args.full_seq_json)
    out_seq_dir = Path(args.out_seq_dir)
    out_csv = Path(args.out_csv)
    clip_dir = Path(args.clip_dir) if str(args.clip_dir).strip() else None
    out_seq_dir.mkdir(parents=True, exist_ok=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    prefix = str(args.prefix).strip() or _clean_slug(full_seq_json.stem.replace("_full_seq", ""))
    rows = list(
        _iter_rows(
            full_seq_json=full_seq_json,
            out_seq_dir=out_seq_dir,
            clip_dir=clip_dir,
            prefix=prefix,
            window_frames=int(args.window_frames),
            stride=int(args.stride),
            max_windows=int(args.max_windows),
        )
    )
    if not rows:
        raise SystemExit("[FATAL] No windows generated.")

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Windows: {len(rows)}")
    print(f"[OK] Seq dir: {out_seq_dir}")
    print(f"[OK] CSV:     {out_csv}")


if __name__ == "__main__":
    main()
