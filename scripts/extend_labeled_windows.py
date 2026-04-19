from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json, slice_swingseq, swing_duration_s, write_swingseq_json


def _load_rows(labels_csv: Path, note_contains: str, label_value: int | None) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    if "notes" not in df.columns or "seq_json" not in df.columns:
        raise SystemExit("[FATAL] labels CSV must include notes and seq_json columns.")
    if label_value is not None and "label" in df.columns:
        df = df[df["label"].fillna(-999).astype(int) == int(label_value)]
    if note_contains:
        needle = note_contains.lower()
        df = df[df["notes"].fillna("").astype(str).str.lower().str.contains(needle)]
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out_seq_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--end_pad_frames", type=int, default=15)
    ap.add_argument("--start_pad_frames", type=int, default=0)
    ap.add_argument("--note_contains", default="followthrough")
    ap.add_argument("--label_value", type=int, default=1)
    args = ap.parse_args()

    labels_csv = Path(args.labels_csv)
    out_seq_dir = Path(args.out_seq_dir)
    out_seq_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = _load_rows(labels_csv, args.note_contains, args.label_value)
    if rows.empty:
        raise SystemExit("[FATAL] No matching labeled rows found.")

    out_rows: List[dict] = []
    for _, row in rows.iterrows():
        seq_path = Path(str(row["seq_json"]))
        seq = read_swingseq_json(seq_path, strict=True)
        swing_mgr = (seq.extra or {}).get("swing_manager") or {}
        source_full = swing_mgr.get("source_full_seq")
        if not source_full:
            continue
        full_seq = read_swingseq_json(Path(source_full), strict=True)
        start = max(0, int(swing_mgr.get("window_start", 0)) - int(args.start_pad_frames))
        end = min(full_seq.n_frames() - 1, int(swing_mgr.get("window_end", 0)) + int(args.end_pad_frames))
        sub = slice_swingseq(full_seq, start, end)
        ex = dict(sub.extra or {})
        ex["swing_manager"] = {
            "swing_index": int(swing_mgr.get("swing_index", 0)),
            "window_start": int(start),
            "window_end": int(end),
            "duration_s": float(swing_duration_s(sub)),
            "source_full_seq": str(source_full),
            "augmentation": {
                "type": "end_pad",
                "start_pad_frames": int(args.start_pad_frames),
                "end_pad_frames": int(args.end_pad_frames),
            },
        }
        sub.extra = ex
        out_name = f"{seq_path.stem}_aug_seq.json"
        out_path = out_seq_dir / out_name
        write_swingseq_json(sub, out_path)
        out_rows.append(
            {
                "candidate_id": out_path.stem,
                "label": row.get("label", ""),
                "notes": row.get("notes", ""),
                "seq_json": str(out_path),
                "window_start": start,
                "window_end": end,
                "duration_s": float(swing_duration_s(sub)),
                "source_full_seq": str(source_full),
            }
        )

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[OK] Augmented seq dir: {out_seq_dir}")
    print(f"[OK] Augmented label CSV: {out_csv}")
    print(f"[INFO] Augmented rows: {len(out_rows)}")


if __name__ == "__main__":
    main()
