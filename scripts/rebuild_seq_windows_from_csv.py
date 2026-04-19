from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List

import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json, slice_swingseq, swing_duration_s, write_swingseq_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--out_seq_dir", required=True)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    labels_csv = Path(args.labels_csv)
    out_seq_dir = Path(args.out_seq_dir)
    out_seq_dir.mkdir(parents=True, exist_ok=True)
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(labels_csv)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    df = df[df["seq_json"].notna() & df["source_full_seq"].notna() & df["window_start"].notna() & df["window_end"].notna()]
    if df.empty:
        raise SystemExit("[FATAL] No usable rows found in CSV.")

    out_rows: List[dict] = []
    for _, row in df.iterrows():
        source_full = Path(str(row["source_full_seq"]))
        full_seq = read_swingseq_json(source_full, strict=True)
        start = max(0, int(row["window_start"]))
        end = min(full_seq.n_frames() - 1, int(row["window_end"]))
        sub = slice_swingseq(full_seq, start, end)

        ex = dict(sub.extra or {})
        ex["swing_manager"] = {
            "window_start": int(start),
            "window_end": int(end),
            "duration_s": float(swing_duration_s(sub)),
            "source_full_seq": str(source_full),
            "augmentation": {
                "type": "manual_csv_bounds",
                "source_labels_csv": str(labels_csv),
            },
        }
        sub.extra = ex

        candidate_id = str(row.get("candidate_id") or Path(str(row["seq_json"])).stem)
        out_path = out_seq_dir / f"{candidate_id}.json"
        write_swingseq_json(sub, out_path)
        out_rows.append(
            {
                "candidate_id": candidate_id,
                "label": row.get("label", ""),
                "notes": row.get("notes", ""),
                "seq_json": str(out_path),
                "window_start": int(start),
                "window_end": int(end),
                "duration_s": float(swing_duration_s(sub)),
                "source_full_seq": str(source_full),
            }
        )

    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    print(f"[OK] Rebuilt seq dir: {out_seq_dir}")
    print(f"[OK] Rebuilt CSV: {out_csv}")
    print(f"[INFO] Rows rebuilt: {len(out_rows)}")


if __name__ == "__main__":
    main()
