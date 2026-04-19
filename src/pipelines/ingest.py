"""
Ingest SwingSeq JSONs -> compute features -> write CSV/Parquet with stable columns.

Usage:
  python -m golfai.pipelines.ingest --seq_glob "data/interim/seq/*_seq.json" --out_csv data/outputs/tables/features.csv
  python -m golfai.pipelines.ingest --seq_glob "data/interim/seq/*_seq.json" --out_csv ... --out_parquet ...
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd

from src.dataio.schema import read_swingseq_json
from src.feedback.phase_assessment import estimate_phase_assessment, focus_swing_seq
from src.features.columns import FEATURE_COLUMNS
from src.features.compute import compute_features


def _iter_seq_paths(seq_glob: str) -> List[Path]:
    return [p for p in sorted(Path().glob(seq_glob)) if p.is_file() and p.suffix.lower() == ".json"]


def _ensure_order_and_fill(df: pd.DataFrame) -> pd.DataFrame:
    for c in FEATURE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan

    id_cols = [c for c in ("swing_id", "src_video") if c in df.columns]
    extras = [c for c in df.columns if c not in (id_cols + FEATURE_COLUMNS)]
    return df[id_cols + FEATURE_COLUMNS + extras]


def _nan_report(df: pd.DataFrame) -> List[Tuple[str, float]]:
    n = len(df)
    if n == 0:
        return []
    ratios = [(c, float(df[c].isna().sum()) / float(n)) for c in FEATURE_COLUMNS if c in df.columns]
    return sorted(ratios, key=lambda kv: kv[1], reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_glob", required=True, help='Glob for *_seq.json (e.g., "data/interim/seq/*_seq.json")')
    ap.add_argument("--out_csv", required=True, help="Output CSV path for features")
    ap.add_argument("--out_parquet", default=None, help="Optional Parquet output path")
    ap.add_argument("--strict", action="store_true", help="Fail on invalid seq JSON instead of skipping")
    ap.add_argument("--no_focus_swing_motion", action="store_true", help="Do not crop single-swing motion before feature extraction")
    args = ap.parse_args()

    seq_paths = _iter_seq_paths(args.seq_glob)
    if not seq_paths:
        raise SystemExit("[FATAL] No seq JSONs found. Check --seq_glob.")

    rows: List[Dict] = []
    for p in seq_paths:
        try:
            seq = read_swingseq_json(p, strict=True)
            raw_bundle = compute_features(seq)
            if not args.no_focus_swing_motion:
                phase_assessment = estimate_phase_assessment(seq, raw_bundle.feats)
                seq, focus_window = focus_swing_seq(seq, raw_bundle.feats, phase_assessment=phase_assessment)
            else:
                focus_window = None
            bundle = compute_features(seq)
            feats = dict(bundle.feats)

            # identifiers
            feats["swing_id"] = p.stem
            feats["src_video"] = str(seq.meta.src or "")
            if focus_window:
                feats["focus_window_start"] = int(focus_window["start"])
                feats["focus_window_end"] = int(focus_window["end"])

            rows.append(feats)
        except Exception as e:
            msg = f"[WARN] Skipping {p.name}: {e}"
            if args.strict:
                raise SystemExit(msg)
            print(msg)

    if not rows:
        raise SystemExit("[FATAL] No valid sequences ingested. Nothing to write.")

    df = pd.DataFrame(rows)
    df = _ensure_order_and_fill(df)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(f"[OK] CSV: {out_csv} | rows={len(df)} cols={len(df.columns)}")

    if args.out_parquet:
        out_parquet = Path(args.out_parquet)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        try:
            df.to_parquet(out_parquet, index=False)
            print(f"[OK] Parquet: {out_parquet}")
        except Exception as e:
            print(f"[WARN] Failed to write Parquet: {e}")

    worst = _nan_report(df)[:8]
    if worst:
        print("NaN-heavy (top 8): " + ", ".join(f"{k}:{v:.2f}" for k, v in worst))


if __name__ == "__main__":
    main()
