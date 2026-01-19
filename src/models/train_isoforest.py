"""
Train IsolationForest on feature CSV with consistent feature order and saved meta.

Usage:
  python -m golfai.models.train_isoforest --features_csv data/outputs/tables/features.csv --out_dir data/models
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import joblib

from src.features.columns import FEATURE_COLUMNS


def _load_csv_align(path: Path, cols: List[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    return df[cols]


def _nan_report(df: pd.DataFrame) -> dict:
    n = len(df)
    return {c: float(df[c].isna().sum()) / float(max(1, n)) for c in df.columns}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_csv", required=True)
    ap.add_argument("--out_dir", default="models")
    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--max_samples", type=float, default=1.0)
    ap.add_argument("--contamination", default="auto")
    args = ap.parse_args()

    csv_path = Path(args.features_csv)
    if not csv_path.exists():
        raise SystemExit(f"[FATAL] features_csv not found: {csv_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    Xdf = _load_csv_align(csv_path, FEATURE_COLUMNS)
    if len(Xdf) == 0:
        raise SystemExit("[FATAL] No rows in features CSV.")

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("iso", IsolationForest(
            n_estimators=args.n_estimators,
            max_samples=args.max_samples,
            contamination=args.contamination,
            random_state=args.random_state,
            n_jobs=-1,
        )),
    ])

    pipe.fit(Xdf.values)

    scaler: StandardScaler = pipe.named_steps["scaler"]
    center = scaler.mean_.astype(float).tolist()
    scale = scaler.scale_.astype(float).tolist()

    nan_stats = _nan_report(Xdf)
    train_summary = {
        "samples": int(len(Xdf)),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "nan_fraction_by_feature": nan_stats,
        "params": {
            "n_estimators": args.n_estimators,
            "max_samples": args.max_samples,
            "contamination": args.contamination,
            "random_state": args.random_state,
        }
    }

    model_path = out_dir / "isoforest_pipeline.joblib"
    meta_path = out_dir / "isoforest_meta.json"

    joblib.dump(pipe, model_path)

    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "center": center,
        "scale": scale,
        "train_summary": train_summary,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("[OK] Trained IsolationForest")
    print(f" - samples:  {train_summary['samples']}")
    print(f" - features: {train_summary['feature_count']}")
    worst = sorted(nan_stats.items(), key=lambda kv: kv[1], reverse=True)[:5]
    if worst:
        print(" - top NaN:", ", ".join(f"{k}:{v:.2f}" for k, v in worst))
    print(f" - saved model: {model_path}")
    print(f" - saved meta:  {meta_path}")


if __name__ == "__main__":
    main()
