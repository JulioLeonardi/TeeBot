from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json
from src.features.compute import compute_features


def _load_labeled_rows(labels_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(labels_csv)
    df = df.loc[:, ~df.columns.astype(str).str.startswith("Unnamed:")]
    if "label" not in df.columns or "seq_json" not in df.columns:
        raise SystemExit("[FATAL] labels CSV must include 'label' and 'seq_json' columns")
    df = df[df["label"].notna() & (df["label"].astype(str).str.strip() != "")]
    df = df[df["seq_json"].notna() & (df["seq_json"].astype(str).str.strip() != "")]
    if df.empty:
        raise SystemExit("[FATAL] No labeled rows found in CSV.")
    return df


def _load_many_labeled_rows(label_paths: List[Path]) -> pd.DataFrame:
    dfs = [_load_labeled_rows(path) for path in label_paths]
    if not dfs:
        raise SystemExit("[FATAL] No label CSVs provided.")
    return pd.concat(dfs, ignore_index=True)


def _featurize_rows(df: pd.DataFrame) -> pd.DataFrame:
    rows: List[Dict] = []
    for _, row in df.iterrows():
        seq_path = Path(str(row["seq_json"]))
        seq = read_swingseq_json(seq_path, strict=True)
        feats = dict(compute_features(seq).feats)
        feats["seq_json"] = str(seq_path)
        feats["label"] = int(row["label"])
        rows.append(feats)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels_csv", nargs="+", required=True)
    ap.add_argument("--out_model", default="data/models/swing_window_classifier.joblib")
    ap.add_argument("--out_meta", default="data/models/swing_window_classifier_meta.json")
    ap.add_argument("--random_state", type=int, default=42)
    args = ap.parse_args()

    label_paths = [Path(p) for p in args.labels_csv]
    labeled = _load_many_labeled_rows(label_paths)
    feats_df = _featurize_rows(labeled)

    feature_cols = [c for c in feats_df.columns if c not in {"seq_json", "label"}]
    X = feats_df[feature_cols].astype(float).values
    y = feats_df["label"].astype(int).values

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.random_state)),
        ]
    )

    metrics: Dict[str, object] = {"samples": int(len(y))}
    unique_labels = np.unique(y)
    if len(y) >= 8 and unique_labels.size >= 2 and np.min(np.bincount(y)) >= 2:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.25,
            stratify=y,
            random_state=args.random_state,
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics["holdout_accuracy"] = float(accuracy_score(y_test, y_pred))
        metrics["classification_report"] = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    else:
        pipe.fit(X, y)
        metrics["holdout_accuracy"] = None
        metrics["classification_report"] = None

    out_model = Path(args.out_model)
    out_meta = Path(args.out_meta)
    out_model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, out_model)

    meta = {
        "feature_columns": feature_cols,
        "labels_csvs": [str(p) for p in label_paths],
        "metrics": metrics,
    }
    out_meta.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[OK] Model: {out_model}")
    print(f"[OK] Meta:  {out_meta}")
    print(f"[INFO] Samples: {len(y)}")


if __name__ == "__main__":
    main()
