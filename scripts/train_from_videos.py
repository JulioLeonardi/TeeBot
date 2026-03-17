from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import joblib
import torch

# Add project root to sys.path for module imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipelines.extract import extract_swingseq
from src.dataio.schema import read_swingseq_json
from src.features.columns import FEATURE_COLUMNS
from src.features.compute import compute_features
from src.detect.swing_segments import SegmentConfig


def _ensure_feature_order(df: pd.DataFrame) -> pd.DataFrame:
    for c in FEATURE_COLUMNS:
        if c not in df.columns:
            df[c] = np.nan
    id_cols = [c for c in ("swing_id", "src_video") if c in df.columns]
    return df[id_cols + FEATURE_COLUMNS]


import torch

def _get_default_device():
    """Get default device: cuda:0 if available, else cpu"""
    return "cuda:0" if torch.cuda.is_available() else "cpu"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos_dir", default="data/swing_videos")
    ap.add_argument("--pattern", default="*.mp4")
    ap.add_argument("--yolo_weights", default="data/yolov8_club/best.pt")
    ap.add_argument("--device", default="auto", help='YOLO device: "auto", "cuda:0", "cuda:1", or "cpu"')
    ap.add_argument("--out_seq_dir", default="data/interim/seq", help="Where to write seq JSONs")
    ap.add_argument("--features_csv", default="data/outputs/tables/features.csv")
    ap.add_argument("--model_dir", default="data/models")

    ap.add_argument("--random_state", type=int, default=42)
    ap.add_argument("--n_estimators", type=int, default=300)
    ap.add_argument("--max_samples", type=float, default=1.0)
    ap.add_argument("--contamination", default="auto")
    ap.add_argument("--min_dur", type=float, default=0.6)
    ap.add_argument("--max_dur", type=float, default=2.5)

    ap.add_argument("--no_postprocess", action="store_true")
    ap.add_argument("--no_segment", action="store_true", help="If set, treat each video as a single swing")
    args = ap.parse_args()

    videos_dir = Path(args.videos_dir)
    out_seq_dir = Path(args.out_seq_dir)
    out_seq_dir.mkdir(parents=True, exist_ok=True)

    weights = Path(args.yolo_weights)
    if not weights.exists():
        raise SystemExit(f"[FATAL] yolo_weights not found: {weights}")

    videos = sorted(videos_dir.glob(args.pattern))
    videos = [v for v in videos if v.is_file()]
    if not videos:
        raise SystemExit(f"[FATAL] No videos found in {videos_dir} matching {args.pattern}")

    rows: List[Dict] = []
    total_swings = 0

    for video in videos:
        print(f"[INFO] Extracting: {video.name}")

        # base output name (we’ll let extract append _full / _swingK)
        base_seq_path = out_seq_dir / f"{video.stem}_seq.json"
        segment_cfg = SegmentConfig(
            min_duration_s=args.min_dur,
            max_duration_s=args.max_dur,
            require_address_takeaway=False,
            use_pose_motion=True,
            min_gap_between_swings_frames=30,
        )

        outs = extract_swingseq(
            video_path=video,
            out_seq_json=base_seq_path,
            yolo_weights_path=str(weights),
            yolo_device=args.device,
            include_pose=True,
            include_club=True,
            do_postprocess=not args.no_postprocess,
            do_phase_label=True,               # default-on anyway
            segment=True,
            segment_cfg=segment_cfg,
        )

        # normalize to list
        if isinstance(outs, Path):
            outs_list = [outs]
        else:
            outs_list = list(outs)

        # If segmentation returns only the full seq fallback, skip it for training
        # (you can change this behavior if you want)
        usable = [p for p in outs_list if "_swing" in p.stem]

        if args.no_segment:
            usable = outs_list

        if not usable:
            print(f"[WARN] No usable swing seqs produced for {video.name}")
            continue

        for p in usable:
            try:
                seq = read_swingseq_json(p, strict=True)
                bundle = compute_features(seq)
                feats = dict(bundle.feats)
                feats["swing_id"] = p.stem
                feats["src_video"] = str(video)
                rows.append(feats)
                total_swings += 1
            except Exception as e:
                print(f"[WARN] Skipping {p.name}: {e}")

    if not rows:
        raise SystemExit("[FATAL] No swings extracted; cannot train.")

    df = pd.DataFrame(rows)
    df = _ensure_feature_order(df)

    features_csv = Path(args.features_csv)
    features_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(features_csv, index=False)
    print(f"[OK] Features CSV: {features_csv} | swings={len(df)}")

    # Train IsolationForest (single multivariate model)
    X = df[FEATURE_COLUMNS].values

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
    pipe.fit(X)

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    model_path = model_dir / "isoforest_pipeline.joblib"
    meta_path = model_dir / "isoforest_meta.json"

    joblib.dump(pipe, model_path)

    scaler: StandardScaler = pipe.named_steps["scaler"]
    meta = {
        "feature_columns": FEATURE_COLUMNS,
        "center": scaler.mean_.astype(float).tolist(),
        "scale": scaler.scale_.astype(float).tolist(),
        "train_summary": {
            "samples": int(len(df)),
            "videos_used": int(len(videos)),
            "swings_used": int(total_swings),
            "segmentation_enabled": bool(not args.no_segment),
            "postprocess_enabled": bool(not args.no_postprocess),
            "params": {
                "n_estimators": args.n_estimators,
                "max_samples": args.max_samples,
                "contamination": args.contamination,
                "random_state": args.random_state,
            },
        }
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[OK] Model: {model_path}")
    print(f"[OK] Meta:  {meta_path}")


if __name__ == "__main__":
    main()
