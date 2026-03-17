"""
Scores a video going through our entire pipeline

Usage:
  python -m golfai.pipelines.score_video \
    --video path/to/swing.mp4 \
    --yolo_weights path/to/best.pt \
    --club driver \
    --rules configs/feedback_rules.yaml \
    --model data/models/isoforest_pipeline.joblib \
    --meta  data/models/isoforest_meta.json \
    --out_root data \
    --make_overlay

Notes:
- Writes seq JSON to: <out_root>/interim/seq/<video_stem>_swing1_seq.json
- Writes report to:   <out_root>/outputs/reports/<video_stem>_swing1_report.md
- Writes overlay to:  <out_root>/outputs/overlays/<video_stem>_swing1_overlay.mp4  (if enabled + markers exist)
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import joblib

from src.dataio.naming import OutputLayout, seq_path, report_path, overlay_path
from src.dataio.schema import read_swingseq_json
from src.pipelines.extract import extract_swingseq
from src.features import compute_features, align_features_for_model
from src.rules.engine import load_rules, apply_rules
from src.overlay.render import render_overlay_from_seq


def _top_z_explanations(x: np.ndarray, feature_names, center, scale, k=3) -> List[Tuple[str, float]]:
    z = (x - center) / np.where(scale == 0, 1.0, scale)
    idx = np.argsort(np.abs(z))[::-1][:k]
    return [(feature_names[i], float(z[i])) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to a swing video")
    ap.add_argument("--swing_id", type=int, default=1, help="Used for naming outputs")
    ap.add_argument("--yolo_weights", required=True, help="YOLOv8 keypoint weights (.pt)")
    ap.add_argument("--yolo_device", default="auto", help='Device for YOLO (e.g., "auto", "cuda:0", "cpu")')
    ap.add_argument("--pose_backend", default="mediapipe", choices=["mediapipe", "yolo"], help="Pose backend")
    ap.add_argument("--pose_weights", default=None, help="Optional pose-model weights for GPU pose backends")
    ap.add_argument("--pose_device", default="auto", help='Device for pose backend (e.g., "auto", "cuda:0", "cpu")')

    ap.add_argument("--club", default="any", help="club scope for rules (any/driver/iron/...)")
    ap.add_argument("--rules", default="configs/feedback_rules.yaml")
    ap.add_argument("--model", default="models/isoforest_pipeline.joblib")
    ap.add_argument("--meta", default="models/isoforest_meta.json")

    ap.add_argument("--out_root", default="data", help="Root folder for data/{interim,outputs,models}")
    ap.add_argument("--make_overlay", action="store_true")
    ap.add_argument("--no_postprocess", action="store_true", help="Disable post-capture Bayes smoothing step")
    ap.add_argument("--no_phase_label", action="store_true", help="Disable phase labeling step")

    # Optional knobs for extraction
    ap.add_argument("--no_pose", action="store_true", help="Disable MediaPipe pose extraction (not recommended)")
    ap.add_argument("--no_club", action="store_true", help="Disable YOLO club extraction (not recommended)")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"[FATAL] Video not found: {video}")

    layout = OutputLayout.under(args.out_root).ensure()

    seq_out = seq_path(layout, video, swing_id=args.swing_id)
    rep_out = report_path(layout, video, swing_id=args.swing_id)
    ov_out = overlay_path(layout, video, swing_id=args.swing_id)

    # 1) Extract + (optional) postprocess + (optional) phase label
    extract_swingseq(
        video_path=video,
        out_seq_json=seq_out,
        yolo_weights_path=args.yolo_weights if not args.no_club else None,
        pose_weights_path=args.pose_weights,
        yolo_device=args.yolo_device,
        pose_device=args.pose_device,
        pose_backend=args.pose_backend,
        include_pose=not args.no_pose,
        include_club=not args.no_club,
        do_postprocess=not args.no_postprocess,
        do_phase_label=not args.no_phase_label,
    )
    print(f"[OK] Seq JSON: {seq_out}")

    # 2) Read seq + compute features
    seq = read_swingseq_json(seq_out, strict=True)
    bundle = compute_features(seq)
    feats, indices = bundle.feats, bundle.indices

    # attach for overlay convenience (path cone uses this)
    extra = dict(seq.extra or {})
    if "exit_heading_std_postimpact" in feats and feats["exit_heading_std_postimpact"] == feats["exit_heading_std_postimpact"]:
        extra["exit_heading_std_postimpact"] = float(feats["exit_heading_std_postimpact"])
    seq.extra = extra

    # 3) Model scoring (optional)
    anomaly_score = None
    z_expl: List[Tuple[str, float]] = []
    if os.path.exists(args.model) and os.path.exists(args.meta):
        pipe = joblib.load(args.model)
        with open(args.meta, "r", encoding="utf-8") as f:
            meta = json.load(f)
        feature_names = meta.get("feature_columns") or []
        center = np.asarray(meta.get("center", [0] * len(feature_names)), dtype=float)
        scale = np.asarray(meta.get("scale", [1] * len(feature_names)), dtype=float)

        x = np.asarray(align_features_for_model(feats), dtype=float)
        scorer = getattr(pipe, "score_samples", None) or getattr(pipe, "decision_function", None)
        if scorer is None:
            raise RuntimeError("Model pipeline has no score_samples or decision_function.")
        anomaly_score = float(scorer(x.reshape(1, -1))[0])
        if feature_names:
            z_expl = _top_z_explanations(x, feature_names, center, scale, k=3)

    # 4) Rules
    rules = load_rules(args.rules)
    hits = apply_rules(rules, feats, args.club)

    # 5) Write markdown report
    rep_out.parent.mkdir(parents=True, exist_ok=True)
    stem = video.stem
    with open(rep_out, "w", encoding="utf-8") as f:
        f.write(f"# Swing Report — {stem}\n\n")
        f.write(f"**Video:** {video}\n\n")
        f.write(f"**Seq JSON:** {seq_out}\n\n")

        if anomaly_score is not None:
            f.write(f"**Anomaly score:** {anomaly_score:.4f}\n\n")
            if z_expl:
                f.write("Top z-contributors:\n\n")
                for name, z in z_expl:
                    f.write(f"- {name}: z={z:.2f}\n")
                f.write("\n")

        f.write("## Cues\n\n")
        if not hits:
            f.write("No rules fired. Nice swing.\n")
        else:
            for h in hits:
                f.write(f"- ({h['severity']}) {h['cue']}  _[{h['id']}]_\n")

        f.write("\n## Key Features\n\n")
        for k, v in sorted(feats.items()):
            f.write(f"- {k}: {v}\n")

    print(f"[OK] Report: {rep_out}")

    # 6) Overlay (optional)
    if args.make_overlay and hits:
        overlay_markers = sorted({m for h in hits for m in (h.get("overlay", {}) or {}).get("markers", [])})
        if overlay_markers:
            ov_out.parent.mkdir(parents=True, exist_ok=True)
            render_overlay_from_seq(
                seq,
                indices=indices,
                overlay_markers=overlay_markers,
                out_path=str(ov_out),
                video_path=str(video),
            )
            print(f"[OK] Overlay: {ov_out}")
        else:
            print("[INFO] No overlay markers requested by fired rules; overlay skipped.")
    elif args.make_overlay:
        print("[INFO] No rules fired; overlay skipped.")


if __name__ == "__main__":
    main()
