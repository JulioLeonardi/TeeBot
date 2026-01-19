"""
Score a SwingSeq (or a video with an associated seq) -> features + rules + optional model + overlay + markdown report.

Usage:
  python -m golfai.pipelines.report --seq_json path/to/_seq.json --club driver --rules configs/feedback_rules.yaml --out_dir data/outputs
  python -m golfai.pipelines.report --video path/to.mp4 --seq_json path/to/_seq.json ...
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import joblib

from src.dataio.schema import read_swingseq_json
from src.features import compute_features, align_features_for_model
from src.rules.engine import load_rules, apply_rules
from src.overlay.render import render_overlay_from_seq


def _top_z_explanations(x: np.ndarray, feature_names, center, scale, k=3) -> List[Tuple[str, float]]:
    z = (x - center) / np.where(scale == 0, 1.0, scale)
    idx = np.argsort(np.abs(z))[::-1][:k]
    return [(feature_names[i], float(z[i])) for i in idx]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_json", required=True, help="Path to *_seq.json (SwingSeq JSON)")
    ap.add_argument("--video", default=None, help="Optional video path (defaults to seq.meta.src if present)")
    ap.add_argument("--club", default="any")
    ap.add_argument("--rules", default="configs/feedback_rules.yaml")
    ap.add_argument("--model", default="models/isoforest_pipeline.joblib")
    ap.add_argument("--meta", default="models/isoforest_meta.json")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--make_overlay", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = read_swingseq_json(args.seq_json, strict=True)
    bundle = compute_features(seq)
    feats, indices = bundle.feats, bundle.indices

    # attach for overlay convenience (path cone uses this)
    extra = dict(seq.extra or {})
    if "exit_heading_std_postimpact" in feats and feats["exit_heading_std_postimpact"] == feats["exit_heading_std_postimpact"]:
        extra["exit_heading_std_postimpact"] = float(feats["exit_heading_std_postimpact"])
    seq.extra = extra

    # model scoring (optional)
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

    # rules
    rules = load_rules(args.rules)
    hits = apply_rules(rules, feats, args.club)

    # write markdown report
    stem = Path(args.seq_json).stem.replace("_seq", "")
    md_path = out_dir / f"{stem}_report.md"
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Swing Report — {stem}\n\n")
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

    # overlay (optional)
    if args.make_overlay and hits:
        overlay_markers = sorted({m for h in hits for m in (h.get("overlay", {}) or {}).get("markers", [])})
        if overlay_markers:
            out_video = str(out_dir / f"{stem}_overlay.mp4")
            render_overlay_from_seq(
                seq,
                indices=indices,
                overlay_markers=overlay_markers,
                out_path=out_video,
                video_path=args.video or seq.meta.src,
            )
            print(f"[OK] Overlay: {out_video}")

    print(f"[OK] Report: {md_path}")
    if anomaly_score is not None:
        print(f"[OK] Anomaly score: {anomaly_score:.4f}")
    for h in hits:
        print(f" - {h['id']}: {h['cue']}")


if __name__ == "__main__":
    main()
