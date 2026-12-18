from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from src.dataio.schema import SwingSeq
from src.feedback.phase_assessment import estimate_phase_assessment, focus_swing_seq
from src.features.align import align_features_for_model
from src.features.compute import FeatureBundle, compute_features


def top_z_explanations(x: np.ndarray, feature_names, center, scale, k: int = 3) -> List[Tuple[str, float]]:
    z = (x - center) / np.where(scale == 0, 1.0, scale)
    idx = np.argsort(np.abs(z))[::-1][:k]
    return [(feature_names[i], float(z[i])) for i in idx]


def feedback_panel_lines(contract) -> List[str]:
    lines = [f"Swing: {contract.swing_id}"]
    primary = [cue for cue in contract.final_cues if cue.get("priority") == "primary"]
    secondary = [cue for cue in contract.final_cues if cue.get("priority") != "primary"]
    if primary:
        lines.append("Primary: " + primary[0].get("cue", "")[:58])
    else:
        lines.append("Primary: none")
    for cue in secondary[:2]:
        lines.append("Note: " + cue.get("cue", "")[:61])
    return lines[:4]


def focus_seq_for_feedback(seq: SwingSeq, *, enabled: bool = True) -> tuple[SwingSeq, Optional[Dict[str, int]]]:
    if not enabled:
        return seq, None
    raw_bundle = compute_features(seq)
    phase_assessment = estimate_phase_assessment(seq, raw_bundle.feats)
    return focus_swing_seq(seq, raw_bundle.feats, phase_assessment=phase_assessment)


def compute_bundle_with_overlay_prep(seq: SwingSeq) -> FeatureBundle:
    bundle = compute_features(seq)
    feats = bundle.feats
    extra = dict(seq.extra or {})
    if "exit_heading_std_postimpact" in feats and feats["exit_heading_std_postimpact"] == feats["exit_heading_std_postimpact"]:
        extra["exit_heading_std_postimpact"] = float(feats["exit_heading_std_postimpact"])
    seq.extra = extra
    return bundle


def compute_anomaly(
    feats: Dict[str, float],
    *,
    model_path: str,
    meta_path: str,
) -> tuple[Optional[float], List[Tuple[str, float]]]:
    if not (os.path.exists(model_path) and os.path.exists(meta_path)):
        return None, []

    pipe = joblib.load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feature_names = meta.get("feature_columns") or []
    center = np.asarray(meta.get("center", [0] * len(feature_names)), dtype=float)
    scale = np.asarray(meta.get("scale", [1] * len(feature_names)), dtype=float)

    x = np.asarray(align_features_for_model(feats), dtype=float)
    scorer = getattr(pipe, "score_samples", None) or getattr(pipe, "decision_function", None)
    if scorer is None:
        raise RuntimeError("Model pipeline has no score_samples or decision_function.")
    anomaly_score = float(scorer(x.reshape(1, -1))[0])
    z_expl = top_z_explanations(x, feature_names, center, scale, k=3) if feature_names else []
    return anomaly_score, z_expl


def render_report_markdown(
    *,
    report_path: Path,
    swing_id: str,
    video_label: Optional[str],
    seq_label: str,
    window: Optional[Dict[str, int]],
    contract,
    feats: Dict[str, float],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    primary_cues = [cue for cue in contract.final_cues if cue.get("priority") == "primary"]
    secondary_cues = [cue for cue in contract.final_cues if cue.get("priority") != "primary"]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write(f"# Swing Report - {swing_id}\n\n")
        if video_label:
            f.write(f"**Video:** {video_label}\n\n")
        f.write(f"**Seq JSON:** {seq_label}\n\n")
        if window:
            f.write(f"**Window:** {window.get('start')} - {window.get('end')}\n\n")

        deviation = contract.overall.get("deviation_score")
        if deviation is not None:
            f.write(f"**Anomaly score:** {deviation:.4f}\n\n")
            top_feats = contract.overall.get("top_deviation_features") or []
            if top_feats:
                f.write("Top z-contributors:\n\n")
                for item in top_feats:
                    f.write(f"- {item['feature']}: z={item['z']:.2f}\n")
                f.write("\n")

        f.write("## Primary Focus\n\n")
        if not primary_cues:
            f.write("No primary coaching cue identified.\n")
        else:
            for cue in primary_cues:
                _write_cue_line(f, cue)

        f.write("\n## Secondary Notes\n\n")
        if not secondary_cues:
            f.write("No secondary notes.\n")
        else:
            for cue in secondary_cues:
                _write_cue_line(f, cue)

        if contract.cue_scores:
            f.write("\n## Cue Scores\n\n")
            for cue in contract.cue_scores:
                score = cue.get("score")
                score_txt = f"{float(score):.2f}" if score is not None else "n/a"
                severity = cue.get("severity", "unknown")
                source = cue.get("source", "unknown")
                f.write(f"- {cue['id']}: {score_txt} ({severity}, {source})\n")

        _write_metrics_v2(f, getattr(contract, "metrics_v2", None))

        f.write("\n## Key Features\n\n")
        for key, value in sorted(feats.items()):
            f.write(f"- {key}: {value}\n")


def _write_metrics_v2(f, m: Optional[Dict[str, object]]) -> None:
    if not m or not m.get("metrics"):
        return
    f.write(f"\n## Measurements (single camera, 2D; view: {m.get('view')}, {m.get('handedness')}-handed)\n\n")
    f.write("| Measurement | Value | Basis | Reliability | Caveat |\n|---|---|---|---|---|\n")
    for name, v in m["metrics"].items():
        f.write(f"| {name} | {v['value']:.3f} {v['unit']} | {v['basis']} | {v['reliability']:.2f} | {v['caveat']} |\n")
    if m.get("not_measured"):
        f.write("\nNot measurable from one 2D camera: " + ", ".join(m["not_measured"]) + ".\n")


def _write_cue_line(f, cue: Dict[str, object]) -> None:
    suffix = f" score={cue['score']:.2f}" if "score" in cue and cue["score"] is not None else ""
    phase_txt = f" [{cue['phase']}]" if cue.get("phase") else ""
    confidence_txt = f" confidence={cue['confidence']:.2f}" if cue.get("softened") and cue.get("confidence") is not None else ""
    evidence_txt = f" Evidence: {cue['evidence_summary']}." if cue.get("evidence_summary") else ""
    f.write(f"- ({cue['severity']}) {cue['cue']}  _[{cue['id']}]_{phase_txt}{suffix}{confidence_txt}{evidence_txt}\n")


def overlay_markers_for_hits(hits: List[Dict[str, object]]) -> List[str]:
    overlay_markers = {
        "frame_label",
        "feedback_panel",
        "pose_keypoints",
        "club_keypoints",
        "phase_bars",
    }
    overlay_markers.update(m for h in hits for m in (h.get("overlay", {}) or {}).get("markers", []))
    return sorted(overlay_markers)
