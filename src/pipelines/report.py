"""
Score a SwingSeq (or a video with an associated seq) -> features + rules + optional model + overlay + markdown report.

Usage:
  python -m golfai.pipelines.report --seq_json path/to/_seq.json --club driver --rules configs/feedback_rules.yaml --out_dir data/outputs
  python -m golfai.pipelines.report --video path/to.mp4 --seq_json path/to/_seq.json ...
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.dataio.schema import read_swingseq_json
from src.feedback.contract import build_feedback_contract, write_feedback_contract
from src.overlay.render import render_overlay_from_seq
from src.pipelines.scoring_common import (
    compute_anomaly,
    compute_bundle_with_overlay_prep,
    feedback_panel_lines,
    focus_seq_for_feedback,
    overlay_markers_for_hits,
    render_report_markdown,
)
from src.rules.engine import apply_rules, load_rules


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_json", required=True, help="Path to *_seq.json (SwingSeq JSON)")
    ap.add_argument("--video", default=None, help="Optional video path (defaults to seq.meta.src if present)")
    ap.add_argument("--club", default="any")
    ap.add_argument("--rules", default="configs/feedback_rules.yaml")
    ap.add_argument("--model", default="models/isoforest_pipeline.joblib")
    ap.add_argument("--meta", default="models/isoforest_meta.json")
    ap.add_argument("--out_dir", default="out")
    ap.add_argument("--make_overlay", action="store_true", default=True)
    ap.add_argument("--no_make_overlay", action="store_false", dest="make_overlay")
    ap.add_argument("--no_focus_swing_motion", action="store_true", help="Do not crop a single-swing seq to the detected swing-motion window before scoring")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq = read_swingseq_json(args.seq_json, strict=True)
    seq, focus_window = focus_seq_for_feedback(seq, enabled=not args.no_focus_swing_motion)
    if focus_window:
        print(f"[OK] Focused seq window: {focus_window['start']} - {focus_window['end']}")
    bundle = compute_bundle_with_overlay_prep(seq)
    feats, indices = bundle.feats, bundle.indices
    anomaly_score, z_expl = compute_anomaly(feats, model_path=args.model, meta_path=args.meta)

    rules = load_rules(args.rules) if os.path.exists(args.rules) else []
    hits = apply_rules(rules, feats, args.club)

    stem = Path(args.seq_json).stem.replace("_seq", "")
    contract = build_feedback_contract(
        seq=seq,
        feats=feats,
        hits=hits,
        anomaly_score=anomaly_score,
        z_expl=z_expl,
        swing_id=stem,
    )
    extra = dict(seq.extra or {})
    extra["overlay_phase_windows"] = dict(contract.phase_assessment.get("windows") or {})
    seq.extra = extra

    md_path = out_dir / f"{stem}_report.md"
    render_report_markdown(
        report_path=md_path,
        swing_id=stem,
        video_label=args.video or seq.meta.src,
        seq_label=args.seq_json,
        window=contract.window,
        contract=contract,
        feats=feats,
    )

    if args.make_overlay:
        out_video = str(out_dir / f"{stem}_overlay.mp4")
        render_overlay_from_seq(
            seq,
            indices=indices,
            overlay_markers=overlay_markers_for_hits(hits),
            out_path=out_video,
            video_path=args.video or seq.meta.src,
            feedback_lines=feedback_panel_lines(contract),
        )
        print(f"[OK] Overlay: {out_video}")

    print(f"[OK] Report: {md_path}")
    contract_path = out_dir / f"{stem}_feedback.json"
    write_feedback_contract(contract, contract_path)
    print(f"[OK] Feedback JSON: {contract_path}")
    if anomaly_score is not None:
        print(f"[OK] Anomaly score: {anomaly_score:.4f}")
    for cue in contract.final_cues:
        print(f" - {cue['id']}: {cue['cue']}")


if __name__ == "__main__":
    main()
