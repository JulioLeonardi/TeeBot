"""
Scores a video going through our entire pipeline.

Supports both:
- single isolated swing videos
- segmented multi-swing videos / compilations
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from src.dataio.naming import OutputLayout, overlay_path, report_path, seq_path
from src.dataio.schema import read_swingseq_json, write_swingseq_json
from src.detect.swing_segments import SegmentConfig
from src.feedback.contract import build_feedback_contract, write_feedback_contract
from src.overlay.render import render_overlay_from_seq
from src.pipelines.extract import extract_swingseq
from src.pipelines.scoring_common import (
    compute_anomaly,
    compute_bundle_with_overlay_prep,
    feedback_panel_lines,
    focus_seq_for_feedback,
    overlay_markers_for_hits,
    render_report_markdown,
)
from src.rules.engine import apply_rules, load_rules


def _score_seq(
    *,
    seq_out: Path,
    rep_out: Path,
    contract_out: Path,
    ov_out: Path,
    video: Path,
    club: str,
    rules_path: str,
    model_path: str,
    meta_path: str,
    make_overlay: bool,
) -> None:
    seq = read_swingseq_json(seq_out, strict=True)
    bundle = compute_bundle_with_overlay_prep(seq)
    feats, indices = bundle.feats, bundle.indices
    anomaly_score, z_expl = compute_anomaly(feats, model_path=model_path, meta_path=meta_path)

    rules = load_rules(rules_path) if os.path.exists(rules_path) else []
    hits = apply_rules(rules, feats, club)

    stem = seq_out.stem.replace("_seq", "")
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

    render_report_markdown(
        report_path=rep_out,
        swing_id=stem,
        video_label=str(video),
        seq_label=str(seq_out),
        window=contract.window,
        contract=contract,
        feats=feats,
    )

    print(f"[OK] Report: {rep_out}")
    write_feedback_contract(contract, contract_out)
    print(f"[OK] Feedback JSON: {contract_out}")

    if make_overlay:
        ov_out.parent.mkdir(parents=True, exist_ok=True)
        render_overlay_from_seq(
            seq,
            indices=indices,
            overlay_markers=overlay_markers_for_hits(hits),
            out_path=str(ov_out),
            video_path=str(video),
            feedback_lines=feedback_panel_lines(contract),
        )
        print(f"[OK] Overlay: {ov_out}")


def _focus_single_swing_seq_inplace(seq_out: Path) -> Optional[Dict[str, int]]:
    seq = read_swingseq_json(seq_out, strict=True)
    focused_seq, focus_window = focus_seq_for_feedback(seq, enabled=True)
    if not focus_window:
        return None
    write_swingseq_json(focused_seq, seq_out)
    return focus_window


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Path to a swing video")
    ap.add_argument("--swing_id", type=int, default=1, help="Used for naming outputs on non-segmented videos")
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
    ap.add_argument("--make_overlay", action="store_true", default=True)
    ap.add_argument("--no_make_overlay", action="store_false", dest="make_overlay")
    ap.add_argument("--no_postprocess", action="store_true", help="Disable post-capture Bayes smoothing step")
    ap.add_argument("--no_phase_label", action="store_true", help="Disable phase labeling step")
    ap.add_argument("--segment", action="store_true", help="Run segmentation and score each detected swing")
    ap.add_argument("--segment_primary_signal", default="pose", choices=["pose", "hybrid"])
    ap.add_argument("--segment_classifier_model", default="data/models/swing_window_classifier_v3.joblib")
    ap.add_argument("--segment_classifier_meta", default="data/models/swing_window_classifier_v3_meta.json")
    ap.add_argument("--segment_classifier_threshold", type=float, default=0.5)
    ap.add_argument("--no_focus_swing_motion", action="store_true", help="Do not crop single-swing feedback to the detected swing-motion window")

    ap.add_argument("--phase_backend", default="legacy", choices=["legacy", "v2"], help="Phase labels: legacy club state machine or v2 swing events")
    ap.add_argument("--handedness", default="right", choices=["right", "left"])
    ap.add_argument("--no_write_v2", action="store_true", help="Do not write the tracked v2 .npz next to each seq JSON")
    ap.add_argument("--no_pose", action="store_true", help="Disable pose extraction (not recommended)")
    ap.add_argument("--no_club", action="store_true", help="Disable club extraction (not recommended)")
    args = ap.parse_args()

    video = Path(args.video)
    if not video.exists():
        raise SystemExit(f"[FATAL] Video not found: {video}")

    layout = OutputLayout.under(args.out_root).ensure()
    seq_out = seq_path(layout, video, swing_id=args.swing_id)
    rep_out = report_path(layout, video, swing_id=args.swing_id)
    ov_out = overlay_path(layout, video, swing_id=args.swing_id)
    seg_base_seq = layout.seq_dir / f"{video.stem}_seq.json"

    outs = extract_swingseq(
        video_path=video,
        out_seq_json=seg_base_seq if args.segment else seq_out,
        yolo_weights_path=args.yolo_weights if not args.no_club else None,
        pose_weights_path=args.pose_weights,
        yolo_device=args.yolo_device,
        pose_device=args.pose_device,
        pose_backend=args.pose_backend,
        include_pose=not args.no_pose,
        include_club=not args.no_club,
        do_postprocess=not args.no_postprocess,
        do_phase_label=not args.no_phase_label,
        segment=bool(args.segment),
        segment_cfg=SegmentConfig(primary_signal=args.segment_primary_signal),
        segment_classifier_model=args.segment_classifier_model if args.segment else None,
        segment_classifier_meta=args.segment_classifier_meta if args.segment else None,
        segment_classifier_threshold=float(args.segment_classifier_threshold),
        write_v2=not args.no_write_v2,
        phase_backend=args.phase_backend,
        handedness=args.handedness,
    )

    if args.segment:
        seq_paths = [Path(p) for p in (outs if isinstance(outs, list) else [outs]) if "_swing" in Path(p).stem]
        print(f"[OK] Segmented swings: {len(seq_paths)}")
        for one_seq in seq_paths:
            stem = one_seq.stem.replace("_seq", "")
            rep_i = layout.reports_dir / f"{stem}_report.md"
            contract_i = layout.reports_dir / f"{stem}_feedback.json"
            ov_i = layout.overlays_dir / f"{stem}_overlay.mp4"
            _score_seq(
                seq_out=one_seq,
                rep_out=rep_i,
                contract_out=contract_i,
                ov_out=ov_i,
                video=video,
                club=args.club,
                rules_path=args.rules,
                model_path=args.model,
                meta_path=args.meta,
                make_overlay=bool(args.make_overlay),
            )
    else:
        focus_window = None
        if not args.no_focus_swing_motion:
            focus_window = _focus_single_swing_seq_inplace(seq_out)
        print(f"[OK] Seq JSON: {seq_out}")
        if focus_window:
            print(f"[OK] Focused single-swing window: {focus_window['start']} - {focus_window['end']}")
        _score_seq(
            seq_out=seq_out,
            rep_out=rep_out,
            contract_out=rep_out.with_name(rep_out.stem.replace("_report", "") + "_feedback.json"),
            ov_out=ov_out,
            video=video,
            club=args.club,
            rules_path=args.rules,
            model_path=args.model,
            meta_path=args.meta,
            make_overlay=bool(args.make_overlay),
        )


if __name__ == "__main__":
    main()
