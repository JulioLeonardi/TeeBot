from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to sys.path for module imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.pipelines.extract import extract_swingseq
from src.dataio.schema import read_swingseq_json
from src.overlay.render import render_overlay_from_seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--yolo_weights", required=True)
    ap.add_argument("--yolo_device", default="auto")
    ap.add_argument("--pose_backend", default="mediapipe", choices=["mediapipe", "yolo"])
    ap.add_argument("--pose_weights", default=None)
    ap.add_argument("--pose_device", default="auto")
    ap.add_argument("--out_seq_dir", default="data/interim/seq")
    ap.add_argument("--out_video", default=None)
    ap.add_argument("--min_dur", type=float, default=0.6)
    ap.add_argument("--max_dur", type=float, default=2.5)
    ap.add_argument("--segment_classifier_model", default=None)
    ap.add_argument("--segment_classifier_meta", default=None)
    ap.add_argument("--segment_classifier_threshold", type=float, default=0.5)
    args = ap.parse_args()

    video = Path(args.video)
    out_seq_dir = Path(args.out_seq_dir)
    out_seq_dir.mkdir(parents=True, exist_ok=True)

    base_seq = out_seq_dir / f"{video.stem}_seq.json"

    # Extract + segment. We don’t care about swing slices here; we want the full seq audit file.
    outs = extract_swingseq(
        video_path=video,
        out_seq_json=base_seq,
        yolo_weights_path=args.yolo_weights,
        pose_weights_path=args.pose_weights,
        yolo_device=args.yolo_device,
        pose_device=args.pose_device,
        pose_backend=args.pose_backend,
        segment=True,
        segment_classifier_model=args.segment_classifier_model,
        segment_classifier_meta=args.segment_classifier_meta,
        segment_classifier_threshold=args.segment_classifier_threshold,
        # keep these ON so the full seq gets segmentation meta; postprocess is irrelevant for window viz
        do_postprocess=False,
        do_phase_label=False,
    )

    full_seq_path = base_seq.with_name(f"{video.stem}_full_seq.json")
    seq = read_swingseq_json(full_seq_path, strict=True)

    out_video = args.out_video or str(Path("data/outputs/overlays") / f"{video.stem}_seg_debug.mp4")
    Path(out_video).parent.mkdir(parents=True, exist_ok=True)

    # We only need the swing window overlay marker; indices can be empty.
    render_overlay_from_seq(
        seq=seq,
        indices={},
        overlay_markers=["swing_windows"],
        out_path=out_video,
        video_path=str(video),
    )

    print(f"[OK] Full seq: {full_seq_path}")
    print(f"[OK] Seg debug overlay: {out_video}")


if __name__ == "__main__":
    main()
