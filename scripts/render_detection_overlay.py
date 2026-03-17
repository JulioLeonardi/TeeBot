from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Add project root to sys.path for module imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.dataio.schema import read_swingseq_json
from src.overlay.render import render_overlay_from_seq


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--full_seq_json", required=True, help="Full-sequence JSON with club detections")
    ap.add_argument("--video", required=True, help="Source video path")
    ap.add_argument("--out", required=True, help="Output overlay video path")
    ap.add_argument(
        "--markers",
        nargs="+",
        default=["club_keypoints", "swing_windows", "frame_label"],
        help="Overlay markers to render",
    )
    args = ap.parse_args()

    seq = read_swingseq_json(args.full_seq_json, strict=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    print(
        json.dumps(
            {
                "full_seq_json": args.full_seq_json,
                "video": args.video,
                "out": args.out,
                "markers": args.markers,
            },
            indent=2,
        )
    )

    render_overlay_from_seq(
        seq=seq,
        indices={},
        overlay_markers=args.markers,
        out_path=args.out,
        video_path=args.video,
    )
    print(f"[OK] Overlay: {args.out}")


if __name__ == "__main__":
    main()
