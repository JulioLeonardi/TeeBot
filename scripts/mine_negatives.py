"""
Mine hard negatives for the club model (Phase 4.1): frames of club-free footage on which
the current model still detects a "club".

  python scripts/mine_negatives.py --weights data/models/YOLO/best.pt \
      --video "data/negative_videos/Nature trail.mp4" --start_frame 6458 \
      --out data/annotated_frames/negatives_v1

Every --stride-th frame in [start_frame, end_frame) is scored. Of the frames with a
detection, up to --n are kept, highest box confidence first, at least --min_gap_s apart
so they aren't near-duplicates. Each kept frame is written as <out>/images/*.jpg with an
empty label file (= "no club"), plus negatives_manifest.json.

Keep any footage used for false-positive EVALUATION out of the mined range.
("Cut nature trail.mp4" = frames 0-5557 of "Nature trail.mp4", hence --start_frame 6458.)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import registry  # noqa: E402
from src.models.base import ModelSpec  # noqa: E402


def select(hits: list, n: int, min_gap: int) -> list:
    """hits: (frame, box_conf). Highest confidence first, no two within min_gap frames."""
    kept: list = []
    for f, c in sorted(hits, key=lambda h: -h[1]):
        if len(kept) >= n:
            break
        if all(abs(f - k) >= min_gap for k, _ in kept):
            kept.append((f, c))
    return sorted(kept)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start_frame", type=int, default=0)
    ap.add_argument("--end_frame", type=int)
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--min_gap_s", type=float, default=2.0)
    ap.add_argument("--conf", type=float, default=ModelSpec.conf)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    model = registry.get_model(ModelSpec("yolo", args.weights, "roboflow_v9", device=args.device, conf=args.conf))
    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    end = args.end_frame or int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    hits, scanned, i, buf = [], 0, 0, []

    def flush():
        nonlocal scanned
        dets = model.predict([b[1] for b in buf])
        hits.extend((f, float(d.box_conf)) for (f, _), d in zip(buf, dets) if d is not None)
        scanned += len(buf)
        buf.clear()

    while i < end and cap.grab():
        if i >= args.start_frame and (i - args.start_frame) % args.stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                buf.append((i, frame))
                if len(buf) == args.batch:
                    flush()
        i += 1
    if buf:
        flush()
    cap.release()

    kept = select(hits, args.n, int(round(args.min_gap_s * fps)))
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)
    want = {f for f, _ in kept}
    cap = cv2.VideoCapture(args.video)
    stem = Path(args.video).stem.replace(" ", "_")
    names = {}
    i = 0   # decode sequentially again (seeking is not frame-exact for H.264)
    while len(names) < len(want) and cap.grab():
        if i in want:
            _, frame = cap.retrieve()
            names[i] = f"neg_{stem}_{i:06d}.jpg"
            cv2.imwrite(str(out / "images" / names[i]), frame)
            (out / "labels" / (Path(names[i]).stem + ".txt")).write_text("")
        i += 1
    cap.release()
    if len(names) < len(want):
        raise RuntimeError(f"Could not read frames {sorted(want - names.keys())[:5]}")

    manifest = {"video": args.video, "weights": args.weights, "conf": args.conf, "range": [args.start_frame, end],
                "stride": args.stride, "frames_scanned": scanned, "frames_with_detection": len(hits),
                "fp_per_1000_scanned": 1000.0 * len(hits) / scanned if scanned else None,
                "kept": [{"name": names[f], "frame": f, "box_conf": round(c, 3)} for f, c in kept]}
    (out / "negatives_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in manifest.items() if k != "kept"} | {"kept": len(kept)}, indent=1))


if __name__ == "__main__":
    main()
