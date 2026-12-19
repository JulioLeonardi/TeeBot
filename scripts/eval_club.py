"""
Evaluate a club keypoint model on a split made by make_club_split.py (Phase 2.3 / 4).

  python scripts/eval_club.py --weights data/models/YOLO/best.pt \
      --split_dir data/annotated_frames/club_split_v1 --split test \
      --videos data/swing_videos --out data/outputs/club_eval/best_test.json

If a sample's source video is in --videos, the model sees the native-resolution video frame
(what production sees) and labels are scaled to it; otherwise it sees the exported 1280x720
(stretched) image. --negatives takes videos with NO club in them and reports false
positives per 1000 frames. Metrics: see src/analysis/club_eval.py.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.club_eval import evaluate, false_positive_rate, parse_yolo_pose_label  # noqa: E402
from src.models import registry  # noqa: E402
from src.models.base import ModelSpec  # noqa: E402
from src.video.source import VideoSource  # noqa: E402


def read_frames(video: Path, indices: List[int]) -> Dict[int, "cv2.typing.MatLike"]:
    """Decode sequentially (as the source map was built) and keep the wanted frame indices."""
    want, out = set(indices), {}
    cap = cv2.VideoCapture(str(video))
    i = 0
    while want - out.keys():
        ok, frame = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = frame
        i += 1
    cap.release()
    missing = want - out.keys()
    if missing:
        raise RuntimeError(f"{video}: could not read frames {sorted(missing)[:5]}...")
    return out


def predict_all(model, images: list, batch: int) -> list:
    preds = []
    for i in range(0, len(images), batch):
        preds += model.predict(images[i:i + batch])
    return preds


def predict_sequential(model, video: Path, wanted: set, batch: int):
    """Run the model on EVERY frame up to the last wanted one, in order (as the session runner does);
    return (images, predictions) of the wanted frames."""
    images, preds, buf = {}, {}, []
    cap = cv2.VideoCapture(str(video))

    def flush():
        for (i, img), p in zip(buf, model.predict([b[1] for b in buf])):
            if i in wanted:
                images[i], preds[i] = img, p
        buf.clear()

    i = 0
    while i <= max(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        buf.append((i, frame))
        if len(buf) == batch:
            flush()
        i += 1
    if buf:
        flush()
    cap.release()
    if wanted - preds.keys():
        raise RuntimeError(f"{video}: could not read frames {sorted(wanted - preds.keys())[:5]}...")
    return images, preds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--weights", required=True, help="Model weights; for --kind club_two_stage: '<detector.pt>|<heatmap.pt>'")
    ap.add_argument("--kind", default="yolo", help="Registry model kind: yolo or club_two_stage")
    ap.add_argument("--split_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--videos", help="Directory with <source video>.mp4, to evaluate on native frames")
    ap.add_argument("--negatives", nargs="*", default=[], help="Videos with no club in them")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--imgsz", type=int, default=ModelSpec.imgsz)
    ap.add_argument("--conf", type=float, default=ModelSpec.conf)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--sequential", action="store_true",
                    help="Run on every video frame in order (needed for frame-to-frame state, e.g. the two-stage box fallback)")
    ap.add_argument("--fallback_frames", type=int, default=ModelSpec.fallback_frames,
                    help="club_two_stage: max consecutive fallback frames (0 = off)")
    ap.add_argument("--fallback_min_conf", type=float, default=ModelSpec.fallback_min_conf,
                    help="club_two_stage: min mean heatmap peak for a fallback")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    split_dir = Path(args.split_dir)
    manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    recs = [r for r in manifest["images"] if r["split"] == args.split]
    model = registry.get_model(ModelSpec(args.kind, args.weights, "roboflow_v9", device=args.device,
                                         imgsz=args.imgsz, conf=args.conf, fallback_frames=args.fallback_frames,
                                         fallback_min_conf=args.fallback_min_conf))

    by_video = defaultdict(list)
    for r in recs:
        by_video[r["video"]].append(r)
    results = {"kind": args.kind, "weights": args.weights, "split_dir": str(split_dir), "split": args.split,
               "device": model.device, "imgsz": args.imgsz, "conf": args.conf, "sequential": args.sequential,
               "fallback": {k: getattr(model, k) for k in ("fallback_frames", "fallback_min_conf") if hasattr(model, k)},
               "per_video": {}}
    all_samples = []
    for video, vrecs in sorted(by_video.items()):
        vpath = Path(args.videos) / f"{video}.mp4" if args.videos else None
        if hasattr(model, "reset"):
            model.reset()
        if vpath is not None and vpath.exists() and args.sequential:
            frames, preds_by_frame = predict_sequential(model, vpath, {r["frame"] for r in vrecs}, args.batch)
            images = [frames[r["frame"]] for r in vrecs]
            preds = [preds_by_frame[r["frame"]] for r in vrecs]
            source = "native video frames, every frame in order"
        else:
            if vpath is not None and vpath.exists():
                frames = read_frames(vpath, [r["frame"] for r in vrecs])
                images = [frames[r["frame"]] for r in vrecs]
                source = "native video frames"
            else:
                images = [cv2.imread(str(split_dir / args.split / "images" / r["name"])) for r in vrecs]
                source = "exported images (stretched to 1280x720)"
            fb = getattr(model, "fallback_frames", None)
            if fb is not None:
                model.fallback_frames = 0          # labelled frames are not consecutive
            preds = predict_all(model, images, args.batch)
            if fb is not None:
                model.fallback_frames = fb
        samples = []
        for r, img, det in zip(vrecs, images, preds):
            h, w = img.shape[:2]
            label = (split_dir / args.split / "labels" / (Path(r["name"]).stem + ".txt")).read_text()
            samples.append({"gts": parse_yolo_pose_label(label, w, h), "pred_xy": None if det is None else det.xy})
        h, w = images[0].shape[:2]
        results["per_video"][video] = {"source": source, "resolution": [w, h], **evaluate(samples)}
        all_samples += samples
    results["overall"] = evaluate(all_samples)

    if args.negatives:
        n = hits = 0
        for path in args.negatives:
            if hasattr(model, "reset"):
                model.reset()
            with VideoSource(path) as src:
                buf = []
                for fr in src:
                    buf.append(fr.image)
                    if len(buf) == args.batch:
                        hits += sum(d is not None for d in model.predict(buf))
                        n, buf = n + len(buf), []
                if buf:
                    hits += sum(d is not None for d in model.predict(buf))
                    n += len(buf)
        results["negatives"] = {"videos": args.negatives, **false_positive_rate(n, hits)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    o = results["overall"]
    print(f"{args.split}: n={o['n_samples']} det={o['detection_rate']:.3f} "
          f"PCK px {o['all']['pck_px']} shaft {o['all']['pck_shaft']} median_err {o['all']['median_err_px']}")


if __name__ == "__main__":
    main()
