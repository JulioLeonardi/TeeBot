"""
Find the source video of each `frame_NNNN_jpg.rf.*` image in a Roboflow export, by comparing it
with frame NNNN of every candidate video (the name gives the frame, not the video). Writes the
frame_source_map.json that scripts/make_club_split.py reads. Golf-Swing-Comp-* images name their
video, so make_club_split.py handles them itself and they are skipped here.

  python scripts/map_frame_sources.py \
      --src "data/annotated_frames/Golf Club Keypoints.v10i.yolov8" \
      --videos data/swing_videos/Swing1.mp4 data/swing_videos/Swing2.mp4 data/swing_videos/Swing3.mp4 \
      --out data/annotated_frames/frame_source_map_v10.json

Each entry records `corr` (correlation with the chosen frame) and `margin` (how much better
than the runner-up video); the script stops if any match is weak or ambiguous.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

_FRAME = re.compile(r"^frame_(\d+)_jpg\.rf\.")
SIZE = (160, 90)


def _small(img: np.ndarray) -> np.ndarray:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), SIZE, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def _video_frames(path: str) -> Dict[int, np.ndarray]:
    cap, out, i = cv2.VideoCapture(path), {}, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        out[i] = _small(img)
        i += 1
    cap.release()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="Roboflow YOLOv8 export directory")
    ap.add_argument("--videos", nargs="+", required=True, help="Candidate source videos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min_corr", type=float, default=0.98)
    ap.add_argument("--min_margin", type=float, default=0.05)
    args = ap.parse_args()

    videos = {Path(v).stem: _video_frames(v) for v in args.videos}
    out, bad = {}, []
    for split in ("train", "valid", "test"):
        for p in sorted((Path(args.src) / split / "images").iterdir()):
            m = _FRAME.match(p.name)
            if not m:
                continue
            frame, img = int(m.group(1)), _small(cv2.imread(str(p)))
            scores = sorted(((float(img @ f[frame]), v) for v, f in videos.items() if frame in f), reverse=True)
            best, video = scores[0]
            margin = best - scores[1][0] if len(scores) > 1 else 1.0
            out[p.name] = {"split": split, "video": video, "frame": frame, "corr": round(best, 4), "margin": round(margin, 4)}
            if best < args.min_corr or margin < args.min_margin:
                bad.append((p.name, out[p.name]))
    if bad:
        raise SystemExit(f"{len(bad)} weak or ambiguous matches, e.g. {bad[:3]}")
    Path(args.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    counts: Dict[str, int] = {}
    for v in out.values():
        counts[v["video"]] = counts.get(v["video"], 0) + 1
    print(json.dumps({"mapped": len(out), "per_video": counts,
                      "min_corr": min(v["corr"] for v in out.values()),
                      "min_margin": min(v["margin"] for v in out.values())}))


if __name__ == "__main__":
    main()
