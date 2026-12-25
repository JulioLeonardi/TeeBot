"""
Build an offline page for labelling swing events frame by frame (Phase 8).

  python scripts/build_event_label_sheet.py --videos data/swing_videos/*.mp4 --out data/outputs/event_sheet

Open <out>/index.html in Chrome or Edge. Frames are exported as images, because browsers cannot seek a
video to an exact frame. Frame numbers match the session runner's `frame_idx`. Frames the runner
treats as repeats are skipped. Detected events are deliberately not shown, so they cannot bias the labels.
Save the downloaded file as data/annotated_frames/event_labels.json (git-ignored).
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.event_eval import EVENTS, FORMAT  # noqa: E402
from src.session.config import SessionConfig  # noqa: E402
from src.session.runner import _thumb  # noqa: E402
from src.video.source import VideoSource  # noqa: E402

TEMPLATE = Path(__file__).with_name("event_label_sheet.html")


def export_frames(video: str, out_dir: Path, width: int) -> dict:
    """Write each distinct frame as <index>.jpg; return the timestamps and repeated frame indices."""
    out_dir.mkdir(parents=True, exist_ok=True)
    t_ms, repeats, prev = [], [], None
    with VideoSource(video) as src:
        for f in src:
            t_ms.append(round(f.t_ms, 2))
            thumb = _thumb(f.image)
            is_repeat = prev is not None and int(np.abs(thumb - prev).max()) <= SessionConfig.dedupe_max_diff
            prev = thumb
            if is_repeat:
                repeats.append(f.index)
                continue
            h, w = f.image.shape[:2]
            img = f.image if w <= width else cv2.resize(f.image, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
            if not cv2.imwrite(str(out_dir / f"{f.index}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85]):
                raise RuntimeError(f"could not write {out_dir / f'{f.index}.jpg'}")
    return {"t_ms": t_ms, "repeats": repeats}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--videos", nargs="+", required=True, help="Video files (wildcards allowed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1280, help="Width of the exported images")
    args = ap.parse_args()

    out = Path(args.out)
    videos = {}
    for path in [p for pat in args.videos for p in sorted(glob.glob(pat))]:
        name = Path(path).stem
        if name in videos:
            raise SystemExit(f"two videos named {name}")
        videos[name] = export_frames(path, out / "frames" / name, args.width)
        print(f"{name}: {len(videos[name]['t_ms'])} frames, {len(videos[name]['repeats'])} repeats skipped")
    if not videos:
        raise SystemExit("no videos found")
    data = json.dumps({"format": FORMAT, "events": EVENTS, "videos": videos}).replace("<", "\\u003c")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*DATA*/null", data)
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"open {(out / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
