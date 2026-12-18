"""
Re-split the Roboflow club-keypoint export by SOURCE VIDEO, so no clip is in more than
one split (the Roboflow split leaks: every video is in train, valid and test; AUDIT §5.4).

  python scripts/make_club_split.py \
      --src "data/annotated_frames/Golf Club Keypoints.v9i.yolov8" \
      --map data/annotated_frames/frame_source_map.json \
      --out data/annotated_frames/club_split_v1

Default assignment (AUDIT §5.4): train = Swing1 + Swing2 + Golf-Swing-Comp-1,
valid = Golf-Swing-Comp-2, test = Swing3.

- train keeps every image, including Roboflow's brightness-augmented copies.
- valid/test keep ONE image per source frame (augmented copies would double-count),
  preferring the un-augmented copy from Roboflow's own valid/test split.

--negatives adds club-free images (empty labels) from scripts/mine_negatives.py to train.

Writes a YOLO dataset (data.yaml + <split>/images, <split>/labels) and
split_manifest.json, which records the source video and frame index of every image
(eval_club.py uses it to read native-resolution frames from the video).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

DEFAULT_ASSIGN = "train=Swing1,Swing2,Golf-Swing-Comp-1;valid=Golf-Swing-Comp-2;test=Swing3"
ROBOFLOW_SPLITS = ("train", "valid", "test")
_COMP = re.compile(r"^(Golf-Swing-Comp-\d+)_(\d+)_jpg\.rf\.")


def parse_assign(s: str) -> Dict[str, str]:
    """'train=A,B;test=C' -> {'A': 'train', 'B': 'train', 'C': 'test'}."""
    out: Dict[str, str] = {}
    for part in s.split(";"):
        split, videos = part.split("=")
        for v in videos.split(","):
            if v in out:
                raise ValueError(f"{v} assigned to two splits")
            out[v] = split.strip()
    return out


def source_of(name: str, frame_map: Dict[str, dict]) -> Tuple[str, int]:
    """(source video, frame index) of an exported image."""
    if name in frame_map:
        return frame_map[name]["video"], int(frame_map[name]["frame"])
    m = _COMP.match(name)
    if m:
        return m.group(1), int(m.group(2))
    raise ValueError(f"Unknown source for {name}")


def plan_split(images: List[Tuple[str, str]], frame_map: Dict[str, dict], assign: Dict[str, str]) -> List[dict]:
    """images: (roboflow_split, filename). Returns one record per kept image."""
    keep: List[dict] = []
    held: Dict[Tuple[str, int], dict] = {}   # dedupe for non-train splits
    for rf_split, name in images:
        video, frame = source_of(name, frame_map)
        if video not in assign:
            raise ValueError(f"Video {video} is not assigned to a split")
        rec = {"name": name, "roboflow_split": rf_split, "video": video, "frame": frame, "split": assign[video]}
        if rec["split"] == "train":
            keep.append(rec)
            continue
        key = (video, frame)
        prev = held.get(key)
        # Prefer an un-augmented copy (Roboflow only augments its train split).
        if prev is None or (prev["roboflow_split"] == "train" and rf_split != "train"):
            held[key] = rec
    return keep + list(held.values())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, help="Roboflow YOLOv8 export directory")
    ap.add_argument("--map", required=True, help="frame_source_map.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--assign", default=DEFAULT_ASSIGN)
    ap.add_argument("--negatives", nargs="*", default=[],
                    help="Dirs from mine_negatives.py; their club-free images are added to TRAIN only")
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    frame_map = json.loads(Path(args.map).read_text(encoding="utf-8"))
    images = [(s, p.name) for s in ROBOFLOW_SPLITS for p in sorted((src / s / "images").iterdir())]
    records = plan_split(images, frame_map, parse_assign(args.assign))
    for neg in map(Path, args.negatives):
        for item in json.loads((neg / "negatives_manifest.json").read_text(encoding="utf-8"))["kept"]:
            records.append({"name": item["name"], "src_dir": str(neg), "video": f"negatives:{neg.name}",
                            "frame": item["frame"], "split": "train"})

    if out.exists():
        shutil.rmtree(out)
    for rec in records:
        base = Path(rec["src_dir"]) if "src_dir" in rec else src / rec["roboflow_split"]
        for sub, ext in (("images", ""), ("labels", ".txt")):
            name = rec["name"] if not ext else Path(rec["name"]).stem + ext
            dst = out / rec["split"] / sub / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / sub / name, dst)

    splits = sorted({r["split"] for r in records})
    # No `path:` key: Ultralytics then resolves splits against this file's folder (portable to Modal).
    yaml_lines = [f"{'val' if s == 'valid' else s}: {s}/images" for s in splits]
    yaml_lines += ["", "kpt_shape: [3, 3]", "flip_idx: [0, 1, 2]", "", "nc: 1", "names: ['golf_club']", ""]
    (out / "data.yaml").write_text("\n".join(yaml_lines), encoding="utf-8")

    counts = Counter((r["split"], r["video"]) for r in records)
    manifest = {"assign": args.assign, "src": str(src), "negatives": args.negatives, "counts": {f"{s}/{v}": n for (s, v), n in sorted(counts.items())},
                "images": sorted(records, key=lambda r: (r["split"], r["video"], r["frame"], r["name"]))}
    (out / "split_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(json.dumps(manifest["counts"], indent=1))


if __name__ == "__main__":
    main()
