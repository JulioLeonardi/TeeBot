from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable, List


def _iter_seq_jsons(seq_dir: Path, pattern: str) -> Iterable[Path]:
    for path in sorted(seq_dir.glob(pattern)):
        if path.is_file():
            yield path


def _load_window_meta(seq_json: Path) -> dict:
    obj = json.loads(seq_json.read_text(encoding="utf-8"))
    extra = obj.get("extra") or {}
    swing_mgr = extra.get("swing_manager") or {}
    return {
        "swing_index": swing_mgr.get("swing_index"),
        "window_start": swing_mgr.get("window_start"),
        "window_end": swing_mgr.get("window_end"),
        "duration_s": swing_mgr.get("duration_s"),
        "source_full_seq": swing_mgr.get("source_full_seq"),
    }


def _find_clip_path(seq_json: Path, clip_dir: Path | None) -> str:
    if clip_dir is None or not clip_dir.exists():
        return ""
    stem_bits = seq_json.stem.split("_swing")
    if len(stem_bits) != 2:
        return ""
    swing_idx = stem_bits[1].replace("_seq", "")
    matches = sorted(clip_dir.glob(f"*_{int(swing_idx):03d}_*.mp4"))
    return str(matches[0]) if matches else ""


def build_label_rows(seq_dir: Path, clip_dir: Path | None, pattern: str) -> List[dict]:
    rows: List[dict] = []
    for seq_json in _iter_seq_jsons(seq_dir, pattern):
        meta = _load_window_meta(seq_json)
        rows.append(
            {
                "candidate_id": seq_json.stem,
                "label": "",
                "notes": "",
                "seq_json": str(seq_json),
                "clip_path": _find_clip_path(seq_json, clip_dir),
                **meta,
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_dir", required=True, help="Directory containing *_swing*_seq.json files")
    ap.add_argument("--out_csv", required=True, help="Output CSV path for labeling")
    ap.add_argument("--clip_dir", default=None, help="Optional directory with exported review clips")
    ap.add_argument("--pattern", default="*_swing*_seq.json", help="Glob pattern for candidate seq JSONs")
    args = ap.parse_args()

    seq_dir = Path(args.seq_dir)
    clip_dir = Path(args.clip_dir) if args.clip_dir else None
    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    rows = build_label_rows(seq_dir, clip_dir, args.pattern)
    if not rows:
        raise SystemExit(f"[FATAL] No swing seq JSONs found in {seq_dir}")

    fieldnames = list(rows[0].keys())
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[OK] Label sheet: {out_csv} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
