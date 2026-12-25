"""
Score detected swing events against hand labels (Phase 8).

  python scripts/eval_events.py --labels data/annotated_frames/event_labels.json \
      --sessions data/outputs/event_sessions/*/session.json --out data/outputs/event_eval/two_stage.json

Sessions are matched to labels by video file name. Only videos marked "done" in the labelling sheet
are scored, so missed and extra swings are meaningful. Metrics: see src/analysis/event_eval.py.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.event_eval import FORMAT, compare_video, summarize  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--labels", required=True)
    ap.add_argument("--sessions", nargs="+", required=True, help="session.json files (wildcards allowed), one per video")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    if labels.get("format") != FORMAT:
        raise SystemExit(f"{args.labels}: expected format {FORMAT!r}")
    sessions = {}
    for path in [p for pat in args.sessions for p in sorted(glob.glob(pat))]:
        s = json.loads(Path(path).read_text(encoding="utf-8"))
        video = Path(s["video"]["path"]).stem
        if video in sessions:
            raise SystemExit(f"two sessions for {video}: {sessions[video][0]} and {path}")
        sessions[video] = (path, s)

    per_video, rows, skipped = {}, [], {}
    for video, lab in labels["videos"].items():
        if not lab["done"]:
            skipped[video] = "labels not marked done"
        elif video not in sessions:
            skipped[video] = "no session given"
        else:
            path, s = sessions[video]
            n_dec = s["progress"]["frames_done"]
            if n_dec != len(lab["t_ms"]):
                raise SystemExit(f"{video}: labels have {len(lab['t_ms'])} frames, {path} has {n_dec}; not the same video")
            per_video[video] = {"session": path, **compare_video(lab, s["swings"])}
            rows += per_video[video]["events"]
    if not per_video:
        raise SystemExit(f"nothing to score: {skipped}")

    res = {"labels": args.labels, "skipped": skipped, "per_event": summarize(rows),
           "swings": {k: sum(v[k] for v in per_video.values()) for k in ("labelled_swings", "predicted_swings")}
           | {k: sum(len(v[k]) for v in per_video.values()) for k in ("missed_swings", "extra_swings")},
           "per_video": per_video}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")

    for video, why in skipped.items():
        print(f"skipped {video}: {why}")
    print("swings:", ", ".join(f"{k.replace('_swings', '')} {v}" for k, v in res["swings"].items()))
    print(f"{'event':<10} {'n':>3} {'med|err|':>8} {'mean|err|':>9} {'max':>5} {'bias':>6} {'<=1':>5} {'<=2':>5} {'<=5':>5}   (frames)")
    for name, m in res["per_event"].items():
        w = m["within"]
        print(f"{name:<10} {m['n']:>3} {m['median_abs_frames']:>8.1f} {m['mean_abs_frames']:>9.1f} {m['max_abs_frames']:>5.0f} "
              f"{m['bias_frames']:>+6.1f} {w['1']:>5.2f} {w['2']:>5.2f} {w['5']:>5.2f}")


if __name__ == "__main__":
    main()
