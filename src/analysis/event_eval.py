"""
Score detected swing events against hand labels (pure functions; CLI: scripts/eval_events.py).

Labels come from the sheet built by scripts/build_event_label_sheet.py:

  {"format": "teebot.event_labels.v1",
   "videos": {"Swing1": {"done": true, "t_ms": [...], "repeats": [...],
                         "swings": [{"events": {"address": 12, ..., "finish": null}}]}}}

- Event values are source frame indices; null = the labeller could not tell; absent = not labelled yet.
- `repeats` are frames identical to the one before them (slow-motion exports). The labeller only sees
  the first frame of such a run, so labels and predictions are both mapped to it before comparing.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

FORMAT = "teebot.event_labels.v1"
EVENTS = ["address", "takeaway", "backswing", "top", "downswing", "impact", "finish"]


def first_of_run(n_frames: int, repeats: Sequence[int]) -> np.ndarray:
    """[n_frames] index of the first frame of each frame's run of identical frames."""
    first = np.arange(n_frames)
    for i in sorted(repeats):
        first[i] = first[i - 1]
    return first


def match_swings(labels: List[Tuple[int, int]], preds: List[Tuple[int, int]]) -> List[Optional[int]]:
    """Index of the predicted swing for each labelled one (or None): one-to-one, largest frame overlap first."""
    overlaps = sorted(((min(lb, pb) - max(la, pa) + 1, -i, -j)
                       for i, (la, lb) in enumerate(labels) for j, (pa, pb) in enumerate(preds)), reverse=True)
    out: List[Optional[int]] = [None] * len(labels)
    for ov, i, j in overlaps:
        if ov > 0 and out[-i] is None and -j not in out:
            out[-i] = -j
    return out


def compare_video(label: Dict, pred_swings: List[Dict]) -> Dict:
    """
    Compare one video. `pred_swings` is the "swings" list of a session.json.
    Error = predicted minus labelled frame, so negative means detected too early.
    """
    t_ms = label["t_ms"]
    first = first_of_run(len(t_ms), label["repeats"])
    labelled = [s["events"] for s in label["swings"]]
    spans = []
    for k, ev in enumerate(labelled):
        frames = [f for f in ev.values() if f is not None]
        if not frames:
            raise ValueError(f"labelled swing {k + 1} has no events")
        spans.append((min(frames), max(frames)))
    match = match_swings(spans, [tuple(p["frames"]) for p in pred_swings])
    rows = []
    for k, (ev, j) in enumerate(zip(labelled, match)):
        if j is None:
            continue
        for name in EVENTS:
            if ev.get(name) is None:
                continue
            p = pred_swings[j]["events"][name]
            a, b = int(first[ev[name]]), int(first[p["frame_idx"]])
            rows.append({"swing": k + 1, "pred_swing": j + 1, "event": name, "label": a, "pred": b,
                         "err_frames": b - a, "err_ms": round(t_ms[b] - t_ms[a], 1), "confidence": p["confidence"]})
    return {
        "labelled_swings": len(labelled), "predicted_swings": len(pred_swings),
        "missed_swings": [k + 1 for k, j in enumerate(match) if j is None],
        "extra_swings": [j + 1 for j in range(len(pred_swings)) if j not in match],
        "events": rows,
    }


def summarize(rows: List[Dict], tolerances: Sequence[int] = (1, 2, 5)) -> Dict[str, Dict]:
    """Per-event error statistics over the compared events of all videos."""
    out = {}
    for name in EVENTS:
        err = np.array([r["err_frames"] for r in rows if r["event"] == name], float)
        if not len(err):
            continue
        ms = np.array([r["err_ms"] for r in rows if r["event"] == name], float)
        out[name] = {
            "n": len(err),
            "median_abs_frames": float(np.median(np.abs(err))), "mean_abs_frames": round(float(np.abs(err).mean()), 2),
            "max_abs_frames": float(np.abs(err).max()), "bias_frames": round(float(err.mean()), 2),
            "median_abs_ms": round(float(np.median(np.abs(ms))), 1),
            "within": {str(t): round(float((np.abs(err) <= t).mean()), 3) for t in tolerances},
        }
    return out
