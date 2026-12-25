"""
The web app's result: run the session runner on one upload and return everything the browser
needs as one JSON-safe dict. The browser draws the overlay on a canvas over the user's own video,
so there is no server-side render or transcode.

Format "teebot.app_result.v1":
  video     fps, w, h, n_frames (as decoded on the server)
  frames    t_ms per frame; body / club: per frame a flat [x0, y0, x1, y1, ...] list in pixels
            (null where a point is missing); body_state / club_state: one digit per point
            (PointState: 2 = measured, 3 = estimated in a short gap, 0 = missing)
  names     body / club keypoint names, in the order of the flat lists
  swings    per swing: frames, events {name: {frame_idx, t_ms, confidence}}, view, metrics
            [{name, value, unit, basis, reliability, description, caveat}], skipped, not_measured,
            cues (src/feedback/cues_v2.py), notes
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src.dataio.keypoints import BodyKpt, ClubKpt
from src.dataio.seq_v2 import PointState, load_npz
from src.feedback.cues_v2 import swing_cues
from src.session.config import SessionConfig
from src.session.runner import process_video

FORMAT = "teebot.app_result.v1"


def analyze_video(video: str, work_dir: str, cfg: SessionConfig) -> Dict[str, Any]:
    """Run the session runner on `video` (outputs in `work_dir`) and build the app result."""
    process_video(video, work_dir, cfg, resume=False)
    return build_result(work_dir)


def build_result(session_dir: str) -> Dict[str, Any]:
    d = Path(session_dir)
    manifest = json.loads((d / "session.json").read_text(encoding="utf-8"))
    tr = load_npz(d / "tracked.npz")
    meta = tr.meta
    frames: Dict[str, Any] = {"t_ms": [round(float(t), 1) for t in tr.t_ms]}
    for name, track in (("body", tr.body), ("club", tr.club)):
        frames[name] = None if track is None else _points(track.xy_filt)
        frames[f"{name}_state"] = None if track is None else ["".join(str(int(s)) for s in row) for row in track.state]

    swings = []
    for s in manifest["swings"]:
        sw = load_npz(d / s["file"])
        metrics = sw.extra.get("metrics") or {}
        measured = _measured_frac(sw.body.state) if sw.body is not None else None
        swings.append({
            "index": s["index"],
            "frames": s["frames"],
            "events": s["events"],
            "view": (metrics.get("view") or {}).get("view"),
            "metrics": [{"name": k, **{f: v.get(f) for f in ("value", "unit", "basis", "reliability", "description", "caveat")}}
                        for k, v in (metrics.get("metrics") or {}).items()],
            "skipped": metrics.get("skipped") or {},
            "not_measured": metrics.get("not_measured") or {},
            "cues": _public_cues(swing_cues(metrics, s["events"], measured)),
            "notes": s.get("notes", []),
        })

    result = {
        "format": FORMAT,
        "video": {"fps": meta.fps, "w": meta.w, "h": meta.h, "n_frames": tr.n_frames()},
        "names": {"body": [k.name for k in BodyKpt], "club": [k.name for k in ClubKpt]},
        "frames": frames,
        "swings": swings,
        "rejected_candidates": len(manifest.get("rejected_candidates", [])),
    }
    json.dumps(result, allow_nan=False)          # fail here, not in the browser, if a NaN slipped through
    return result


def _points(xy: np.ndarray) -> List[List[Optional[int]]]:
    flat = xy.reshape(len(xy), -1)
    return [[int(round(float(v))) if math.isfinite(v) else None for v in row] for row in flat]


def _measured_frac(state: np.ndarray) -> Optional[float]:
    used = (state != PointState.MISSING).any(axis=0)          # joints this pose model outputs at all
    if not used.any():
        return None
    return float(np.isin(state[:, used], (PointState.MEASURED, PointState.SMOOTHED)).mean())


def _public_cues(cues: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    keep = ("id", "cue", "severity", "priority", "phase", "evidence_summary", "confidence")
    return [{k: c.get(k) for k in keep} for c in cues]
