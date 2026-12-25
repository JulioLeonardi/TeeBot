"""
Cues for the web app from the session runner's v2 output (events + measurements).

Only cues whose quantity is the same in v2 as in v1 are produced, with the v1 thresholds and
texts from `cue_scores.py`; no new judgement thresholds are invented here (those are the owner's
call, issue #2):
  tempo_balance     backswing / downswing duration ratio (unaffected by slow motion)
  tracking_quality  how much of the swing the pose model measured (event confidence only softens it)
Every measurement is still shown to the user, with its caveat, by the app.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from src.feedback.cue_scores import (
    CUE_CATALOG,
    _issue_score_from_lower_bound,
    _issue_score_from_upper_bound,
    _severity_from_issue,
    promote_cue_scores_to_final_cues,
)


def swing_cues(metrics: Dict[str, Any], events: Dict[str, Any], measured_frac: Optional[float]) -> List[Dict[str, Any]]:
    """
    metrics: compute_metrics() result; events: {name: {"confidence": ...}};
    measured_frac: fraction of the swing's body points the pose model measured (not estimated).
    Returns the promoted cues (same fields as the v1 `final_cues`).
    """
    ev_conf = [float(e["confidence"]) for e in events.values() if e.get("confidence") is not None]
    phase_conf = sum(ev_conf) / len(ev_conf) if ev_conf else None
    scores = []

    tempo = (metrics.get("metrics") or {}).get("tempo_ratio")
    if tempo is not None:
        r = float(tempo["value"])
        scores.append(_score("tempo_balance", _issue_score_from_upper_bound(abs(r - 3.0), 0.35, 1.8), "heuristic",
                             {"tempo_ratio_bd": r, "phase_confidence": float(tempo["reliability"])}))

    # Scored on the measured fraction only (v1's pose visibility). v2 event confidence tops out at
    # 0.7 for single-source events by design, so v1's 0.9 bar does not carry over to it.
    if measured_frac is not None:
        scores.append(_score("tracking_quality", _issue_score_from_lower_bound(measured_frac, 0.9, 0.55), "quality",
                             {"pose_visible_frac": measured_frac, "phase_confidence": phase_conf}))

    return promote_cue_scores_to_final_cues([s for s in scores if s["score"] is not None])


def _score(cue_id: str, score: Optional[float], source: str, evidence: Dict[str, Any]) -> Dict[str, Any]:
    return {"id": cue_id, "label": CUE_CATALOG[cue_id]["label"], "score": score, "source": source,
            "severity": _severity_from_issue(score), "evidence": evidence, "overlay": {}}
