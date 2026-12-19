from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import math

import numpy as np

from src.feedback.cue_scores import derive_cue_scores, promote_cue_scores_to_final_cues
from src.feedback.phase_assessment import estimate_phase_assessment
from src.dataio.schema import SwingSeq
from src.features.columns import FEATURE_COLUMNS


def _is_finite_number(x: Any) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except Exception:
        return False


def _round_or_none(x: Any, ndigits: int = 4) -> Optional[float]:
    return round(float(x), ndigits) if _is_finite_number(x) else None


@dataclass
class FeedbackContract:
    swing_id: str
    video_src: Optional[str]
    window: Optional[Dict[str, int]]
    measurements: Dict[str, Optional[float]]
    phase_assessment: Dict[str, Any]
    quality: Dict[str, Optional[float]]
    overall: Dict[str, Any]
    cue_scores: List[Dict[str, Any]]
    final_cues: List[Dict[str, Any]]
    metrics_v2: Optional[Dict[str, Any]] = None   # single-camera 2D measurements (src/analysis/metrics.py)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _feature_coverage(feats: Dict[str, Any]) -> float:
    values = [feats.get(name) for name in FEATURE_COLUMNS]
    if not values:
        return 0.0
    finite = sum(1 for v in values if _is_finite_number(v))
    return float(finite) / float(len(values))


def _club_visible_frac(seq: SwingSeq) -> float:
    if not seq.club_kpts_px:
        return 0.0
    good = 0
    for frm in seq.club_kpts_px:
        if frm is None:
            continue
        try:
            head = frm[2]
            if _is_finite_number(head[0]) and _is_finite_number(head[1]):
                good += 1
        except Exception:
            continue
    return float(good) / float(max(1, len(seq.club_kpts_px)))


def _overall_quality_score(quality: Dict[str, Optional[float]]) -> Optional[float]:
    vals = [quality.get(k) for k in ("feature_coverage", "pose_visible_frac", "club_visible_frac", "phase_confidence")]
    vals = [float(v) for v in vals if _is_finite_number(v)]
    if not vals:
        return None
    return round(float(np.mean(vals)), 4)


def build_feedback_contract(
    *,
    seq: SwingSeq,
    feats: Dict[str, Any],
    hits: Sequence[Dict[str, Any]],
    anomaly_score: Optional[float],
    z_expl: Sequence[Tuple[str, float]],
    swing_id: str,
) -> FeedbackContract:
    swing_mgr = (seq.extra or {}).get("swing_manager") or {}
    window = None
    if "window_start" in swing_mgr and "window_end" in swing_mgr:
        window = {
            "start": int(swing_mgr["window_start"]),
            "end": int(swing_mgr["window_end"]),
        }

    measurements = {name: _round_or_none(feats.get(name)) for name in FEATURE_COLUMNS}
    phase_assessment = estimate_phase_assessment(seq, feats)
    quality = {
        "feature_coverage": _round_or_none(_feature_coverage(feats)),
        "pose_visible_frac": _round_or_none(feats.get("pose_visible_frac")),
        "club_visible_frac": _round_or_none(_club_visible_frac(seq)),
        "phase_confidence": _round_or_none(phase_assessment.get("confidence")),
    }
    quality["overall_quality"] = _overall_quality_score(quality)

    metrics_v2 = (seq.extra or {}).get("metrics_v2")
    view = (metrics_v2 or {}).get("view")
    cue_scores: List[Dict[str, Any]] = derive_cue_scores(feats, phase_assessment=phase_assessment, view=view)
    for hit in hits:
        cue_scores.append(
            {
                "id": hit.get("id"),
                "score": 1.0,
                "source": "rule",
                "severity": hit.get("severity", "low"),
                "evidence": {},
            }
        )

    overall = {
        "deviation_score": _round_or_none(anomaly_score),
        "top_deviation_features": [
            {"feature": name, "z": _round_or_none(z)}
            for name, z in z_expl
        ],
    }

    final_cues = promote_cue_scores_to_final_cues(cue_scores)
    final_cues.extend([
        {
            "id": hit.get("id"),
            "severity": hit.get("severity", "low"),
            "cue": hit.get("cue", ""),
            "overlay": hit.get("overlay", {}) or {},
            "source": "rule",
            "phase": None,
            "evidence_summary": None,
            "priority": "secondary",
            "rank": None,
        }
        for hit in hits
    ])

    return FeedbackContract(
        swing_id=swing_id,
        video_src=seq.meta.src,
        window=window,
        measurements=measurements,
        phase_assessment=phase_assessment,
        quality=quality,
        overall=overall,
        cue_scores=cue_scores,
        final_cues=final_cues,
        metrics_v2=metrics_v2,
    )


def write_feedback_contract(contract: FeedbackContract, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(contract.to_dict(), f, indent=2)
    return path
