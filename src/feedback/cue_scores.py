from __future__ import annotations

from typing import Any, Dict, List, Optional
import math


def _as_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
        if math.isfinite(v):
            return v
    except Exception:
        pass
    return None


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _issue_score_from_range(value: Optional[float], good_lo: float, good_hi: float) -> Optional[float]:
    if value is None or good_hi <= good_lo:
        return None
    if good_lo <= value <= good_hi:
        return 0.0
    if value < good_lo:
        return round(_clamp01((good_lo - value) / max(good_lo, 1e-6)), 4)
    return round(_clamp01((value - good_hi) / max(good_hi - good_lo, 1e-6)), 4)


def _issue_score_from_upper_bound(value: Optional[float], good_hi: float, bad_hi: float) -> Optional[float]:
    if value is None or bad_hi <= good_hi:
        return None
    if value <= good_hi:
        return 0.0
    return round(_clamp01((value - good_hi) / (bad_hi - good_hi)), 4)


def _issue_score_from_lower_bound(value: Optional[float], good_lo: float, bad_lo: float) -> Optional[float]:
    if value is None or good_lo <= bad_lo:
        return None
    if value >= good_lo:
        return 0.0
    return round(_clamp01((good_lo - value) / (good_lo - bad_lo)), 4)


def _severity_from_issue(score: Optional[float]) -> str:
    if score is None:
        return "unknown"
    if score >= 0.75:
        return "high"
    if score >= 0.45:
        return "med"
    return "low"


CUE_CATALOG: Dict[str, Dict[str, Any]] = {
    "tempo_balance": {
        "label": "Tempo Balance",
        "cue_med": "Tempo looks inconsistent between backswing and downswing.",
        "cue_high": "Tempo is far from the expected backswing-to-downswing balance.",
        "phase_label": "transition",
        "overlay": {"markers": ["frame_label"]},
    },
    # 2D only: this is how much the line between the shoulders rotates *in the image*, not a
    # measured shoulder turn. Suppressed for down-the-line video, where it says nothing about turn.
    "shoulder_turn": {
        "label": "Shoulder Line Rotation (2D)",
        "cue_med": "In the video, the shoulder line rotates only a little through the swing (a 2D estimate, not a measured shoulder turn).",
        "cue_high": "In the video, the shoulder line barely rotates through the swing, which can mean a restricted turn (2D estimate, not a measured shoulder turn).",
        "cue_med_phase": "In the video, the shoulder line rotates only a little through the backswing (a 2D estimate, not a measured shoulder turn).",
        "cue_high_phase": "In the video, the shoulder line barely rotates through the backswing, which can mean a restricted turn (2D estimate, not a measured shoulder turn).",
        "phase_label": "backswing",
        "overlay": {"markers": ["frame_label"]},
    },
    "head_stability": {
        "label": "Head Stability",
        "cue_med": "Head movement looks a bit noisy during the swing.",
        "cue_high": "Head movement looks excessive and may affect strike consistency.",
        "cue_med_phase": "Head movement looks a bit noisy during the downswing.",
        "cue_high_phase": "Head movement looks excessive during the downswing and may affect strike consistency.",
        "phase_label": "downswing",
        "overlay": {"markers": ["frame_label"]},
    },
    "lower_body_stability": {
        "label": "Lower Body Stability",
        "cue_med": "Lower-body sway looks a little unstable.",
        "cue_high": "Lower-body sway looks excessive and may be affecting control.",
        "cue_med_phase": "Lower-body sway looks a little unstable during the downswing.",
        "cue_high_phase": "Lower-body sway looks excessive during the downswing and may be affecting control.",
        "phase_label": "downswing",
        "overlay": {"markers": ["frame_label"]},
    },
    "swing_path_completeness": {
        "label": "Swing Path Completeness",
        "cue_med": "The captured swing window looks a little incomplete.",
        "cue_high": "The captured swing window looks incomplete and may miss important motion.",
        "phase_label": "full_swing",
        "overlay": {"markers": ["frame_label"]},
    },
    "tracking_quality": {
        "label": "Tracking Quality",
        "cue_med": "Tracking quality is only fair, so feedback confidence is limited.",
        "cue_high": "Tracking quality is weak, so this feedback should be treated cautiously.",
        "phase_label": "full_swing",
        "overlay": {"markers": ["frame_label"]},
    },
}


def _phase_label_for_cue(cue_id: str, source: str) -> Optional[str]:
    if source not in {"phase", "heuristic"}:
        return None
    return CUE_CATALOG.get(cue_id, {}).get("phase_label")


def _cue_confidence(evidence: Dict[str, Any]) -> float:
    vals = []
    for key in ("phase_confidence", "pose_visible_frac"):
        val = _as_float(evidence.get(key))
        if val is not None:
            vals.append(max(0.0, min(1.0, val)))
    if not vals:
        return 1.0
    return float(sum(vals) / len(vals))


def _soften_cue_text(text: str) -> str:
    if not text:
        return "Possible issue detected."
    return "Possible issue: " + text[:1].lower() + text[1:]


def _format_evidence_value(key: str, value: Any) -> Optional[str]:
    val = _as_float(value)
    if val is None:
        return None
    if "deg" in key:
        return f"{val:.1f} deg"
    if key.endswith("_w") or key.endswith("_h"):
        return f"{val:.4f}"
    if "ratio" in key:
        return f"{val:.2f}"
    if "completeness" in key or "confidence" in key:
        return f"{val:.2f}"
    return f"{val:.3f}"


def _summarize_evidence(cue_id: str, evidence: Dict[str, Any]) -> Optional[str]:
    if not evidence:
        return None
    preferred_keys = {
        "tempo_balance": ["tempo_ratio_bd"],
        "shoulder_turn": ["backswing_shoulder_turn_deg", "shoulder_turn_change_deg"],
        "head_stability": ["head_stability_x_w", "head_stability_y_h"],
        "lower_body_stability": ["hip_sway_x_w"],
        "swing_path_completeness": ["phase_completeness", "total_path_h"],
        "tracking_quality": ["pose_visible_frac", "phase_confidence"],
    }.get(cue_id, list(evidence.keys()))

    parts: List[str] = []
    for key in preferred_keys:
        if key not in evidence:
            continue
        txt = _format_evidence_value(key, evidence.get(key))
        if txt is None:
            continue
        label = {
            "tempo_ratio_bd": "tempo ratio",
            "backswing_shoulder_turn_deg": "backswing shoulder-line rotation in image",
            "shoulder_turn_change_deg": "shoulder-line rotation in image",
            "head_stability_x_w": "head x stability",
            "head_stability_y_h": "head y stability",
            "hip_sway_x_w": "hip sway",
            "phase_completeness": "phase completeness",
            "total_path_h": "path coverage",
            "pose_visible_frac": "pose visibility",
            "phase_confidence": "phase confidence",
        }.get(key, key)
        parts.append(f"{label}={txt}")
        if len(parts) >= 2:
            break
    if not parts:
        return None
    return ", ".join(parts)


# Cues whose measurement is meaningless from a given camera view.
CUES_INVALID_FOR_VIEW = {"down_the_line": {"shoulder_turn"}}


def derive_cue_scores(
    feats: Dict[str, Any],
    *,
    phase_assessment: Optional[Dict[str, Any]] = None,
    view: Optional[str] = None,
) -> List[Dict[str, Any]]:
    phase_measurements = dict((phase_assessment or {}).get("measurements") or {})
    phase_confidence = _as_float((phase_assessment or {}).get("confidence"))

    tempo_ratio = _as_float(phase_measurements.get("tempo_ratio_bd_soft"))
    if tempo_ratio is None:
        tempo_ratio = _as_float(feats.get("tempo_ratio_bd"))

    shoulder_turn = _as_float(phase_measurements.get("backswing_shoulder_turn_deg"))
    if shoulder_turn is None:
        shoulder_turn = _as_float(feats.get("shoulder_turn_change_deg"))

    head_x = _as_float(phase_measurements.get("downswing_head_stability_x_w"))
    if head_x is None:
        head_x = _as_float(feats.get("head_stability_x_w"))

    head_y = _as_float(phase_measurements.get("downswing_head_stability_y_h"))
    if head_y is None:
        head_y = _as_float(feats.get("head_stability_y_h"))

    hip_sway = _as_float(phase_measurements.get("downswing_hip_sway_x_w"))
    if hip_sway is None:
        hip_sway = _as_float(feats.get("hip_sway_x_w"))

    pose_visible = _as_float(feats.get("pose_visible_frac"))
    phase_completeness = _as_float(phase_measurements.get("phase_completeness"))
    path_total = _as_float(feats.get("total_path_h"))
    tracking_quality_val = pose_visible
    if tracking_quality_val is None:
        tracking_quality_val = phase_confidence
    elif phase_confidence is not None:
        tracking_quality_val = min(tracking_quality_val, phase_confidence)

    head_instability = None
    if head_x is not None or head_y is not None:
        vals = [v for v in (head_x, head_y) if v is not None]
        head_instability = sum(vals) / max(len(vals), 1)

    raw = [
        {
            "id": "tempo_balance",
            "score": _issue_score_from_upper_bound(abs(tempo_ratio - 3.0) if tempo_ratio is not None else None, 0.35, 1.8),
            "source": "heuristic",
            "evidence": {"tempo_ratio_bd": tempo_ratio, "phase_confidence": phase_confidence},
        },
        {
            "id": "shoulder_turn",
            "score": _issue_score_from_lower_bound(shoulder_turn, 40.0, 15.0),
            "source": "phase" if _as_float(phase_measurements.get("backswing_shoulder_turn_deg")) is not None else "heuristic",
            "evidence": {"backswing_shoulder_turn_deg": shoulder_turn, "phase_confidence": phase_confidence},
        },
        {
            "id": "head_stability",
            "score": _issue_score_from_upper_bound(head_instability, 0.0055, 0.018),
            "source": "phase" if _as_float(phase_measurements.get("downswing_head_stability_x_w")) is not None else "heuristic",
            "evidence": {"head_stability_x_w": head_x, "head_stability_y_h": head_y, "phase_confidence": phase_confidence},
        },
        {
            "id": "lower_body_stability",
            "score": _issue_score_from_upper_bound(hip_sway, 0.0055, 0.018),
            "source": "phase" if _as_float(phase_measurements.get("downswing_hip_sway_x_w")) is not None else "heuristic",
            "evidence": {"hip_sway_x_w": hip_sway, "phase_confidence": phase_confidence},
        },
        {
            "id": "swing_path_completeness",
            "score": _issue_score_from_lower_bound(
                phase_completeness if phase_completeness is not None else path_total,
                0.85 if phase_completeness is not None else 0.75,
                0.45 if phase_completeness is not None else 0.3,
            ),
            "source": "phase" if phase_completeness is not None else "heuristic",
            "evidence": {"phase_completeness": phase_completeness, "total_path_h": path_total},
        },
        {
            "id": "tracking_quality",
            "score": _issue_score_from_lower_bound(tracking_quality_val, 0.9, 0.55),
            "source": "quality",
            "evidence": {
                "pose_visible_frac": pose_visible,
                "phase_confidence": phase_confidence,
            },
        },
    ]

    out: List[Dict[str, Any]] = []
    invalid = CUES_INVALID_FOR_VIEW.get(view or "", set())
    for cue in raw:
        score = cue["score"]
        if score is None or cue["id"] in invalid:
            continue
        cat = CUE_CATALOG.get(cue["id"], {})
        out.append(
            {
                "id": cue["id"],
                "label": cat.get("label", cue["id"]),
                "score": score,
                "source": cue["source"],
                "severity": _severity_from_issue(score),
                "evidence": cue["evidence"],
                "overlay": cat.get("overlay", {}),
            }
        )
    return out


def promote_cue_scores_to_final_cues(
    cue_scores: List[Dict[str, Any]],
    *,
    min_score: float = 0.45,
    max_items: int = 3,
) -> List[Dict[str, Any]]:
    promoted: List[Dict[str, Any]] = []
    ranked = sorted(
        (c for c in cue_scores if c.get("source") != "rule" and _as_float(c.get("score")) is not None),
        key=lambda c: float(c["score"]),
        reverse=True,
    )
    for cue in ranked:
        score = float(cue["score"])
        confidence = _cue_confidence(cue.get("evidence", {}) or {})
        effective_score = score * confidence
        if effective_score < float(min_score):
            continue
        cat = CUE_CATALOG.get(cue["id"], {})
        severity = cue.get("severity", "med")
        phase_label = _phase_label_for_cue(cue["id"], cue.get("source", "heuristic"))
        if phase_label and cue.get("source") == "phase":
            cue_text = cat.get("cue_high_phase") if severity == "high" else cat.get("cue_med_phase")
        else:
            cue_text = cat.get("cue_high") if severity == "high" else cat.get("cue_med")
        softened = confidence < 0.75 or score < 0.6
        out_severity = severity
        if softened:
            cue_text = _soften_cue_text(cue_text or cue.get("label", cue["id"]))
            if severity == "high":
                out_severity = "med"
        promoted.append(
            {
                "id": cue["id"],
                "severity": out_severity,
                "cue": cue_text or cue.get("label", cue["id"]),
                "overlay": cue.get("overlay", {}) or {},
                "source": cue.get("source", "heuristic"),
                "score": round(score, 4),
                "confidence": round(confidence, 4),
                "phase": phase_label,
                "evidence_summary": _summarize_evidence(cue["id"], cue.get("evidence", {}) or {}),
                "softened": softened,
                "impact": round(effective_score, 4),
            }
        )
        if len(promoted) >= int(max_items):
            break
    promoted.sort(key=lambda c: float(c.get("impact", c.get("score", 0.0))), reverse=True)
    primary_rank = None
    for idx, cue in enumerate(promoted, start=1):
        if cue.get("source") != "quality":
            primary_rank = idx
            break
    if primary_rank is None and promoted:
        primary_rank = 1
    for idx, cue in enumerate(promoted, start=1):
        priority = "primary" if idx == primary_rank else "secondary"
        cue["priority"] = priority
        cue["rank"] = idx
    return promoted
