"""
Utilities to align features to FEATURE_COLUMNS for ML models.
"""

from __future__ import annotations

from typing import Dict, List
import math

from src.features.columns import FEATURE_COLUMNS


def _as_float(x) -> float:
    try:
        if x is None:
            return float("nan")
        v = float(x)
        if math.isnan(v) or math.isinf(v):
            return float("nan")
        return v
    except Exception:
        return float("nan")


def align_features_for_model(feats: Dict[str, float]) -> List[float]:
    """
    Return a dense list of floats in the canonical FEATURE_COLUMNS order.
    Missing entries -> NaN.
    """
    return [_as_float(feats.get(k)) for k in FEATURE_COLUMNS]
