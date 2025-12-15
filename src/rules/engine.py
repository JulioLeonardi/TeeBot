"""
Simple YAML rules evaluator for swing features.

Rule schema (list of dicts):
- id: str
- applies_to: ["any" | "driver" | "iron" | ...] (optional)
- severity: "low"|"med"|"high" (optional)
- cue: str
- overlay: { markers: [...] } (optional)
- when: logic node:
    { all: [ {field,op,value}, ... ] }
    { any: [ {field,op,value}, ... ] }
    or single condition {field,op,value}
Ops: >, >=, <, <=, ==, !=, between, isna, notna
"""

from __future__ import annotations

from typing import Dict, Any, List
import math
import yaml

OPS = {">", ">=", "<", "<=", "==", "!=", "between", "isna", "notna"}


def _is_na(x):
    return x is None or (isinstance(x, float) and math.isnan(x))


def _ok(cond: Dict[str, Any], feats: Dict[str, Any]) -> bool:
    field = cond.get("field")
    op = cond.get("op")
    val = cond.get("value")
    x = feats.get(field)

    if op not in OPS:
        return False
    if op == "isna":
        return _is_na(x)
    if op == "notna":
        return not _is_na(x)
    if _is_na(x):
        return False

    try:
        if op == ">":
            return float(x) > float(val)
        if op == ">=":
            return float(x) >= float(val)
        if op == "<":
            return float(x) < float(val)
        if op == "<=":
            return float(x) <= float(val)
        if op == "==":
            return float(x) == float(val)
        if op == "!=":
            return float(x) != float(val)
        if op == "between":
            lo, hi = val
            return float(lo) <= float(x) <= float(hi)
    except Exception:
        return False

    return False


def _eval_logic(node: Dict[str, Any], feats: Dict[str, Any]) -> bool:
    if not node:
        return True
    if "all" in node:
        return all(_ok(c, feats) for c in node["all"])
    if "any" in node:
        return any(_ok(c, feats) for c in node["any"])
    return _ok(node, feats)


def load_rules(yaml_path: str) -> List[Dict[str, Any]]:
    with open(yaml_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or []
    out = []
    for r in data:
        if isinstance(r, dict) and "id" in r:
            out.append(r)
    return out


def apply_rules(rules: List[Dict[str, Any]], feats: Dict[str, Any], club: str) -> List[Dict[str, Any]]:
    club = (club or "any").lower()
    hits: List[Dict[str, Any]] = []

    for r in rules:
        scopes = [s.lower() for s in (r.get("applies_to") or ["any"])]
        if "any" not in scopes and club not in scopes:
            continue

        when = r.get("when", {})
        if _eval_logic(when, feats):
            hits.append({
                "id": r.get("id"),
                "severity": r.get("severity", "low"),
                "cue": r.get("cue", ""),
                "overlay": r.get("overlay", {}) or {},
            })

    return hits
