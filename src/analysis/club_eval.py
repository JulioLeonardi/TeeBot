"""
Club keypoint accuracy against YOLO-format labels.

PCK is reported two ways (HANDOFF §3, "Evaluation details to keep fixed"):
- in full-image pixels of the frame the model actually saw, and
- relative to the ground-truth shaft length (grip end -> heel distance).
A keypoint counts as correct only if the model detected a club AND the point is within
the threshold, so missed detections lower PCK. Only labelled keypoints (visibility > 0)
are scored. CADDIE's PCK@5 is in 360x360 crop space at 200-300 fps, so it is not
comparable to these numbers [CADDIE §3.1, §4].
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

KPT_NAMES = ("grip", "heel", "toe")   # Roboflow v9: k0 grip end, k1 heel of the face, k2 toe
PX_THRESHOLDS = (5, 10, 20, 40)
REL_THRESHOLDS = (0.05, 0.1, 0.2)


def parse_yolo_pose_label(text: str, w: int, h: int, k: int = 3) -> List[dict]:
    """One dict per object: xy [k,2] in pixels of a (w, h) image, vis [k]."""
    objs = []
    for line in text.splitlines():
        p = line.split()
        if not p:
            continue
        kp = np.asarray(p[5:5 + 3 * k], dtype=np.float64).reshape(k, 3)
        objs.append({"xy": kp[:, :2] * (w, h), "vis": kp[:, 2].astype(int)})
    return objs


def match_gt(gts: List[dict], pred_xy: Optional[np.ndarray]) -> dict:
    """Pick the ground-truth object the prediction is closest to (first one if no prediction)."""
    if pred_xy is None or len(gts) == 1:
        return gts[0]
    return min(gts, key=lambda g: float(np.nanmean(np.linalg.norm(g["xy"] - pred_xy, axis=1))))


def evaluate(samples: Sequence[dict],
             px_thresholds: Sequence[float] = PX_THRESHOLDS,
             rel_thresholds: Sequence[float] = REL_THRESHOLDS) -> Dict[str, dict]:
    """samples: {"gts": [obj, ...], "pred_xy": [k,2] array or None}. Returns per-keypoint and overall metrics."""
    errs: Dict[str, List[float]] = {n: [] for n in KPT_NAMES}   # nan = not detected
    shaft: Dict[str, List[float]] = {n: [] for n in KPT_NAMES}
    detected = 0
    for s in samples:
        pred = s["pred_xy"]
        detected += pred is not None
        gt = match_gt(s["gts"], pred)
        length = float(np.linalg.norm(gt["xy"][0] - gt["xy"][1]))
        for i, name in enumerate(KPT_NAMES):
            if gt["vis"][i] <= 0:
                continue
            errs[name].append(float("nan") if pred is None else float(np.linalg.norm(pred[i] - gt["xy"][i])))
            shaft[name].append(length)

    def summary(e: np.ndarray, L: np.ndarray) -> dict:
        ok = ~np.isnan(e)
        with np.errstate(invalid="ignore"):
            return {
                "n": int(len(e)),
                "median_err_px": float(np.median(e[ok])) if ok.any() else None,
                "pck_px": {str(t): float(np.mean(ok & (e <= t))) if len(e) else None for t in px_thresholds},
                "pck_shaft": {str(t): float(np.mean(ok & (e <= t * L))) if len(e) else None for t in rel_thresholds},
            }

    out = {"n_samples": len(samples), "detection_rate": detected / len(samples) if samples else None}
    out["keypoints"] = {n: summary(np.asarray(errs[n]), np.asarray(shaft[n])) for n in KPT_NAMES}
    out["all"] = summary(np.concatenate([errs[n] for n in KPT_NAMES]), np.concatenate([shaft[n] for n in KPT_NAMES]))
    all_len = np.concatenate([shaft[n] for n in KPT_NAMES])
    out["median_shaft_px"] = float(np.median(all_len)) if len(all_len) else None
    return out


def false_positive_rate(n_frames: int, n_with_detection: int) -> dict:
    """False positives per 1000 frames on footage that contains no club."""
    return {"frames": n_frames, "frames_with_detection": n_with_detection,
            "fp_per_1000": 1000.0 * n_with_detection / n_frames if n_frames else None}
