"""
Swing measurements from a tracked SwingSeqV2 and its detected events.

Every measurement is a 2D image measurement from one camera, and is labelled as such:
  basis        "time", "2d_angle" (angle measured in the image plane) or
               "2d_distance" (image distance in body heights, bh)
  views        camera views in which the measurement means something; it is only
               computed when the detected view is one of them
  reliability  0..1, from how measured (vs interpolated/missing) the input points
               were and the confidence of the events used
  caveat       what the number does NOT tell you

Rotations (shoulder/hip turn, X-factor), the true swing-plane angle, clubface
angle and 3D club path cannot be measured from one 2D camera. They are listed
under `not_measured` with the reason, instead of being approximated.

Conventions: image y points down; "bh" = body height (median vertical extent of
the golfer). Lead/trail come from the golfer's handedness (seq.meta.handedness).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.dataio.keypoints import DERIVED_BODY, BodyKpt, ClubKpt, derived_point, lead, trail
from src.dataio.seq_v2 import PointState, SwingSeqV2
from src.tracking.tracker import body_height_px

FACE_ON, DTL, ANY = "face_on", "down_the_line", "any"

NOT_MEASURED = {
    "shoulder_turn_deg": "Rotation about the spine needs depth; a single 2D camera only sees its projection.",
    "hip_turn_deg": "Rotation about the spine needs depth; a single 2D camera only sees its projection.",
    "x_factor_deg": "Difference of two 3D rotations; not measurable from one 2D camera.",
    "swing_plane_angle_deg": "True plane angle needs 3D; down-the-line images give only the shaft-plane line proxy.",
    "clubface_angle_deg": "Face orientation needs a close, high-speed view of the clubhead; no model predicts it.",
    "club_path_deg": "In-to-out path is a 3D direction; one camera cannot resolve it.",
}


@dataclass
class MetricsConfig:
    face_on_min_ratio: float = 0.45   # shoulder+hip width / torso length at address
    dtl_max_ratio: float = 0.30


# ---------------------------------------------------------------------------
# View
# ---------------------------------------------------------------------------

def infer_view(seq: SwingSeqV2, events: Dict[str, object], cfg: Optional[MetricsConfig] = None) -> Dict[str, object]:
    """
    Face-on vs down-the-line from body proportions at address: seen face-on the
    shoulders and hips are wide relative to the torso; seen down-the-line they overlap.
    """
    cfg = cfg or MetricsConfig()
    if seq.body is None or not events.get("available"):
        return {"view": "unknown", "confidence": 0.0, "reason": "no body or events"}
    a, b = _address_window(events)
    xy = seq.body.best_xy()[a:b + 1].astype(np.float64)
    torso = np.linalg.norm(derived_point(xy, DERIVED_BODY["NECK"]) - derived_point(xy, DERIVED_BODY["PELVIS"]), axis=1)
    sh = np.abs(xy[:, BodyKpt.L_SHOULDER, 0] - xy[:, BodyKpt.R_SHOULDER, 0])
    hp = np.abs(xy[:, BodyKpt.L_HIP, 0] - xy[:, BodyKpt.R_HIP, 0])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = 0.5 * (sh + hp) / torso
    ratios = ratios[np.isfinite(ratios)]
    r = float(np.median(ratios)) if ratios.size else np.nan
    if not np.isfinite(r):
        return {"view": "unknown", "confidence": 0.0, "reason": "address posture not visible"}
    if r >= cfg.face_on_min_ratio:
        view, conf = FACE_ON, min(1.0, (r - cfg.dtl_max_ratio) / (cfg.face_on_min_ratio - cfg.dtl_max_ratio) / 2)
    elif r <= cfg.dtl_max_ratio:
        view, conf = DTL, min(1.0, (cfg.face_on_min_ratio - r) / (cfg.face_on_min_ratio - cfg.dtl_max_ratio) / 2)
    else:
        view, conf = "unknown", 0.0
    return {"view": view, "confidence": round(float(conf), 3), "width_to_torso_ratio": round(float(r), 3)}


# ---------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------

@dataclass
class MetricDef:
    name: str
    unit: str
    basis: str
    views: Tuple[str, ...]
    description: str
    caveat: str
    fn: Optional[Callable[["_Ctx"], Tuple[Optional[float], float, List[str]]]] = None  # -> value, input quality, events used


class _Ctx:
    def __init__(self, seq: SwingSeqV2, events: Dict[str, object]):
        self.seq = seq
        self.ev = events["events"]
        self.bh = body_height_px(seq)
        self.hand = seq.meta.handedness
        self.body = seq.body.best_xy().astype(np.float64) if seq.body is not None else None
        self.club = seq.club.best_xy().astype(np.float64) if seq.club is not None else None
        a, b = _address_window(events)
        self.addr = slice(a, b + 1)
        self.seg_end = int((events.get("segment") or [0, seq.n_frames() - 1])[1])

    def f(self, name: str) -> int:
        return int(self.ev[name]["frame"])

    # --- points --------------------------------------------------------
    def body_pt(self, k, frames) -> Tuple[np.ndarray, float]:
        if self.body is None:
            return np.full(2, np.nan), 0.0
        return _median(self.body[frames, int(k)]), _quality(self.seq.body.state[frames, int(k)])

    def body_mid(self, pair, frames) -> Tuple[np.ndarray, float]:
        (p, qa), (q, qb) = self.body_pt(pair[0], frames), self.body_pt(pair[1], frames)
        return 0.5 * (p + q), min(qa, qb)

    def head(self, frames):
        return self.body_mid((BodyKpt.L_EAR, BodyKpt.R_EAR), frames) if self._ok_ears(frames) else self.body_pt(BodyKpt.NOSE, frames)

    def _ok_ears(self, frames) -> bool:
        p, _ = self.body_mid((BodyKpt.L_EAR, BodyKpt.R_EAR), frames)
        return bool(np.isfinite(p).all())

    def club_pt(self, k, frames) -> Tuple[np.ndarray, float]:
        if self.club is None:
            return np.full(2, np.nan), 0.0
        return _median(self.club[frames, int(k)]), _quality(self.seq.club.state[frames, int(k)])

    def clubhead(self, frames):
        (h, qh), (t, qt) = self.club_pt(ClubKpt.HEAD_HEEL, frames), self.club_pt(ClubKpt.HEAD_TOE, frames)
        if np.isfinite(h).all() and np.isfinite(t).all():
            return 0.5 * (h + t), min(qh, qt)
        return (t, qt) if np.isfinite(t).all() else (h, qh)

    # --- directions ----------------------------------------------------
    def ball_dir(self) -> Optional[np.ndarray]:
        """Down-the-line: horizontal unit vector from the golfer toward the ball."""
        head, _ = self.clubhead(self.addr)
        pel, _ = self.body_mid(DERIVED_BODY["PELVIS"], self.addr)
        if not (np.isfinite(head).all() and np.isfinite(pel).all()) or head[0] == pel[0]:
            return None
        return np.array([math.copysign(1.0, head[0] - pel[0]), 0.0])

    def target_dir(self) -> Optional[np.ndarray]:
        """Face-on: horizontal unit vector toward the target (the lead side)."""
        l, _ = self.body_pt(lead(self.hand, "SHOULDER"), self.addr)
        t, _ = self.body_pt(trail(self.hand, "SHOULDER"), self.addr)
        if not (np.isfinite(l).all() and np.isfinite(t).all()) or l[0] == t[0]:
            return None
        return np.array([math.copysign(1.0, l[0] - t[0]), 0.0])


def _m_tempo(part: str):
    def fn(c: _Ctx):
        t = c.seq.t_ms
        bs = float(t[c.f("top")] - t[c.f("takeaway")])
        ds = float(t[c.f("impact")] - t[c.f("top")])
        val = {"backswing": bs, "downswing": ds, "ratio": bs / ds if ds > 0 else None}[part]
        return val, 1.0, ["takeaway", "top", "impact"]
    return fn


def _m_lead_arm_top(c: _Ctx):
    f = slice(c.f("top"), c.f("top") + 1)
    (s, q1), (e, q2), (w, q3) = (c.body_pt(lead(c.hand, j), f) for j in ("SHOULDER", "ELBOW", "WRIST"))
    return _angle_at(e, s, w), min(q1, q2, q3), ["top"]


def _m_head_vertical_impact(c: _Ctx):
    (a, qa), (b, qb) = c.head(c.addr), c.head(slice(c.f("impact"), c.f("impact") + 1))
    return -(b[1] - a[1]) / c.bh, min(qa, qb), ["address", "impact"]  # positive = head moved up


def _m_toward(dir_fn: Callable[[_Ctx], Optional[np.ndarray]], point: str, event: str):
    def fn(c: _Ctx):
        d = dir_fn(c)
        if d is None:
            return None, 0.0, ["address", event]
        get = c.head if point == "head" else (lambda fr: c.body_mid(DERIVED_BODY["PELVIS"], fr))
        (a, qa), (b, qb) = get(c.addr), get(slice(c.f(event), c.f(event) + 1))
        return float(np.dot(b - a, d)) / c.bh, min(qa, qb), ["address", event]
    return fn


def _torso_angle_from_vertical(c: _Ctx, frames) -> Tuple[float, float]:
    (n, q1), (p, q2) = c.body_mid(DERIVED_BODY["NECK"], frames), c.body_mid(DERIVED_BODY["PELVIS"], frames)
    v = n - p
    return math.degrees(math.atan2(abs(v[0]), -v[1])), min(q1, q2)


def _m_forward_bend_address(c: _Ctx):
    a, q = _torso_angle_from_vertical(c, c.addr)
    return a, q, ["address"]


def _m_forward_bend_change(c: _Ctx):
    a, qa = _torso_angle_from_vertical(c, c.addr)
    b, qb = _torso_angle_from_vertical(c, slice(c.f("impact"), c.f("impact") + 1))
    return b - a, min(qa, qb), ["address", "impact"]  # negative = stood up (lost posture)


def _shaft_line(c: _Ctx):
    (g, qg), (h, qh) = c.club_pt(ClubKpt.GRIP_END, c.addr), c.clubhead(c.addr)
    return g, h, min(qg, qh)


def _above_line(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """Signed distance of p from line a-b; positive = above the line (toward the top of the image)."""
    d = b - a
    nrm = np.array([d[1], -d[0]]) / (np.linalg.norm(d) + 1e-9)
    if nrm[1] > 0:
        nrm = -nrm
    return float(np.dot(p - a, nrm))


def _m_hands_vs_plane_top(c: _Ctx):
    g, h, q = _shaft_line(c)
    f = slice(c.f("top"), c.f("top") + 1)
    hands, qh = c.body_mid((BodyKpt.L_WRIST, BodyKpt.R_WRIST), f)
    return _above_line(hands, h, g) / c.bh, min(q, qh), ["address", "top"]


def _p6_frame(c: _Ctx) -> Optional[int]:
    """Downswing position 6: first frame after the transition with the hands down at hip height."""
    if c.body is None:
        return None
    hands = 0.5 * (c.body[:, BodyKpt.L_WRIST] + c.body[:, BodyKpt.R_WRIST])
    hip_y = 0.5 * (c.body[:, BodyKpt.L_HIP, 1] + c.body[:, BodyKpt.R_HIP, 1])
    for i in range(c.f("downswing"), c.f("impact")):
        if np.isfinite(hands[i, 1]) and np.isfinite(hip_y[i]) and hands[i, 1] >= hip_y[i]:
            return i
    return None


def _m_p6_shaft_steepness(c: _Ctx):
    i = _p6_frame(c)
    if i is None:
        return None, 0.0, ["downswing", "impact"]
    a, qa = _shaft_angle_from_horizontal(c, c.addr)
    b, qb = _shaft_angle_from_horizontal(c, slice(i, i + 1))
    return b - a, min(qa, qb), ["address", "downswing", "impact"]


def _shaft_angle_from_horizontal(c: _Ctx, frames) -> Tuple[float, float]:
    """Acute angle of the shaft line from horizontal (0-90), whichever end is higher:
    a shaft parallel to the address shaft line has the same value."""
    (g, qg), (h, qh) = c.club_pt(ClubKpt.GRIP_END, frames), c.clubhead(frames)
    v = g - h
    return math.degrees(math.atan2(abs(v[1]), abs(v[0]))), min(qg, qh)


def _m_shaft_steepness_change(c: _Ctx):
    a, qa = _shaft_angle_from_horizontal(c, c.addr)
    b, qb = _shaft_angle_from_horizontal(c, slice(c.f("impact"), c.f("impact") + 1))
    return b - a, min(qa, qb), ["address", "impact"]


def _m_forward_shaft_lean(c: _Ctx):
    d = c.target_dir()
    f = slice(c.f("impact"), c.f("impact") + 1)
    (g, qg), (h, qh) = c.club_pt(ClubKpt.GRIP_END, f), c.clubhead(f)
    if d is None:
        return None, 0.0, ["impact"]
    v = g - h
    return math.degrees(math.atan2(float(np.dot(v, d)), -v[1])), min(qg, qh), ["address", "impact"]


def _m_spine_tilt_address(c: _Ctx):
    d = c.target_dir()
    (n, q1), (p, q2) = c.body_mid(DERIVED_BODY["NECK"], c.addr), c.body_mid(DERIVED_BODY["PELVIS"], c.addr)
    if d is None:
        return None, 0.0, ["address"]
    v = n - p
    return math.degrees(math.atan2(-float(np.dot(v, d)), -v[1])), min(q1, q2), ["address"]  # positive = away from target


def _m_finish_pelvis_over_lead_foot(c: _Ctx):
    d = c.target_dir()
    f = _finish_window(c)
    pel, qp = c.body_mid(DERIVED_BODY["PELVIS"], f)
    ank, qa = c.body_pt(lead(c.hand, "ANKLE"), f)
    if d is None:
        return None, 0.0, ["finish"]
    return float(np.dot(pel - ank, d)) / c.bh, min(qp, qa), ["address", "finish"]


def _m_finish_stability(c: _Ctx):
    if c.body is None:
        return None, 0.0, ["finish"]
    f = _finish_window(c)
    xy, t = c.body[f], c.seq.t_ms[f] / 1000.0
    if len(t) < 3:
        return None, 0.0, ["finish"]
    sp = np.linalg.norm(np.diff(xy, axis=0), axis=-1) / np.diff(t)[:, None]
    # Quality over the joints this pose model outputs at all (COCO has no feet).
    used = (c.seq.body.state != PointState.MISSING).any(axis=0)
    return float(np.nanmedian(sp)) / c.bh, _quality(c.seq.body.state[f][:, used]), ["finish"]


METRICS: List[MetricDef] = [
    MetricDef("tempo_backswing_ms", "ms", "time", (ANY,), "Takeaway to top.", "Video time: slow-motion footage stretches it."),
    MetricDef("tempo_downswing_ms", "ms", "time", (ANY,), "Top to impact.", "Video time: slow-motion footage stretches it."),
    MetricDef("tempo_ratio", "ratio", "time", (ANY,), "Backswing / downswing duration.", "Unaffected by slow motion; depends on top and impact timing."),
    # Face-on only: seen down-the-line the lead arm points at the camera at the top and the
    # projected angle is badly foreshortened (100-120 deg on tour players' straight arms).
    MetricDef("lead_arm_angle_top_deg", "deg", "2d_angle", (FACE_ON,),
              "Angle at the lead elbow at the top (180 = straight).",
              "Projected angle: an arm pointing toward or away from the camera looks more bent or straighter than it is."),
    MetricDef("head_vertical_impact_bh", "bh", "2d_distance", (ANY,),
              "Head rise from address to impact (positive = up).", "Image-vertical only."),
    MetricDef("finish_stability_bh_s", "bh/s", "2d_distance", (ANY,),
              "Median body-point speed while holding the finish (lower = steadier).",
              "Short or cut-off finishes give few frames."),
    # Down-the-line
    MetricDef("pelvis_toward_ball_impact_bh", "bh", "2d_distance", (DTL,),
              "Pelvis movement toward the ball from address to impact (early-extension proxy).",
              "Needs the camera roughly on the hand line; depth movement is invisible."),
    MetricDef("head_toward_ball_impact_bh", "bh", "2d_distance", (DTL,),
              "Head movement toward the ball from address to impact.", "Image-plane component only."),
    MetricDef("torso_forward_bend_address_deg", "deg", "2d_angle", (DTL,),
              "Torso (pelvis to neck midpoint) angle from vertical at address.",
              "Pose keypoints are joint centres, not the spine; compare across your own swings rather than to tour numbers."),
    MetricDef("torso_forward_bend_change_impact_deg", "deg", "2d_angle", (DTL,),
              "Change in forward bend from address to impact (negative = standing up).",
              "Same keypoint caveat as forward bend."),
    MetricDef("hands_above_shaft_plane_top_bh", "bh", "2d_distance", (DTL,),
              "Hands at the top relative to the address shaft line (positive = above the line).",
              "2D shaft-plane line proxy; depends on camera height and alignment."),
    MetricDef("p6_shaft_steepness_vs_address_deg", "deg", "2d_angle", (DTL,),
              "Shaft steepness when the hands reach hip height in the downswing (P6) minus at address "
              "(positive = steeper than the address shaft plane, the over-the-top direction; negative = shallower).",
              "2D shaft-plane proxy; depends on camera height and alignment; club detections near the hands are the least reliable."),
    MetricDef("shaft_steepness_change_impact_deg", "deg", "2d_angle", (DTL,),
              "Shaft angle from horizontal at impact minus address (positive = steeper, hands higher).",
              "Projected angle."),
    # Face-on
    MetricDef("head_toward_target_impact_bh", "bh", "2d_distance", (FACE_ON,),
              "Head movement toward the target from address to impact (negative = staying back).", "Image-plane component only."),
    MetricDef("pelvis_toward_target_impact_bh", "bh", "2d_distance", (FACE_ON,),
              "Pelvis slide toward the target from address to impact.", "Image-plane component only."),
    MetricDef("forward_shaft_lean_impact_deg", "deg", "2d_angle", (FACE_ON,),
              "Shaft angle from vertical at impact (positive = grip ahead of the clubhead toward the target).",
              "Projected angle; impact frame timing at 30 fps limits precision."),
    MetricDef("spine_tilt_address_deg", "deg", "2d_angle", (FACE_ON,),
              "Torso tilt from vertical at address (positive = away from the target).", "Projected angle."),
    MetricDef("finish_pelvis_over_lead_foot_bh", "bh", "2d_distance", (FACE_ON,),
              "Pelvis position over the lead ankle in the finish (>= 0 = weight on the lead side).",
              "Weight distribution is inferred from position, not measured."),
]

_FNS: Dict[str, Callable] = {
    "tempo_backswing_ms": _m_tempo("backswing"),
    "tempo_downswing_ms": _m_tempo("downswing"),
    "tempo_ratio": _m_tempo("ratio"),
    "lead_arm_angle_top_deg": _m_lead_arm_top,
    "head_vertical_impact_bh": _m_head_vertical_impact,
    "finish_stability_bh_s": _m_finish_stability,
    "pelvis_toward_ball_impact_bh": _m_toward(lambda c: c.ball_dir(), "pelvis", "impact"),
    "head_toward_ball_impact_bh": _m_toward(lambda c: c.ball_dir(), "head", "impact"),
    "torso_forward_bend_address_deg": _m_forward_bend_address,
    "torso_forward_bend_change_impact_deg": _m_forward_bend_change,
    "hands_above_shaft_plane_top_bh": _m_hands_vs_plane_top,
    "p6_shaft_steepness_vs_address_deg": _m_p6_shaft_steepness,
    "shaft_steepness_change_impact_deg": _m_shaft_steepness_change,
    "head_toward_target_impact_bh": _m_toward(lambda c: c.target_dir(), "head", "impact"),
    "pelvis_toward_target_impact_bh": _m_toward(lambda c: c.target_dir(), "pelvis", "impact"),
    "forward_shaft_lean_impact_deg": _m_forward_shaft_lean,
    "spine_tilt_address_deg": _m_spine_tilt_address,
    "finish_pelvis_over_lead_foot_bh": _m_finish_pelvis_over_lead_foot,
}
for _m in METRICS:
    _m.fn = _FNS[_m.name]


def compute_metrics(seq: SwingSeqV2, events: Dict[str, object], *, view: Optional[str] = None,
                    cfg: Optional[MetricsConfig] = None) -> Dict[str, object]:
    """
    Measurements for the detected (or given) view. Returns
    {"view": {...}, "handedness", "metrics": {name: {...}}, "skipped": {name: reason}, "not_measured": {...}}.
    """
    view_info = infer_view(seq, events, cfg) if view is None else {"view": view, "confidence": 1.0, "source": "given"}
    out: Dict[str, object] = {"view": view_info, "handedness": seq.meta.handedness, "metrics": {}, "skipped": {},
                              "not_measured": dict(NOT_MEASURED)}
    if not events.get("available"):
        out["skipped"] = {m.name: "no swing events" for m in METRICS}
        return out
    ctx = _Ctx(seq, events)
    v = view_info["view"]
    for m in METRICS:
        if ANY not in m.views and v not in m.views:
            out["skipped"][m.name] = f"only meaningful in {', '.join(m.views)} view (detected: {v})"
            continue
        val, q, used = m.fn(ctx)
        if val is None or not math.isfinite(val):
            out["skipped"][m.name] = "required points or events missing"
            continue
        ev_conf = min(float(ctx.ev[e]["confidence"]) for e in used if e in ctx.ev) if used else 1.0
        out["metrics"][m.name] = {
            "value": round(float(val), 4), "unit": m.unit, "basis": m.basis, "views": list(m.views),
            "reliability": round(float(q * ev_conf), 3), "events": used,
            "description": m.description, "caveat": m.caveat,
        }
    return out


def summary(result: Dict[str, object]) -> Dict[str, object]:
    """Compact form for the v1 JSON / report: name -> value, unit, basis, reliability."""
    return {
        "view": result["view"].get("view"),
        "handedness": result.get("handedness"),
        "metrics": {k: {f: v[f] for f in ("value", "unit", "basis", "reliability", "caveat")} for k, v in result["metrics"].items()},
        "not_measured": sorted(result.get("not_measured", {})),
    }


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _address_window(events: Dict[str, object]) -> Tuple[int, int]:
    e = events["events"]
    a = int(e["address"]["frame"])
    return a, max(a, int(e["takeaway"]["frame"]) - 1)


def _finish_window(c: _Ctx) -> slice:
    """Finish frame plus up to 0.5 s of the hold, not crossing the end of the swing's segment."""
    a = c.f("finish")
    end = min(c.seg_end, c.seq.n_frames() - 1, a + int(round(0.5 * c.seq.meta.fps)))
    return slice(a, max(a, end) + 1)


def _median(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=np.float64).reshape(-1, 2)
    ok = np.isfinite(p).all(axis=1)
    return np.median(p[ok], axis=0) if ok.any() else np.full(2, np.nan)


def _quality(state: np.ndarray) -> float:
    s = np.asarray(state).ravel()
    if s.size == 0:
        return 0.0
    q = np.where(np.isin(s, (PointState.SMOOTHED, PointState.MEASURED)), 1.0,
                 np.where(np.isin(s, (PointState.INTERPOLATED, PointState.REJECTED)), 0.5, 0.0))
    return float(q.mean())


def _angle_at(vertex: np.ndarray, a: np.ndarray, b: np.ndarray) -> Optional[float]:
    u, v = a - vertex, b - vertex
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if not (np.isfinite(nu) and np.isfinite(nv)) or nu == 0 or nv == 0:
        return None
    return math.degrees(math.acos(float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))))
