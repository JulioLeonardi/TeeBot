"""
Temporal tracking for body and club keypoints on a SwingSeqV2.

Raw measurements (`track.xy`) are never modified. Output goes to `track.xy_filt`
with a per-point `PointState`:
  SMOOTHED      filtered value backed by an accepted detection in that frame
  INTERPOLATED  estimate inside a short gap (<= max_gap_ms) with no detection
  REJECTED      a detection existed but failed a plausibility/continuity check
                (xy_filt holds the gap estimate if the gap is short, else NaN)
  MISSING       nothing usable

Club pipeline
1. Plausibility: grip must be near a wrist; shaft must not be longer than the body.
2. Continuity: a detection must be reachable from at least one neighbouring
   detection at a physically possible speed (no golfer moves a clubhead faster
   than ~40 body-heights/s). Isolated detections with no neighbours are kept.
3. Smoothing: constant-velocity Kalman filter + RTS smoother on real timestamps.
   Measurement noise scales with 1/confidence. Process noise is speed-scheduled
   with a centripetal bound (a ~ v^2 / r): small when the club is still (jitter
   is smoothed), large on the downswing (real speed is not blunted).

Body pipeline
1. Points below `min_body_conf` are not used as measurements.
2. Left/right swap correction per joint pair against the last known positions.
3. Same smoother as the club.

All distances are expressed in "body heights" (bh): the median vertical extent
of the measured body, so thresholds do not depend on resolution or zoom.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, Optional, Tuple

import numpy as np

from src.dataio.keypoints import BodyKpt, ClubKpt
from src.dataio.seq_v2 import PointState, PointTrack, SwingSeqV2

log = logging.getLogger(__name__)

_DEFAULT_CLUB_MAX_SPEED = {  # body-heights per second (image-plane speed <= 3D speed)
    "GRIP_END": 15.0, "GRIP_BOTTOM": 20.0, "HOSEL": 40.0, "HEAD_HEEL": 40.0, "HEAD_TOE": 40.0,
}

_LR_PAIRS = [(BodyKpt[f"L_{j}"], BodyKpt[f"R_{j}"]) for j in
             ("EAR", "SHOULDER", "ELBOW", "WRIST", "HIP", "KNEE", "ANKLE", "HEEL", "TOE")]


@dataclass
class TrackerConfig:
    # Smoother
    meas_sigma_bh: float = 0.004      # measurement noise std at confidence 1.0
    min_meas_conf: float = 0.05       # confidence floor for noise scaling
    accel_min_bh: float = 2.0         # process-noise acceleration floor (bh/s^2)
    accel_max_bh: float = 1500.0      # ceiling (bh/s^2)
    arc_radius_bh: float = 0.6        # a ~ v^2 / r; r ~ hands-to-clubhead arc radius
    max_gap_ms: float = 100.0         # longest gap filled with estimates
    # Club gates
    grip_wrist_gate_bh: float = 0.3
    club_max_len_bh: float = 1.0
    club_max_speed_bh_s: Dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_CLUB_MAX_SPEED))
    continuity_window: int = 3        # frames on each side to look for support
    continuity_slack_bh: float = 0.03
    # Body
    min_body_conf: float = 0.3
    swap_ratio: float = 0.5           # swap if cost(swapped) < ratio * cost(kept)
    swap_min_move_bh: float = 0.03
    # Scene cuts
    cut_window: int = 3               # steady frames required on each side
    cut_step_bh: float = 0.15         # 75th-percentile point jump across the cut
    cut_ratio: float = 4.0            # jump must exceed this x the steadiness on either side
    cut_min_points: int = 5


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def track(seq: SwingSeqV2, cfg: Optional[TrackerConfig] = None) -> SwingSeqV2:
    """
    Return a new SwingSeqV2 with `xy_filt` and `state` filled for body and club.
    The sequence is split at detected scene cuts; nothing is smoothed, gated or
    gap-filled across a cut.
    """
    cfg = cfg or TrackerConfig()
    seq.validate()
    n = seq.n_frames()
    t_s = seq.t_ms.astype(np.float64) / 1000.0
    bh = body_height_px(seq)
    cuts = detect_cuts(seq, bh, cfg)
    bounds = list(zip([0] + cuts, cuts + [n]))
    stats: Dict[str, object] = {"body_height_px": bh, "cuts": cuts, "body": {}, "club": {}}

    body = club = None
    if seq.body is not None:
        body = PointTrack.empty(n, seq.body.xy.shape[1])
        body.xy_filt = np.full_like(body.xy, np.nan)
    if seq.club is not None:
        club = PointTrack.empty(n, seq.club.xy.shape[1])
        club.xy_filt = np.full_like(club.xy, np.nan)

    for a, b in bounds:
        sl = slice(a, b)
        body_seg = None
        if seq.body is not None:
            body_seg, st = _track_body(seq.body._slice(sl), t_s[sl], bh, cfg)
            _put(body, body_seg, sl)
            _merge_counts(stats["body"], st)
        if seq.club is not None:
            wrists = None
            if body_seg is not None:
                # Every wrist estimate (raw at any confidence, and filtered): pose often
                # mislocates hands under blur, and a background false positive is far from all of them.
                w = [BodyKpt.L_WRIST, BodyKpt.R_WRIST]
                wrists = np.concatenate([seq.body.xy[sl][:, w], body_seg.xy_filt[:, w]], axis=1)
            club_seg, st = _track_club(seq.club._slice(sl), t_s[sl], bh, wrists, cfg)
            _put(club, club_seg, sl)
            _merge_counts(stats["club"], st)

    if body is not None:
        body.xy, body.conf = seq.body.xy.copy(), seq.body.conf.copy()
        stats["body"]["measured_frac"] = float(np.isin(body.state, (PointState.SMOOTHED,)).mean())
    if club is not None:
        club.xy, club.conf = seq.club.xy.copy(), seq.club.conf.copy()

    extra = json.loads(json.dumps(seq.extra))
    extra["tracking"] = {"version": "v2.2", "config": asdict(cfg), "stats": stats}
    out = replace(seq, meta=replace(seq.meta), body=body, club=club, extra=extra)
    out.validate()
    return out


def detect_cuts(seq: SwingSeqV2, bh: float, cfg: TrackerConfig) -> list:
    """
    Frames where a new shot starts (hard cut between takes/clips). A cut is a step
    change: points are steady in the `cut_window` frames before and after, but the
    two configurations differ a lot. Real motion is never steady on both sides.
    Uses confident body points plus club points.
    """
    pts, ok = [], []
    if seq.body is not None:
        pts.append(seq.body.xy)
        ok.append(np.isfinite(seq.body.xy).all(-1) & (np.nan_to_num(seq.body.conf) >= cfg.min_body_conf))
    if seq.club is not None:
        pts.append(seq.club.xy)
        ok.append(np.isfinite(seq.club.xy).all(-1))
    if not pts:
        return []
    xy, ok = np.concatenate(pts, axis=1).astype(np.float64), np.concatenate(ok, axis=1)
    n, w = xy.shape[0], cfg.cut_window
    scores = np.zeros(n)
    for i in range(w, n - w + 1):
        a, b = slice(i - w, i), slice(i, i + w)
        m = ok[a].all(0) & ok[b].all(0)
        if m.sum() < cfg.cut_min_points:
            continue
        pa, pb = xy[a][:, m], xy[b][:, m]
        ma, mb = np.median(pa, 0), np.median(pb, 0)
        step = np.linalg.norm(mb - ma, axis=-1)
        spread = np.maximum(np.linalg.norm(pa - ma, axis=-1).max(0), np.linalg.norm(pb - mb, axis=-1).max(0))
        s75, sp75 = np.quantile(step, 0.75), np.quantile(spread, 0.75)
        if s75 > cfg.cut_step_bh * bh and s75 > cfg.cut_ratio * (sp75 + 0.01 * bh):
            scores[i] = s75 / (sp75 + 0.01 * bh)
    cuts = []
    for i in np.flatnonzero(scores):
        if scores[i] == scores[max(0, i - w):i + w + 1].max():
            cuts.append(int(i))
    return cuts


def _put(dst: PointTrack, src: PointTrack, sl: slice) -> None:
    dst.state[sl] = src.state
    dst.xy_filt[sl] = src.xy_filt


def _merge_counts(acc: Dict[str, object], new: Dict[str, object]) -> None:
    for k, v in new.items():
        if isinstance(v, dict):
            _merge_counts(acc.setdefault(k, {}), v)
        elif isinstance(v, (int, np.integer)):
            acc[k] = int(acc.get(k, 0)) + int(v)


def body_height_px(seq: SwingSeqV2, min_conf: float = 0.3) -> float:
    """Median vertical extent of confidently measured body points; falls back to 60% of frame height."""
    if seq.body is not None:
        ok = np.isfinite(seq.body.xy[..., 1]) & (np.nan_to_num(seq.body.conf) >= min_conf)
        ys = np.where(ok, seq.body.xy[..., 1], np.nan)
        enough = ok.sum(axis=1) >= 6
        if enough.sum() >= 5:
            ext = np.nanmax(ys[enough], axis=1) - np.nanmin(ys[enough], axis=1)
            val = float(np.median(ext))
            if val > 1.0:
                return val
    log.warning("Body height unavailable; using 60%% of frame height as scale.")
    return 0.6 * float(seq.meta.h)


# ---------------------------------------------------------------------------
# Club
# ---------------------------------------------------------------------------

def _track_club(club: PointTrack, t_s: np.ndarray, bh: float, wrists: Optional[np.ndarray], cfg: TrackerConfig):
    xy = club.xy
    n, k = xy.shape[:2]
    present = np.isfinite(xy).all(axis=-1)          # [N, K]
    det = present.any(axis=1)                         # frame has a detection
    rejected = np.zeros(n, bool)
    reasons = {"wrist_gate": 0, "too_long": 0, "discontinuous": 0}

    # 1) Plausibility
    grip = xy[:, ClubKpt.GRIP_END]
    head = _first_finite(xy, (ClubKpt.HEAD_TOE, ClubKpt.HEAD_HEEL, ClubKpt.HOSEL))
    shaft_len = np.linalg.norm(head - grip, axis=1)
    too_long = det & (shaft_len > cfg.club_max_len_bh * bh)
    reasons["too_long"] = int(too_long.sum())
    rejected |= too_long
    if wrists is not None:
        d = np.linalg.norm(wrists - grip[:, None, :], axis=-1)       # [N, n_wrist_estimates]
        d_min = np.nanmin(np.where(np.isfinite(d), d, np.inf), axis=1)
        far = det & np.isfinite(grip).all(axis=1) & np.isfinite(d_min) & (d_min > cfg.grip_wrist_gate_bh * bh)
        reasons["wrist_gate"] = int((far & ~rejected).sum())
        rejected |= far

    # 2) Continuity at physically possible speed
    vmax = np.array([cfg.club_max_speed_bh_s[c.name] for c in ClubKpt], float) * bh   # px/s
    slack = cfg.continuity_slack_bh * bh
    cand = det & ~rejected
    idx = np.flatnonzero(cand)
    discontinuous = np.zeros(n, bool)
    for i in idx:
        # Nearest candidate on each side only: a far neighbour would excuse an impossible one-frame jump.
        lo, hi = max(0, i - cfg.continuity_window), min(n, i + cfg.continuity_window + 1)
        before = [j for j in range(i - 1, lo - 1, -1) if cand[j]][:1]
        after = [j for j in range(i + 1, hi) if cand[j]][:1]
        nbrs = before + after
        if not nbrs:
            continue  # isolated: nothing to judge against
        ok = False
        for j in nbrs:
            both = present[i] & present[j]
            if not both.any():
                continue
            dist = np.linalg.norm(xy[i, both] - xy[j, both], axis=-1)
            if np.all(dist <= vmax[both] * abs(t_s[i] - t_s[j]) + slack):
                ok = True
                break
        discontinuous[i] = not ok
    reasons["discontinuous"] = int(discontinuous.sum())
    rejected |= discontinuous

    accepted = present & ~rejected[:, None]
    xy_filt, est = smooth_points(xy, accepted, club.conf, t_s, bh, cfg)

    state = np.full((n, k), PointState.MISSING, np.uint8)
    state[est] = PointState.INTERPOLATED
    state[accepted] = PointState.SMOOTHED
    state[present & rejected[:, None]] = PointState.REJECTED
    stats = {"frames_with_detection": int(det.sum()), "rejected": reasons,
             "accepted_frames": int(accepted.any(axis=1).sum())}
    return PointTrack(xy=club.xy.copy(), conf=club.conf.copy(), state=state, xy_filt=xy_filt), stats


def _first_finite(xy: np.ndarray, order) -> np.ndarray:
    out = np.full((xy.shape[0], 2), np.nan, np.float32)
    for c in reversed(order):
        v = xy[:, int(c)]
        ok = np.isfinite(v).all(axis=1)
        out[ok] = v[ok]
    return out


# ---------------------------------------------------------------------------
# Body
# ---------------------------------------------------------------------------

def _track_body(body: PointTrack, t_s: np.ndarray, bh: float, cfg: TrackerConfig):
    xy = body.xy
    conf = np.nan_to_num(body.conf, nan=0.0)
    valid = np.isfinite(xy).all(axis=-1) & (conf >= cfg.min_body_conf)
    work = np.where(valid[..., None], xy, np.nan).astype(np.float32)
    work_conf = np.where(valid, conf, np.nan).astype(np.float32)
    swaps = _fix_lr_swaps(work, work_conf, valid, bh, cfg)

    xy_filt, est = smooth_points(work, valid, work_conf, t_s, bh, cfg)
    state = np.full(valid.shape, PointState.MISSING, np.uint8)
    state[est] = PointState.INTERPOLATED
    state[valid] = PointState.SMOOTHED
    stats = {"lr_swaps": swaps, "measured_frac": float(valid.mean())}
    return PointTrack(xy=body.xy.copy(), conf=body.conf.copy(), state=state, xy_filt=xy_filt), stats


def _fix_lr_swaps(work: np.ndarray, conf: np.ndarray, valid: np.ndarray, bh: float, cfg: TrackerConfig) -> Dict[str, int]:
    """In place: swap a L/R pair when the swapped assignment matches the last known positions much better."""
    n = work.shape[0]
    counts: Dict[str, int] = {}
    min_move = cfg.swap_min_move_bh * bh
    for l, r in _LR_PAIRS:
        ref_l = ref_r = None
        c = 0
        for i in range(n):
            if valid[i, l] and valid[i, r] and ref_l is not None and ref_r is not None:
                same = np.linalg.norm(work[i, l] - ref_l) + np.linalg.norm(work[i, r] - ref_r)
                swap = np.linalg.norm(work[i, l] - ref_r) + np.linalg.norm(work[i, r] - ref_l)
                if same > min_move and swap < cfg.swap_ratio * same:
                    work[i, [l, r]] = work[i, [r, l]]
                    conf[i, [l, r]] = conf[i, [r, l]]
                    c += 1
            if valid[i, l]:
                ref_l = work[i, l].copy()
            if valid[i, r]:
                ref_r = work[i, r].copy()
        if c:
            counts[l.name[2:]] = c
    return counts


# ---------------------------------------------------------------------------
# Smoother
# ---------------------------------------------------------------------------

def smooth_points(xy: np.ndarray, valid: np.ndarray, conf: np.ndarray, t_s: np.ndarray, bh: float, cfg: TrackerConfig) -> Tuple[np.ndarray, np.ndarray]:
    """
    Kalman + RTS smoothing per keypoint. Returns (xy_filt [N,K,2], estimated [N,K]),
    where `estimated` marks gap frames that received an estimate (no measurement).
    Frames outside [first, last] measurement, and gaps longer than max_gap_ms, are NaN.
    """
    n, k = valid.shape
    out = np.full((n, k, 2), np.nan, np.float32)
    est = np.zeros((n, k), bool)
    for j in range(k):
        v = valid[:, j]
        if not v.any():
            continue
        cj = np.nan_to_num(conf[:, j], nan=1.0)
        filt = _rts_2d(xy[:, j].astype(np.float64), v, cj, t_s, bh, cfg)
        gap_ok = _short_gaps(v, t_s, cfg.max_gap_ms / 1000.0)
        keep = v | gap_ok
        out[keep, j] = filt[keep]
        est[:, j] = gap_ok
    return out, est


def _short_gaps(valid: np.ndarray, t_s: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Interior frames without a measurement whose surrounding measurements are <= max_gap_s apart."""
    out = np.zeros_like(valid)
    idx = np.flatnonzero(valid)
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1 and (t_s[b] - t_s[a]) <= max_gap_s + 1e-9:
            out[a + 1:b] = True
    return out


def _local_speed(z: np.ndarray, valid: np.ndarray, t_s: np.ndarray) -> np.ndarray:
    """Per-frame speed (px/s) from measurements, max over a +-2 frame neighbourhood."""
    n = len(t_s)
    idx = np.flatnonzero(valid)
    sp = np.zeros(n)
    if len(idx) < 2:
        return sp
    seg = np.linalg.norm(np.diff(z[idx], axis=0), axis=1) / np.maximum(np.diff(t_s[idx]), 1e-6)
    for (a, b), s in zip(zip(idx[:-1], idx[1:]), seg):
        sp[a:b + 1] = np.maximum(sp[a:b + 1], s)
    pad = np.pad(sp, 2, mode="edge")
    return np.max(np.stack([pad[i:i + n] for i in range(5)]), axis=0)


def _rts_2d(z: np.ndarray, valid: np.ndarray, conf: np.ndarray, t_s: np.ndarray, bh: float, cfg: TrackerConfig) -> np.ndarray:
    """Constant-velocity Kalman + RTS for one 2D point. x and y share the model; returns [N, 2]."""
    n = len(t_s)
    idx = np.flatnonzero(valid)
    first, last = int(idx[0]), int(idx[-1])
    out = np.full((n, 2), np.nan)
    if first == last:
        out[first] = z[first]
        return out

    speed = _local_speed(z, valid, t_s)
    accel = np.clip((speed ** 2) / (cfg.arc_radius_bh * bh), cfg.accel_min_bh * bh, cfg.accel_max_bh * bh)
    r_base = (cfg.meas_sigma_bh * bh) ** 2

    m = last - first + 1
    xf = np.zeros((m, 2, 2))    # [step, coord, (pos, vel)]
    pf = np.zeros((m, 2, 2))    # covariance (shared by both coords)
    xp = np.zeros((m, 2, 2))
    pp = np.zeros((m, 2, 2))
    fs = np.zeros((m, 2, 2))

    x = np.stack([z[first], np.zeros(2)], axis=1)          # [coord, state]
    p = np.diag([r_base, (cfg.accel_max_bh * bh * 0.1) ** 2])
    for s in range(m):
        i = first + s
        dt = max(t_s[i] - t_s[i - 1], 1e-6) if s else 0.0
        f = np.array([[1.0, dt], [0.0, 1.0]])
        a = accel[i]
        q = a * a * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        if s:
            x = x @ f.T
            p = f @ p @ f.T + q
        xp[s], pp[s], fs[s] = x, p, f
        if valid[i]:
            r = r_base / max(conf[i], cfg.min_meas_conf)
            s_var = p[0, 0] + r
            gain = p[:, 0] / s_var                         # [2]
            x = x + np.outer(z[i] - x[:, 0], gain)
            p = p - np.outer(gain, p[0, :])
            p = 0.5 * (p + p.T)
        xf[s], pf[s] = x, p

    xs = xf.copy()
    ps = pf.copy()
    for s in range(m - 2, -1, -1):
        f = fs[s + 1]
        c = pf[s] @ f.T @ np.linalg.pinv(pp[s + 1])
        xs[s] = xf[s] + (xs[s + 1] - xp[s + 1]) @ c.T
        ps[s] = pf[s] + c @ (ps[s + 1] - pp[s + 1]) @ c.T
    out[first:last + 1] = xs[:, :, 0]
    return out
