"""
Swing event detection on a tracked SwingSeqV2 containing one swing.

Events (each with frame, source frame index, time, confidence and evidence):
  address    start of the last still period before the swing
  takeaway   first movement of the clubhead (or hands) away from the address position
  backswing  hands rise above waist height (end of the takeaway phase)
  top        clubhead slowest as it turns, at or after the hands' highest point (hands-based fallback)
  downswing  hands moving down at a set fraction of their peak downward speed: transition ends
  impact     after top, clubhead closest to its address position while near peak speed
  finish     first frame of the held finish pose (hands high, club and hands steady); else the last frame

The definitions match the labelling sheet (scripts/event_label_sheet.html), and the thresholds
were checked against hand labels with scripts/eval_events.py (docs/HANDOFF.md §0 step 3).

Phases between events: Address, Takeaway, Backswing, Top, Transition, Downswing,
Impact, Follow-through, Finish.

No fixed timings: every threshold is relative to body height (bh) or to the
swing's own peak speeds, and all durations use real timestamps.

Confidence = signal quality around the event (fraction of measured rather than
interpolated/missing points) x agreement between club-based and pose-based
estimates where both exist (otherwise a fixed single-source factor).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional

import numpy as np

from src.dataio.keypoints import BodyKpt, ClubKpt
from src.dataio.seq_v2 import PointState, SwingSeqV2
from src.tracking.tracker import body_height_px

PHASES = ["Address", "Takeaway", "Backswing", "Top", "Transition", "Downswing", "Impact", "Follow-through", "Finish"]

# Map to the labels the v1 feature code understands (src/features/compute.py).
LEGACY_PHASE = {
    "Address": "Address", "Takeaway": "Backswing", "Backswing": "Backswing", "Top": "Top",
    "Transition": "Top", "Downswing": "Downswing", "Impact": "Impact",
    "Follow-through": "Follow", "Finish": "Finish",
}


@dataclass
class EventConfig:
    still_speed_bh_s: float = 0.35       # below this the club/hands count as still
    still_max_frac_of_peak: float = 0.05 # ...or this fraction of the swing's own peak speed, if lower
    still_min_s: float = 0.2             # minimum still period for address / finish
    takeaway_disp_bh: float = 0.03       # clubhead displacement that confirms the takeaway...
    takeaway_onset_bh: float = 0.01      # ...which starts where the displacement first exceeded this
    address_club_drop_bh: float = 0.2    # address: clubhead at least this far below the grip
    address_hands_above_hip_bh: float = 0.05  # pose-only address: hands no higher than this above hips
    backswing_waist_frac: float = 0.4   # backswing: hands above this fraction of hips -> shoulders
    anchor_half_span_s: float = 0.1     # downswing anchor: downward hand speed over +-this span
    max_backswing_s: float = 3.0         # search window before the downswing peak
    club_top_before_hands: int = 2      # frames before the hands' top still searched for the club's top
    impact_speed_frac: float = 0.3       # impact must be at >= this fraction of peak head speed (the blurred head reads slow at impact)
    impact_after_peak_s: float = 0.15
    transition_down_speed_frac: float = 0.2   # downswing starts at this fraction of peak downward hand speed
    agreement_tau_s: float = 0.1         # floor of the club-vs-pose disagreement scale (s)
    agreement_frac: float = 0.1          # ... scale = max(floor, frac x takeaway-to-impact duration)
    single_source_conf: float = 0.7
    min_club_coverage: float = 0.5       # fraction of frames with club estimates to use the club


@dataclass
class Signals:
    t: np.ndarray
    bh: float
    head: Optional[np.ndarray]      # [N, 2] clubhead (centre of heel/toe when both exist)
    grip: Optional[np.ndarray]
    hands: Optional[np.ndarray]     # wrist midpoint
    hip_y: Optional[np.ndarray]
    waist_y: Optional[np.ndarray]   # backswing_waist_frac of the way from hips up to shoulders
    shoulder_y: Optional[np.ndarray]
    head_q: np.ndarray              # [N] 1 = measured, 0.5 = estimated, 0 = missing
    hands_q: np.ndarray


def detect_events(seq: SwingSeqV2, cfg: Optional[EventConfig] = None) -> Dict[str, object]:
    """
    Detect events of the main swing. If the tracker found scene cuts, each segment
    between cuts is analysed separately and the one with the fastest swing is kept.
    Event "frame" values are positions in `seq`.
    """
    cfg = cfg or EventConfig()
    n = seq.n_frames()
    bh = body_height_px(seq)
    cuts = list(((seq.extra.get("tracking") or {}).get("stats") or {}).get("cuts") or [])
    bounds = [(a, b) for a, b in zip([0] + cuts, cuts + [n]) if b - a >= 5]

    best = None
    for a, b in bounds:
        res = _detect_core(seq.slice(a, b - 1), cfg, bh)
        if res["available"] and (best is None or res["peak_speed_bh_s"] > best[1]["peak_speed_bh_s"]):
            best = (a, res)
    if best is None:
        return {"available": False, "reason": "no club or hand signal", "events": {}, "config": asdict(cfg)}
    a, res = best
    for e in res["events"].values():
        e["frame"] += a
    res["segment"] = [a, next(b for aa, b in bounds if aa == a) - 1]
    res["n_segments"] = len(bounds)
    return res


def _detect_core(seq: SwingSeqV2, cfg: EventConfig, bh: float) -> Dict[str, object]:
    sig = _signals(seq, cfg, bh)
    n, t = len(sig.t), sig.t
    ev: Dict[str, Dict[str, object]] = {}
    notes: List[str] = []

    head_sp = _speed(sig.head, t) / sig.bh if sig.head is not None else None
    hands_sp = _speed(sig.hands, t) / sig.bh if sig.hands is not None else None
    # Anchor on the hands when available: pose is steadier than the club detector,
    # and a club false positive can produce a spurious speed spike.
    main_sp = hands_sp if hands_sp is not None and np.isfinite(hands_sp).any() else head_sp
    if main_sp is None or not np.isfinite(main_sp).any():
        return {"available": False, "reason": "no club or hand signal", "events": {}, "config": asdict(cfg)}

    # Anchor: peak speed of the downswing. For the hands, only downward motion counts:
    # in the follow-through the hands move up, sometimes faster than in the downswing.
    # Downward speed is measured over a short span, not frame to frame, so wrist
    # jitter (common for the occluded lead wrist at the top) cannot outrun the real downswing.
    if main_sp is hands_sp:
        down_sp = span_velocity(sig.hands[:, 1], t, cfg.anchor_half_span_s) / sig.bh
        if np.isfinite(down_sp).any() and np.nanmax(down_sp) > 0:
            main_sp = np.where(down_sp > 0, down_sp, np.nan)
    peak = int(np.nanargmax(main_sp))
    peak_speed = float(main_sp[peak])
    lo = int(np.searchsorted(t, t[peak] - cfg.max_backswing_s))

    # --- Top -------------------------------------------------------------
    top_hands = None
    if sig.hands is not None:
        hy = sig.hands[lo:peak + 1, 1]
        if np.isfinite(hy).any():
            top_hands = lo + int(np.nanargmin(hy))

    # --- Address & takeaway (need a search window ending at top) ----------
    # A pause at the top is also "still"; address additionally needs the address
    # posture: club hanging below the grip, or (pose only) hands at/below hip height.
    still = _still_mask(head_sp, hands_sp, cfg) & _address_posture(sig, cfg)
    end_search = top_hands if top_hands is not None else peak
    addr_run = _last_run(still[:end_search], t, cfg.still_min_s)
    if addr_run is not None:
        addr_start, addr_end = addr_run
    else:
        addr_start, addr_end = 0, 0
        notes.append("no still address period found; using sequence start")

    ref = sig.head if sig.head is not None else sig.hands
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN address window -> NaN, handled below
        addr_pos = np.nanmedian(ref[addr_start:addr_end + 1], axis=0)
    # Takeaway: the club passing takeaway_disp_bh confirms the swing has started; the event
    # is where that movement began (walk back to takeaway_onset_bh). In slow motion the
    # first movement is below the still-speed threshold, so the still period itself can
    # run into the takeaway: measure from its first frames and search from its start.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        early = ref[addr_start:int(np.searchsorted(t, t[addr_start] + cfg.still_min_s, side="right"))]
        start_pos = np.nanmedian(early, axis=0) if len(early) else addr_pos
    if not np.isfinite(start_pos).all():
        start_pos = addr_pos
    disp = np.linalg.norm(ref - start_pos, axis=1) / sig.bh
    takeaway = _first(np.flatnonzero((np.arange(n) > addr_start) & (np.arange(n) < end_search) & (disp > cfg.takeaway_disp_bh)))
    if takeaway is None:
        takeaway = addr_end + 1
        notes.append("takeaway threshold never crossed")
    else:
        while takeaway - 1 > addr_start and np.nan_to_num(disp[takeaway - 1], nan=0.0) > cfg.takeaway_onset_bh:
            takeaway -= 1

    # Club top: the clubhead nearly stops to reverse direction. Slowest clubhead
    # frame between the hands' top and the downswing peak, with the hands above the
    # hips (excludes address). The club keeps going back after the hands stop, so it
    # never turns before them; searching earlier picks up slow frames mid-backswing.
    # Image-plane shaft rotation is not used: in a down-the-line view it keeps
    # increasing into the downswing.
    top_club = None
    if sig.head is not None and head_sp is not None:
        idx = np.arange(max(takeaway, top_hands - cfg.club_top_before_hands) if top_hands is not None else takeaway, peak)
        if sig.hands is not None and sig.hip_y is not None:
            idx = idx[np.nan_to_num(sig.hands[idx, 1], nan=np.inf) < np.nan_to_num(sig.hip_y[idx], nan=-np.inf)]
        sp = head_sp[idx] if len(idx) else np.array([])
        if np.isfinite(sp).any():
            top_club = int(idx[np.nanargmin(sp)])

    # Preliminary top (hands first) bounds the later searches; the final top is fused below.
    top = top_hands if top_hands is not None else top_club
    if top is None:
        top = takeaway
        notes.append("top not found")

    ev["address"] = _event(addr_start, sig, cfg, q=_q_for(sig, club=sig.head is not None), found=addr_run is not None)
    ev["takeaway"] = _event(takeaway, sig, cfg, q=_q_for(sig, club=sig.head is not None))

    # --- Backswing starts when hands rise above waist height -----------------
    # (hip keypoints are the hip joints, below where people see "hip height")
    backswing = None
    if sig.hands is not None and sig.waist_y is not None:
        above = (sig.hands[:, 1] < sig.waist_y)
        backswing = _first(np.flatnonzero(above & (np.arange(n) > takeaway) & (np.arange(n) <= top)))
    if backswing is None:
        backswing = takeaway
        notes.append("hands never rose above the waist before top; backswing = takeaway")
    ev["backswing"] = _event(backswing, sig, cfg, q=sig.hands_q)

    # --- Impact ----------------------------------------------------------
    # Hands peak before impact (and slow-motion playback stretches the gap), so the
    # window extends past the peak by at least the top-to-peak duration.
    after = max(cfg.impact_after_peak_s, t[peak] - t[top])
    win_end = int(np.searchsorted(t, t[peak] + after, side="right"))
    cand = np.arange(top + 1, min(win_end, n))
    impact_club = impact_hands = None
    if sig.hands is not None and len(cand):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hands_addr = np.nanmedian(sig.hands[addr_start:addr_end + 1], axis=0)
        d = np.linalg.norm(sig.hands[cand] - hands_addr, axis=1)
        if np.isfinite(d).any():
            impact_hands = int(cand[np.nanargmin(d)])
    if sig.head is not None and head_sp is not None and len(cand):
        # Per-frame speed is jumpy at 30 fps around impact; require speed near the frame (+-2).
        sp = _rolling_max(np.nan_to_num(head_sp), 2)
        # The reference speed is the downswing's (up to the hands' impact): the blurred
        # follow-through can carry detections that jump about, whose speed would otherwise
        # set the bar and exclude the real impact frames.
        ref = cand[cand <= impact_hands] if impact_hands is not None else cand
        ref_sp = np.max(np.nan_to_num(head_sp)[ref]) if impact_hands is not None else np.max(sp[cand])
        fast = cand[sp[cand] >= cfg.impact_speed_frac * ref_sp]
        if len(fast):
            d = np.linalg.norm(sig.head[fast] - addr_pos, axis=1)
            if np.isfinite(d).any():
                impact_club = int(fast[np.nanargmin(d)])
    prelim_impact = impact_hands if impact_hands is not None else (impact_club if impact_club is not None else peak)
    # Hands and club legitimately differ a little (the club lags the hands at the top);
    # judge disagreement relative to this swing's own duration, so tempo and slow-motion
    # playback do not change the confidence.
    tau = max(cfg.agreement_tau_s, cfg.agreement_frac * (t[prelim_impact] - t[takeaway]))

    # The club's top is searched only after the hands' top, where a gap to the hands is
    # expected (the club keeps setting after the hands stop), so the club is not overruled.
    top, top_src = (top_club, "club") if top_club is not None else (top_hands, "hands" if top_hands is not None else None)
    if top is None:
        top = takeaway
    # At impact club and hands nearly coincide, so the tolerance is tighter: a
    # fraction of the downswing rather than of the whole swing.
    tau_imp = max(cfg.agreement_tau_s, cfg.agreement_frac * (t[prelim_impact] - t[top]))
    impact, imp_src = _fuse(impact_club, impact_hands, t, tau_imp, notes, "impact")
    if impact is None:
        impact = peak
    ev["top"] = _event(top, sig, cfg, other=_other(top_src, top_club, top_hands),
                       q=_q_for(sig, club=top_src == "club"), tau=tau)
    ev["top"]["evidence"] = {"club_frame": top_club, "hands_frame": top_hands, "used": top_src}
    ev["impact"] = _event(impact, sig, cfg, tau=tau_imp, other=_other(imp_src, impact_club, impact_hands),
                          q=_q_for(sig, club=imp_src == "club"), found=imp_src is not None)
    ev["impact"]["evidence"] = {"club_frame": impact_club, "hands_frame": impact_hands, "peak_speed_frame": peak, "used": imp_src}

    # --- Transition end (downswing start) --------------------------------
    # First frame after top where the hands move down at a set fraction of their peak
    # downward speed (top to impact), measured over the anchor span to ignore jitter.
    downswing = None
    if sig.hands is not None and impact > top + 1:
        down_sp = span_velocity(sig.hands[:, 1], t, cfg.anchor_half_span_s)
        seg = np.arange(top + 1, impact)
        win = down_sp[top:impact + 1]
        if np.isfinite(win).any() and np.nanmax(win) > 0:
            downswing = _first(seg[np.nan_to_num(down_sp[seg]) >= cfg.transition_down_speed_frac * np.nanmax(win)])
    if downswing is None:
        downswing = min(top + 1, impact)
        notes.append("transition end not resolved; downswing starts right after top")
    ev["downswing"] = _event(downswing, sig, cfg, q=sig.hands_q)

    # --- Finish: first frame of the held finish pose ------------------------
    # Hands above the shoulders, club and hands still (as for address) for still_min_s.
    # Footage often cuts away before the pose is held; then the last frame stands in.
    after = np.arange(n) > impact
    fin_mask = after & _still_mask(head_sp, hands_sp, cfg)
    if sig.hands is not None and sig.shoulder_y is not None:
        fin_mask &= np.nan_to_num(sig.hands[:, 1], nan=np.inf) < np.nan_to_num(sig.shoulder_y, nan=-np.inf)
    fin_run = _first_run(fin_mask, t, cfg.still_min_s)
    finish = fin_run[0] if fin_run is not None else n - 1
    if fin_run is None:
        notes.append("no held finish found; using last frame")
    ev["finish"] = _event(finish, sig, cfg, q=_q_for(sig, club=sig.head is not None), found=fin_run is not None)

    order = ["address", "takeaway", "backswing", "top", "downswing", "impact", "finish"]
    frames = [ev[k]["frame"] for k in order]
    ordered = all(a <= b for a, b in zip(frames, frames[1:]))
    if not ordered:
        notes.append("events out of order; confidences reduced")
        for k in order:
            ev[k]["confidence"] = round(ev[k]["confidence"] * 0.5, 3)

    for k in ev:
        i = ev[k]["frame"]
        ev[k]["frame_idx"] = int(seq.frame_idx[i])
        ev[k]["t_ms"] = float(seq.t_ms[i])

    tempo = {
        "backswing_ms": float(seq.t_ms[top] - seq.t_ms[takeaway]),
        "downswing_ms": float(seq.t_ms[impact] - seq.t_ms[top]),
    }
    tempo["ratio"] = tempo["backswing_ms"] / tempo["downswing_ms"] if tempo["downswing_ms"] > 0 else None
    return {"available": True, "events": ev, "ordered": ordered, "tempo": tempo, "peak_speed_bh_s": peak_speed,
            "source": "club+pose" if sig.head is not None else "pose", "notes": notes, "config": asdict(cfg)}


def phase_labels(result: Dict[str, object], n: int) -> List[str]:
    """Per-frame phase names from detected events ("" before address / when unavailable)."""
    labels = [""] * n
    if not result.get("available"):
        return labels
    e = {k: v["frame"] for k, v in result["events"].items()}
    spans = [
        ("Address", e["address"], e["takeaway"] - 1),
        ("Takeaway", e["takeaway"], e["backswing"] - 1),
        ("Backswing", e["backswing"], e["top"] - 1),
        ("Top", e["top"], e["top"]),
        ("Transition", e["top"] + 1, e["downswing"] - 1),
        ("Downswing", e["downswing"], e["impact"] - 1),
        ("Impact", e["impact"], e["impact"]),
        ("Follow-through", e["impact"] + 1, e["finish"] - 1),
        ("Finish", e["finish"], n - 1),
    ]
    for name, a, b in spans:
        for i in range(max(a, 0), min(b, n - 1) + 1):
            labels[i] = name
    return labels


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _signals(seq: SwingSeqV2, cfg: EventConfig, bh: float) -> Signals:
    n = seq.n_frames()
    t = seq.t_ms.astype(np.float64) / 1000.0
    head = grip = hands = hip_y = waist_y = shoulder_y = None
    head_q = np.zeros(n)
    hands_q = np.zeros(n)

    if seq.club is not None:
        xy = seq.club.best_xy().astype(np.float64)
        heel, toe = xy[:, ClubKpt.HEAD_HEEL], xy[:, ClubKpt.HEAD_TOE]
        h = np.where(np.isfinite(heel) & np.isfinite(toe), 0.5 * (heel + toe), np.where(np.isfinite(toe), toe, heel))
        if np.isfinite(h).all(axis=1).mean() >= cfg.min_club_coverage:
            head = h
            grip = xy[:, ClubKpt.GRIP_END]
            head_q = _quality(seq.club.state[:, [ClubKpt.HEAD_HEEL, ClubKpt.HEAD_TOE]])

    if seq.body is not None:
        xy = seq.body.best_xy().astype(np.float64)
        w = xy[:, [BodyKpt.L_WRIST, BodyKpt.R_WRIST]]
        hands = np.nanmean(w, axis=1) if np.isfinite(w).any() else None
        hips = xy[:, [BodyKpt.L_HIP, BodyKpt.R_HIP], 1]
        hip_y = np.nanmean(hips, axis=1) if np.isfinite(hips).any() else None
        sh = xy[:, [BodyKpt.L_SHOULDER, BodyKpt.R_SHOULDER], 1]
        shoulder_y = np.nanmean(sh, axis=1) if np.isfinite(sh).any() else None
        if hip_y is not None and shoulder_y is not None:
            waist_y = hip_y + cfg.backswing_waist_frac * (shoulder_y - hip_y)
        hands_q = _quality(seq.body.state[:, [BodyKpt.L_WRIST, BodyKpt.R_WRIST]])
    return Signals(t=t, bh=bh, head=head, grip=grip, hands=hands, hip_y=hip_y, waist_y=waist_y, shoulder_y=shoulder_y, head_q=head_q, hands_q=hands_q)


def _quality(state: np.ndarray) -> np.ndarray:
    measured = np.isin(state, (PointState.SMOOTHED, PointState.MEASURED))
    estimated = np.isin(state, (PointState.INTERPOLATED, PointState.REJECTED))
    return np.max(np.where(measured, 1.0, np.where(estimated, 0.5, 0.0)), axis=1)


def _q_for(sig: Signals, *, club: bool) -> np.ndarray:
    return sig.head_q if club else sig.hands_q


def _speed(p: Optional[np.ndarray], t: np.ndarray) -> Optional[np.ndarray]:
    if p is None:
        return None
    v = np.gradient(p, t, axis=0)
    return np.linalg.norm(v, axis=1)


def span_velocity(y: np.ndarray, t: np.ndarray, half_s: float) -> np.ndarray:
    """dy/dt over [t - half_s, t + half_s] (nearest frames, clipped at the ends); NaN where unknown."""
    n = len(t)
    lo = np.clip(np.searchsorted(t, t - half_s), 0, n - 1)
    hi = np.clip(np.searchsorted(t, t + half_s, side="right") - 1, 0, n - 1)
    dt = t[hi] - t[lo]
    with np.errstate(all="ignore"):
        return np.where(dt > 0, (y[hi] - y[lo]) / dt, np.nan)


def _still_mask(head_sp, hands_sp, cfg: EventConfig) -> np.ndarray:
    """Frames where club and hands are below still_speed_bh_s, tightened to
    still_max_frac_of_peak x their peak speed for slow swings (slow-motion footage)."""
    masks = []
    for sp in (head_sp, hands_sp):
        if sp is None:
            continue
        thr = min(cfg.still_speed_bh_s, cfg.still_max_frac_of_peak * np.nanmax(sp))
        masks.append(np.nan_to_num(sp, nan=np.inf) <= thr)
    return np.logical_and.reduce(masks) if masks else np.zeros(0, bool)


def _rolling_max(x: np.ndarray, r: int) -> np.ndarray:
    pad = np.pad(x, r, mode="edge")
    return np.max(np.stack([pad[i:i + len(x)] for i in range(2 * r + 1)]), axis=0)


def _other(used: Optional[str], club: Optional[int], hands: Optional[int]) -> Optional[int]:
    """The estimate that was not used (for the agreement term), if both exist."""
    if club is None or hands is None:
        return None
    return hands if used == "club" else club


def _fuse(club: Optional[int], hands: Optional[int], t: np.ndarray, tau: float, notes: List[str], name: str):
    """Club estimate when there is one (it is more precise); hands otherwise. A disagreement
    beyond tau is noted (the agreement term of the confidence also drops)."""
    if club is not None and hands is not None:
        if abs(t[club] - t[hands]) > tau:
            notes.append(f"{name}: club estimate disagrees with hands; using club")
        return club, "club"
    if club is not None:
        return club, "club"
    if hands is not None:
        return hands, "hands"
    return None, None


def _address_posture(sig: Signals, cfg: EventConfig) -> np.ndarray:
    n = len(sig.t)
    if sig.head is not None and sig.grip is not None:
        return np.nan_to_num((sig.head[:, 1] - sig.grip[:, 1]) / sig.bh, nan=-1.0) >= cfg.address_club_drop_bh
    if sig.hands is not None and sig.hip_y is not None:
        return np.nan_to_num((sig.hands[:, 1] - sig.hip_y) / sig.bh, nan=-1.0) >= -cfg.address_hands_above_hip_bh
    return np.ones(n, bool)


def _runs(mask: np.ndarray):
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            yield i, j
            i = j + 1
        else:
            i += 1


def _last_run(mask: np.ndarray, t: np.ndarray, min_s: float):
    found = None
    for a, b in _runs(mask):
        if t[b] - t[a] >= min_s - 1e-9:
            found = (a, b)
    return found


def _first_run(mask: np.ndarray, t: np.ndarray, min_s: float):
    for a, b in _runs(mask):
        if t[b] - t[a] >= min_s - 1e-9:
            return a, b
    return None


def _first(idx: np.ndarray) -> Optional[int]:
    return int(idx[0]) if len(idx) else None


def _event(i: int, sig: Signals, cfg: EventConfig, *, q: np.ndarray, other: Optional[int] = None, found: bool = True,
           tau: Optional[float] = None) -> Dict[str, object]:
    n = len(sig.t)
    lo, hi = max(0, i - 2), min(n, i + 3)
    visibility = float(np.mean(q[lo:hi])) if hi > lo else 0.0
    if other is None:
        agreement = cfg.single_source_conf
    else:
        agreement = math.exp(-abs(sig.t[i] - sig.t[other]) / (tau or cfg.agreement_tau_s))
    conf = visibility * agreement * (1.0 if found else 0.3)
    return {"frame": int(i), "confidence": round(float(conf), 3)}
