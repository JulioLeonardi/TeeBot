"""
Swing event detection on a tracked SwingSeqV2 containing one swing.

Events (each with frame, source frame index, time, confidence and evidence):
  address    start of the last still period before the swing
  takeaway   clubhead (or hands) leaves the address position
  backswing  hands rise above hip height (end of the takeaway phase)
  top        club reaches its farthest rotation from address (hands-based fallback)
  downswing  hands accelerate down: transition ends
  impact     after top, clubhead closest to its address position while near peak speed
  finish     motion settles after impact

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
    still_min_s: float = 0.2             # minimum still period for address / finish
    takeaway_disp_bh: float = 0.03       # clubhead displacement that starts the takeaway
    address_club_drop_bh: float = 0.2    # address: clubhead at least this far below the grip
    address_hands_above_hip_bh: float = 0.05  # pose-only address: hands no higher than this above hips
    max_backswing_s: float = 3.0         # search window before the downswing peak
    impact_speed_frac: float = 0.5       # impact must be at >= this fraction of peak head speed
    impact_after_peak_s: float = 0.15
    transition_hand_speed_frac: float = 0.3
    finish_speed_frac: float = 0.1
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
    if main_sp is hands_sp:
        down = np.gradient(sig.hands[:, 1], t) > 0
        if np.isfinite(np.where(down, main_sp, np.nan)).any():
            main_sp = np.where(down, main_sp, np.nan)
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
    disp = np.linalg.norm(ref - addr_pos, axis=1) / sig.bh
    takeaway = _first(np.flatnonzero((np.arange(n) > addr_end) & (np.arange(n) < end_search) & (disp > cfg.takeaway_disp_bh)))
    if takeaway is None:
        takeaway = addr_end + 1
        notes.append("takeaway threshold never crossed")

    # Club top: the clubhead nearly stops to reverse direction. Slowest clubhead
    # frame between takeaway and the downswing peak, with the hands above the hips
    # (excludes address). Image-plane shaft rotation is not used: in a
    # down-the-line view it keeps increasing into the downswing.
    top_club = None
    if sig.head is not None and head_sp is not None:
        idx = np.arange(takeaway, peak)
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

    # --- Backswing starts when hands rise above hip height ------------------
    backswing = None
    if sig.hands is not None and sig.hip_y is not None:
        above = (sig.hands[:, 1] < sig.hip_y)
        backswing = _first(np.flatnonzero(above & (np.arange(n) > takeaway) & (np.arange(n) <= top)))
    if backswing is None:
        backswing = takeaway
        notes.append("hands never rose above hips before top; backswing = takeaway")
    ev["backswing"] = _event(backswing, sig, cfg, q=sig.hands_q)

    # --- Impact ----------------------------------------------------------
    # Hands peak before impact (and slow-motion playback stretches the gap), so the
    # window extends past the peak by at least the top-to-peak duration.
    after = max(cfg.impact_after_peak_s, t[peak] - t[top])
    win_end = int(np.searchsorted(t, t[peak] + after, side="right"))
    cand = np.arange(top + 1, min(win_end, n))
    impact_club = impact_hands = None
    if sig.head is not None and head_sp is not None and len(cand):
        # Per-frame speed is jumpy at 30 fps around impact; require speed near the frame (+-2).
        sp = _rolling_max(np.nan_to_num(head_sp), 2)
        fast = cand[sp[cand] >= cfg.impact_speed_frac * np.max(sp[cand])]
        if len(fast):
            d = np.linalg.norm(sig.head[fast] - addr_pos, axis=1)
            if np.isfinite(d).any():
                impact_club = int(fast[np.nanargmin(d)])
    if sig.hands is not None and len(cand):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hands_addr = np.nanmedian(sig.hands[addr_start:addr_end + 1], axis=0)
        d = np.linalg.norm(sig.hands[cand] - hands_addr, axis=1)
        if np.isfinite(d).any():
            impact_hands = int(cand[np.nanargmin(d)])
    prelim_impact = impact_hands if impact_hands is not None else (impact_club if impact_club is not None else peak)
    # Hands and club legitimately differ a little (the club lags the hands at the top);
    # judge disagreement relative to this swing's own duration, so tempo and slow-motion
    # playback do not change the confidence.
    tau = max(cfg.agreement_tau_s, cfg.agreement_frac * (t[prelim_impact] - t[takeaway]))

    top, top_src = _fuse(top_club, top_hands, t, tau, notes, "top")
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
    downswing = None
    if hands_sp is not None and impact > top + 1:
        seg = np.arange(top + 1, impact)
        hpk = np.nanmax(hands_sp[top:impact + 1]) if np.isfinite(hands_sp[top:impact + 1]).any() else np.nan
        if np.isfinite(hpk):
            moving_down = np.diff(sig.hands[:, 1], prepend=np.nan)[seg] > 0
            fast = np.nan_to_num(hands_sp[seg]) >= cfg.transition_hand_speed_frac * hpk
            downswing = _first(seg[moving_down & fast])
    if downswing is None:
        downswing = min(top + 1, impact)
        notes.append("transition end not resolved; downswing starts right after top")
    ev["downswing"] = _event(downswing, sig, cfg, q=sig.hands_q)

    # --- Finish ----------------------------------------------------------
    after = np.arange(n) > impact
    fin_mask = after & _still_mask(head_sp, hands_sp, cfg, frac_of_peak=cfg.finish_speed_frac)
    fin_run = _first_run(fin_mask, t, cfg.still_min_s)
    finish = fin_run[0] if fin_run is not None else n - 1
    if fin_run is None:
        notes.append("no settled finish found; using last frame")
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
    head = grip = hands = hip_y = None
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
        hands_q = _quality(seq.body.state[:, [BodyKpt.L_WRIST, BodyKpt.R_WRIST]])
    return Signals(t=t, bh=bh, head=head, grip=grip, hands=hands, hip_y=hip_y, head_q=head_q, hands_q=hands_q)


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


def _still_mask(head_sp, hands_sp, cfg: EventConfig, frac_of_peak: Optional[float] = None) -> np.ndarray:
    masks = []
    for sp in (head_sp, hands_sp):
        if sp is None:
            continue
        thr = cfg.still_speed_bh_s if frac_of_peak is None else max(cfg.still_speed_bh_s, frac_of_peak * np.nanmax(sp))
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
    """Club estimate when it agrees with the hands (it is more precise); hands otherwise."""
    if club is not None and hands is not None:
        if abs(t[club] - t[hands]) <= tau:
            return club, "club"
        notes.append(f"{name}: club estimate disagrees with hands; using hands")
        return hands, "hands"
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
