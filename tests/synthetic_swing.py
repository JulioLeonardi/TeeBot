"""
Synthetic golf swing for tests: a 2D golfer (static body, moving arms) and a club
rotating about the hands, with a slow backswing and a fast downswing.

Image coordinates (y down). Right-handed golfer seen face-on: the club starts
pointing down, rotates back (clockwise on screen) to the top, then down through
impact (back at the address angle) and on to the finish.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np

from src.dataio.keypoints import N_BODY, N_CLUB, BodyKpt, ClubKpt
from src.dataio.seq_v2 import PointState, PointTrack, SeqMeta, SwingSeqV2

BH = 600.0  # body height in px


@dataclass
class SwingTiming:
    address_s: float = 1.0
    backswing_s: float = 0.9
    pause_s: float = 0.1
    downswing_s: float = 0.25
    follow_s: float = 0.5
    finish_hold_s: float = 1.0


def _club_angle(t: np.ndarray, tm: SwingTiming) -> np.ndarray:
    """Shaft angle from straight down (rad). 0 at address/impact, +2.6 at top, -2.4 at finish."""
    top, fin = 2.6, -2.4
    a = np.zeros_like(t)
    t1 = tm.address_s
    t2 = t1 + tm.backswing_s
    t3 = t2 + tm.pause_s
    t4 = t3 + tm.downswing_s
    t5 = t4 + tm.follow_s
    bs = (t > t1) & (t <= t2)
    a[bs] = top * (1 - np.cos(np.pi * (t[bs] - t1) / tm.backswing_s)) / 2
    a[(t > t2) & (t <= t3)] = top
    ds = (t > t3) & (t <= t4)
    u = (t[ds] - t3) / tm.downswing_s
    a[ds] = top * (1 - u ** 2)                    # accelerating downswing
    fo = (t > t4) & (t <= t5)
    u = (t[fo] - t4) / tm.follow_s
    a[fo] = fin * np.sin(np.pi / 2 * u)           # decelerating follow-through
    a[t > t5] = fin
    return a


def make_swing(fps: float = 30.0, tm: SwingTiming = SwingTiming(), *, seed: int = 0, noise_px: float = 0.0,
               conf: float = 0.9) -> Dict[str, object]:
    total = tm.address_s + tm.backswing_s + tm.pause_s + tm.downswing_s + tm.follow_s + tm.finish_hold_s
    t = np.arange(0.0, total, 1.0 / fps)
    n = len(t)
    ang = _club_angle(t, tm)

    shoulder_c = np.array([640.0, 300.0])
    hands_r = 0.33 * BH
    hands = shoulder_c + hands_r * np.stack([-np.sin(0.75 * ang), np.cos(0.75 * ang)], axis=1)  # hands above the shoulders at the top
    shaft_dir = np.stack([-np.sin(ang), np.cos(ang)], axis=1)
    shaft_len = 0.55 * BH
    grip = hands
    heel = grip + shaft_len * shaft_dir
    toe = heel + 0.07 * BH * np.stack([np.cos(ang), np.sin(ang)], axis=1)

    rng = np.random.default_rng(seed)
    body = np.full((n, N_BODY, 2), np.nan, np.float32)
    fixed = {
        BodyKpt.NOSE: (640, 120), BodyKpt.L_EAR: (655, 115), BodyKpt.R_EAR: (625, 115),
        BodyKpt.L_SHOULDER: (700, 300), BodyKpt.R_SHOULDER: (580, 300),
        BodyKpt.L_HIP: (680, 480), BodyKpt.R_HIP: (600, 480),
        BodyKpt.L_KNEE: (690, 590), BodyKpt.R_KNEE: (590, 590),
        BodyKpt.L_ANKLE: (700, 700), BodyKpt.R_ANKLE: (580, 700),
        BodyKpt.L_HEEL: (695, 715), BodyKpt.R_HEEL: (585, 715),
        BodyKpt.L_TOE: (720, 720), BodyKpt.R_TOE: (560, 720),
    }
    for kpt, p in fixed.items():
        body[:, kpt] = p
    body[:, BodyKpt.L_WRIST] = hands + [8, 0]
    body[:, BodyKpt.R_WRIST] = hands - [8, 0]
    body[:, BodyKpt.L_ELBOW] = (body[:, BodyKpt.L_SHOULDER] + hands) / 2
    body[:, BodyKpt.R_ELBOW] = (body[:, BodyKpt.R_SHOULDER] + hands) / 2

    club = np.full((n, N_CLUB, 2), np.nan, np.float32)
    club[:, ClubKpt.GRIP_END] = grip
    club[:, ClubKpt.HEAD_HEEL] = heel
    club[:, ClubKpt.HEAD_TOE] = toe
    truth_club = club.copy()
    if noise_px:
        body += rng.normal(0, noise_px, body.shape).astype(np.float32)
        club += rng.normal(0, noise_px, club.shape).astype(np.float32)

    i_top = int(np.argmax(ang))
    i_impact = int(np.argmin(np.abs(t - (tm.address_s + tm.backswing_s + tm.pause_s + tm.downswing_s))))
    return {"t": t, "body": body, "club": club, "truth_club": truth_club, "conf": conf,
            "i_takeaway": int(np.argmax(t > tm.address_s)), "i_top_end": int(np.argmax(t > tm.address_s + tm.backswing_s + tm.pause_s)) - 1,
            "i_top": i_top, "i_impact": i_impact, "fps": fps}


def to_seq(sw: Dict[str, object]) -> SwingSeqV2:
    body, club, conf = sw["body"], sw["club"], sw["conf"]
    n = body.shape[0]

    def track(xy):
        present = np.isfinite(xy).all(axis=-1)
        return PointTrack(
            xy=xy.astype(np.float32),
            conf=np.where(present, conf, np.nan).astype(np.float32),
            state=np.where(present, PointState.MEASURED, PointState.MISSING).astype(np.uint8),
        )

    return SwingSeqV2(
        meta=SeqMeta(fps=sw["fps"], w=1280, h=720, src="synthetic"),
        frame_idx=np.arange(n, dtype=np.int64), t_ms=sw["t"] * 1000.0,
        body=track(body), club=track(club),
        club_box_conf=np.full(n, conf, np.float32),
    )
