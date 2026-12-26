import unittest

import numpy as np

from src.events.swing_events import LEGACY_PHASE, PHASES, detect_events, phase_labels
from src.tracking.tracker import track
from src.dataio.keypoints import BodyKpt
from tests.synthetic_swing import BH, SwingTiming, make_swing, to_seq

TEMPOS = {
    "normal": SwingTiming(),
    "slow": SwingTiming(backswing_s=1.4, downswing_s=0.35, pause_s=0.3),
    "quick": SwingTiming(backswing_s=0.6, downswing_s=0.2, pause_s=0.0),
}


class TestEventsSynthetic(unittest.TestCase):
    def _check(self, sw, r, *, impact_tol=1, top_tol=2):
        self.assertTrue(r["available"])
        e = {k: v["frame"] for k, v in r["events"].items()}
        self.assertLessEqual(abs(e["impact"] - sw["i_impact"]), impact_tol)
        self.assertGreaterEqual(e["top"], sw["i_top"] - top_tol)
        self.assertLessEqual(e["top"], sw["i_top_end"] + top_tol)
        self.assertLessEqual(abs(e["takeaway"] - sw["i_takeaway"]), 0.25 * sw["fps"])
        self.assertTrue(r["ordered"])
        for v in r["events"].values():
            self.assertGreaterEqual(v["confidence"], 0.0)
            self.assertLessEqual(v["confidence"], 1.0)

    def test_tempos_and_frame_rates(self):
        for name, tm in TEMPOS.items():
            for fps in (30.0, 60.0):
                with self.subTest(tempo=name, fps=fps):
                    sw = make_swing(fps=fps, tm=tm, noise_px=2.0)
                    self._check(sw, detect_events(track(to_seq(sw))))

    def test_pose_only_fallback(self):
        sw = make_swing(fps=30.0, noise_px=2.0)
        sw["club"][:] = np.nan
        r = detect_events(track(to_seq(sw)))
        self.assertEqual(r["source"], "pose")
        self._check(sw, r, impact_tol=2)

    def test_tempo_ratio_tracks_timing(self):
        sw = make_swing(fps=60.0, tm=SwingTiming(backswing_s=0.9, pause_s=0.0, downswing_s=0.3), noise_px=1.0)
        r = detect_events(track(to_seq(sw)))
        self.assertAlmostEqual(r["tempo"]["ratio"], 3.0, delta=0.5)

    def test_picks_the_faster_take_after_a_cut(self):
        a = make_swing(fps=30.0, tm=TEMPOS["slow"], noise_px=1.0)
        b = make_swing(fps=30.0, tm=TEMPOS["quick"], noise_px=1.0, seed=1)
        n = len(a["t"])
        sw = dict(b)
        sw["body"] = np.concatenate([a["body"], b["body"]])
        sw["club"] = np.concatenate([a["club"], b["club"]])
        sw["t"] = np.arange(len(sw["body"])) / 30.0
        r = detect_events(track(to_seq(sw)))
        self.assertEqual(r["n_segments"], 2)
        self.assertEqual(r["segment"][0], n)
        self.assertLessEqual(abs(r["events"]["impact"]["frame"] - (n + b["i_impact"])), 1)

    def test_lead_wrist_jitter_at_top_does_not_move_impact(self):
        # Real footage: the occluded lead wrist jumps back and forth near the top, so its
        # frame-to-frame speed beats the real downswing (Swing5, swing 2).
        for seed in range(8):
            with self.subTest(seed=seed):
                sw = make_swing(fps=30.0, tm=TEMPOS["slow"], noise_px=1.0)
                span = np.arange(sw["i_top"] - 8, sw["i_top_end"] + 1)
                sw["body"][span, BodyKpt.L_WRIST] += np.random.default_rng(seed).normal(0, 0.15 * BH, (len(span), 2))
                r = detect_events(to_seq(sw))
                self.assertLessEqual(abs(r["events"]["impact"]["frame"] - sw["i_impact"]), 1)

    def test_clubhead_junk_in_follow_through_does_not_move_impact(self):
        # Real footage: the club detector finds the blurred club just after impact, and the
        # keypoints jump about; their speed beats the downswing's (Swing1 and Swing5).
        # Some jumps land back near the address position, where impact is searched for.
        for seed in range(8):
            with self.subTest(seed=seed):
                sw = make_swing(fps=30.0, noise_px=1.0)
                head = sw["club"][:, 3:5].mean(axis=1)
                peak_step = np.max(np.linalg.norm(np.diff(head, axis=0), axis=1))
                addr = sw["club"][0].copy()
                rng = np.random.default_rng(seed)
                for k, i in enumerate(range(sw["i_impact"] + 5, sw["i_impact"] + 10)):
                    jump = np.array([0.0, (-6, 0, 6, 12, 4)[k] * peak_step])
                    sw["club"][i] = addr + jump + rng.normal(0, 0.05 * BH, 2)
                r = detect_events(to_seq(sw))
                self.assertLessEqual(abs(r["events"]["impact"]["frame"] - sw["i_impact"]), 1)

    def test_no_signal(self):
        sw = make_swing()
        sw["club"][:] = np.nan
        sw["body"][:] = np.nan
        seq = to_seq(sw)
        seq.body = None
        seq.club = None
        r = detect_events(seq)
        self.assertFalse(r["available"])


class TestPhaseLabels(unittest.TestCase):
    def test_labels_follow_phase_order_and_legacy_mapping(self):
        sw = make_swing(fps=30.0, noise_px=1.0)
        r = detect_events(track(to_seq(sw)))
        labels = phase_labels(r, len(sw["t"]))
        seen = [p for i, p in enumerate(labels) if p and (i == 0 or labels[i - 1] != p)]
        self.assertEqual(seen, [p for p in PHASES if p in seen])  # monotone order, no repeats
        for p in ("Address", "Top", "Downswing", "Impact", "Finish"):
            self.assertIn(p, seen)
        self.assertEqual(labels[r["events"]["impact"]["frame"]], "Impact")
        self.assertEqual(set(LEGACY_PHASE), set(PHASES))

    def test_unavailable_gives_empty_labels(self):
        self.assertEqual(phase_labels({"available": False}, 3), ["", "", ""])


if __name__ == "__main__":
    unittest.main()
