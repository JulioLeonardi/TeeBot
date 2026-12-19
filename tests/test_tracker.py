import unittest

import numpy as np

from src.dataio.keypoints import BodyKpt, ClubKpt
from src.dataio.seq_v2 import PointState as S
from src.pipelines.postprocess import PostprocessConfig, _bayes_smooth_1d
from src.tracking.tracker import TrackerConfig, body_height_px, detect_cuts, track
from tests.synthetic_swing import BH, make_swing, to_seq

TOE = ClubKpt.HEAD_TOE


def _peak_speed(p, t):
    return np.nanmax(np.linalg.norm(np.diff(p, axis=0), axis=1) / np.diff(t))


class TestSmoothing(unittest.TestCase):
    def test_fast_motion_is_not_blunted_and_noise_is_reduced(self):
        sw = make_swing(fps=30.0, noise_px=2.0)
        t, truth = sw["t"], sw["truth_club"][:, TOE]
        tr = track(to_seq(sw))
        new = tr.club.xy_filt[:, TOE]
        raw = sw["club"][:, TOE].astype(float)
        old = np.stack([_bayes_smooth_1d(raw[:, d], frame_mask=np.ones(len(t), bool), cfg=PostprocessConfig()) for d in (0, 1)], 1)

        true_peak = _peak_speed(truth, t)
        self.assertGreater(_peak_speed(new, t) / true_peak, 0.95)
        self.assertLess(_peak_speed(old, t) / true_peak, 0.8)  # the v1 smoother blunts the downswing

        err = lambda p: np.nanmean(np.linalg.norm(p - truth, axis=1))
        self.assertLess(err(new), err(raw))
        addr = slice(0, 27)
        self.assertLess(np.std(new[addr], 0).mean(), 0.5 * np.std(raw[addr], 0).mean())

    def test_raw_measurements_untouched(self):
        sw = make_swing(noise_px=1.0)
        seq = to_seq(sw)
        raw_before = seq.club.xy.copy()
        tr = track(seq)
        np.testing.assert_array_equal(tr.club.xy, raw_before)
        np.testing.assert_array_equal(seq.club.xy, raw_before)
        self.assertIsNone(seq.club.xy_filt)

    def test_body_height(self):
        self.assertAlmostEqual(body_height_px(to_seq(make_swing())), BH, delta=0.05 * BH)


class TestRejectionAndGaps(unittest.TestCase):
    def test_background_detection_far_from_hands_is_rejected(self):
        sw = make_swing(noise_px=1.0)
        sw["club"][95:99] = [[100, 50], [np.nan, np.nan], [np.nan, np.nan], [130, 400], [140, 410]]
        tr = track(to_seq(sw))
        self.assertTrue((tr.club.state[95:99, TOE] == S.REJECTED).all())
        self.assertGreaterEqual(tr.extra["tracking"]["stats"]["club"]["rejected"]["wrist_gate"], 4)

    def test_physically_impossible_jump_is_rejected(self):
        sw = make_swing(fps=60.0, noise_px=1.0)
        i = 20  # address: club still
        grip = sw["club"][i, ClubKpt.GRIP_END]
        for k in (ClubKpt.HEAD_HEEL, TOE):  # flip the head to the other side of the grip
            sw["club"][i, k] = 2 * grip - sw["club"][i, k]
        tr = track(to_seq(sw))
        self.assertEqual(tr.club.state[i, TOE], S.REJECTED)
        self.assertEqual(tr.extra["tracking"]["stats"]["club"]["rejected"]["discontinuous"], 1)
        # the gap estimate lands back on the true position
        self.assertLess(np.linalg.norm(tr.club.xy_filt[i, TOE] - sw["truth_club"][i, TOE]), 5.0)

    def test_short_gaps_interpolated_long_gaps_missing(self):
        sw = make_swing(fps=30.0, noise_px=1.0)
        sw["club"][40:42] = np.nan      # 2 frames (100 ms between measurements -> filled)
        sw["club"][100:108] = np.nan    # 8 frames -> left missing
        sw["club"][:3] = np.nan         # no extrapolation before the first detection
        tr = track(to_seq(sw))
        self.assertTrue((tr.club.state[40:42, TOE] == S.INTERPOLATED).all())
        self.assertTrue(np.isfinite(tr.club.xy_filt[40:42, TOE]).all())
        self.assertTrue((tr.club.state[100:108, TOE] == S.MISSING).all())
        self.assertTrue(np.isnan(tr.club.xy_filt[100:108, TOE]).all())
        self.assertTrue(np.isnan(tr.club.xy_filt[:3, TOE]).all())

    def test_low_confidence_body_points_not_used(self):
        sw = make_swing()
        seq = to_seq(sw)
        seq.body.conf[10:20, BodyKpt.L_KNEE] = 0.1
        tr = track(seq)
        self.assertTrue((tr.body.state[10:20, BodyKpt.L_KNEE] == S.MISSING).all())


class TestLeftRight(unittest.TestCase):
    def test_swapped_elbows_are_corrected(self):
        sw = make_swing(noise_px=0.5)
        l, r = BodyKpt.L_ELBOW, BodyKpt.R_ELBOW
        truth_l = sw["body"][:, l].copy()
        sw["body"][20:26, [l, r]] = sw["body"][20:26, [r, l]]
        tr = track(to_seq(sw))
        self.assertEqual(tr.extra["tracking"]["stats"]["body"]["lr_swaps"].get("ELBOW"), 6)
        np.testing.assert_allclose(tr.body.xy_filt[20:26, l], truth_l[20:26], atol=3.0)
        # raw keeps what the model said
        np.testing.assert_array_equal(tr.body.xy[20:26, l], sw["body"][20:26, l])


class TestBlocks(unittest.TestCase):
    def test_blocked_tracking_equals_single_pass(self):
        sw = make_swing(fps=60.0, noise_px=2.0)
        sw["club"][90:93] = np.nan
        seq = to_seq(sw)
        one = track(seq, TrackerConfig(block_frames=10 ** 9))
        many = track(seq, TrackerConfig(block_frames=40, block_overlap_s=1.0))   # blocks of 40 frames
        for name in ("body", "club"):
            a, b = getattr(one, name), getattr(many, name)
            np.testing.assert_allclose(a.xy_filt, b.xy_filt, atol=1e-3)
            np.testing.assert_array_equal(a.state, b.state)
        self.assertEqual(one.extra["tracking"]["stats"]["club"], many.extra["tracking"]["stats"]["club"])


class TestCuts(unittest.TestCase):
    def _two_takes(self):
        a = make_swing(fps=30.0, noise_px=1.0)
        b = make_swing(fps=30.0, noise_px=1.0, seed=1)
        n = len(a["t"])
        sw = dict(a)
        sw["body"] = np.concatenate([a["body"], b["body"]])
        sw["club"] = np.concatenate([a["club"], b["club"]])
        sw["t"] = np.arange(2 * n) / 30.0
        return sw, n

    def test_cut_detected_between_takes(self):
        sw, n = self._two_takes()   # finish hold of take 1 -> address of take 2
        seq = to_seq(sw)
        cuts = detect_cuts(seq, body_height_px(seq), TrackerConfig())
        self.assertEqual(cuts, [n])

    def test_no_cuts_in_continuous_swings(self):
        for fps in (30.0, 60.0, 240.0):
            seq = to_seq(make_swing(fps=fps, noise_px=2.0))
            self.assertEqual(detect_cuts(seq, body_height_px(seq), TrackerConfig()), [], fps)

    def test_nothing_bridges_a_cut(self):
        sw, n = self._two_takes()
        seq = to_seq(sw)
        tr = track(seq)
        self.assertEqual(tr.extra["tracking"]["stats"]["cuts"], [n])
        alone = track(seq.slice(0, n - 1))   # first take tracked on its own
        np.testing.assert_allclose(tr.club.xy_filt[:n], alone.club.xy_filt, atol=1e-3)
        np.testing.assert_array_equal(tr.club.state[:n], alone.club.state)
        np.testing.assert_allclose(tr.body.xy_filt[:n], alone.body.xy_filt, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
