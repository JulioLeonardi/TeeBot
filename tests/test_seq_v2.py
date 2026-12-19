import math
import os
import tempfile
import unittest

import numpy as np

from src.dataio.keypoints import BodyKpt, ClubKpt
from src.dataio.schema import SwingSeq, VideoMeta
from src.dataio.seq_v2 import PointState, from_v1, load_npz, save_npz, to_v1

W, H, FPS = 1280, 720, 30.0


def _v1(n=6, *, pose_backend="mediapipe", postprocessed=False, with_conf=True):
    pose, club = [], []
    for i in range(n):
        frame = [[float("nan"), float("nan"), 0.0, 0.0] for _ in range(33)]
        for slot in range(33):
            frame[slot] = [0.1 + 0.01 * slot, 0.2 + 0.01 * i, 0.0, 0.9]
        pose.append(None if i == 2 else frame)
        club.append(None if i == 3 else [[100.0 + i, 200.0], [300.0, 400.0 + i], [320.0, 410.0]])
    extra = {"pose_backend": pose_backend}
    if postprocessed:
        extra["postprocess"] = {"club_bayes_enabled": True}
    if with_conf:
        extra["club_conf"] = {
            "box": [None if c is None else 0.5 + 0.01 * i for i, c in enumerate(club)],
            "kpt": [None if c is None else [0.9, 0.8, 0.7] for c in club],
        }
    return SwingSeq(
        meta=VideoMeta(fps=FPS, w=W, h=H, src="x.mp4"),
        frame_idx=list(range(n)), t=[i / FPS for i in range(n)],
        club_kpts_px=club, pose_lms=pose, extra=extra,
    )


class TestFromV1(unittest.TestCase):
    def test_shapes_and_units(self):
        s = from_v1(_v1())
        self.assertEqual(s.n_frames(), 6)
        self.assertAlmostEqual(float(s.t_ms[1]), 1000 / FPS, places=6)
        # pose normalized -> px, mediapipe slot 15 = L_WRIST
        self.assertAlmostEqual(float(s.body.xy[0, BodyKpt.L_WRIST, 0]), (0.1 + 0.15) * W, places=3)
        self.assertEqual(s.body.state[2, BodyKpt.L_WRIST], PointState.MISSING)
        self.assertEqual(s.body.state[0, BodyKpt.L_WRIST], PointState.MEASURED)

    def test_club_raw_and_confidences(self):
        s = from_v1(_v1())
        np.testing.assert_allclose(s.club.xy[0, ClubKpt.HEAD_TOE], [320, 410])
        self.assertEqual(s.club.state[3, ClubKpt.GRIP_END], PointState.MISSING)
        self.assertEqual(s.club.state[0, ClubKpt.HOSEL], PointState.MISSING)
        self.assertAlmostEqual(float(s.club_box_conf[1]), 0.51, places=5)
        self.assertTrue(math.isnan(s.club_box_conf[3]))
        self.assertAlmostEqual(float(s.club.conf[0, ClubKpt.HEAD_HEEL]), 0.8, places=5)
        self.assertIsNone(s.club.xy_filt)
        self.assertNotIn("club_conf", s.extra)

    def test_postprocessed_v1_is_not_reported_as_raw(self):
        s = from_v1(_v1(postprocessed=True))
        self.assertTrue(np.isnan(s.club.xy).all())
        np.testing.assert_allclose(s.club.xy_filt[0, ClubKpt.GRIP_END], [100, 200])
        self.assertEqual(s.club.state[0, ClubKpt.GRIP_END], PointState.SMOOTHED)

    def test_yolo_backend_feet_are_not_measured(self):
        s = from_v1(_v1(pose_backend="yolo"))
        for k in (BodyKpt.L_HEEL, BodyKpt.R_TOE):
            self.assertTrue(np.isnan(s.body.xy[:, k]).all())
            self.assertTrue((s.body.state[:, k] == PointState.MISSING).all())
        self.assertEqual(s.meta.body_source, "coco17")

    def test_missing_confidences_are_unknown(self):
        s = from_v1(_v1(with_conf=False))
        self.assertTrue(np.isnan(s.club_box_conf).all())
        self.assertTrue(np.isnan(s.club.conf).all())


class TestRoundTrip(unittest.TestCase):
    def test_v1_v2_v1(self):
        v1 = _v1()
        back = to_v1(from_v1(v1))
        back.validate(strict=True)
        self.assertEqual(back.club_kpts_px, v1.club_kpts_px)
        mapped_slots = [0, 7, 8, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
        for i in range(v1.n_frames()):
            if v1.pose_lms[i] is None:
                self.assertIsNone(back.pose_lms[i])
                continue
            for slot in mapped_slots:
                np.testing.assert_allclose(back.pose_lms[i][slot][:2], v1.pose_lms[i][slot][:2], rtol=1e-5)
                self.assertAlmostEqual(back.pose_lms[i][slot][3], 0.9, places=5)
            self.assertTrue(math.isnan(back.pose_lms[i][1][0]))  # unmapped (eye) slot dropped
        np.testing.assert_allclose(back.t, v1.t)
        self.assertEqual(back.extra["club_conf"]["box"][3], None)
        self.assertAlmostEqual(back.extra["club_conf"]["box"][0], 0.5, places=5)

    def test_npz_roundtrip(self):
        s = from_v1(_v1(postprocessed=True))
        s.extra["note"] = {"a": [1, 2]}
        with tempfile.TemporaryDirectory() as d:
            p = save_npz(s, os.path.join(d, "seq.npz"))
            r = load_npz(p)
        np.testing.assert_array_equal(r.t_ms, s.t_ms)
        np.testing.assert_array_equal(r.body.xy, s.body.xy)
        np.testing.assert_array_equal(r.club.state, s.club.state)
        np.testing.assert_array_equal(r.club.xy_filt, s.club.xy_filt)
        np.testing.assert_array_equal(r.club_box_conf, s.club_box_conf)
        self.assertEqual(r.meta, s.meta)
        self.assertEqual(r.extra, s.extra)

    def test_load_rejects_other_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.npz")
            np.savez_compressed(p, manifest=np.array('{"format": "other"}'))
            with self.assertRaises(ValueError):
                load_npz(p)


class TestSliceAndValidate(unittest.TestCase):
    def test_slice_copies_window_only(self):
        s = from_v1(_v1(n=10))
        sub = s.slice(3, 6)
        self.assertEqual(sub.n_frames(), 4)
        np.testing.assert_array_equal(sub.frame_idx, [3, 4, 5, 6])
        np.testing.assert_array_equal(sub.t_ms, s.t_ms[3:7])
        sub.club.xy[:] = -1
        sub.extra["x"] = 1
        self.assertFalse((s.club.xy == -1).any())
        self.assertNotIn("x", s.extra)
        with self.assertRaises(ValueError):
            s.slice(7, 2)

    def test_validate_catches_bad_shapes_and_time(self):
        s = from_v1(_v1())
        s.t_ms = s.t_ms[::-1].copy()
        with self.assertRaises(ValueError):
            s.validate()
        s = from_v1(_v1())
        s.club.conf = s.club.conf[:, :2]
        with self.assertRaises(ValueError):
            s.validate()


if __name__ == "__main__":
    unittest.main()
