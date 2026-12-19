import unittest

import numpy as np

from src.dataio.keypoints import (
    BODY_SCHEMAS, CLUB_SCHEMAS, DERIVED_BODY, N_BODY, N_CLUB, BodyKpt, ClubKpt,
    derived_point, lead, to_canonical, trail,
)


class TestKeypoints(unittest.TestCase):
    def test_mappings_are_injective(self):
        for name, m in {**BODY_SCHEMAS, **CLUB_SCHEMAS}.items():
            self.assertEqual(len(set(m.values())), len(m), name)

    def test_coco_and_mediapipe_agree_on_left_right(self):
        coco = {v: k for k, v in BODY_SCHEMAS["coco17"].items()}
        mp = {v: k for k, v in BODY_SCHEMAS["mediapipe33"].items()}
        # COCO: odd = left, even = right (from shoulders on); MediaPipe: odd = left, even = right.
        for kpt in coco:
            if kpt.name.startswith(("L_", "R_")):
                self.assertEqual(coco[kpt] % 2 == 1, kpt.name.startswith("L_"), kpt)
                self.assertEqual(mp[kpt] % 2 == 1, kpt.name.startswith("L_"), kpt)

    def test_coco_has_no_feet(self):
        self.assertNotIn(BodyKpt.L_HEEL, BODY_SCHEMAS["coco17"].values())
        self.assertNotIn(BodyKpt.R_TOE, BODY_SCHEMAS["coco17"].values())

    def test_roboflow_v9_club_mapping(self):
        native = np.array([[[10, 1], [20, 2], [30, 3]]], np.float32)
        xy, conf = to_canonical(native, np.array([[0.9, 0.8, 0.7]]), CLUB_SCHEMAS["roboflow_v9"], N_CLUB)
        self.assertEqual(xy.shape, (1, N_CLUB, 2))
        np.testing.assert_array_equal(xy[0, ClubKpt.GRIP_END], [10, 1])
        np.testing.assert_array_equal(xy[0, ClubKpt.HEAD_HEEL], [20, 2])
        np.testing.assert_array_equal(xy[0, ClubKpt.HEAD_TOE], [30, 3])
        self.assertTrue(np.isnan(xy[0, ClubKpt.HOSEL]).all())
        self.assertEqual(conf[0, ClubKpt.HOSEL], 0.0)
        self.assertAlmostEqual(float(conf[0, ClubKpt.HEAD_TOE]), 0.7, places=6)

    def test_body_mapping_shape(self):
        xy, conf = to_canonical(np.zeros((5, 17, 2)), np.ones((5, 17)), BODY_SCHEMAS["coco17"], N_BODY)
        self.assertEqual(xy.shape, (5, N_BODY, 2))
        self.assertEqual(conf.shape, (5, N_BODY))

    def test_lead_trail(self):
        self.assertEqual(lead("right", "WRIST"), BodyKpt.L_WRIST)
        self.assertEqual(trail("right", "WRIST"), BodyKpt.R_WRIST)
        self.assertEqual(lead("left", "SHOULDER"), BodyKpt.R_SHOULDER)
        with self.assertRaises(KeyError):
            lead("ambi", "WRIST")

    def test_derived_point(self):
        xy = np.full((N_BODY, 2), np.nan, np.float32)
        xy[BodyKpt.L_HIP] = [0, 0]
        xy[BodyKpt.R_HIP] = [10, 4]
        np.testing.assert_array_equal(derived_point(xy, DERIVED_BODY["PELVIS"]), [5, 2])
        self.assertTrue(np.isnan(derived_point(xy, DERIVED_BODY["NECK"])).all())


if __name__ == "__main__":
    unittest.main()
