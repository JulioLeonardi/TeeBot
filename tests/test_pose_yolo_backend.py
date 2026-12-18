import unittest

import numpy as np

from src.detect.pose_yolo import _map_coco17_to_pose33


class TestPoseYoloBackend(unittest.TestCase):
    def test_maps_core_coco_joints_into_expected_pose33_slots(self) -> None:
        xy = np.zeros((17, 2), dtype=float)
        conf = np.zeros(17, dtype=float)
        xy[5] = [100.0, 200.0]   # left shoulder
        xy[9] = [140.0, 240.0]   # left wrist
        xy[15] = [180.0, 500.0]  # left ankle
        conf[[5, 9, 15]] = [0.9, 0.8, 0.7]

        frame = _map_coco17_to_pose33(xy, conf, w=1000, h=1000)

        self.assertAlmostEqual(frame[11][0], 0.1)
        self.assertAlmostEqual(frame[11][1], 0.2)
        self.assertAlmostEqual(frame[15][0], 0.14)
        self.assertAlmostEqual(frame[15][1], 0.24)
        self.assertAlmostEqual(frame[27][0], 0.18)
        self.assertAlmostEqual(frame[27][1], 0.5)
        self.assertEqual(frame[29], frame[27])
        self.assertEqual(frame[31], frame[27])

    def test_maps_ears(self) -> None:
        xy = np.zeros((17, 2), dtype=float)
        conf = np.zeros(17, dtype=float)
        xy[3], xy[4] = [300.0, 100.0], [340.0, 100.0]   # left / right ear
        conf[[3, 4]] = [0.8, 0.7]
        frame = _map_coco17_to_pose33(xy, conf, w=1000, h=1000)
        self.assertEqual(frame[7], [0.3, 0.1, 0.0, 0.8])
        self.assertAlmostEqual(frame[8][0], 0.34)
        self.assertAlmostEqual(frame[8][3], 0.7)


if __name__ == "__main__":
    unittest.main()
