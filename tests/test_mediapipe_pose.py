import unittest
from types import SimpleNamespace

import numpy as np

from src.dataio.keypoints import BODY_SCHEMAS, N_BODY, NATIVE_K, BodyKpt, to_canonical
from src.models.base import ModelSpec
from src.models.mediapipe_pose import FRAME_MS, MediaPipePoseModel


def _lm(x, y, vis=0.9, presence=0.8):
    return SimpleNamespace(x=x, y=y, visibility=vis, presence=presence)


class FakeLandmarker:
    def __init__(self, results):
        self.results, self.calls, self.closed = list(results), [], False

    def detect_for_video(self, image, t_ms):
        self.calls.append(t_ms)
        return self.results.pop(0)

    def close(self):
        self.closed = True


class TestMediaPipePose(unittest.TestCase):
    def setUp(self):
        pose = [_lm(0.5, 0.5, vis=0.1) for _ in range(NATIVE_K["mediapipe33"])]
        pose[15] = _lm(0.25, 0.75)      # left wrist
        self.fakes = []

        def factory(spec):
            self.fakes.append(FakeLandmarker([SimpleNamespace(pose_landmarks=[pose]), SimpleNamespace(pose_landmarks=[])] * 2))
            return self.fakes[-1]

        self.model = MediaPipePoseModel(ModelSpec("mediapipe", "x.task", "mediapipe33", conf=0.5), factory=factory)

    def test_pixels_confidence_and_misses(self):
        img = np.zeros((100, 200, 3), np.uint8)
        det, miss = self.model.predict([img, img])
        self.assertIsNone(miss)
        self.assertEqual(det.xy.shape, (33, 2))
        xy, conf = to_canonical(det.xy, det.conf, BODY_SCHEMAS["mediapipe33"], N_BODY)
        np.testing.assert_allclose(xy[BodyKpt.L_WRIST], [50.0, 75.0])
        self.assertAlmostEqual(float(conf[BodyKpt.L_WRIST]), 0.9, places=5)
        self.assertAlmostEqual(det.box_conf, 0.8, places=5)

    def test_timestamps_increase_and_reset_starts_over(self):
        img = np.zeros((10, 10, 3), np.uint8)
        self.model.predict([img, img])
        self.assertEqual(self.fakes[0].calls, [0, FRAME_MS])
        self.model.reset()
        self.assertTrue(self.fakes[0].closed)
        self.model.predict([img])
        self.assertEqual(self.fakes[1].calls, [0])


if __name__ == "__main__":
    unittest.main()
