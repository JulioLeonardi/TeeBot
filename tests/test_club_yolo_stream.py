import unittest
from unittest import mock

import cv2
import numpy as np
import torch

import src.detect.club_yolo as club_yolo
import src.models.yolo as yolo_mod
from src.models import registry
from src.video.source import VideoSource
from tests.test_video_source import FakeCapture


class _Kpts:
    def __init__(self, xy, conf):
        self.xy, self.conf = xy, conf

    def __len__(self):
        return self.xy.shape[0]


class _Boxes:
    def __init__(self, conf):
        self.conf = conf

    def __len__(self):
        return self.conf.shape[0]


class _Res:
    def __init__(self, keypoints, boxes):
        self.keypoints, self.boxes = keypoints, boxes


class FakeYOLO:
    """Even frames: two detections (second is better). Odd frames: nothing."""

    loads = 0
    last_kwargs = None

    def __init__(self, _weights):
        FakeYOLO.loads += 1

    def predict(self, images, **kwargs):
        FakeYOLO.last_kwargs = kwargs
        out = []
        for img in images:
            fid = int(img[0, 0, 0])
            if fid % 2:
                out.append(_Res(_Kpts(torch.zeros((0, 3, 2)), torch.zeros((0, 3))), _Boxes(torch.zeros(0))))
                continue
            xy = torch.tensor([[[1.0, 1.0]] * 3, [[fid, 10.0], [fid, 20.0], [fid, 30.0]]])
            kc = torch.tensor([[0.1, 0.1, 0.1], [0.9, 0.8, 0.7]])
            out.append(_Res(_Kpts(xy, kc), _Boxes(torch.tensor([0.2, 0.6]))))
        return out


class TestRunClubModel(unittest.TestCase):
    def setUp(self):
        registry.release_all()
        FakeYOLO.loads = 0

    def tearDown(self):
        registry.release_all()

    def _run(self, fake_cap, **kw):
        with mock.patch.object(yolo_mod, "construct_yolo", FakeYOLO), \
             mock.patch.object(club_yolo, "VideoSource", lambda p: VideoSource(p, capture_factory=lambda _: fake_cap)):
            return club_yolo.run_club_model("fake.mp4", yolo_weights_path="w.pt", device="cpu", chunk_size=3, **kw)

    def test_header_undercount_no_index_error_and_confidences(self):
        cap = FakeCapture([True] * 7, [i * 40.0 for i in range(7)], header_count=4)
        s = self._run(cap)
        self.assertEqual(len(s.points), 7)
        self.assertEqual(len(s.t_ms), 7)
        self.assertEqual(s.t_ms[3], 120.0)
        # best box (index 1) chosen, its keypoints and confidences kept
        self.assertEqual(s.points[2], [[2.0, 10.0], [2.0, 20.0], [2.0, 30.0]])
        self.assertAlmostEqual(s.box_conf[2], 0.6, places=5)
        np.testing.assert_allclose(s.kpt_conf[2], [0.9, 0.8, 0.7], rtol=1e-5)
        self.assertIsNone(s.points[1])
        self.assertIsNone(s.box_conf[1])

    def test_model_loaded_once_and_reused(self):
        for _ in range(3):
            self._run(FakeCapture([True] * 3, [0, 33, 66]))
        self.assertEqual(FakeYOLO.loads, 1)
        self.assertEqual(registry.loaded(), 1)
        registry.release_all()
        self.assertEqual(registry.loaded(), 0)

    def test_stride_leaves_skipped_frames_empty(self):
        cap = FakeCapture([True] * 6, [i * 33.0 for i in range(6)])
        s = self._run(cap, frame_stride=4)
        self.assertEqual([p is not None for p in s.points], [True, False, False, False, True, False])

    def test_predict_kwargs_no_deprecated_half(self):
        # ultralytics 8.4 replaced half= with quantize=; FP32 (None) on CPU.
        self._run(FakeCapture([True] * 3, [0, 33, 66]))
        self.assertNotIn("half", FakeYOLO.last_kwargs)
        self.assertIsNone(FakeYOLO.last_kwargs["quantize"])
        self.assertEqual(FakeYOLO.last_kwargs["device"], "cpu")

    def test_backward_compatible_wrapper(self):
        cap = FakeCapture([True] * 3, [0, 33, 66], fps=30.0, w=8, h=6)
        with mock.patch.object(yolo_mod, "construct_yolo", FakeYOLO), \
             mock.patch.object(club_yolo, "VideoSource", lambda p: VideoSource(p, capture_factory=lambda _: cap)):
            fps, w, h, pts = club_yolo.extract_club_keypoints_from_video("fake.mp4", yolo_weights_path="w.pt", device="cpu")
        self.assertEqual((fps, w, h, len(pts)), (30.0, 8, 6, 3))


if __name__ == "__main__":
    unittest.main()
