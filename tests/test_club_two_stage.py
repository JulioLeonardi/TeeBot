import unittest

import numpy as np
import torch

from src.models import club_heatmap as ch
from src.models.base import ModelSpec
from src.models.two_stage import TwoStageClubModel


class TestGeometry(unittest.TestCase):
    def test_affine_round_trip_with_rotation_and_flip(self):
        pts = np.array([[100.0, 50.0], [130.0, 200.0], [90.0, 210.0]])
        for rot, flip in ((0, False), (25, False), (-30, True)):
            m = ch.crop_affine(110, 130, 240, rot_deg=rot, flip=flip)
            back = ch.apply_affine(ch.invert_affine(m), ch.apply_affine(m, pts))
            np.testing.assert_allclose(back, pts, atol=1e-6)

    def test_box_centre_maps_to_crop_centre_and_side_fits(self):
        m = ch.crop_affine(*ch.square_from_box(500, 300, 100, 200, pad=0.3))
        np.testing.assert_allclose(ch.apply_affine(m, np.array([[500.0, 300.0]])), [[ch.CROP / 2] * 2])
        # Top and bottom of the box are inside the crop with the 30% pad
        y = ch.apply_affine(m, np.array([[500.0, 200.0], [500.0, 400.0]]))[:, 1]
        self.assertTrue((y > 0).all() and (y < ch.CROP).all())

    def test_flip_mirrors_x(self):
        m = ch.crop_affine(100, 100, ch.CROP, flip=True)   # scale 1, centred
        np.testing.assert_allclose(ch.apply_affine(m, np.array([[100.0 - 50, 100.0]])), [[ch.CROP / 2 + 50, ch.CROP / 2]])


class TestTargets(unittest.TestCase):
    def test_encode_decode_is_subpixel_exact(self):
        kp = np.array([[101.3, 57.9], [200.0, 300.2], [10.7, 349.1]])
        heat, off, omask, kmask = ch.make_targets(kp, np.array([2, 1, 2]))
        np.testing.assert_array_equal(kmask, [1, 1, 1])
        xy, conf = ch.decode(torch.from_numpy(heat)[None], torch.from_numpy(off)[None])
        np.testing.assert_allclose(xy[0], kp, atol=1e-4)
        self.assertTrue((conf > 0.9).all())

    def test_unlabelled_or_outside_keypoints_are_masked(self):
        _, _, omask, kmask = ch.make_targets(np.array([[10.0, 10.0], [400.0, 10.0], [20.0, 20.0]]), np.array([2, 2, 0]))
        np.testing.assert_array_equal(kmask, [1, 0, 0])
        self.assertEqual(omask[1].sum() + omask[2].sum(), 0)

    def test_loss_zero_at_target_and_positive_elsewhere(self):
        heat, off, omask, kmask = (torch.from_numpy(a)[None] for a in ch.make_targets(np.array([[90.0, 90.0]] * 3), np.array([2, 2, 2])))
        self.assertAlmostEqual(float(ch.heatmap_loss(heat, off, heat, off, omask, kmask)[0]), 0.0, places=6)
        self.assertGreater(float(ch.heatmap_loss(heat * 0, off, heat, off, omask, kmask)[0]), 0.0)


class _Boxes:
    def __init__(self, xywh, conf):
        self.xywh, self.conf = torch.tensor(xywh, dtype=torch.float32), torch.tensor(conf, dtype=torch.float32)

    def __len__(self):
        return len(self.conf)


class _Res:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeDetector:
    def __init__(self):
        self.kwargs = None

    def predict(self, images, **kwargs):
        self.kwargs = kwargs
        return [_Res(_Boxes([[100, 120, 40, 80], [300, 300, 50, 50]], [0.3, 0.9])), _Res(_Boxes(np.zeros((0, 4)), []))]


class FakeKeypointer(torch.nn.Module):
    """Puts every keypoint at the crop centre, i.e. at the chosen box centre in the image."""

    def forward(self, x):
        n = x.shape[0]
        heat = torch.zeros(n, ch.K, ch.HM, ch.HM)
        heat[:, :, ch.HM // 2, ch.HM // 2] = 0.8
        return heat, torch.zeros(n, ch.K, 2, ch.HM, ch.HM)


class TestTwoStageAdapter(unittest.TestCase):
    def test_best_box_crop_and_back_to_image_coords(self):
        det = FakeDetector()
        m = TwoStageClubModel(ModelSpec("club_two_stage", "d.pt|k.pt", "roboflow_v9", device="cpu"),
                              detector=det, keypointer=FakeKeypointer())
        imgs = [np.zeros((480, 640, 3), np.uint8)] * 2
        out = m.predict(imgs)
        self.assertIsNone(out[1])
        np.testing.assert_allclose(out[0].xy, [[300, 300]] * 3, atol=1e-3)   # box with conf 0.9 wins
        np.testing.assert_allclose(out[0].conf, [0.8] * 3)
        self.assertAlmostEqual(out[0].box_conf, 0.9, places=5)
        self.assertNotIn("half", det.kwargs)
        self.assertIsNone(det.kwargs["quantize"])

    def test_network_shapes(self):
        net = ch.ClubHeatmapNet(pretrained=False, drop_path=0.0).eval()
        heat, off = net(torch.zeros(2, 3, ch.CROP, ch.CROP))
        self.assertEqual(tuple(heat.shape), (2, ch.K, ch.HM, ch.HM))
        self.assertEqual(tuple(off.shape), (2, ch.K, 2, ch.HM, ch.HM))


if __name__ == "__main__":
    unittest.main()
