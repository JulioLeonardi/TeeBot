import unittest

import numpy as np

from src.dataio.schema import SwingSeq, VideoMeta
from src.pipelines.postprocess import PostprocessConfig, _bayes_smooth_1d, postprocess


class TestPostprocessBayes(unittest.TestCase):
    def test_bayes_smoother_fills_missing_values(self) -> None:
        cfg = PostprocessConfig(
            club_bayes_process_var=1.0,
            club_bayes_measurement_var=4.0,
            club_bayes_gating_sigma=0.0,
        )
        series = np.array([0.0, 10.0, np.nan, np.nan, 40.0, 50.0], dtype=float)
        mask = np.ones(series.shape[0], dtype=bool)

        smoothed = _bayes_smooth_1d(series, frame_mask=mask, cfg=cfg)

        self.assertTrue(np.isfinite(smoothed).all())
        self.assertGreater(smoothed[2], 10.0)
        self.assertLess(smoothed[2], 40.0)
        self.assertGreater(smoothed[3], smoothed[2])

    def test_bayes_smoother_respects_mask_boundaries(self) -> None:
        cfg = PostprocessConfig(
            club_bayes_process_var=0.5,
            club_bayes_measurement_var=1.0,
            club_bayes_gating_sigma=0.0,
        )
        series = np.array([0.0, 1.0, np.nan, 3.0, 100.0, 101.0], dtype=float)
        mask = np.array([True, True, True, True, False, False], dtype=bool)

        smoothed = _bayes_smooth_1d(series, frame_mask=mask, cfg=cfg)

        self.assertTrue(np.isfinite(smoothed[:4]).all())
        self.assertEqual(smoothed[4], series[4])
        self.assertEqual(smoothed[5], series[5])
        self.assertLess(smoothed[3], 10.0)

    def test_postprocess_updates_club_frames_and_provenance(self) -> None:
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1280, h=720, src="demo.mp4"),
            frame_idx=[0, 1, 2, 3],
            t=[0.0, 1 / 30.0, 2 / 30.0, 3 / 30.0],
            club_kpts_px=[
                [[0.0, 0.0], [10.0, 10.0], [20.0, 20.0]],
                [[5.0, 5.0], [15.0, 15.0], [25.0, 25.0]],
                None,
                [[15.0, 15.0], [25.0, 25.0], [35.0, 35.0]],
            ],
            pose_lms=None,
            phase=["Backswing", "Top", "Downswing", "Impact"],
            extra={},
        )
        cfg = PostprocessConfig(
            restrict_to_swing_phases=True,
            club_bayes_process_var=1.0,
            club_bayes_measurement_var=4.0,
        )

        out = postprocess(seq, cfg=cfg)

        self.assertIsNotNone(out.club_kpts_px[2])
        self.assertEqual(out.extra["postprocess"]["bayes_model"], "constant_velocity_kalman_rts")
        self.assertEqual(out.extra["postprocess"]["version"], "v1_kalman_rts")


if __name__ == "__main__":
    unittest.main()
