import unittest

import numpy as np

from src.dataio.schema import SwingSeq, VideoMeta
from src.detect.swing_segments import (
    SegmentConfig,
    _address_mask,
    _collapse_nearby_windows,
    _dedupe_overlapping_windows,
    _infer_pose_video_regime,
    _pose_continuous_peak_windows,
    _pose_dense_windows,
    _pose_progression_window,
    _passes_swing_progression,
    _speed_px_s,
    _hand_gate_mask,
    _recent_address_run_start,
    _finalize_swing_window,
    _trim_to_follow_cooldown,
    _window_arc_metrics,
)


def _pose_frame(wrist_xy, body_box):
    frame = [[0.0, 0.0, 0.0, 0.0] for _ in range(33)]
    x0, y0, x1, y1 = body_box
    corners = [(x0, y0), (x1, y0), (x0, y1), (x1, y1)]
    for idx, (x, y) in zip((11, 12, 23, 24), corners):
        frame[idx] = [x, y, 0.0, 1.0]
    frame[15] = [wrist_xy[0], wrist_xy[1], 0.0, 1.0]
    frame[16] = [wrist_xy[0], wrist_xy[1], 0.0, 1.0]
    return frame


class TestSwingSegmentationHandGate(unittest.TestCase):
    def test_rejects_grip_far_from_wrists(self) -> None:
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=[0, 1],
            club_kpts_px=[
                [[520.0, 520.0], [530.0, 530.0], [540.0, 540.0]],
                [[900.0, 900.0], [910.0, 910.0], [920.0, 920.0]],
            ],
            pose_lms=[
                _pose_frame((0.5, 0.5), (0.35, 0.25, 0.65, 0.85)),
                _pose_frame((0.5, 0.5), (0.35, 0.25, 0.65, 0.85)),
            ],
        )
        cfg = SegmentConfig(
            require_grip_near_hands=True,
            grip_kpt_index=0,
            hand_gate_radius_scale=0.15,
            hand_gate_min_radius_px=40.0,
        )

        mask = _hand_gate_mask(seq, cfg)

        self.assertTrue(mask[0])
        self.assertFalse(mask[1])

    def test_defaults_to_keep_when_pose_missing(self) -> None:
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=[0],
            club_kpts_px=[[[900.0, 900.0], [910.0, 910.0], [920.0, 920.0]]],
            pose_lms=[None],
        )
        cfg = SegmentConfig(require_grip_near_hands=True, grip_kpt_index=0)

        mask = _hand_gate_mask(seq, cfg)

        self.assertTrue(np.array_equal(mask, np.array([True], dtype=bool)))

    def test_collapse_nearby_windows_keeps_stronger_candidate(self) -> None:
        wins = [(100, 150), (175, 210), (400, 450)]
        scores = [1000.0, 2400.0, 900.0]

        out = _collapse_nearby_windows(wins, scores, cooldown=40)

        self.assertEqual(out, [(175, 210), (400, 450)])

    def test_dedupe_overlapping_windows_keeps_strongest_overlap_cluster(self) -> None:
        wins = [(1416, 1473), (1416, 1458), (1416, 1484), (1533, 1584)]
        scores = [9000.0, 7000.0, 8200.0, 5000.0]
        cfg = SegmentConfig(
            pose_dense_dedupe_enabled=True,
            pose_dense_dedupe_iou=0.25,
            pose_dense_dedupe_overlap_frac=0.6,
        )

        kept_wins, kept_scores = _dedupe_overlapping_windows(wins, scores, cfg)

        self.assertEqual(kept_wins, [(1416, 1473), (1533, 1584)])
        self.assertEqual(kept_scores, [9000.0, 5000.0])

    def test_arc_metrics_prefer_curved_path_over_straight_line(self) -> None:
        curved_x = np.array([0.0, 1.0, 2.0, 2.0, 1.0, 0.0], dtype=float)
        curved_y = np.array([0.0, 0.0, 1.0, 2.0, 3.0, 3.0], dtype=float)
        straight_x = np.array([0.0, 1.0, 2.0, 3.0, 4.0], dtype=float)
        straight_y = np.zeros_like(straight_x)

        curved = _window_arc_metrics(curved_x, curved_y, body_scale=5.0)
        straight = _window_arc_metrics(straight_x, straight_y, body_scale=5.0)

        self.assertGreater(curved["heading_span_deg"], straight["heading_span_deg"])
        self.assertGreater(curved["path_to_chord_ratio"], straight["path_to_chord_ratio"])

    def test_recent_address_run_is_found_within_lookback(self) -> None:
        cfg = SegmentConfig(address_min_run=3, address_lookback_frames=10)
        mask = np.array([False, True, True, True, False, False, False, False, False], dtype=bool)

        start = _recent_address_run_start(mask, start_idx=8, cfg=cfg)

        self.assertEqual(start, 1)

    def test_followthrough_signature_accepts_downward_slowing_motion(self) -> None:
        pose_frames = []
        club_frames = []
        for i in range(10):
            frame = [[0.0, 0.0, 0.0, 0.0] for _ in range(33)]
            frame[11] = [0.4, 0.35, 0.0, 1.0]
            frame[12] = [0.6, 0.35, 0.0, 1.0]
            pose_frames.append(frame)
            club_frames.append([[460.0, 250.0], [480.0, 260.0], [500.0, 280.0 + 18.0 * i]])

        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=list(range(10)),
            club_kpts_px=club_frames,
            pose_lms=pose_frames,
        )
        club_sp = np.array([4000, 4200, 3800, 2500, 1800, 1200, 900, 700, 500, 300], dtype=float)
        cfg = SegmentConfig(require_followthrough_signature=True, require_follow_cooldown=False)

        trimmed = _trim_to_follow_cooldown(seq, 0, 9, club_sp, cfg)

        self.assertEqual(trimmed, (0, 9))

    def test_address_mask_requires_downward_club_orientation(self) -> None:
        pose_frames = [_pose_frame((0.5, 0.45), (0.35, 0.25, 0.65, 0.85)) for _ in range(2)]
        club_frames = [
            [[510.0, 560.0], [515.0, 680.0], [520.0, 780.0]],
            [[540.0, 540.0], [610.0, 530.0], [680.0, 520.0]],
        ]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=[0, 1],
            club_kpts_px=club_frames,
            pose_lms=pose_frames,
        )
        xs = np.array([520.0, 680.0], dtype=float)
        ys = np.array([780.0, 520.0], dtype=float)
        club_sp = _speed_px_s(xs, ys, 30.0)
        cfg = SegmentConfig(address_require_club_down=True, address_min_downshaft_frac=0.5)

        mask = _address_mask(seq, cfg, club_sp, np.array([True, True], dtype=bool))

        self.assertTrue(bool(mask[0]))
        self.assertFalse(bool(mask[1]))

    def test_finalize_rejects_window_that_ends_at_top_of_backswing(self) -> None:
        pose_frames = [_pose_frame((0.5, 0.45), (0.35, 0.25, 0.65, 0.85)) for _ in range(8)]
        club_frames = [
            [[490.0, 600.0], [495.0, 700.0], [500.0, 800.0]],
            [[500.0, 580.0], [505.0, 670.0], [510.0, 760.0]],
            [[510.0, 540.0], [520.0, 620.0], [530.0, 700.0]],
            [[530.0, 500.0], [545.0, 560.0], [560.0, 620.0]],
            [[550.0, 490.0], [575.0, 525.0], [600.0, 560.0]],
            [[570.0, 490.0], [605.0, 505.0], [640.0, 520.0]],
            [[580.0, 490.0], [620.0, 500.0], [660.0, 510.0]],
            [[580.0, 490.0], [625.0, 499.0], [670.0, 508.0]],
        ]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=list(range(8)),
            club_kpts_px=club_frames,
            pose_lms=pose_frames,
        )
        club_sp = np.array([900, 1300, 1700, 2100, 1600, 1200, 800, 500], dtype=float)
        pose_sp = np.zeros_like(club_sp)
        vis = np.ones_like(club_sp, dtype=bool)
        cfg = SegmentConfig(
            require_post_top_motion=True,
            min_post_top_frames=3,
            min_post_top_path_body_scale=0.06,
            min_peak_speed_px_s=700.0,
            min_window_score=100.0,
            require_arc_confirmation=False,
        )

        out = _finalize_swing_window(seq, 0, 3, 7, club_sp, pose_sp, vis, cfg)

        self.assertIsNone(out)

    def test_progression_rejects_impact_only_window(self) -> None:
        pose_frames = [_pose_frame((0.5, 0.45), (0.35, 0.25, 0.65, 0.85)) for _ in range(9)]
        club_frames = [
            [[560.0, 480.0], [600.0, 490.0], [640.0, 500.0]],
            [[565.0, 495.0], [610.0, 505.0], [655.0, 515.0]],
            [[570.0, 520.0], [620.0, 530.0], [670.0, 540.0]],
            [[575.0, 555.0], [630.0, 565.0], [685.0, 575.0]],
            [[580.0, 590.0], [640.0, 600.0], [700.0, 610.0]],
            [[582.0, 620.0], [645.0, 628.0], [708.0, 636.0]],
            [[584.0, 635.0], [648.0, 642.0], [712.0, 649.0]],
            [[585.0, 643.0], [650.0, 649.0], [715.0, 655.0]],
            [[586.0, 648.0], [651.0, 653.0], [716.0, 658.0]],
        ]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=list(range(9)),
            club_kpts_px=club_frames,
            pose_lms=pose_frames,
        )
        club_sp = np.array([2400, 2600, 2100, 1700, 1200, 900, 700, 500, 350], dtype=float)
        cfg = SegmentConfig()

        ok, metrics = _passes_swing_progression(seq, 0, 8, club_sp, cfg)

        self.assertFalse(ok)
        self.assertLess(metrics["pre_top_frames"], cfg.min_pre_top_frames)

    def test_progression_accepts_full_swing_shape(self) -> None:
        pose_frames = [_pose_frame((0.5, 0.45), (0.35, 0.25, 0.65, 0.85)) for _ in range(14)]
        head_pts = [
            (520.0, 820.0),
            (535.0, 770.0),
            (560.0, 700.0),
            (590.0, 610.0),
            (620.0, 520.0),
            (640.0, 470.0),
            (610.0, 560.0),
            (565.0, 690.0),
            (530.0, 800.0),
            (550.0, 760.0),
            (585.0, 700.0),
            (620.0, 670.0),
            (645.0, 655.0),
            (660.0, 650.0),
        ]
        club_frames = [[[x - 40.0, y - 180.0], [x - 20.0, y - 90.0], [x, y]] for x, y in head_pts]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=list(range(14)),
            club_kpts_px=club_frames,
            pose_lms=pose_frames,
        )
        club_sp = np.array([900, 1200, 1500, 1800, 2000, 1700, 2600, 3200, 2400, 1700, 1200, 800, 500, 300], dtype=float)
        cfg = SegmentConfig(
            require_arc_confirmation=False,
            min_window_score=100.0,
            min_peak_speed_px_s=700.0,
            min_swing_frames=8,
            min_duration_s=0.0,
        )

        ok, _ = _passes_swing_progression(seq, 0, 13, club_sp, cfg)
        out = _finalize_swing_window(seq, 0, 7, 13, club_sp, np.zeros_like(club_sp), np.ones_like(club_sp, dtype=bool), cfg)

        self.assertTrue(ok)
        self.assertIsNotNone(out)

    def test_pose_progression_window_accepts_full_pose_swing(self) -> None:
        pose_frames = []
        wrist_path = [
            (0.50, 0.68), (0.50, 0.68), (0.50, 0.68),
            (0.52, 0.63), (0.56, 0.56), (0.60, 0.48),
            (0.56, 0.58), (0.50, 0.72), (0.46, 0.82),
            (0.49, 0.77), (0.53, 0.73), (0.56, 0.71),
        ]
        for wx, wy in wrist_path:
            frame = _pose_frame((wx, wy), (0.35, 0.25, 0.65, 0.85))
            frame[27] = [0.44, 0.88, 0.0, 1.0]
            frame[28] = [0.56, 0.88, 0.0, 1.0]
            frame[29] = [0.44, 0.89, 0.0, 1.0]
            frame[30] = [0.56, 0.89, 0.0, 1.0]
            frame[31] = [0.44, 0.90, 0.0, 1.0]
            frame[32] = [0.56, 0.90, 0.0, 1.0]
            pose_frames.append(frame)

        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=list(range(len(pose_frames))),
            club_kpts_px=None,
            pose_lms=pose_frames,
        )
        wrist_x = np.array([500, 500, 500, 520, 560, 600, 560, 500, 460, 490, 530, 560], dtype=float)
        wrist_y = np.array([680, 680, 680, 630, 560, 480, 580, 720, 820, 770, 730, 710], dtype=float)
        wrist_sp = _speed_px_s(wrist_x, wrist_y, 30.0)
        body_scale = np.full(len(wrist_x), 800.0, dtype=float)
        cfg = SegmentConfig(
            primary_signal="pose",
            min_swing_frames=8,
            min_duration_s=0.0,
            min_peak_pose_speed_px_s=150.0,
        )

        out = _pose_progression_window(seq, 0, 2, len(wrist_x) - 1, wrist_x, wrist_y, wrist_sp, body_scale, cfg)

        self.assertIsNotNone(out)

    def test_pose_dense_windows_recovers_swing_without_clean_address_run(self) -> None:
        wrist_path = []
        wrist_path.extend([(0.50, 0.70)] * 4)
        wrist_path.extend([(0.52, 0.66), (0.56, 0.58), (0.61, 0.48)])
        wrist_path.extend([(0.57, 0.56), (0.51, 0.70), (0.47, 0.82)])
        wrist_path.extend([(0.49, 0.78), (0.53, 0.74), (0.56, 0.72)])
        wrist_path.extend([(0.56, 0.72)] * 4)

        pose_frames = []
        for wx, wy in wrist_path:
            frame = _pose_frame((wx, wy), (0.35, 0.25, 0.65, 0.85))
            frame[27] = [0.44, 0.88, 0.0, 1.0]
            frame[28] = [0.56, 0.88, 0.0, 1.0]
            frame[29] = [0.44, 0.89, 0.0, 1.0]
            frame[30] = [0.56, 0.89, 0.0, 1.0]
            frame[31] = [0.44, 0.90, 0.0, 1.0]
            frame[32] = [0.56, 0.90, 0.0, 1.0]
            pose_frames.append(frame)

        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="dense.mp4"),
            frame_idx=list(range(len(pose_frames))),
            club_kpts_px=None,
            pose_lms=pose_frames,
        )
        wrist_x = np.array([pt[0] * 1000.0 for pt in wrist_path], dtype=float)
        wrist_y = np.array([pt[1] * 1000.0 for pt in wrist_path], dtype=float)
        wrist_sp = _speed_px_s(wrist_x, wrist_y, 30.0)
        body_scale = np.full(len(wrist_x), 800.0, dtype=float)
        cfg = SegmentConfig(
            primary_signal="pose",
            min_swing_frames=8,
            min_duration_s=0.0,
            min_peak_pose_speed_px_s=150.0,
            pose_dense_enabled=True,
            pose_dense_speed_quantile=0.7,
            pose_dense_speed_floor_px_s=120.0,
            pose_dense_merge_gap_frames=6,
            pose_dense_min_active_frames=2,
            pose_dense_low_speed_frac=0.30,
            pose_follow_path_body_scale=0.02,
            min_post_peak_slow_frac=0.0,
        )

        out = _pose_dense_windows(seq, wrist_x, wrist_y, wrist_sp, body_scale, [], cfg)

        self.assertEqual(len(out), 1)
        s, e, _ = out[0]
        self.assertLessEqual(s, 4)
        self.assertGreaterEqual(e, 12)

    def test_infer_pose_video_regime_marks_short_clip_as_single(self) -> None:
        pose_frames = [_pose_frame((0.5, 0.7), (0.35, 0.25, 0.65, 0.85)) for _ in range(30)]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="short.mp4"),
            frame_idx=list(range(len(pose_frames))),
            club_kpts_px=None,
            pose_lms=pose_frames,
        )

        regime, metrics = _infer_pose_video_regime(seq, SegmentConfig())

        self.assertEqual(regime, "single")
        self.assertLess(metrics["duration_s"], 20.0)

    def test_pose_continuous_peak_windows_returns_one_window_per_peak_cluster(self) -> None:
        wrist_path = [(0.50, 0.70)] * 20
        wrist_path += [(0.52, 0.66), (0.56, 0.58), (0.60, 0.48), (0.56, 0.58), (0.50, 0.72)]
        wrist_path += [(0.50, 0.72)] * 25
        wrist_path += [(0.51, 0.68), (0.55, 0.60), (0.59, 0.50), (0.55, 0.61), (0.50, 0.73)]
        wrist_path += [(0.50, 0.73)] * 20

        pose_frames = [_pose_frame((wx, wy), (0.35, 0.25, 0.65, 0.85)) for wx, wy in wrist_path]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="continuous.mp4"),
            frame_idx=list(range(len(pose_frames))),
            club_kpts_px=None,
            pose_lms=pose_frames,
        )
        wrist_x = np.array([pt[0] * 1000.0 for pt in wrist_path], dtype=float)
        wrist_y = np.array([pt[1] * 1000.0 for pt in wrist_path], dtype=float)
        wrist_sp = _speed_px_s(wrist_x, wrist_y, 30.0)
        body_scale = np.full(len(wrist_x), 800.0, dtype=float)
        cfg = SegmentConfig(
            continuous_peak_quantile=0.9,
            continuous_peak_floor_px_s=200.0,
            continuous_peak_min_gap_s=0.8,
            continuous_min_swing_frames=10,
            continuous_min_duration_s=0.0,
        )

        out = _pose_continuous_peak_windows(seq, wrist_x, wrist_y, wrist_sp, body_scale, [], cfg)

        self.assertEqual(len(out), 2)


if __name__ == "__main__":
    unittest.main()
