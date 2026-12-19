import unittest

from src.dataio.schema import SwingSeq, VideoMeta
from src.feedback.contract import build_feedback_contract
from src.feedback.cue_scores import promote_cue_scores_to_final_cues
from src.feedback.phase_assessment import estimate_phase_assessment, focus_swing_seq


class TestFeedbackContract(unittest.TestCase):
    @staticmethod
    def _pose_frame(
        *,
        nose=(0.5, 0.2),
        lsh=(0.4, 0.4),
        rsh=(0.6, 0.4),
        lwr=(0.5, 0.65),
        rwr=(0.52, 0.65),
        lhip=(0.46, 0.65),
        rhip=(0.54, 0.65),
    ):
        frame = [[0.0, 0.0, 0.0, 0.0] for _ in range(33)]
        for idx, pt in {
            0: nose,
            11: lsh,
            12: rsh,
            15: lwr,
            16: rwr,
            23: lhip,
            24: rhip,
        }.items():
            frame[idx] = [pt[0], pt[1], 0.0, 0.99]
        return frame

    def test_build_feedback_contract_has_expected_sections(self) -> None:
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="demo.mp4"),
            frame_idx=[0, 1, 2],
            club_kpts_px=None,
            pose_lms=None,
            extra={"swing_manager": {"window_start": 10, "window_end": 20}},
        )
        feats = {
            "pose_visible_frac": 0.9,
            "duration_s": 1.2,
            "tempo_ratio_bd": 1.1,
            "shoulder_turn_change_deg": 10.0,
            "hip_sway_x_w": 0.018,
            "head_stability_x_w": 0.015,
            "head_stability_y_h": 0.018,
            "total_path_h": 0.35,
        }
        hits = [{"id": "tempo", "severity": "med", "cue": "Tempo is rushed", "overlay": {"markers": ["frame_label"]}}]

        contract = build_feedback_contract(
            seq=seq,
            feats=feats,
            hits=hits,
            anomaly_score=-0.42,
            z_expl=[("duration_s", 1.8)],
            swing_id="demo_swing1",
        )

        self.assertEqual(contract.swing_id, "demo_swing1")
        self.assertEqual(contract.window, {"start": 10, "end": 20})
        self.assertIn("feature_coverage", contract.quality)
        self.assertGreaterEqual(len(contract.cue_scores), 2)
        self.assertTrue(any(c["source"] == "heuristic" for c in contract.cue_scores))
        self.assertTrue(any(c["source"] == "rule" for c in contract.cue_scores))
        self.assertTrue(any(c["source"] == "rule" and c["id"] == "tempo" for c in contract.final_cues))
        self.assertTrue(any(c["source"] != "rule" for c in contract.final_cues))

    def test_build_feedback_contract_includes_soft_phase_assessment(self) -> None:
        pose_lms = [
            self._pose_frame(lwr=(0.50, 0.66), rwr=(0.52, 0.66), rsh=(0.60, 0.40)),
            self._pose_frame(lwr=(0.50, 0.66), rwr=(0.52, 0.66), rsh=(0.60, 0.40)),
            self._pose_frame(lwr=(0.49, 0.58), rwr=(0.51, 0.58), rsh=(0.60, 0.37)),
            self._pose_frame(lwr=(0.47, 0.46), rwr=(0.49, 0.46), rsh=(0.60, 0.33)),
            self._pose_frame(lwr=(0.51, 0.54), rwr=(0.53, 0.54), rsh=(0.60, 0.36)),
            self._pose_frame(lwr=(0.63, 0.63), rwr=(0.65, 0.63), rsh=(0.60, 0.42)),
            self._pose_frame(lwr=(0.69, 0.57), rwr=(0.71, 0.57), rsh=(0.60, 0.44)),
            self._pose_frame(lwr=(0.70, 0.54), rwr=(0.72, 0.54), rsh=(0.60, 0.44)),
            self._pose_frame(lwr=(0.70, 0.54), rwr=(0.72, 0.54), rsh=(0.60, 0.44)),
        ]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="pose_demo.mp4"),
            frame_idx=list(range(len(pose_lms))),
            pose_lms=pose_lms,
            club_kpts_px=None,
            extra={"swing_manager": {"window_start": 100, "window_end": 108}},
        )
        feats = {
            "pose_visible_frac": 1.0,
            "duration_s": 0.3,
            "shoulder_turn_change_deg": 8.0,
            "hip_sway_x_w": 0.004,
            "head_stability_x_w": 0.003,
            "head_stability_y_h": 0.004,
            "total_path_h": 0.5,
        }

        contract = build_feedback_contract(
            seq=seq,
            feats=feats,
            hits=[],
            anomaly_score=None,
            z_expl=[],
            swing_id="pose_demo_swing1",
        )

        self.assertTrue(contract.phase_assessment["available"])
        self.assertIn("backswing", contract.phase_assessment["windows"])
        self.assertIn("downswing", contract.phase_assessment["windows"])
        self.assertIsNotNone(contract.quality.get("phase_confidence"))
        self.assertTrue(any(c["id"] == "shoulder_turn" and c["source"] == "phase" for c in contract.cue_scores))
        shoulder_final = next(c for c in contract.final_cues if c["id"] == "shoulder_turn")
        self.assertEqual(shoulder_final["phase"], "backswing")
        self.assertIn("backswing", shoulder_final["cue"].lower())
        self.assertIn("backswing shoulder-line rotation in image", shoulder_final["evidence_summary"])
        self.assertIn("not a measured shoulder turn", shoulder_final["cue"])
        self.assertEqual(shoulder_final["priority"], "primary")
        self.assertEqual(shoulder_final["rank"], 1)

    def test_borderline_low_confidence_cue_is_softened_or_suppressed(self) -> None:
        promoted = promote_cue_scores_to_final_cues(
            [
                {
                    "id": "lower_body_stability",
                    "label": "Lower Body Stability",
                    "score": 0.56,
                    "source": "phase",
                    "severity": "med",
                    "evidence": {"hip_sway_x_w": 0.011, "phase_confidence": 0.7},
                    "overlay": {"markers": ["frame_label"]},
                },
                {
                    "id": "tracking_quality",
                    "label": "Tracking Quality",
                    "score": 0.52,
                    "source": "quality",
                    "severity": "med",
                    "evidence": {"pose_visible_frac": 0.6},
                    "overlay": {"markers": ["frame_label"]},
                },
            ]
        )

        self.assertEqual(len(promoted), 0)

        softened = promote_cue_scores_to_final_cues(
            [
                {
                    "id": "shoulder_turn",
                    "label": "Shoulder Turn",
                    "score": 0.9,
                    "source": "phase",
                    "severity": "high",
                    "evidence": {"backswing_shoulder_turn_deg": 18.0, "phase_confidence": 0.72},
                    "overlay": {"markers": ["frame_label"]},
                }
            ]
        )

        self.assertEqual(len(softened), 1)
        self.assertTrue(softened[0]["softened"])
        self.assertEqual(softened[0]["severity"], "med")
        self.assertIn("possible issue", softened[0]["cue"].lower())

    def test_primary_priority_prefers_main_non_quality_cue(self) -> None:
        promoted = promote_cue_scores_to_final_cues(
            [
                {
                    "id": "tracking_quality",
                    "label": "Tracking Quality",
                    "score": 0.95,
                    "source": "quality",
                    "severity": "high",
                    "evidence": {"pose_visible_frac": 0.95, "phase_confidence": 0.95},
                    "overlay": {"markers": ["frame_label"]},
                },
                {
                    "id": "shoulder_turn",
                    "label": "Shoulder Turn",
                    "score": 0.8,
                    "source": "phase",
                    "severity": "high",
                    "evidence": {"backswing_shoulder_turn_deg": 16.0, "phase_confidence": 1.0},
                    "overlay": {"markers": ["frame_label"]},
                },
            ]
        )

        primary = next(c for c in promoted if c["priority"] == "primary")
        self.assertEqual(primary["id"], "shoulder_turn")
        quality = next(c for c in promoted if c["id"] == "tracking_quality")
        self.assertEqual(quality["priority"], "secondary")

    def test_focus_swing_seq_trims_idle_context(self) -> None:
        pose_lms = []
        for _ in range(12):
            pose_lms.append(self._pose_frame(lwr=(0.50, 0.66), rwr=(0.52, 0.66), rsh=(0.60, 0.40)))
        pose_lms.extend(
            [
                self._pose_frame(lwr=(0.50, 0.66), rwr=(0.52, 0.66), rsh=(0.60, 0.40)),
                self._pose_frame(lwr=(0.49, 0.58), rwr=(0.51, 0.58), rsh=(0.60, 0.37)),
                self._pose_frame(lwr=(0.47, 0.46), rwr=(0.49, 0.46), rsh=(0.60, 0.33)),
                self._pose_frame(lwr=(0.51, 0.54), rwr=(0.53, 0.54), rsh=(0.60, 0.36)),
                self._pose_frame(lwr=(0.63, 0.63), rwr=(0.65, 0.63), rsh=(0.60, 0.42)),
                self._pose_frame(lwr=(0.69, 0.57), rwr=(0.71, 0.57), rsh=(0.60, 0.44)),
                self._pose_frame(lwr=(0.70, 0.54), rwr=(0.72, 0.54), rsh=(0.60, 0.44)),
            ]
        )
        for _ in range(14):
            pose_lms.append(self._pose_frame(lwr=(0.70, 0.54), rwr=(0.72, 0.54), rsh=(0.60, 0.44)))

        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="focus_demo.mp4"),
            frame_idx=list(range(len(pose_lms))),
            pose_lms=pose_lms,
            club_kpts_px=None,
            extra={},
        )
        feats = {"pose_visible_frac": 1.0}
        phase = estimate_phase_assessment(seq, feats)
        focused, window = focus_swing_seq(seq, feats, phase_assessment=phase, pad_pre_frames=4, pad_post_frames=6, min_trim_frames=4)

        self.assertIsNotNone(window)
        assert window is not None
        self.assertGreater(window["start"], 0)
        self.assertLess(window["end"], seq.n_frames() - 1)
        self.assertLess(focused.n_frames(), seq.n_frames())
        self.assertEqual((focused.extra or {}).get("swing_manager", {}).get("window_start"), window["start"])
        self.assertEqual((focused.extra or {}).get("swing_manager", {}).get("window_end"), window["end"])


if __name__ == "__main__":
    unittest.main()
