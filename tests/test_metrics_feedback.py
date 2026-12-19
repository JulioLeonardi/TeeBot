import os
import tempfile
import unittest

from src.dataio.schema import SwingSeq, VideoMeta
from src.feedback.contract import build_feedback_contract
from src.feedback.cue_scores import derive_cue_scores
from src.pipelines.scoring_common import render_report_markdown

FEATS = {"shoulder_turn_change_deg": 8.0, "pose_visible_frac": 0.95}
METRICS_V2 = {
    "view": "down_the_line",
    "handedness": "right",
    "metrics": {"tempo_ratio": {"value": 3.1, "unit": "ratio", "basis": "time", "reliability": 0.7,
                                "caveat": "Unaffected by slow motion."}},
    "not_measured": ["shoulder_turn_deg", "x_factor_deg"],
}


class TestViewAwareFeedback(unittest.TestCase):
    def test_shoulder_line_cue_suppressed_down_the_line(self):
        ids = lambda view: {c["id"] for c in derive_cue_scores(FEATS, view=view)}
        self.assertIn("shoulder_turn", ids("face_on"))
        self.assertIn("shoulder_turn", ids(None))
        self.assertNotIn("shoulder_turn", ids("down_the_line"))

    def test_contract_and_report_carry_measurements(self):
        seq = SwingSeq(meta=VideoMeta(fps=30.0, w=640, h=480), frame_idx=[0, 1, 2],
                       extra={"metrics_v2": METRICS_V2})
        c = build_feedback_contract(seq=seq, feats=FEATS, hits=[], anomaly_score=None, z_expl=[], swing_id="s")
        self.assertEqual(c.metrics_v2["view"], "down_the_line")
        self.assertNotIn("shoulder_turn", {x["id"] for x in c.cue_scores})
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.md")
            render_report_markdown(report_path=__import__("pathlib").Path(path), swing_id="s", video_label=None,
                                   seq_label="s.json", window=None, contract=c, feats=FEATS)
            text = open(path, encoding="utf-8").read()
        self.assertIn("Measurements (single camera, 2D; view: down_the_line", text)
        self.assertIn("| tempo_ratio | 3.100 ratio | time | 0.70 |", text)
        self.assertIn("Not measurable from one 2D camera: shoulder_turn_deg, x_factor_deg.", text)


if __name__ == "__main__":
    unittest.main()
