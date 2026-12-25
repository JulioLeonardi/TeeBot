import json
import os
import tempfile
import unittest

from src.app.result import FORMAT, analyze_video
from src.feedback.cues_v2 import swing_cues
from src.models import registry
from src.session.config import SessionConfig
from tests.synthetic_session import SyntheticSwingModel, specs, write_video

POSE, CLUB = specs()


class TestAppResult(unittest.TestCase):
    def test_result_from_a_synthetic_session(self):
        registry.register_kind("synthetic", lambda spec: SyntheticSwingModel(spec))
        period = SyntheticSwingModel(POSE).period
        with tempfile.TemporaryDirectory() as d:
            video = os.path.join(d, "v.mp4")
            n = write_video(video, period * 2)
            r = analyze_video(video, os.path.join(d, "work"), SessionConfig(pose=POSE, club=CLUB))
        json.dumps(r, allow_nan=False)
        self.assertEqual(r["format"], FORMAT)
        self.assertEqual(r["video"]["n_frames"], n)
        f = r["frames"]
        self.assertEqual(len(f["t_ms"]), n)
        self.assertEqual(len(f["body"][0]), 2 * len(r["names"]["body"]))
        self.assertEqual(len(f["club_state"][0]), len(r["names"]["club"]))
        self.assertEqual(len(r["swings"]), 2)
        sw = r["swings"][0]
        self.assertEqual(set(sw["events"]), {"address", "takeaway", "backswing", "top", "downswing", "impact", "finish"})
        tempo = next(m for m in sw["metrics"] if m["name"] == "tempo_ratio")
        self.assertTrue(tempo["description"] and tempo["caveat"])
        self.assertIn("shoulder_turn_deg", sw["not_measured"])
        self.assertIsInstance(sw["cues"], list)


class TestCuesV2(unittest.TestCase):
    EVENTS = {"top": {"confidence": 0.7}, "impact": {"confidence": 0.7}}

    def _tempo(self, ratio, reliability=1.0):
        return {"metrics": {"tempo_ratio": {"value": ratio, "reliability": reliability}}}

    def test_balanced_tempo_and_good_tracking_give_no_cue(self):
        self.assertEqual(swing_cues(self._tempo(3.0), self.EVENTS, 0.98), [])

    def test_unbalanced_tempo_is_flagged_only_when_reliable(self):
        cues = swing_cues(self._tempo(6.0), self.EVENTS, 0.98)
        self.assertEqual([c["id"] for c in cues], ["tempo_balance"])
        self.assertEqual(swing_cues(self._tempo(6.0, reliability=0.2), self.EVENTS, 0.98), [])

    def test_poorly_measured_swing_gets_a_tracking_cue(self):
        cues = swing_cues(self._tempo(3.0), self.EVENTS, 0.4)
        self.assertEqual([c["id"] for c in cues], ["tracking_quality"])


if __name__ == "__main__":
    unittest.main()
