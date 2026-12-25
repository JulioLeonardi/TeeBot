import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.analysis.event_eval import EVENTS, FORMAT, compare_video, first_of_run, match_swings, summarize


def _label(swings, n=200, repeats=(), done=True):
    return {"done": done, "t_ms": [i * 40.0 for i in range(n)], "repeats": list(repeats),
            "swings": [{"events": e} for e in swings]}


def _events(start, step=10):
    return {e: start + i * step for i, e in enumerate(EVENTS)}


def _pred(a, b, events):
    return {"frames": [a, b], "events": {k: {"frame_idx": v, "confidence": 0.7} for k, v in events.items()}}


class TestMatching(unittest.TestCase):
    def test_first_of_run(self):
        self.assertEqual(first_of_run(6, [1, 2, 5]).tolist(), [0, 0, 0, 3, 4, 4])

    def test_order_does_not_matter(self):
        self.assertEqual(match_swings([(0, 50), (100, 150)], [(90, 160), (0, 60)]), [1, 0])

    def test_one_prediction_is_used_once(self):
        self.assertEqual(match_swings([(0, 50), (60, 80)], [(0, 100)]), [0, None])


class TestCompare(unittest.TestCase):
    def test_error_sign_and_ms(self):
        lab = _events(10)
        r = compare_video(_label([lab]), [_pred(0, 199, {**lab, "impact": lab["impact"] - 3})])
        err = {e["event"]: (e["err_frames"], e["err_ms"]) for e in r["events"]}
        self.assertEqual(err["impact"], (-3, -120.0))
        self.assertEqual(err["top"], (0, 0.0))

    def test_split_swing_counts_as_extra(self):
        lab = _events(10)                                   # frames 10-70
        r = compare_video(_label([lab]), [_pred(0, 55, lab), _pred(56, 199, _events(60))])
        self.assertEqual((r["missed_swings"], r["extra_swings"]), ([], [2]))
        self.assertTrue(all(e["pred_swing"] == 1 for e in r["events"]))

    def test_missed_swing(self):
        r = compare_video(_label([_events(0), _events(100)]), [_pred(0, 80, _events(0))])
        self.assertEqual((r["missed_swings"], r["extra_swings"]), ([2], []))

    def test_repeated_frames_are_the_same_frame(self):
        lab = _events(10)
        r = compare_video(_label([lab], repeats=[61, 62]), [_pred(0, 199, {**lab, "impact": 62})])
        self.assertEqual([e["err_frames"] for e in r["events"] if e["event"] == "impact"], [0])

    def test_cannot_tell_is_not_scored(self):
        r = compare_video(_label([{**_events(10), "finish": None}]), [_pred(0, 199, _events(10))])
        self.assertNotIn("finish", [e["event"] for e in r["events"]])


class TestSummary(unittest.TestCase):
    def test_statistics(self):
        rows = [{"event": "top", "err_frames": e, "err_ms": e * 40.0} for e in (-1, 2, 6)]
        s = summarize(rows)
        self.assertEqual(list(s), ["top"])
        self.assertEqual((s["top"]["n"], s["top"]["median_abs_frames"], s["top"]["max_abs_frames"]), (3, 2.0, 6.0))
        self.assertEqual(s["top"]["median_abs_ms"], 80.0)
        self.assertAlmostEqual(s["top"]["bias_frames"], 2.33)
        self.assertEqual(s["top"]["within"], {"1": 0.333, "2": 0.667, "5": 0.667})


class TestCli(unittest.TestCase):
    def _run(self, tmp, labels, frames_done=200):
        (tmp / "labels.json").write_text(json.dumps({"format": FORMAT, "videos": labels}))
        (tmp / "A").mkdir()
        (tmp / "A" / "session.json").write_text(json.dumps({
            "video": {"path": "somewhere/A.mp4"}, "progress": {"frames_done": frames_done},
            "swings": [_pred(0, 199, _events(12))]}))
        script = Path(__file__).resolve().parent.parent / "scripts" / "eval_events.py"
        return subprocess.run([sys.executable, str(script), "--labels", str(tmp / "labels.json"),
                               "--sessions", str(tmp / "*" / "session.json"), "--out", str(tmp / "out.json")],
                              capture_output=True, text=True)

    def test_scores_only_finished_videos(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            p = self._run(tmp, {"A": _label([_events(10)]), "B": _label([], done=False)})
            self.assertEqual(p.returncode, 0, p.stderr)
            r = json.loads((tmp / "out.json").read_text())
            self.assertEqual(r["per_event"]["impact"]["bias_frames"], 2.0)
            self.assertEqual(list(r["skipped"]), ["B"])

    def test_rejects_a_different_video(self):
        with tempfile.TemporaryDirectory() as d:
            p = self._run(Path(d), {"A": _label([_events(10)])}, frames_done=150)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn("not the same video", p.stderr)


if __name__ == "__main__":
    unittest.main()
