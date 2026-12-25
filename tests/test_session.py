import dataclasses
import json
import os
import tempfile
import unittest
import unittest.mock

import numpy as np

from src.dataio.seq_v2 import load_npz
from src.models import registry
from src.session.config import SessionConfig
from src.session.runner import main as runner_main, process_video
from src.session.segment import find_swings
from src.tracking.tracker import track
from tests.synthetic_session import SyntheticSwingModel, specs, write_video
from src.dataio.keypoints import BodyKpt
from tests.synthetic_swing import BH, SwingTiming, make_swing, to_seq

POSE, CLUB = specs()
PERIOD = SyntheticSwingModel(POSE).period
TRUTH = SyntheticSwingModel(POSE).truth
N_SWINGS = 3


def _cfg(**kw):
    return SessionConfig(pose=POSE, club=CLUB, chunk_frames=100, **kw)


class SessionTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        registry.register_kind("synthetic", lambda spec: SyntheticSwingModel(spec))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.video = os.path.join(cls.tmp.name, "s.mp4")
        write_video(cls.video, PERIOD * N_SWINGS)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def setUp(self):
        registry.release_all()
        SyntheticSwingModel.calls = 0
        SyntheticSwingModel.fail_after = None

    def tearDown(self):
        SyntheticSwingModel.fail_after = None
        registry.release_all()

    def out(self, name):
        return os.path.join(self.tmp.name, name)


class TestSessionRun(SessionTestBase):
    def test_full_run_outputs(self):
        m = process_video(self.video, self.out("full"), _cfg(), resume=False)
        n = PERIOD * N_SWINGS
        self.assertTrue(m["progress"]["complete"])
        self.assertEqual(m["progress"]["frames_done"], n)
        self.assertEqual(len(m["progress"]["chunks"]), int(np.ceil(n / 100)))
        self.assertEqual(SyntheticSwingModel.calls, 2 * n)  # pose + club, each frame once (single decode)
        self.assertEqual(len(m["swings"]), N_SWINGS)
        for k, s in enumerate(m["swings"]):
            self.assertLessEqual(abs(s["events"]["impact"]["frame_idx"] - (k * PERIOD + TRUTH["i_impact"])), 1)
            self.assertTrue(os.path.exists(os.path.join(self.out("full"), s["file"])))
            self.assertIn("tempo_ratio", s["measurements"]["metrics"])
        sw = load_npz(os.path.join(self.out("full"), m["swings"][1]["file"]))
        self.assertEqual(int(sw.frame_idx[0]), m["swings"][1]["frames"][0])   # source frame indices kept
        self.assertTrue(sw.extra["events"]["available"])
        self.assertTrue(os.path.exists(os.path.join(self.out("full"), "tracked.npz")))
        for key in ("stage_a", "stage_b", "peak_rss_mb"):
            self.assertIn(key, m["perf"])
        lines = [json.loads(x) for x in open(os.path.join(self.out("full"), "session.log.jsonl"), encoding="utf-8")]
        self.assertTrue(any(x["msg"] == "stage B done" and x["swings"] == N_SWINGS for x in lines))

    def test_crash_then_resume_matches_uninterrupted_run(self):
        ref = process_video(self.video, self.out("ref"), _cfg(), resume=False)
        registry.release_all()
        SyntheticSwingModel.calls = 0
        SyntheticSwingModel.fail_after = 2 * 150                # dies inside the 2nd chunk
        with self.assertRaises(RuntimeError):
            process_video(self.video, self.out("crash"), _cfg(), resume=False)
        partial = json.load(open(os.path.join(self.out("crash"), "session.json"), encoding="utf-8"))
        self.assertEqual(partial["progress"]["frames_done"], 100)
        self.assertFalse(partial["progress"]["complete"])

        SyntheticSwingModel.fail_after = None
        SyntheticSwingModel.calls = 0
        m = process_video(self.video, self.out("crash"), _cfg(), resume=True)
        self.assertEqual(SyntheticSwingModel.calls, 2 * (PERIOD * N_SWINGS - 100))   # only the remaining frames
        self.assertEqual(m["perf"]["stage_a"]["frames_skipped_resume"], 100)
        self.assertEqual([s["events"] for s in m["swings"]], [s["events"] for s in ref["swings"]])

        SyntheticSwingModel.calls = 0                            # complete -> no inference at all
        process_video(self.video, self.out("crash"), _cfg(), resume=True)
        self.assertEqual(SyntheticSwingModel.calls, 0)

    def test_changed_model_settings_start_over(self):
        process_video(self.video, self.out("cfgchange"), _cfg(), resume=False)
        SyntheticSwingModel.calls = 0
        cfg = _cfg()
        cfg.club = dataclasses.replace(cfg.club, conf=0.3)
        process_video(self.video, self.out("cfgchange"), cfg, resume=True)
        self.assertEqual(SyntheticSwingModel.calls, 2 * PERIOD * N_SWINGS)

    def test_duplicate_frames_reuse_results(self):
        video = self.out("dups.mp4")
        n = write_video(video, PERIOD, repeat=2)                 # every frame twice, like slow-motion footage
        m = process_video(video, self.out("dups"), _cfg(), resume=False)
        a = m["perf"]["stage_a"]
        self.assertEqual(a["frames_decoded"], n)
        self.assertGreaterEqual(a["frames_dedup"], int(0.9 * n / 2))
        self.assertEqual(SyntheticSwingModel.calls, 2 * a["frames_inferred"])
        tr = load_npz(os.path.join(self.out("dups"), "tracked.npz"))
        np.testing.assert_array_equal(tr.club.xy[0::2], tr.club.xy[1::2])


    def test_small_moving_object_is_not_a_duplicate(self):
        # Regression: a golfer is a small part of the frame. A mean-difference test called these
        # frames repeats; only frames where no pixel changed beyond noise may reuse results.
        import cv2
        from tests.synthetic_session import encode
        video = self.out("small_motion.mp4")
        wr = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
        for i in range(40):
            img = np.full((360, 640, 3), 90, np.uint8)
            img[:96, :160] = encode(i)                      # index for the stand-in model
            img[200:212, 300 + 2 * i:312 + 2 * i] = 230     # small object moving 2 px per frame
            img[20:, 160:] = 90                             # (rest of the frame static)
            img[200:212, 300 + 2 * i:312 + 2 * i] = 230
            wr.write(img)
        wr.release()
        m = process_video(video, self.out("small_motion"), _cfg(), resume=False)
        self.assertEqual(m["perf"]["stage_a"]["frames_dedup"], 0)

    def test_scene_cut_resets_models_between_frames(self):
        # MediaPipe's VIDEO mode carries landmarks (and wrist visibility) across a cut for ~1 s;
        # the runner resets every model at a cut, after the frames before it are predicted.
        import cv2
        from tests.synthetic_session import encode
        cut = 25
        video = self.out("cut.mp4")
        wr = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (640, 360))
        for i in range(50):
            img = np.full((360, 640, 3), 200 if i >= cut else 90, np.uint8)   # new scene at the cut
            img[:96, :160] = encode(i)                      # index for the stand-in model
            wr.write(img)
        wr.release()
        resets = []

        class Recording(SyntheticSwingModel):
            def reset(self):
                resets.append(SyntheticSwingModel.calls)

        registry.register_kind("synthetic_reset", lambda spec: Recording(dataclasses.replace(spec, kind="synthetic")))
        pose = dataclasses.replace(POSE, kind="synthetic_reset")
        m = process_video(video, self.out("cut"), SessionConfig(pose=pose, batch_size=16), resume=False)
        self.assertEqual(m["perf"]["stage_a"]["model_resets_at"], [cut])
        self.assertEqual(resets, [0, cut])                  # start of video, then once all pre-cut frames ran
        m = process_video(video, self.out("cut_off"), SessionConfig(pose=pose, cut_reset_mean_diff=0), resume=False)
        self.assertEqual(m["perf"]["stage_a"]["model_resets_at"], [])


class TestConfigAndSegmentation(unittest.TestCase):
    def test_yaml_overrides_and_unknown_keys(self):
        cfg = SessionConfig.from_dict({"club": {"weights": "w.pt", "conf": 0.3}, "chunk_frames": 50,
                                       "tracker": {"max_gap_ms": 80.0}})
        self.assertEqual((cfg.club.schema, cfg.club.conf, cfg.club.kind), ("roboflow_v9", 0.3, "yolo"))
        self.assertEqual(cfg.chunk_frames, 50)
        self.assertEqual(cfg.tracker.max_gap_ms, 80.0)
        with self.assertRaises(ValueError):
            SessionConfig.from_dict({"chunk_frame": 10})
        with self.assertRaises(ValueError):
            SessionConfig.from_dict({"tracker": {"max_gap": 1}})

    def test_example_config_and_cli_default_to_mediapipe(self):
        cfg = SessionConfig.from_yaml(os.path.join(os.path.dirname(__file__), "..", "configs", "session.example.yaml"))
        self.assertEqual((cfg.pose.kind, cfg.pose.schema), ("mediapipe", "mediapipe33"))
        seen = {}
        fake = lambda video, out, cfg, resume: seen.update(cfg=cfg) or {"swings": [], "perf": {}}
        with unittest.mock.patch("src.session.runner.process_video", fake):
            runner_main(["--video", "v.mp4", "--out", "o", "--pose_weights", "m/pose_landmarker_full.task",
                         "--club_weights", "c.pt"])
        self.assertEqual((seen["cfg"].pose.kind, seen["cfg"].pose.schema), ("mediapipe", "mediapipe33"))
        self.assertEqual((seen["cfg"].club.kind, seen["cfg"].club.schema), ("yolo", "roboflow_v9"))

    def test_inference_key_covers_two_stage_weights_and_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            det, kpt = os.path.join(d, "det.pt"), os.path.join(d, "kpt.pt")
            for p in (det, kpt):
                with open(p, "wb") as f:
                    f.write(b"v1")
            club = {"kind": "club_two_stage", "weights": f"{det}|{kpt}"}
            key = SessionConfig.from_dict({"club": club}).inference_key()
            self.assertNotEqual(key, SessionConfig.from_dict({"club": {**club, "fallback_frames": 0}}).inference_key())
            self.assertNotEqual(key, SessionConfig.from_dict({"club": {**club, "fallback_min_conf": 0.5}}).inference_key())
            with open(kpt, "wb") as f:
                f.write(b"v2-longer")                      # changing either file must change the key
            self.assertNotEqual(key, SessionConfig.from_dict({"club": club}).inference_key())

    def test_windows_do_not_cross_cuts(self):
        a, b = make_swing(fps=30.0, noise_px=1.0), make_swing(fps=30.0, noise_px=1.0, seed=1)
        n = len(a["t"])
        sw = dict(a)
        sw["body"] = np.concatenate([a["body"], b["body"]])
        sw["club"] = np.concatenate([a["club"], b["club"]])
        sw["t"] = np.arange(2 * n) / 30.0
        tr = track(to_seq(sw))
        self.assertEqual(tr.extra["tracking"]["stats"]["cuts"], [n])
        wins = find_swings(tr, SessionConfig().segmentation)
        self.assertEqual(len(wins), 2)
        for s, e in wins:
            self.assertFalse(s < n <= e)

    def test_wrist_jitter_at_the_top_does_not_split_a_slow_swing(self):
        # Slow-motion footage: the lead wrist jitters at the top more than min_gap_s before the
        # downswing; frame-to-frame speed made that a second "swing" (Swing5, issue #7).
        tm = SwingTiming(backswing_s=2.5, pause_s=2.5, downswing_s=0.6, follow_s=1.0)
        for seed in range(5):
            with self.subTest(seed=seed):
                sw = make_swing(fps=30.0, tm=tm, noise_px=1.0)
                span = np.arange(sw["i_top_end"] - 75, sw["i_top_end"] - 60)
                jumps = np.random.default_rng(seed).integers(0, 2, len(span))[:, None]   # flips between two spots
                sw["body"][span, BodyKpt.L_WRIST] += jumps * [0.15 * BH, 0.15 * BH]
                wins = find_swings(to_seq(sw), SessionConfig().segmentation)
                self.assertEqual(len(wins), 1)
                self.assertTrue(wins[0][0] <= sw["i_impact"] <= wins[0][1])


if __name__ == "__main__":
    unittest.main()
