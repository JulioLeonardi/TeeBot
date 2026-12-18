import json
import os
import tempfile
import unittest
from unittest import mock

import numpy as np

import src.pipelines.extract as extract
from src.dataio.keypoints import BODY_SCHEMAS, ClubKpt
from src.dataio.seq_v2 import load_npz
from src.detect.stream import DetectorStream
from src.video.source import VideoInfo
from tests.synthetic_swing import make_swing

W, H = 1280, 720
SW = make_swing(fps=30.0, noise_px=1.0)
N = len(SW["t"])
INFO = VideoInfo(src="v.mp4", fps=30.0, w=W, h=H, n_frames_header=N)
T_MS = list(SW["t"] * 1000.0)


def _club(*_, **__):
    c = SW["club"]
    pts = [[[float(v) for v in c[i, k]] for k in (ClubKpt.GRIP_END, ClubKpt.HEAD_HEEL, ClubKpt.HEAD_TOE)] for i in range(N)]
    return DetectorStream(info=INFO, t_ms=T_MS, points=pts, box_conf=[0.8] * N, kpt_conf=[[0.9, 0.9, 0.9]] * N)


def _pose(*_, **__):
    canon_to_mp = {int(c): slot for slot, c in BODY_SCHEMAS["mediapipe33"].items()}
    frames = []
    for i in range(N):
        f = [[float("nan"), float("nan"), 0.0, 0.0] for _ in range(33)]
        for c, slot in canon_to_mp.items():
            x, y = SW["body"][i, c]
            f[slot] = [float(x) / W, float(y) / H, 0.0, 0.9]
        frames.append(f)
    return DetectorStream(info=INFO, t_ms=T_MS, points=frames)


def _run(d, **kw):
    with mock.patch.object(extract, "run_club_model", _club), mock.patch.object(extract, "run_pose_model_yolo", _pose):
        return extract.extract_swingseq(
            video_path="v.mp4", out_seq_json=os.path.join(d, "s_seq.json"),
            yolo_weights_path="w.pt", pose_weights_path="p.pt", pose_backend="yolo", **kw,
        )


class TestExtractV2(unittest.TestCase):
    def test_writes_tracked_npz_with_events(self):
        with tempfile.TemporaryDirectory() as d:
            out = _run(d)
            s2 = load_npz(os.path.join(d, "s_seq.npz"))
            v1 = json.load(open(out, encoding="utf-8"))
        self.assertTrue(s2.extra["events"]["available"])
        self.assertLessEqual(abs(s2.extra["events"]["events"]["impact"]["frame"] - SW["i_impact"]), 1)
        self.assertIsNotNone(s2.club.xy_filt)
        # v2 was built from RAW detections, not the v1-smoothed ones
        self.assertTrue(np.isfinite(s2.club.xy[:, ClubKpt.GRIP_END]).all())
        # default stays legacy for the v1 phases
        self.assertEqual(v1["extra"]["phase_detector_version"], "v1")

    def test_phase_backend_v2_labels_v1_phases(self):
        with tempfile.TemporaryDirectory() as d:
            out = _run(d, phase_backend="v2")
            v1 = json.load(open(out, encoding="utf-8"))
        self.assertEqual(v1["extra"]["phase_detector_version"], "v2")
        phases = v1["phase"]
        self.assertIn("Impact", phases)
        self.assertIn("Follow", phases)
        self.assertLessEqual(set(phases), {"", "Address", "Backswing", "Top", "Downswing", "Impact", "Follow", "Finish"})

    def test_write_v2_can_be_disabled(self):
        with tempfile.TemporaryDirectory() as d:
            _run(d, write_v2=False)
            self.assertFalse(os.path.exists(os.path.join(d, "s_seq.npz")))


if __name__ == "__main__":
    unittest.main()
