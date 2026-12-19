import json
import os
import tempfile
import unittest
from unittest import mock

import src.pipelines.extract as extract
from src.detect.stream import DetectorStream
from src.video.source import VideoInfo

INFO = VideoInfo(src="v.mp4", fps=30.0, w=640, h=480, n_frames_header=4)
T_MS = [0.0, 30.0, 70.0, 100.0, 140.0]  # variable frame rate


def _club(*_, **__):
    pts = [[[10.0 + i, 20.0], [30.0, 40.0], [35.0, 45.0]] for i in range(5)]
    pts[2] = None
    return DetectorStream(
        info=INFO, t_ms=list(T_MS), points=pts,
        box_conf=[0.5, 0.6, None, 0.7, 0.8], kpt_conf=[[0.9, 0.8, 0.7]] * 2 + [None] + [[0.9, 0.8, 0.7]] * 2,
    )


def _pose(*_, **__):
    frame = [[0.5, 0.5, 0.0, 0.9] for _ in range(33)]
    return DetectorStream(info=INFO, t_ms=list(T_MS), points=[frame] * 5)


class TestExtractTimestampsAndConfidences(unittest.TestCase):
    def test_decoder_timestamps_and_club_conf_are_persisted(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(extract, "run_club_model", _club), \
             mock.patch.object(extract, "run_pose_model_yolo", _pose):
            out = extract.extract_swingseq(
                video_path="v.mp4", out_seq_json=os.path.join(d, "s_seq.json"),
                yolo_weights_path="w.pt", pose_weights_path="p.pt", pose_backend="yolo",
                do_phase_label=False, do_postprocess=False,
            )
            data = json.load(open(out, encoding="utf-8"))
        self.assertEqual(data["t"], [t / 1000.0 for t in T_MS])
        self.assertEqual(data["extra"]["timestamps"], "decoder")
        self.assertEqual(data["extra"]["club_conf"]["box"], [0.5, 0.6, None, 0.7, 0.8])
        self.assertIsNone(data["extra"]["club_conf"]["kpt"][2])
        self.assertEqual(len(data["club_kpts_px"]), 5)

    def test_postprocess_keeps_club_conf(self):
        with tempfile.TemporaryDirectory() as d, \
             mock.patch.object(extract, "run_club_model", _club), \
             mock.patch.object(extract, "run_pose_model_yolo", _pose):
            out = extract.extract_swingseq(
                video_path="v.mp4", out_seq_json=os.path.join(d, "s_seq.json"),
                yolo_weights_path="w.pt", pose_weights_path="p.pt", pose_backend="yolo",
            )
            data = json.load(open(out, encoding="utf-8"))
        self.assertEqual(len(data["extra"]["club_conf"]["box"]), 5)


if __name__ == "__main__":
    unittest.main()
