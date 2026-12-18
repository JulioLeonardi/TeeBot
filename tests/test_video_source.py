import os
import tempfile
import unittest

import cv2
import numpy as np

from src.video.source import VideoSource, iter_batches


class FakeCapture:
    """Mimics cv2.VideoCapture: yields `reads` (False = failed read) with given timestamps."""

    def __init__(self, reads, t_ms, *, fps=30.0, header_count=None, w=8, h=6):
        self._reads = list(reads)
        self._t = list(t_ms)
        self._i = -1
        self._ok_i = -1
        self._props = {
            cv2.CAP_PROP_FPS: fps,
            cv2.CAP_PROP_FRAME_WIDTH: w,
            cv2.CAP_PROP_FRAME_HEIGHT: h,
            cv2.CAP_PROP_FRAME_COUNT: header_count if header_count is not None else sum(self._reads),
        }
        self.released = False
        self._w, self._h = w, h

    def isOpened(self):
        return True

    def read(self):
        self._i += 1
        if self._i >= len(self._reads) or not self._reads[self._i]:
            return False, None
        self._ok_i += 1
        return True, np.full((self._h, self._w, 3), self._ok_i % 255, np.uint8)

    def get(self, prop):
        if prop == cv2.CAP_PROP_POS_MSEC:
            return self._t[self._ok_i]
        return self._props.get(prop, 0)

    def release(self):
        self.released = True


def _source(fake, **kw):
    return VideoSource("fake.mp4", capture_factory=lambda _: fake, **kw)


class TestVideoSource(unittest.TestCase):
    def test_length_follows_decoded_frames_not_header(self):
        fake = FakeCapture([True] * 10, [i * 33.3 for i in range(10)], header_count=6)
        with _source(fake) as src:
            frames = list(src)
        self.assertEqual(len(frames), 10)
        self.assertEqual([f.index for f in frames], list(range(10)))
        self.assertTrue(fake.released)

    def test_variable_frame_rate_timestamps_are_kept(self):
        t = [0.0, 33.0, 50.0, 120.0, 130.0]
        with _source(FakeCapture([True] * 5, t)) as src:
            self.assertEqual([f.t_ms for f in src], t)

    def test_unusable_timestamps_fall_back_to_fps(self):
        with _source(FakeCapture([True] * 4, [0.0, 0.0, float("nan"), 0.0], fps=25.0)) as src:
            ts = [f.t_ms for f in src]
            self.assertEqual(src.n_timestamp_fallbacks, 3)
        self.assertEqual(ts, [0.0, 40.0, 80.0, 120.0])

    def test_failed_read_mid_stream_is_skipped(self):
        reads = [True, True, False, True, True]
        fake = FakeCapture(reads, [0, 33, 66, 99], header_count=5)
        with _source(fake) as src:
            frames = list(src)
            self.assertEqual(src.n_failed_reads, 1)
        self.assertEqual(len(frames), 4)
        self.assertEqual([f.index for f in frames], [0, 1, 2, 3])

    def test_too_many_consecutive_failures_stop(self):
        reads = [True] + [False] * 10 + [True]
        with _source(FakeCapture(reads, [0, 33], header_count=12), max_consecutive_failures=3) as src:
            self.assertEqual(len(list(src)), 1)

    def test_real_video_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "clip.mp4")
            wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
            for i in range(12):
                wr.write(np.full((48, 64, 3), i * 10, np.uint8))
            wr.release()
            with VideoSource(path) as src:
                frames = list(src)
                info = src.info
        self.assertEqual(len(frames), 12)
        self.assertEqual((info.w, info.h), (64, 48))
        self.assertAlmostEqual(info.fps, 30.0, places=3)
        self.assertTrue(np.all(np.diff([f.t_ms for f in frames]) > 0))
        self.assertAlmostEqual(frames[1].t_ms - frames[0].t_ms, 1000 / 30, places=1)

    def test_iter_batches(self):
        self.assertEqual([len(b) for b in iter_batches(range(10), 4)], [4, 4, 2])


if __name__ == "__main__":
    unittest.main()
