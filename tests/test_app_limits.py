import os
import tempfile
import unittest

import cv2
import numpy as np

from src.app.limits import InputError, Limits, check_video, expired, stale_count_keys, take_quota


def _video(path, frames, size=(64, 48), fps=30.0):
    wr = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        wr.write(np.full((size[1], size[0], 3), i % 255, np.uint8))
    wr.release()


class TestQuota(unittest.TestCase):
    def test_per_ip_and_global_caps(self):
        lim, counts = Limits(per_ip_daily=2, global_daily=3), {}
        self.assertIsNone(take_quota(counts, "a", "d1", lim))
        self.assertIsNone(take_quota(counts, "a", "d1", lim))
        self.assertIn("Daily limit of 2", take_quota(counts, "a", "d1", lim))      # this IP is done
        self.assertIsNone(take_quota(counts, "b", "d1", lim))
        self.assertIn("demo has reached", take_quota(counts, "c", "d1", lim))      # everyone is done
        self.assertEqual(counts["global:d1"], 3)                                   # refusals aren't counted
        self.assertIsNone(take_quota(counts, "a", "d2", lim))                      # a new day
        self.assertEqual(stale_count_keys(counts, "d2"), ["global:d1", "ip:a:d1", "ip:b:d1"])

    def test_expired(self):
        lim = Limits(retention_hours=24)
        self.assertFalse(expired(1000.0, 1000.0 + 23 * 3600, lim))
        self.assertTrue(expired(1000.0, 1000.0 + 25 * 3600, lim))
        self.assertTrue(expired(None, 0.0, lim))


class TestCheckVideo(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.tmp.cleanup()

    def path(self, name):
        return os.path.join(self.tmp.name, name)

    def test_accepts_a_short_clip(self):
        _video(self.path("ok.mp4"), 60)
        seconds, frames = check_video(self.path("ok.mp4"), Limits())
        self.assertEqual(frames, 60)
        self.assertAlmostEqual(seconds, 2.0, places=1)

    def test_rejects_long_clips_and_huge_frames(self):
        _video(self.path("long.mp4"), 90)
        with self.assertRaisesRegex(InputError, "trim the video to 2 seconds"):
            check_video(self.path("long.mp4"), Limits(max_seconds=2.0))
        with self.assertRaisesRegex(InputError, "trim"):
            check_video(self.path("long.mp4"), Limits(max_frames=50))
        _video(self.path("wide.mp4"), 5, size=(320, 48))
        with self.assertRaisesRegex(InputError, "resolution"):
            check_video(self.path("wide.mp4"), Limits(max_side_px=200))

    def test_rejects_files_that_are_not_video(self):
        with open(self.path("notes.mp4"), "wb") as f:
            f.write(b"not a video at all" * 100)
        with self.assertRaisesRegex(InputError, "couldn't be read"):
            check_video(self.path("notes.mp4"), Limits())


if __name__ == "__main__":
    unittest.main()
