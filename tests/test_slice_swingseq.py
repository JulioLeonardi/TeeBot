import copy
import time
import unittest

from src.dataio.schema import SwingSeq, VideoMeta, slice_swingseq


def _reference_slice(seq, start, end):
    """The previous implementation (deep-copies the whole sequence first)."""
    out = copy.deepcopy(seq)
    sl = slice(start, end + 1)
    out.frame_idx = list(range(end - start + 1))
    if out.t is not None:
        out.t = out.t[sl]
        if out.t and out.t[0] is not None:
            t0 = float(out.t[0])
            out.t = [None if x is None else float(x) - t0 for x in out.t]
    for name in ("club_kpts_px", "pose_lms", "phase"):
        if getattr(out, name) is not None:
            setattr(out, name, getattr(out, name)[sl])
    extra = dict(out.extra or {})
    extra["slice"] = {"start": int(start), "end": int(end)}
    out.extra = extra
    return out


def _seq(n, *, club_conf=False):
    pose = [None if i % 7 == 0 else [[0.5, 0.5 + i * 1e-4, 0.0, 0.9] for _ in range(33)] for i in range(n)]
    club = [None if i % 5 == 0 else [[i, 1.0], [i, 2.0], [i, 3.0]] for i in range(n)]
    extra = {"pose_backend": "yolo", "nested": {"a": [1, 2]}}
    if club_conf:
        extra["club_conf"] = {"box": [None if c is None else 0.5 for c in club], "kpt": [None if c is None else [0.9, 0.8, 0.7] for c in club]}
    return SwingSeq(
        meta=VideoMeta(fps=60.0, w=1280, h=720, src="x.mp4"),
        frame_idx=list(range(n)), t=[i / 60.0 for i in range(n)],
        club_kpts_px=club, pose_lms=pose, phase=["Address"] * n, extra=extra,
    )


class TestSliceSwingSeq(unittest.TestCase):
    def test_matches_previous_implementation(self):
        seq = _seq(50)
        for s, e in ((0, 49), (10, 20), (45, 60)):
            e2 = min(e, 49)
            self.assertEqual(slice_swingseq(seq, s, e).to_dict(), _reference_slice(seq, s, e2).to_dict())

    def test_slice_is_independent_of_source(self):
        seq = _seq(20)
        sub = slice_swingseq(seq, 5, 10)
        sub.pose_lms[1][0][0] = -1.0
        sub.club_kpts_px[1][0][0] = -1.0
        sub.extra["nested"]["a"].append(3)
        sub.meta.fps = 1.0
        self.assertEqual(seq.pose_lms[6][0][0], 0.5)
        self.assertEqual(seq.club_kpts_px[6][0][0], 6)
        self.assertEqual(seq.extra["nested"]["a"], [1, 2])
        self.assertEqual(seq.meta.fps, 60.0)

    def test_club_conf_sliced_with_streams(self):
        seq = _seq(20, club_conf=True)
        sub = slice_swingseq(seq, 4, 11)
        self.assertEqual(len(sub.extra["club_conf"]["box"]), 8)
        self.assertEqual(sub.extra["club_conf"]["box"], seq.extra["club_conf"]["box"][4:12])
        self.assertEqual(len(seq.extra["club_conf"]["box"]), 20)

    def test_cost_does_not_scale_with_session_length(self):
        seq = _seq(20_000)
        t0 = time.perf_counter()
        slice_swingseq(seq, 100, 220)
        dt = time.perf_counter() - t0
        print(f"\n[slice_swingseq] 121 frames from N=20000: {dt:.3f}s")
        self.assertLess(dt, 0.5)


if __name__ == "__main__":
    unittest.main()
