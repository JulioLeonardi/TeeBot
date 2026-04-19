import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np

from src.dataio.schema import SwingSeq, VideoMeta
from src.pipelines.extract import _filter_windows_with_classifier


class _DummyModel:
    def predict_proba(self, x):
        rows = np.asarray(x).shape[0]
        return np.tile(np.array([[0.1, 0.9]], dtype=float), (rows, 1))


def _pose_frame(xy):
    frame = [[0.0, 0.0, 0.0, 1.0] for _ in range(33)]
    frame[11] = [0.4, 0.3, 0.0, 1.0]
    frame[12] = [0.6, 0.3, 0.0, 1.0]
    frame[23] = [0.45, 0.6, 0.0, 1.0]
    frame[24] = [0.55, 0.6, 0.0, 1.0]
    frame[15] = [xy[0], xy[1], 0.0, 1.0]
    frame[16] = [xy[0], xy[1], 0.0, 1.0]
    return frame


class TestExtractClassifierSkip(unittest.TestCase):
    def test_classifier_skips_pose_only_windows_without_club_visibility(self) -> None:
        pose = [_pose_frame((0.5, 0.7)), _pose_frame((0.54, 0.62)), _pose_frame((0.58, 0.5)), _pose_frame((0.52, 0.72))]
        seq = SwingSeq(
            meta=VideoMeta(fps=30.0, w=1000, h=1000, src="pose_only.mp4"),
            frame_idx=[0, 1, 2, 3],
            club_kpts_px=None,
            pose_lms=pose,
            phase=["Address", "Backswing", "Top", "Follow"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            model_path = tmp_path / "model.joblib"
            meta_path = tmp_path / "meta.json"
            joblib.dump(_DummyModel(), model_path)
            meta_path.write_text(json.dumps({"feature_columns": ["duration_s", "pose_visible_frac"]}), encoding="utf-8")

            kept, meta = _filter_windows_with_classifier(
                seq,
                [(0, 3)],
                model_path=model_path,
                meta_path=meta_path,
                threshold=0.95,
            )

        self.assertEqual(kept, [(0, 3)])
        self.assertEqual(len(meta["candidates_scored"]), 1)
        row = meta["candidates_scored"][0]
        self.assertTrue(row["classifier_skipped"])
        self.assertEqual(row["skip_reason"], "insufficient_club_visibility")


if __name__ == "__main__":
    unittest.main()
