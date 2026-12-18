import unittest

import numpy as np

from src.analysis.club_eval import evaluate, false_positive_rate, match_gt, parse_yolo_pose_label


def _gt(xy, vis=(2, 2, 2)):
    return {"xy": np.asarray(xy, float), "vis": np.asarray(vis)}


GT = _gt([[100, 0], [100, 100], [110, 100]])   # shaft length 100 px


class TestParse(unittest.TestCase):
    def test_normalized_to_pixels(self):
        objs = parse_yolo_pose_label("0 0.5 0.5 0.1 0.1 0.25 0.5 1 0.5 0.5 2 0.75 1.0 2\n", 200, 100)
        self.assertEqual(len(objs), 1)
        np.testing.assert_allclose(objs[0]["xy"], [[50, 50], [100, 50], [150, 100]])
        np.testing.assert_array_equal(objs[0]["vis"], [1, 2, 2])

    def test_two_objects(self):
        line = "0 0.5 0.5 0.1 0.1 0 0 2 0 0 2 0 0 2"
        self.assertEqual(len(parse_yolo_pose_label(line + "\n" + line + "\n", 10, 10)), 2)


class TestEvaluate(unittest.TestCase):
    def test_pck_px_and_shaft(self):
        pred = GT["xy"] + [[3, 0], [0, 8], [30, 0]]   # errors 3, 8, 30 px
        r = evaluate([{"gts": [GT], "pred_xy": pred}], px_thresholds=(5, 10), rel_thresholds=(0.05, 0.1))
        self.assertEqual(r["detection_rate"], 1.0)
        self.assertEqual(r["keypoints"]["grip"]["pck_px"], {"5": 1.0, "10": 1.0})
        self.assertEqual(r["keypoints"]["heel"]["pck_px"], {"5": 0.0, "10": 1.0})
        self.assertEqual(r["keypoints"]["toe"]["pck_px"], {"5": 0.0, "10": 0.0})
        self.assertEqual(r["keypoints"]["heel"]["pck_shaft"], {"0.05": 0.0, "0.1": 1.0})
        self.assertAlmostEqual(r["all"]["pck_px"]["10"], 2 / 3)
        self.assertEqual(r["median_shaft_px"], 100.0)

    def test_missed_detection_counts_as_failure(self):
        r = evaluate([{"gts": [GT], "pred_xy": GT["xy"]}, {"gts": [GT], "pred_xy": None}], px_thresholds=(5,))
        self.assertEqual(r["detection_rate"], 0.5)
        self.assertEqual(r["all"]["pck_px"]["5"], 0.5)
        self.assertEqual(r["keypoints"]["grip"]["median_err_px"], 0.0)

    def test_unlabelled_keypoint_skipped(self):
        gt = _gt(GT["xy"], vis=(0, 2, 2))
        r = evaluate([{"gts": [gt], "pred_xy": GT["xy"] + 100}])
        self.assertEqual(r["keypoints"]["grip"]["n"], 0)
        self.assertEqual(r["keypoints"]["heel"]["n"], 1)

    def test_match_closest_gt(self):
        far = _gt(GT["xy"] + 500)
        self.assertIs(match_gt([far, GT], GT["xy"] + 1), GT)
        self.assertIs(match_gt([far, GT], None), far)

    def test_fp_rate(self):
        self.assertEqual(false_positive_rate(2000, 3)["fp_per_1000"], 1.5)


if __name__ == "__main__":
    unittest.main()
