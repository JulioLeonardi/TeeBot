import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

from make_club_split import parse_assign, plan_split, source_of  # noqa: E402
from mine_negatives import select  # noqa: E402

FMAP = {"frame_0007_jpg.rf.a.jpg": {"video": "Swing3", "frame": 7},
        "frame_0007_jpg.rf.b.jpg": {"video": "Swing3", "frame": 7},
        "frame_0001_jpg.rf.c.jpg": {"video": "Swing1", "frame": 1},
        "frame_0001_jpg.rf.d.jpg": {"video": "Swing1", "frame": 1}}
ASSIGN = parse_assign("train=Swing1;valid=Golf-Swing-Comp-2;test=Swing3")


class TestSplit(unittest.TestCase):
    def test_source_of(self):
        self.assertEqual(source_of("Golf-Swing-Comp-2_0041_jpg.rf.x.jpg", {}), ("Golf-Swing-Comp-2", 41))
        self.assertEqual(source_of("frame_0007_jpg.rf.a.jpg", FMAP), ("Swing3", 7))
        with self.assertRaises(ValueError):
            source_of("other.jpg", {})

    def test_train_keeps_copies_test_dedupes_preferring_unaugmented(self):
        imgs = [("train", "frame_0007_jpg.rf.a.jpg"), ("test", "frame_0007_jpg.rf.b.jpg"),
                ("train", "frame_0001_jpg.rf.c.jpg"), ("train", "frame_0001_jpg.rf.d.jpg")]
        recs = plan_split(imgs, FMAP, ASSIGN)
        test = [r for r in recs if r["split"] == "test"]
        self.assertEqual([r["name"] for r in test], ["frame_0007_jpg.rf.b.jpg"])
        self.assertEqual(sum(r["split"] == "train" for r in recs), 2)

    def test_unassigned_video_is_an_error(self):
        with self.assertRaises(ValueError):
            plan_split([("train", "Golf-Swing-Comp-1_0001_jpg.rf.x.jpg")], {}, ASSIGN)

    def test_video_in_two_splits_is_an_error(self):
        with self.assertRaises(ValueError):
            parse_assign("train=A;test=A")


class TestSelectNegatives(unittest.TestCase):
    def test_highest_conf_first_with_gap(self):
        hits = [(100, 0.9), (110, 0.95), (300, 0.5), (500, 0.2)]
        self.assertEqual(select(hits, n=2, min_gap=60), [(110, 0.95), (300, 0.5)])
        self.assertEqual(select(hits, n=10, min_gap=60), [(110, 0.95), (300, 0.5), (500, 0.2)])


if __name__ == "__main__":
    unittest.main()
