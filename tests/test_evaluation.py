"""
Tests that keep the locked test set fair.

Run from the project folder:
    python -m unittest tests.test_evaluation -v
"""

import hashlib
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import splits
from evaluation.evaluate import score


class LockedSetTests(unittest.TestCase):
    def test_file_is_unchanged(self):
        self.assertGreater(len(splits.read_splits()), 0)

    def test_a_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "splits.csv"
            changed.write_bytes(splits.SPLITS_FILE.read_bytes().replace(b"test,", b"val,", 1))
            with mock.patch.object(splits, "SPLITS_FILE", changed):
                with self.assertRaisesRegex(RuntimeError, "has changed"):
                    splits.read_splits()

    def test_every_type_is_covered(self):
        counts = Counter((r["category"], r["split"]) for r in splits.read_splits())
        categories = {category for category, _ in counts}
        self.assertEqual(len(categories), 15)
        for category in categories - {"Report"}:
            self.assertEqual(counts[category, "test"], 100)
            self.assertEqual(counts[category, "val"], 100)
        self.assertEqual((counts["Report", "test"], counts["Report", "val"]), (45, 20))

    def test_no_image_is_in_two_groups(self):
        rows = splits.read_splits()
        names = Counter((r["category"], r["file"]) for r in rows)
        self.assertEqual(max(names.values()), 1)

        groups = defaultdict(set)
        for r in rows:
            groups[r["md5"]].add(r["split"])
        for md5, where in groups.items():
            self.assertEqual(len(where), 1, md5)

    @unittest.skipUnless(splits.DATASET_DIR.exists(), "DATASETS is not on this computer")
    def test_images_on_disk_are_the_right_ones(self):
        for r in splits.read_splits():
            data = (splits.DATASET_DIR / r["category"] / r["file"]).read_bytes()
            self.assertEqual(hashlib.md5(data).hexdigest(), r["md5"], r["file"])


class TrainingTests(unittest.TestCase):
    def test_training_never_sees_locked_images(self):
        from train import train_classifier

        rows = [r for r in splits.read_splits() if r["category"] == "Report"]
        with tempfile.TemporaryDirectory() as folder:
            reports = Path(folder) / "Report"
            reports.mkdir()
            for r in rows:
                (reports / r["file"]).touch()
            (reports / "new_document.png").touch()

            def names(split):
                with mock.patch.object(
                    train_classifier, "read_files",
                    side_effect=lambda files: [f"text of {f.name}" for f in files],
                ):
                    texts, _, _ = train_classifier.load_dataset(folder, 1000, split=split)
                return {t.replace("text of ", "") for t in texts}

            self.assertEqual(names("train"), {"new_document.png"})
            self.assertEqual(names("val"), {r["file"] for r in rows if r["split"] == "val"})

    def test_an_existing_model_is_never_overwritten(self):
        from train import train_classifier

        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "model.safetensors").touch()
            with self.assertRaisesRegex(SystemExit, "will not be overwritten"):
                train_classifier.train_model(Path(folder))

    def test_every_text_is_used_once_per_epoch(self):
        from train.train_classifier import SimilarLengthSampler

        order = list(SimilarLengthSampler(["x" * (i % 97) for i in range(1003)], batch_size=8))
        self.assertEqual(sorted(order), list(range(1003)))


class ScoreTests(unittest.TestCase):
    def test_each_type_counts_the_same(self):
        # 9 of 10 letters right, 0 of 1 memos right
        rows = [("Letter", "Letter", 0.95)] * 9 + [("Letter", "Memo", 0.5), ("Memo", "Letter", 0.99)]
        result = score(rows, threshold=0.9)
        self.assertAlmostEqual(result["accuracy"], 0.45)
        self.assertAlmostEqual(result["asks_user"], 1 / 11)
        self.assertAlmostEqual(result["accuracy_when_sure"], 0.9)


if __name__ == "__main__":
    unittest.main()
