"""
Tests that keep the locked test set fair.

Run from the project folder:
    python -m unittest tests.test_evaluation -v
"""

import csv
import hashlib
import json
import random
import re
import shutil
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path
from unittest import mock

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import evaluate_own, labels, splits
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


class RightLabelsTests(unittest.TestCase):
    """The corrected types of the old scans, in label_fixes.csv."""

    def test_only_known_types_and_each_page_once(self):
        fixes = labels._fixes()
        with open(labels.FIXES_FILE, encoding="utf-8") as f:
            self.assertEqual(len(fixes), sum(1 for _ in f) - 1)
        types = {r["category"] for r in splits.read_splits()}
        for (folder, _), right in fixes.items():
            self.assertIn(folder, types)
            self.assertIn(right, types | {""})
            self.assertNotEqual(folder, right)

    def test_a_changed_list_is_refused(self):
        labels._fixes.cache_clear()
        self.addCleanup(labels._fixes.cache_clear)
        with tempfile.TemporaryDirectory() as folder:
            changed = Path(folder) / "label_fixes.csv"
            changed.write_bytes(labels.FIXES_FILE.read_bytes() + b"Email,x.tif,Memo\n")
            with mock.patch.object(labels, "FIXES_FILE", changed), self.assertRaisesRegex(RuntimeError, "has changed"):
                labels.right_type("Email/x.tif")

    def test_right_type_of_a_page(self):
        with mock.patch.object(labels, "_fixes", lambda: {("budget", "a.tif"): "invoice", ("budget", "b.tif"): ""}):
            self.assertEqual(labels.right_type("DATASETS/budget/a.tif"), "invoice")
            self.assertIsNone(labels.right_type("DATASETS/budget/b.tif"))
            self.assertEqual(labels.right_type("DATASETS/budget/c.tif"), "budget")

    def test_what_the_authors_wrote_becomes_a_type(self):
        def record(**changes):
            return {"label": "budget", "label_correct": True, "label_fixed": "budget", "mixed": False, **changes}

        self.assertEqual(labels.judge([record()], "budget"), "budget")
        self.assertEqual(labels.judge([record(label_correct=False, label_fixed="invoice")], "budget"), "invoice")
        self.assertEqual(labels.judge([record(label_correct=False, label_fixed=None)], "budget"), "")
        self.assertEqual(labels.judge([record(label_correct=False, label_fixed="file_folder")], "budget"), "")
        self.assertEqual(labels.judge([record(label_correct=None)], "budget"), "")
        self.assertEqual(labels.judge([record(mixed=True)], "budget"), "")
        self.assertEqual(labels.judge([record(), record()], "budget"), "")  # the same file name twice
        self.assertEqual(labels.judge([record(label="memo"), record()], "budget"), "budget")

    def test_training_uses_the_right_types(self):
        from train import train_classifier

        with tempfile.TemporaryDirectory() as folder:
            for name in ("budget/a.png", "budget/b.png", "budget/c.png", "invoice/d.png"):
                (Path(folder) / name).parent.mkdir(exist_ok=True)
                (Path(folder) / name).touch()
            with mock.patch.object(labels, "_fixes", lambda: {("budget", "a.png"): "invoice", ("budget", "b.png"): ""}), \
                    mock.patch.object(train_classifier, "read_files",
                                      side_effect=lambda files, older_is_fine: [f"the text of {f.name}" for f in files]):
                texts, numbers, types = train_classifier.load_dataset(folder, 1000)
        found = {text[-5:]: number for text, number in zip(texts, numbers)}
        self.assertEqual(found, {"a.png": types["invoice"], "c.png": types["budget"], "d.png": types["invoice"]})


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
                    side_effect=lambda files, older_is_fine: [f"text of {f.name}" for f in files],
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


class RealPagesTests(unittest.TestCase):
    """The parts of the real modern pages, in public_splits.csv."""

    def setUp(self):
        from evaluation import evaluate_modern

        self.modern = evaluate_modern
        data = evaluate_modern.SPLITS_FILE.read_text(encoding="utf-8").splitlines()
        self.rows = list(csv.DictReader(data))
        pages = {row["page"]: Path(row["type"]) / f"{row['page']}.jpg" for row in self.rows}
        patch = mock.patch.object(evaluate_modern, "all_pages", return_value=pages)
        patch.start()
        self.addCleanup(patch.stop)

    def test_every_page_has_one_part(self):
        parts = [self.modern.pages_for(part) for part in ("learn", "check", "exam")]
        self.assertEqual([len(part) for part in parts], [252, 249, 501])
        self.assertEqual(len(set().union(*parts)), 1002)

    def test_a_changed_file_is_refused(self):
        with mock.patch.object(self.modern, "LOCKED_SHA256", "another"), self.assertRaisesRegex(RuntimeError, "has changed"):
            self.modern.pages_for("exam")

    def test_training_never_sees_the_exam(self):
        from train import train_modern

        seen = []
        with mock.patch.object(train_modern, "read_files", side_effect=lambda paths: seen.extend(paths) or ["a long text"] * len(paths)), \
                mock.patch.object(self.modern, "FOLDER", PROJECT_ROOT):
            for part in re.findall(r'real_pages\("(\w+)"\)', Path(train_modern.__file__).read_text(encoding="utf-8")):
                train_modern.real_pages(part)
        self.assertEqual(len(seen), 252 + 249)
        self.assertFalse(set(seen) & set(self.modern.pages_for("exam")))

    def test_siglip_never_sees_locked_pages(self):
        from train import train_siglip

        asked = []

        def files_for(split, name):
            asked.append(split)
            return [Path(name) / f"{split}{i}.tif" for i in range(3)]

        with mock.patch.object(train_siglip, "files_for", files_for):
            pages = train_siglip.choose_pages(2)
        self.assertEqual(set(asked), {"train", "val"})  # never "test"
        self.assertEqual([len(pages[part]) for part in ("train", "val", "learn", "check")], [15 * 2, 15 * 3, 252, 249])
        seen = {Path(file) for found in pages.values() for file, _ in found}
        self.assertFalse(seen & set(self.modern.pages_for("exam")))

    def test_the_layer_on_top_of_siglip_learns(self):
        import numpy as np
        import torch
        from train import train_siglip

        types = np.arange(300) % 3
        seen = np.random.default_rng(1).normal(5, 2, (300, 8)).astype(np.float32)
        seen[np.arange(300), types] += 6  # each type has a sign of its own
        model = mock.Mock(head=torch.nn.Linear(8, 3))
        train_siglip.teach(model, seen, types, np.ones(300))
        with torch.no_grad():
            guesses = model.head(torch.from_numpy(seen)).argmax(1).numpy()
        self.assertGreater((guesses == types).mean(), 0.9)

    def test_pages_that_look_or_read_alike_stay_together(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, (left, top) in enumerate(((10, 10), (11, 10), (150, 200))):
                page = Image.new("L", (300, 400), 255)
                page.paste(0, (left, top, left + 100, top + 120))
                paths.append(Path(folder) / f"{i}.png")
                page.save(paths[-1])
            self.assertEqual(len(set(self.modern._alike(paths, ["", "", ""]))), 2)
            text = "the quick brown fox jumps over the lazy dog and then runs away from the angry farmer"
            self.assertEqual(len(set(self.modern._alike(paths[1:], [text, text + " today"]))), 1)


class SavedTextTests(unittest.TestCase):
    def test_old_readings_are_only_used_for_training(self):
        from evaluation import evaluate

        with tempfile.TemporaryDirectory() as folder, mock.patch.object(evaluate, "CACHE_DIR", Path(folder)):
            page = Path(folder) / "page.png"
            page.write_bytes(b"a page")
            key = evaluate._md5(page)
            older, newest = (Path(folder) / f"ocr-{version}.jsonl" for version in (evaluate.CACHE_VERSION - 1, evaluate.CACHE_VERSION))
            older.write_text(json.dumps([key, "old reading"]) + "\n")
            self.assertEqual(evaluate.read_files([page], older_is_fine=True), ["old reading"])
            with mock.patch.object(evaluate, "Pool") as pool:
                pool.return_value.__enter__.return_value.imap_unordered.return_value = [(key, "new reading")]
                self.assertEqual(evaluate.read_files([page]), ["new reading"])
            self.assertEqual(evaluate.read_files([page], older_is_fine=True), ["new reading"])


class PracticeTests(unittest.TestCase):
    """The modern practice documents."""

    def test_every_type_gets_the_same_number(self):
        from train.make_modern import KINDS, plan

        jobs = plan(20)
        self.assertEqual(Counter(job["type"] for job in jobs), {name: 20 for name in KINDS})
        self.assertEqual(jobs, plan(20))  # the same every time, so it can go on after a stop
        kinds = {part: {(job["type"], job["kind"]) for job in jobs if job["part"] == part} for part in ("train", "val")}
        self.assertFalse(kinds["train"] & kinds["val"])
        self.assertFalse([job for job in jobs if "{" in job["prompt"]])

    def test_markdown_is_removed_but_not_the_lines(self):
        from train.make_modern import clean

        self.assertEqual(clean("## Costs\n| Item | Plan |\n|---|---|\n| **Rent** | 100 |\n"), "Costs\nItem   Plan\nRent   100")

    def test_the_varied_documents_keep_some_text(self):
        from train.make_modern import KINDS, vary

        for name in KINDS:
            for seed in range(30):
                self.assertGreater(len(vary(name, "A line of text here\n" * 12, random.Random(seed))), 30)


class ScoreTests(unittest.TestCase):
    def test_each_type_counts_the_same(self):
        # 9 of 10 letters right, 0 of 1 memos right
        rows = [("Letter", "Letter", 0.95)] * 9 + [("Letter", "Memo", 0.5), ("Memo", "Letter", 0.99)]
        result = score(rows, threshold=0.9)
        self.assertAlmostEqual(result["accuracy"], 0.45)
        self.assertAlmostEqual(result["asks_user"], 1 / 11)
        self.assertAlmostEqual(result["accuracy_when_sure"], 0.9)


class AnswerTests(unittest.TestCase):
    def test_other_ways_to_say_an_answer(self):
        from evaluation.evaluate_search import is_answer

        row = {"answer": "Total due: $23,300.00", "short": "$23,300 / 23,300 dollars"}
        for said, right in {
            "The total is **$23,300.00**.": True, "$23,300": True, "23,300 dollars": True,
            "$23,300.50": False, "$123,300": False, "I cannot find it": False,
        }.items():
            with self.subTest(said):
                self.assertEqual(is_answer(said, row), right)
        self.assertFalse(is_answer("In 2018", {"answer": "18 engineers", "short": "18"}))


class OwnDocumentsTests(unittest.TestCase):
    """Scoring your own documents, sorted into folders."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)

    def add(self, name):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")

    def test_the_folder_names_are_the_types(self):
        for name in ("INVOICE/a.pdf", "letter/b.png", "letter/notes.xyz", "loose.pdf", ".hidden/c.pdf"):
            self.add(name)
        found = [(name, path.name) for name, path in evaluate_own.read_types(self.folder, ["invoice", "Letter"])]
        self.assertEqual(sorted(found), [("Letter", "b.png"), ("invoice", "a.pdf")])

    def test_files_that_can_not_be_read_are_named(self):
        for name in ("invoice/a.pdf", "invoice/IMG_1.HEIC", "invoice/.DS_Store", "READ ME FIRST.txt"):
            self.add(name)
        self.assertEqual(evaluate_own.left_out(self.folder), ["invoice/IMG_1.HEIC"])

    def test_a_wrong_folder_name_is_explained(self):
        self.add("bills/a.pdf")
        with self.assertRaisesRegex(SystemExit, "bills"):
            evaluate_own.read_types(self.folder, ["invoice", "Letter"])

    def test_an_empty_folder_is_explained(self):
        with self.assertRaisesRegex(SystemExit, "No documents"):
            evaluate_own.read_types(self.folder, ["invoice"])


if __name__ == "__main__":
    unittest.main()
