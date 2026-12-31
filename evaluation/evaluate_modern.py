"""
Score the sorting of real modern pages.

    python -m evaluation.evaluate_modern --name "what I changed"                # while you work
    python -m evaluation.evaluate_modern --part exam --name "what I changed"    # the final exam

The pages are RVL-CDIP-N: 1,002 pages of 12 types, mostly from the years after 2000,
collected by Larson and others (2022, licence CC BY 3.0). Put the five parquet files of
https://huggingface.co/datasets/jordyvl/RVL-CDIP-N/tree/main/data
into DATASETS/.modern/public. They have no reports, slides or advertisements.

public_splits.csv says what each page is for:
    learn  the text model may learn from it
    check  compare ideas while you work
    exam   only to report the score of a finished model
Pages that look or read alike are always in the same part.
"""

import argparse
import csv
import hashlib
import io
import random
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from evaluation.splits import DATASET_DIR

FOLDER = DATASET_DIR / ".modern" / "public"
SPLITS_FILE = Path(__file__).resolve().parent / "public_splits.csv"
# The fingerprint of public_splits.csv. See splits.py.
LOCKED_SHA256 = "32eeff48fcb87933aab13a5f81e234b5eef472303db5316a876c70db7bf22de9"
# The names of our types, in the order of the numbers in the parquet files
TYPES = ["budget", "Email", "Form", "Note", "invoice", "Letter", "Memo", "News", "questionnaire", "Resume",
         "Scientific", "specification"]
EXTENSIONS = {"JPEG": "jpg", "PNG": "png", "TIFF": "tif"}


def unpack():
    """Save each page as a picture in FOLDER/pages/<type>, once."""
    if (FOLDER / "pages").exists():
        return
    packed = sorted(FOLDER.glob("*.parquet"))
    if len(packed) != 5:
        raise SystemExit(__doc__)
    import pyarrow.parquet as parquet
    from PIL import Image

    unfinished, number = FOLDER / "pages.unfinished", 0
    for path in packed:
        for row in parquet.read_table(path).to_pylist():
            folder = unfinished / TYPES[row["label"]]
            folder.mkdir(parents=True, exist_ok=True)
            data = row["image"]["bytes"]
            (folder / f"{number:04}.{EXTENSIONS[Image.open(io.BytesIO(data)).format]}").write_bytes(data)
            number += 1
    unfinished.rename(FOLDER / "pages")


def all_pages() -> dict:
    """{"0001": path, ...} for every page."""
    unpack()
    return {path.stem: path for path in sorted((FOLDER / "pages").glob("*/*.*")) if path.stem.isdigit()}


def pages_for(part: str) -> list:
    """The pages of one part: "learn", "check" or "exam"."""
    data = SPLITS_FILE.read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCKED_SHA256:
        raise RuntimeError("evaluation/public_splits.csv has changed. Restore it with git, or scores can't be compared.")
    pages = all_pages()
    return [pages[row["page"]] for row in csv.DictReader(data.decode("utf-8").splitlines()) if row["part"] == part]


# ---------------------------------------------------------------------------
# Choosing the parts. This was done once.
# ---------------------------------------------------------------------------

def _alike(paths: list, texts: list) -> list:
    """A group number for each page. Pages that look or read alike get the same one."""
    from PIL import Image

    looks = []
    for path in paths:
        small = np.asarray(Image.open(path).convert("L").resize((48, 64), Image.BOX), float)
        small = small - small.mean()
        looks.append((small / (np.linalg.norm(small) + 1e-6)).ravel())
    same = np.array(looks) @ np.array(looks).T > 0.9
    phrases = []
    for text in texts:
        words = re.findall(r"[a-z]{2,}", text.lower())
        phrases.append({tuple(words[i:i + 4]) for i in range(len(words) - 3)})
    group = list(range(len(paths)))

    def head(i):
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(paths)):
        for j in range(i):
            shared = len(phrases[i] & phrases[j])
            if same[i, j] or shared > 0.25 * max(1, min(len(phrases[i]), len(phrases[j]))) and shared >= 8:
                group[head(i)] = head(j)
    return [head(i) for i in range(len(paths))]


def make_splits(out: Path = SPLITS_FILE):
    """Give half of the pages of each type to the exam, a quarter to learning and a quarter to checking."""
    from evaluation.evaluate import read_files

    if out.exists():
        raise SystemExit(f"{out} is there already, and it stays as it is.")
    pages = all_pages()
    groups = defaultdict(list)
    for (page, path), group in zip(pages.items(), _alike(list(pages.values()), read_files(list(pages.values())))):
        groups[group].append((page, path.parent.name))
    order = list(groups.values())
    random.Random(2026).shuffle(order)
    order.sort(key=len, reverse=True)  # large groups first, while there is room for them
    total = defaultdict(int)
    for page, path in pages.items():
        total[path.parent.name] += 1
    share, given, part_of = {"exam": 0.5, "learn": 0.25, "check": 0.25}, defaultdict(int), {}
    for members in order:
        name = members[0][1]
        part = max(share, key=lambda part: share[part] - given[part, name] / total[name])
        for page, kind in members:
            part_of[page] = part
            given[part, kind] += 1
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["page", "type", "part"])
        writer.writerows([page, path.parent.name, part_of[page]] for page, path in sorted(pages.items()))
    print(f"{len(pages)} pages in {len(groups)} groups")
    for name in sorted(total):
        print(f"{name:<15}", {part: given[part, name] for part in share})
    print("Fingerprint:", hashlib.sha256(out.read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=["check", "exam"], default="check")
    parser.add_argument("--name", required=True, help="a short note about this model")
    parser.add_argument("--model", help="score only the model in this folder (default: what the app uses)")
    args = parser.parse_args()

    from tqdm import tqdm

    from evaluation.evaluate import read_files, report_and_save
    from pipeline.classifier import DocumentClassifier
    from pipeline.parser import first_page_picture

    classifier = DocumentClassifier(args.model)
    classifier.learned = None  # what a user taught it must not change the scores
    if not classifier.is_loaded:
        raise SystemExit("No trained model found. Run: python train/train_classifier.py")
    paths = pages_for(args.part)
    rows = []
    for path, text in zip(tqdm(paths, desc="Classifying"), read_files(paths)):
        page = first_page_picture(path.read_bytes(), path.name)
        rows.append((path.parent.name, *classifier.predict(text, page)))
    report_and_save(f"modern-{args.part}", args.name, classifier, rows)


if __name__ == "__main__":
    main()
