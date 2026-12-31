"""
Score the document classifier.

    python -m evaluation.evaluate --name "what I changed"      # while you work
    python -m evaluation.evaluate --split test --name "..."    # the final exam

It reads each image and classifies it with the same code as the app, so the
score is what users get. Every run adds one line to evaluation/results.csv.

About one in ten labels of the old scans is wrong (see evaluation/labels.py). So the
score is given twice: with the old labels, to compare with earlier scores, and with the
right labels, without the pages that have no single clear type.

The first run reads all the images with OCR, which takes several minutes. The
text is saved in evaluation/.cache, so later runs are much faster.
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from evaluation.labels import right_type
from evaluation.splits import DATASET_DIR, files_for, read_splits

HERE = Path(__file__).resolve().parent
CACHE_DIR = HERE / ".cache"
# Raise this number when the app starts to read images differently, so that text
# saved by the old version is not used. Version 2 turns sideways pages upright,
# version 3 enlarges small pages.
CACHE_VERSION = 3
RESULTS_FILE = HERE / "results.csv"


# ---------------------------------------------------------------------------
# Reading the images
# ---------------------------------------------------------------------------

def _md5(path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def _ocr(item):
    os.environ["OMP_THREAD_LIMIT"] = "1"  # one core per image, many images at once
    from pipeline.parser import parse_document

    md5, path = item
    return md5, parse_document(path)[0]


def read_files(files: list, older_is_fine: bool = False) -> list:
    """Return the text of each file, exactly as the app would read it.

    Text is saved in evaluation/.cache, so each image is only read once. With
    `older_is_fine`, text saved by an older version of the app is used too. That is
    good enough for training, where reading all images again would take hours.
    """
    key = {f: _md5(f) for f in files}

    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / f"ocr-{CACHE_VERSION}.jsonl"
    texts = {}
    versions = range(1 if older_is_fine else CACHE_VERSION, CACHE_VERSION + 1)
    for saved in (CACHE_DIR / f"ocr-{version}.jsonl" for version in versions):
        if saved.exists():
            with open(saved, encoding="utf-8") as f:
                texts.update(json.loads(line) for line in f)

    todo = list({key[f]: str(f) for f in files if key[f] not in texts}.items())
    if todo:
        workers = max(1, (os.cpu_count() or 2) - 2)
        with Pool(workers) as pool, open(cache_file, "a", encoding="utf-8") as out:
            results = pool.imap_unordered(_ocr, todo)
            for md5, text in tqdm(results, total=len(todo), desc="Reading images"):
                texts[md5] = text
                out.write(json.dumps([md5, text]) + "\n")

    return [texts[key[f]] for f in files]


def read_texts(split: str) -> list:
    """Return [(category, file name, text), ...] for "val" or "test"."""
    files = [f for category in categories() for f in files_for(split, category)]
    return [(f.parent.name, f.name, text) for f, text in zip(files, read_files(files))]


def categories() -> list:
    return sorted({row["category"] for row in read_splits()})


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def score(rows: list, threshold: float) -> dict:
    """Summarise [(true type, predicted type, confidence), ...].

    Accuracy is the average over document types, so a type with fewer images
    counts as much as the others.
    """
    by_type = defaultdict(list)
    for true, predicted, _ in rows:
        by_type[true].append(true == predicted)

    per_type = {name: sum(hits) / len(hits) for name, hits in by_type.items()}
    accuracy = sum(per_type.values()) / len(per_type)
    # 95% margin of error for an average of per-type scores
    variance = sum(p * (1 - p) / len(by_type[name]) for name, p in per_type.items())
    margin = 1.96 * math.sqrt(variance) / len(per_type)

    sure = [true == predicted for true, predicted, confidence in rows if confidence >= threshold]
    return {
        "images": len(rows),
        "accuracy": accuracy,
        "margin": margin,
        "per_type": per_type,
        "asks_user": 1 - len(sure) / len(rows),
        "accuracy_when_sure": sum(sure) / len(sure) if sure else 0.0,
    }


def print_report(result: dict, rows: list):
    mistakes = defaultdict(Counter)
    for true, predicted, _ in rows:
        if true != predicted:
            mistakes[true][predicted] += 1

    print(f"\n{'Type':<16}{'Accuracy':>9}   Most often mistaken for")
    for name, accuracy in sorted(result["per_type"].items(), key=lambda x: x[1]):
        common = ", ".join(f"{p} ({n})" for p, n in mistakes[name].most_common(2))
        print(f"{name:<16}{accuracy:>9.1%}   {common}")

    print(f"\nAccuracy: {result['accuracy']:.1%} (give or take {result['margin']:.1%}) "
          f"on {result['images']} images")
    print(f"Asks the user to check: {result['asks_user']:.1%} of documents")
    print(f"Accuracy when it does not ask: {result['accuracy_when_sure']:.1%}")


def save_result(split: str, name: str, model_id: str, result: dict):
    is_new = not RESULTS_FILE.exists()
    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        if is_new:
            writer.writerow(["date", "split", "name", "model", "images", "accuracy", "margin",
                             "asks_user", "accuracy_when_sure"])
        writer.writerow([
            datetime.date.today().isoformat(), split, name, model_id, result["images"],
            *(f"{result[k]:.4f}" for k in ("accuracy", "margin", "asks_user", "accuracy_when_sure")),
        ])


def report_and_save(split: str, name: str, classifier, rows: list):
    """Print the score of [(true type, predicted type, confidence), ...] and add it to results.csv."""
    result = score(rows, classifier.review_threshold)
    print_report(result, rows)
    model_id = "+".join(
        hashlib.sha256((Path(path) / "model.safetensors").read_bytes()).hexdigest()[:8]
        for path in classifier.model_paths
    )
    save_result(split, name, model_id, result)
    print(f"Saved to {RESULTS_FILE.relative_to(HERE.parent)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=["val", "test"], default="val")
    parser.add_argument("--name", required=True, help="a short note about this model")
    parser.add_argument("--model", help="score only the model in this folder (default: what the app uses)")
    args = parser.parse_args()

    from pipeline.classifier import DocumentClassifier
    from pipeline.parser import first_page_picture

    classifier = DocumentClassifier(args.model)
    classifier.learned = None  # what a user taught it must not change the scores
    if not classifier.is_loaded:
        raise SystemExit("No trained model found. Run: python train/train_classifier.py")

    rows, right_rows = [], []
    for category, file, text in tqdm(read_texts(args.split), desc="Classifying"):
        page = first_page_picture((DATASET_DIR / category / file).read_bytes(), file) if classifier.look or classifier.siglip else None
        predicted, confidence = classifier.predict(text, page)
        rows.append((category, predicted, confidence))
        if right_type(DATASET_DIR / category / file):
            right_rows.append((right_type(DATASET_DIR / category / file), predicted, confidence))

    print("\nWith the old labels:")
    report_and_save(args.split, args.name, classifier, rows)
    print("\nWith the right labels:")
    report_and_save(f"{args.split}-right-labels", args.name, classifier, right_rows)


if __name__ == "__main__":
    main()
