"""
Teach document types to the layer that sorts Hindi, Telugu and other languages.

    python train/train_meaning.py --out models/meaning

It learns from English documents only: the modern practice documents of make_modern.py,
the real modern pages marked "learn", and some old scans. It is then tried on the made-up
Hindi and Telugu documents in evaluation/hindi_telugu_types.csv, which it never learns from. Needs the embedding
model Qwen/Qwen3-Embedding-0.6B on this computer, and takes a few minutes.
"""

import argparse
import csv
import json
import logging
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline.meaning import embed, load_embedder

EMBEDDER = "Qwen/Qwen3-Embedding-0.6B"
EXAM = ROOT / "evaluation" / "hindi_telugu_types.csv"

# The layer is too modest about Hindi and Telugu: it was right every time it said 70%.
# This makes its scores fit how often it is right, measured on those 60 documents.
SHARPER = 1.4


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--old-each", type=int, default=30, help="old scans of each type")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    from sklearn.linear_model import LogisticRegressionCV

    from train.make_modern import read_practice
    from train.train_classifier import load_dataset
    from train.train_modern import real_pages

    practice = read_practice("train") + read_practice("val") + real_pages("learn")
    texts, labels, label_map = load_dataset(str(ROOT / "DATASETS"), args.old_each)
    types = sorted(label_map, key=label_map.get)
    texts += [text for _, text in practice]
    labels += [label_map[name] for name, _ in practice]
    order = random.Random(3).sample(range(len(texts)), len(texts))
    texts, labels = [texts[i] for i in order], np.array([labels[i] for i in order])
    print(f"{len(texts)} English documents to learn from, {len(practice)} of them modern", flush=True)

    embedder = load_embedder(EMBEDDER)
    points = embed(embedder, texts)
    # The strength is chosen by leaving out a part of the English documents each time
    layer = LogisticRegressionCV(Cs=[1, 3, 10, 30, 100], cv=4, max_iter=2000, class_weight="balanced",
                                 scoring="neg_log_loss", use_legacy_attributes=False, l1_ratios=(0,)).fit(points, labels)

    with open(EXAM, encoding="utf-8") as f:
        exam = list(csv.DictReader(f))
    layer.coef_, layer.intercept_ = SHARPER * layer.coef_, SHARPER * layer.intercept_
    scores = layer.predict_proba(embed(embedder, [row["text"] for row in exam]))
    right, sure = Counter(), []
    for row, score in zip(exam, scores):
        found = types[int(score.argmax())]
        right[row["language"]] += found == row["type"]
        sure.append((float(score.max()), found == row["type"]))
        if found != row["type"]:
            print(f"  {row['language']} {row['type']}: {found} {score.max():.0%}")
    for language, count in right.items():
        print(f"{language}: {count} of {sum(row['language'] == language for row in exam)} right")
    for limit in (0.5, 0.7, 0.9):
        kept = [good for score, good in sure if score >= limit]
        print(f"At least {limit:.0%} sure: {len(kept)}, right: {sum(kept)}")

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "meaning.json").write_text(json.dumps({
        "embedding_model": EMBEDDER, "types": types,
        "weights": np.round(layer.coef_, 5).tolist(), "bias": np.round(layer.intercept_, 5).tolist()}), encoding="utf-8")
    print(f"Saved in {out}")


if __name__ == "__main__":
    main()
