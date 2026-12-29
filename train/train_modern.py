"""
Teach the text model modern documents: slides, data sheets, class notes, long reports.

    python train/make_modern.py                      # write the practice documents first
    python train/train_modern.py --out models/modern

It goes on from a model that already knows the old scans, and shows it modern documents
and old scans together, so that it learns the new without forgetting the old. If the real
modern pages are there (see evaluation/evaluate_modern.py), it learns from those marked
"learn", and is checked with those marked "check". The exam pages are never touched.
Every round the practice documents are varied: with a title page, from a later page on,
or with the mistakes of a badly read photo.
"""

import argparse
import csv
import logging
import os
import random
import sys
import time
from pathlib import Path

# Must be set before torch. See train_classifier.py.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")

import torch
import yaml
from sklearn.metrics import balanced_accuracy_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation import evaluate_modern
from evaluation.evaluate import read_files
from train.make_modern import like_a_scan, read_practice, vary
from train.train_classifier import SimilarLengthSampler, augment_text, load_dataset, make_collate, pick_device

logger = logging.getLogger("train_modern")


def predict(model, tokenizer, texts: list, device, max_length: int = 512) -> list:
    """The number of the most likely type for each text."""
    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    collate, found = make_collate(tokenizer, max_length), [0] * len(texts)
    with torch.no_grad():
        for start in range(0, len(order), 16):
            batch = order[start:start + 16]
            ids, mask, _ = collate([(texts[i], 0) for i in batch])
            answers = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits.argmax(-1).tolist()
            for i, answer in zip(batch, answers):
                found[i] = answer
    return found


def real_pages(part: str) -> list:
    """[(type, text), ...] of the real modern pages, or [] if they aren't on this computer."""
    if not evaluate_modern.FOLDER.exists():
        logger.warning("The real modern pages are missing, so only the practice documents are used.")
        return []
    paths = evaluate_modern.pages_for(part)
    return [(path.parent.name, text) for path, text in zip(paths, read_files(paths)) if len(text.strip()) > 10]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", default="models/classifier_3", help="the model to go on from")
    parser.add_argument("--out", required=True, help="the folder for the new model")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--old-each", type=int, default=200, help="old scans of each type in every round")
    parser.add_argument("--repeat", type=int, default=4, help="how often each practice document is shown in a round")
    parser.add_argument("--rate", type=float, default=1.5e-5)
    args = parser.parse_args()

    out = PROJECT_ROOT / args.out
    if (out / "model.safetensors").exists():
        raise SystemExit(f"There is already a model in {out}. Choose another folder.")
    if torch.backends.mps.is_available():
        # Never take more than about half of the Mac's memory, so it stays usable meanwhile
        torch.mps.set_per_process_memory_fraction(0.55)

    # The old scans stay the same for all rounds of one run, but others are drawn each round
    old_texts, old_labels, label_map = load_dataset(str(PROJECT_ROOT / "DATASETS"), 1000)
    by_type = {}
    for text, label in zip(old_texts, old_labels):
        by_type.setdefault(label, []).append(text)
    old_val, old_val_labels, _ = load_dataset(str(PROJECT_ROOT / "DATASETS"), split="val")
    practice = [(name, text) for name, text in read_practice("train")]
    checks = read_practice("val")
    real, real_checks = real_pages("learn"), real_pages("check")
    if not practice:
        raise SystemExit("No practice documents found. Run: python train/make_modern.py")
    dice = random.Random(7)
    # Half of the checks have front pages or mistakes too, always the same ones
    check_texts = [text if i % 2 else vary(name, text, dice) for i, (name, text) in enumerate(checks)]
    check_labels = [label_map[name] for name, _ in checks]
    real_labels = [label_map[name] for name, _ in real_checks]
    logger.info(f"To learn from: {len(practice)} practice documents, {len(real)} real modern pages and {len(old_texts)} "
                f"old scans. To check with: {len(checks)}, {len(real_checks)} and {len(old_val)}")

    torch.manual_seed(7)
    random.seed(7)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(PROJECT_ROOT / args.start)
    model = AutoModelForSequenceClassification.from_pretrained(PROJECT_ROOT / args.start).to(device)
    # The model knows its words already. Keeping them as they are saves 0.6 GB of memory.
    model.get_input_embeddings().weight.requires_grad_(False)
    # Work some things out twice instead of keeping them: 4 GB instead of over 6
    model.gradient_checkpointing_enable()
    with open(PROJECT_ROOT / args.start / "label_map.yaml", encoding="utf-8") as f:
        if yaml.safe_load(f) != label_map:
            raise SystemExit("The model to start from knows other document types.")
    collate = make_collate(tokenizer, 512)

    exams = {"practice": (check_texts, check_labels), "real": ([text for _, text in real_checks], real_labels),
             "old_scans": (old_val, old_val_labels)}
    exams = {name: exam for name, exam in exams.items() if exam[0]}

    def check(when: str) -> list:
        scores = [balanced_accuracy_score(right, predict(model, tokenizer, texts, device)) for texts, right in exams.values()]
        if device.type == "mps":
            torch.mps.empty_cache()
        logger.info(f"{when}: " + ", ".join(f"{name} {score:.1%}" for name, score in zip(exams, scores)))
        return scores

    history = [[0, "", *(f"{score:.4f}" for score in check("Before"))]]
    best = 0.0

    batch = 8
    each_round = sum(min(args.old_each, len(texts)) for texts in by_type.values()) + args.repeat * (len(practice) + len(real))
    steps = args.rounds * (each_round // batch + 1)
    optimizer = torch.optim.AdamW([value for value in model.parameters() if value.requires_grad], lr=args.rate, weight_decay=0.01)
    plan = get_linear_schedule_with_warmup(optimizer, steps // 20, steps)
    count, began = 0, time.time()
    for number in range(1, args.rounds + 1):
        rows = [(augment_text(text), label) for label, texts in by_type.items()
                for text in random.sample(texts, min(args.old_each, len(texts)))]
        rows += [(vary(name, text, random), label_map[name]) for name, text in practice for _ in range(args.repeat)]
        rows += [(like_a_scan(text, random) if random.random() < 0.3 else augment_text(text), label_map[name])
                 for name, text in real for _ in range(args.repeat)]
        order = list(SimilarLengthSampler([text for text, _ in rows], batch))
        model.train()
        total = torch.zeros((), device=device)
        for start in range(0, len(order), batch):
            ids, mask, labels = collate([rows[i] for i in order[start:start + batch]])
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type != "cpu"):
                answers = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
            loss = torch.nn.functional.cross_entropy(answers.float(), labels.to(device), label_smoothing=0.05)
            loss.backward()
            total += loss.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            plan.step()
            optimizer.zero_grad()
            count += 1
            if count % 100 == 0:
                left = (time.time() - began) / count * (steps - count) / 60
                logger.info(f"Round {number}, step {count} of {steps}, loss {total.item() / (start // batch + 1):.3f}, {left:.0f} minutes left")
        scores = check(f"Round {number}")
        history.append([number, f"{total.item() / (len(order) // batch + 1):.4f}", *(f"{score:.4f}" for score in scores)])
        if sum(scores) > best:
            best = sum(scores)
            out.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(out)
            tokenizer.save_pretrained(out)
            with open(out / "label_map.yaml", "w", encoding="utf-8") as f:
                yaml.dump(label_map, f)
            logger.info(f"Saved in {out}")
        with open(out / "history.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["round", "loss", *exams], *history])


if __name__ == "__main__":
    main()
