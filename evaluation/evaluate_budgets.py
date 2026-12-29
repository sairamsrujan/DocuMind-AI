"""
Score how well the app reads scanned budgets.

    python -m evaluation.evaluate_budgets                  # while you work
    python -m evaluation.evaluate_budgets --split final    # the final exam
    python -m evaluation.evaluate_budgets --tesseract      # what other computers get

budgets.csv holds the correct answers for some of the images, read by eye: the
years the budget covers, the amounts in its final total row from left to right,
and whether they are in thousands or millions. An empty value means the page has
none, so finding one is a mistake. "?" means it can't be judged, and it is left out.
"""

import argparse
import csv
import os
import re
from collections import Counter
from decimal import Decimal
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from evaluation.splits import DATASET_DIR

ANSWERS_FILE = Path(__file__).resolve().parent / "budgets.csv"


def years(period: str) -> set:
    """The years in a period: {1988} for "01/01/88 to 12/31/88"."""
    found = {int(y) for y in re.findall(r"(?:19|20)\d\d", period)}
    found |= {1900 + int(y) for y in re.findall(r"[/.\-]\d{1,2}[/.\-](\d\d)\b", period)}
    found |= {int(a + b) for a, b in re.findall(r"(19|20)\d\d\s*[-/]\s*(\d\d)\b", period)}
    return found


def judge(correct, found) -> str:
    if not found:
        return "missed" if correct else "right to find none"
    if not correct:
        return "made up"
    return "right" if correct == found else "wrong"


def judge_total(correct: list, found: list) -> str:
    """Judge a total row. `found` lists (amount, sure), and only sure amounts can be wrong."""
    sure = [amount for amount, is_sure in found if is_sure]
    extra = Counter(sure) - Counter(correct)
    if not correct or not sure:
        return judge(correct, sure)
    if extra:
        return "has a wrong amount"
    return "right" if sure == correct else "partly read"


def read(row: dict) -> tuple:
    """Read one budget as the app does."""
    os.environ["OMP_THREAD_LIMIT"] = "1"  # one core per image, many images at once
    from pipeline.budget import read_budget

    path = DATASET_DIR / "budget" / row["file"]
    return row, read_budget("", path.read_bytes(), path.name)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tesseract", action="store_true",
                        help="score what computers other than Macs get")
    parser.add_argument("--split", choices=["practice", "final"], default="practice")
    args = parser.parse_args()
    if args.tesseract:
        os.environ["DOCUMIND_NO_MAC_READER"] = "1"

    with open(ANSWERS_FILE, encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == args.split]

    from pipeline import mac_reader

    # The Mac's reader can fail when several programs use it at the same time
    workers = 1 if mac_reader.available() else max(1, (os.cpu_count() or 2) // 2)
    scores = {field: Counter() for field in ("total", "period", "amounts_in")}
    amounts = Counter()
    with Pool(workers) as pool:
        for row, found in tqdm(pool.imap(read, rows), total=len(rows), desc="Reading budgets"):
            results = {}
            if row["period"] != "?":
                results["period"] = judge(set(map(int, row["period"].split())), years(found.get("period", "")))
            if row["amounts_in"] != "?":
                results["amounts_in"] = judge(row["amounts_in"], found.get("amounts_in", ""))
            if row["total"] != "?":
                correct = [Decimal(a) for a in row["total"].split()]
                total = [(Decimal(t["amount"].replace(",", "")), t["sure"]) for t in found.get("total", [])]
                results["total"] = judge_total(correct, total)
                sure = Counter(a for a, is_sure in total if is_sure)
                right = sum((sure & Counter(correct)).values())
                amounts.update({"all": len(correct), "right": right, "wrong": sure.total() - right})
                if found.get("adds_up"):
                    amounts["pages that add up"] += 1
                    amounts["pages that add up and are right"] += [a for a, _ in total] == correct
            for field, result in results.items():
                scores[field][result] += 1
                if result not in ("right", "right to find none"):
                    got = (" ".join(a if s else a + "?" for a, s in ((t["amount"], t["sure"]) for t in found.get("total", [])))
                           if field == "total" else found.get(field, ""))
                    tqdm.write(f"{row['file']:<28} {field:<10} {result:<19} correct: {row[field] or 'none'}   "
                               f"found: {got or 'nothing'}")

    for field, score in scores.items():
        there = sum(n for result, n in score.items() if result not in ("right to find none", "made up"))
        print(f"\n{field}: {score['right']} of {there} right")
        print("  " + ", ".join(f"{n} {result}" for result, n in score.most_common() if result != "right"))
    print(f"\nAmounts in total rows: {amounts['right']} of {amounts['all']} read and marked as sure, "
          f"{amounts['wrong']} marked as sure but wrong")
    print(f"Totals that add up: {amounts['pages that add up and are right']} of "
          f"{amounts['pages that add up']} right")


if __name__ == "__main__":
    main()
