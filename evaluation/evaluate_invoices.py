"""
Score how well the app reads scanned invoices.

    python -m evaluation.evaluate_invoices                  # while you work
    python -m evaluation.evaluate_invoices --split final    # the final exam
    python -m evaluation.evaluate_invoices --tesseract      # what other computers get
    python -m evaluation.evaluate_invoices --dates          # only the date of each invoice

invoices.csv holds the correct invoice number and total for some of the images,
read by eye. An empty value means the page has none, so finding one is a mistake.
"?" means it can't be judged, and it is left out.
"""

import argparse
import csv
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

from tqdm import tqdm

from evaluation.splits import DATASET_DIR

ANSWERS_FILE = Path(__file__).resolve().parent / "invoices.csv"
DATES_FILE = Path(__file__).resolve().parent / "invoice_dates.csv"
FIELDS = {"invoice_number": "invoice_number", "total": "total_amount"}


def same(field: str, a: str, b: str) -> bool:
    """Compare two answers, ignoring commas, spaces and dashes."""
    if field == "date":  # 09/01/85 can mean two days, and either is accepted
        from pipeline.dates import possible_days

        return tuple(map(int, a.split("-"))) in possible_days(b)
    if field == "total":
        return float(a.replace(",", "")) == float(b.replace(",", ""))
    return re.sub(r"[^A-Z0-9]", "", a.upper()) == re.sub(r"[^A-Z0-9]", "", b.upper())


def judge(field: str, correct: str, found: str) -> str:
    if not found:
        return "missed" if correct else "right to find none"
    if not correct:
        return "made up"
    return "right" if same(field, correct, found) else "wrong"


def read(row: dict) -> tuple:
    """Read one invoice exactly as the app does."""
    os.environ["OMP_THREAD_LIMIT"] = "1"  # one core per image, many images at once
    from pipeline.extractor import EntityExtractor
    from pipeline.parser import parse_document

    path = DATASET_DIR / "invoice" / row["file"]
    text = parse_document(str(path))[0]
    found = EntityExtractor().extract_all(text, "invoice", path.read_bytes(), path.name)
    return row, found["invoice_entities"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--tesseract", action="store_true",
                        help="score what computers other than Macs get")
    parser.add_argument("--split", choices=["practice", "final"], default="practice")
    parser.add_argument("--dates", action="store_true", help="score the dates, from invoice_dates.csv")
    args = parser.parse_args()

    with open(DATES_FILE if args.dates else ANSWERS_FILE, encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == args.split]

    fields = {"date": "invoice_date"} if args.dates else FIELDS
    scores = {field: Counter() for field in fields}
    checks = {True: Counter(), False: Counter()}
    guesses = Counter()  # totals shown with "please check", counted as missed above
    if args.tesseract:
        os.environ["DOCUMIND_NO_MAC_READER"] = "1"

    from pipeline import mac_reader

    # The Mac's reader can fail when several programs use it at the same time
    workers = 1 if mac_reader.available() else max(1, (os.cpu_count() or 2) // 2)
    with Pool(workers) as pool:
        for row, found in tqdm(pool.imap(read, rows), total=len(rows), desc="Reading invoices"):
            for field, key in fields.items():
                if row[field] == "?":
                    continue
                if field == "total" and found.get("total_is_guess"):  # the user is asked to check it
                    guesses[judge(field, row[field], found[key])] += 1
                    found = {name: value for name, value in found.items() if name != key}
                result = judge(field, row[field], found.get(key, ""))
                scores[field][result] += 1
                if field == "total" and "adds_up" in found:
                    checks[found["adds_up"]][result] += 1
                if result not in ("right", "right to find none"):
                    tqdm.write(f"{row['file']:<28} {field:<15} correct: {row[field] or 'none':<12} "
                               f"found: {found.get(key, 'nothing'):<12} {result}")

    for field, score in scores.items():
        there = score["right"] + score["wrong"] + score["missed"]
        print(f"\n{field}: {score['right']} of {there} found correctly, {score['wrong']} wrong, "
              f"{score['missed']} missed")
        print(f"  pages without one: {score['right to find none']} left empty, {score['made up']} made up")
    if args.dates:
        return
    print(f"\nTotals that add up: {checks[True]['right']} of {checks[True].total()} right")
    print(f"Totals with a warning: {checks[False].total() - checks[False]['right']} of "
          f"{checks[False].total()} really wrong")
    if guesses:
        print(f"Missed totals where a guess is shown to check: {guesses['right']} of {guesses.total()} right")


if __name__ == "__main__":
    main()
