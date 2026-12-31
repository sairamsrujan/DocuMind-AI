"""
The right types of the old scans.

About one in ten labels of RVL-CDIP is wrong. Larson and Leach checked all of them by hand
in 2026 ("Data Quality in RVL-CDIP: A Systematic Audit"). label_fixes.csv lists our pages
that are in the wrong folder, with their right type. The type is empty if a page has none
of our types, has several at once, or if the authors could not decide.

The images stay in their folders, and splits.csv stays as it is. So old scores can still be
compared, and new ones are given with both the old and the right labels.

The list was made once, from the three files of
https://huggingface.co/datasets/stefan-hf/rvlcdip-label-fixes (licence CC BY 4.0) in
DATASETS/.labels, with:  python -m evaluation.labels
"""

import csv
import hashlib
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional

from evaluation.splits import DATASET_DIR, IMAGE_EXTENSIONS, read_splits

FIXES_FILE = Path(__file__).resolve().parent / "label_fixes.csv"
# The fingerprint of label_fixes.csv. See splits.py.
LOCKED_SHA256 = "7826d46f007a1b6f0373387e16ebd6c18f64e27fa1e06c8963d07d1c2bf1a978"

# Their names for our types. "file_folder" is not one of ours.
TYPES = {
    "email": "Email", "form": "Form", "letter": "Letter", "memo": "Memo", "news_article": "News",
    "handwritten": "Note", "resume": "Resume", "scientific_report": "Scientific",
    "scientific_publication": "Scientific", "advertisement": "advertisement", "budget": "budget",
    "invoice": "invoice", "presentation": "presentation", "questionnaire": "questionnaire",
    "specification": "specification",
}


@lru_cache(maxsize=1)
def _fixes() -> dict:
    """{(folder, file name): right type, or "" if it has none}"""
    data = FIXES_FILE.read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCKED_SHA256:
        raise RuntimeError("evaluation/label_fixes.csv has changed. Restore it with git, or scores can't be compared.")
    return {(row["folder"], row["file"]): row["type"] for row in csv.DictReader(data.decode("utf-8").splitlines())}


def right_type(path) -> Optional[str]:
    """The right type of a page in DATASETS, or None if it has no single clear type."""
    path = Path(path)
    return _fixes().get((path.parent.name, path.name), path.parent.name) or None


# ---------------------------------------------------------------------------
# Making the list. This was done once.
# ---------------------------------------------------------------------------

def judge(records: list, folder: str) -> str:
    """The right type for a page in a folder, from what the authors wrote about it. "" if there is none."""
    same = [record for record in records if TYPES.get(record["label"]) == folder]
    if len(same) != 1:  # a few file names exist twice
        return ""
    record = same[0]
    if record["label_correct"] is None or record["mixed"]:
        return ""
    return folder if record["label_correct"] else TYPES.get(record["label_fixed"], "")


def make_fixes(source: Path = DATASET_DIR / ".labels", out: Path = FIXES_FILE):
    import pyarrow.parquet as parquet

    if out.exists():
        raise SystemExit(f"{out} is there already, and it stays as it is.")
    records = defaultdict(list)
    for name in ("train", "validation", "test"):
        table = parquet.read_table(source / f"{name}.parquet",
                                   columns=["rvlcdip_path", "label", "label_correct", "label_fixed", "mixed"])
        for record in table.to_pylist():
            records[record["rvlcdip_path"].rsplit("/", 1)[-1]].append(record)

    rows = []
    for folder in sorted({row["category"] for row in read_splits()}):
        for file in sorted((DATASET_DIR / folder).iterdir()):
            # Pages from Tobacco3482 are not in the list, and keep their type
            if file.suffix.lower() in IMAGE_EXTENSIONS and file.name in records:
                right = judge(records[file.name], folder)
                if right != folder:
                    rows.append([folder, file.name, right])
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["folder", "file", "type"])
        writer.writerows(rows)
    print(f"{len(rows)} pages, {sum(bool(row[2]) for row in rows)} of them with another type")
    print("Fingerprint:", hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    make_fixes()
