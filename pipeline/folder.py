"""
DocuMind AI - Folder Module
Reads every document in a folder and writes one line about each into a CSV file.

Each line is saved at once. If the work is stopped, running it again goes on
with the files that are still missing.
"""

import csv
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from . import budget as budgets, invoice as invoices
from .parser import IMAGE_EXTENSIONS, first_page_picture, parse_document

logger = logging.getLogger(__name__)

EXTENSIONS = (".pdf", ".eml", ".docx", *IMAGE_EXTENSIONS)

COLUMNS = ["file", "type", "confidence", "please_check", "date", "total", "details"]


def find_documents(folder: Path) -> List[Path]:
    """All documents in a folder and the folders inside it. Hidden ones are left out."""
    found = []
    for place, folders, files in os.walk(folder):
        folders[:] = sorted(name for name in folders if not name.startswith("."))
        found += [Path(place) / name for name in sorted(files)
                  if name.lower().endswith(EXTENSIONS) and not name.startswith((".", "~$"))]
    return found


def _safe(value: Any) -> str:
    """Text for a spreadsheet. A document must not be able to start a formula there."""
    text = " ".join(str(value).split())
    return "'" + text if re.match(r"[=+\-@]", text) and not re.fullmatch(r"-?[\d.,]+", text) else text


def _describe(doc_type: str, entities: Dict[str, Any]) -> Dict[str, str]:
    """Pick the total, the other details, and what the user should check."""
    found = dict(entities.get(f"{doc_type.lower()}_entities") or {})
    row, check = {"total": "", "details": ""}, []
    if doc_type.lower() == "invoice":
        row["total"] = found.get("total_amount", "")
        if found.get("adds_up") is False:
            check.append("the total does not add up")
        if found.get("total_is_guess"):
            check.append("the total was hard to read")
        if found.get("matches_words") is False:
            check.append("the amount in words is different")
        facts = [fact for fact in invoices.summary(found) if fact[0] not in ("total_amount", "total_check", "total_in_words")]
    elif doc_type.lower() == "budget":
        total = found.get("total", [])
        row["total"] = " | ".join(part["amount"] for part in total)
        if not all(part["sure"] for part in total):
            check.append("the total was hard to read")
        facts = [fact for fact in budgets.summary(found) if fact[0] in ("Period", "Amounts are in")]
    else:
        facts = [(name, ", ".join(value) if isinstance(value, list) else value)
                 for name, value in found.items() if name != "experience_section"]
    row["details"] = "; ".join(f"{name.replace('_', ' ')}: {value}" for name, value in facts)
    return {**row, "please_check": ", ".join(check)}


def read_one(path: Path, classifier, extractor) -> Dict[str, str]:
    """Read one document and describe it in one line."""
    text, metadata = parse_document(str(path))
    page = first_page_picture(path.read_bytes(), path.name)
    if not text.strip():
        if page is None or not (classifier.look or classifier.siglip):
            return {"please_check": "no text could be read"}
        # Handwriting or a picture: the look of the page still says something
        doc_type, confidence = classifier.predict("", page)
        return {"type": doc_type, "confidence": f"{confidence:.0%}",
                "please_check": "no text could be read, so the type is a guess from the look of the page"}
    doc_type, confidence = classifier.predict(text, page, metadata)
    row = {"type": doc_type, "confidence": f"{confidence:.0%}"}
    if classifier.needs_review(confidence):
        # Details depend on the type, so a wrong guess would give wrong details
        entities = extractor.extract_all(text)
        row["please_check"] = "the type is a guess"
    else:
        entities = extractor.extract_all(text, doc_type, path.read_bytes(), path.name)
        row.update(_describe(doc_type, entities))
    # The date of a bill, or else the first date in the document
    row["date"] = (entities.get("invoice_entities") or {}).get("invoice_date") or next(iter(entities["dates"]), "")
    return row


def read_folder(folder, out, classifier, extractor,
                progress: Optional[Callable[[int, int, str], None]] = None) -> Dict[str, int]:
    """
    Read every document in a folder into a CSV file.

    Args:
        folder: The folder with the documents.
        out: The CSV file. If it is there already, only new files are added.
        classifier, extractor: The same ones the rest of the app uses.
        progress: Called before each file with its number, how many there are, and its name.

    Returns:
        How many files were "read" now, "skipped" because they were in the CSV
        file already, how many "failed", and how many the user should "check".
    """
    folder, out = Path(folder), Path(out)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                raise ValueError(f"{out.name} is not a list made by this app, so it is left as it is. "
                                 "Choose another name.")
            done = {row["file"] for row in reader}

    names = {str(path.relative_to(folder)): path for path in find_documents(folder)}
    todo = {name: path for name, path in names.items() if _safe(name) not in done}
    count = {"read": 0, "skipped": len(names) - len(todo), "failed": 0, "check": 0}
    # Excel needs the mark at the start of the file to show Hindi, Telugu and the rupee sign
    with open(out, "a", encoding="utf-8" if done else "utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, COLUMNS, restval="")
        if not out.stat().st_size:
            writer.writeheader()
        for number, (name, path) in enumerate(todo.items(), 1):
            if progress:
                progress(number, len(todo), name)
            try:
                row = read_one(path, classifier, extractor)
                count["read"] += 1
            except Exception as e:  # one broken file must not stop the others
                logger.warning(f"Could not read {name}: {e}")
                row = {"please_check": f"could not be read: {e}"}
                count["failed"] += 1
            count["check"] += bool(row.get("please_check"))
            writer.writerow({key: _safe(value) for key, value in {"file": name, **row}.items()})
            f.flush()
    return count
