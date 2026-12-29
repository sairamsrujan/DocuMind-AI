"""
DocuMind AI - Highlight Module
Marks on a scanned page where the details were found, so they are easy to check.
"""

import logging
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from PIL import Image, ImageDraw

from . import mac_reader
from .page import Word, join_words, read_with_mac, read_with_tesseract

logger = logging.getLogger(__name__)

# Red always means "please check"
BLUE, GREEN, PURPLE, RED = "#2563eb", "#16a34a", "#9333ea", "#dc2626"

# With more amounts to check than this, boxes would cover the page. The "?" in the table is clearer then.
_MOST_TO_CHECK = 12

_MOST_WORDS = 6     # "October 24 , 1986" is at most this many words
_MIN_ALIKE = 0.8    # how much a misread word may differ


class Mark(NamedTuple):
    """Something to mark on a page."""
    name: str           # what it is, for the line under the picture
    value: str
    colour: str
    last: bool = False  # if it is there more than once, take the lowest one, as for a final total


def invoice_marks(details: Dict[str, Any]) -> List[Mark]:
    """What to mark on an invoice."""
    is_doubtful = (details.get("adds_up") is False or details.get("matches_words") is False
                   or details.get("total_is_guess", False))
    wanted = (("invoice_number", "🟪 invoice number", PURPLE, False), ("invoice_date", "🟩 date", GREEN, False),
              ("total_amount", *(("🟥 total, please check", RED) if is_doubtful else ("🟦 total", BLUE)), True))
    return [Mark(name, details[key], colour, last) for key, name, colour, last in wanted if details.get(key)]


def budget_marks(budget: Dict[str, Any]) -> List[Mark]:
    """What to mark on a budget: the final total, and in red the amounts that were hard to read."""
    marks = [Mark("🟦 total", part["amount"], BLUE, True) for part in budget.get("total", []) if part["sure"]]
    unsure = [part["amount"] for part in budget.get("total", []) if not part["sure"]]
    items = [str(cell).rstrip(" ?") for table in budget.get("tables", []) for row in table["rows"] for cell in row
               if re.search(r"\d[^a-z]* \?$", str(cell), re.IGNORECASE)]
    items = [amount for amount in dict.fromkeys(items) if len(_plain(amount)) > 2]  # "5" is everywhere
    if len(items) <= _MOST_TO_CHECK:
        unsure += items
    return marks + [Mark("🟥 hard to read, please check", amount, RED, True) for amount in dict.fromkeys(unsure)]


def _plain(text: str) -> str:
    """Only the letters and digits. "$4,490.10" and "4,490.10" are then the same."""
    return "".join(c for c in text.lower() if c.isalnum())


def find_value(words: List[Word], value: str, last: bool = False) -> Optional[Word]:
    """Find a value on a page. Returns the box around it, or None.

    If it is there more than once, the first one counts, or the `last` one. The
    final total is the last.
    """
    wanted = _plain(value)
    if not wanted:
        return None
    found: List[Tuple[float, float, Word]] = []
    for start in words:
        line = sorted((w for w in words if w.x >= start.x and abs(w.middle - start.middle) <= 0.6 * max(w.h, start.h)),
                      key=lambda w: w.x)
        phrase: List[Word] = []
        for word in line[:_MOST_WORDS]:
            if phrase and word.x - phrase[-1].right > 3 * start.h:
                break
            phrase.append(word)
            text = "".join(_plain(w.text) for w in phrase)
            if len(text) > len(wanted) + 4:
                break
            alike = 1.0 if text == wanted else SequenceMatcher(None, text, wanted).ratio()
            # A digit more or less is another amount, unless only a currency was added
            if alike < 1 and wanted.isdigit() and re.sub(r"\D", "", text) != wanted:
                continue
            if alike >= _MIN_ALIKE:
                box = join_words(phrase)
                found.append((alike, box.y if last else -box.y, box))
    return max(found, key=lambda f: f[:2])[2] if found else None


def mark(img: Image.Image, marks: List[Mark]) -> Tuple[Image.Image, List[str]]:
    """Draw a box around each value on a scanned page.

    Returns the page the right way up, and the names of what was found on it.
    """
    grey = img.convert("L")
    page = None
    if mac_reader.available():
        try:
            page = read_with_mac(grey)
        except RuntimeError as e:
            logger.warning(f"The Mac reader failed, so Tesseract is used: {e}")
    page = page or read_with_tesseract(grey)

    picture, marked = page.img.convert("RGB"), []
    draw = ImageDraw.Draw(picture)
    line = max(2, round(max(picture.size) / 400))
    for name, value, colour, last in marks:
        boxes = (find_value(words, value, last) for words in page.readings)
        box = next(filter(None, boxes), None)
        if box:
            x, y, w, h = (side / page.scale for side in box[1:5])
            space = 0.35 * h + line
            draw.rectangle((x - space, y - space, x + w + space, y + h + space), outline=colour, width=line)
            marked.append(name)
    return picture, list(dict.fromkeys(marked))


def mark_file(pages: List[Image.Image], marks: List[Mark]) -> List[Tuple[Image.Image, List[str]]]:
    """Mark the values on the pages of a document. Pages without any are left out."""
    results = (mark(page, marks) for page in pages) if marks else ()
    return [(picture, marked) for picture, marked in results if marked]
