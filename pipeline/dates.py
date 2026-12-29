"""
DocuMind AI - Dates Module
Finds the date of an invoice among all the dates on the page.

A bill often shows several: when it is due, when goods were shipped, and stamps
such as "Received". The right one is found by the label next to it or above it.
"""

import re
from collections import Counter
from typing import List, NamedTuple, Optional, Set, Tuple

from .page import Word, in_column, is_text, is_word, join_words, letters_of, nearly, to_the_right

_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_OTHER_NAMES = {"okt": 10, "dez": 12, "mai": 5}  # as printed in Germany, Belgium and the Netherlands
_HINDI = {"जनवरी": 1, "फरवरी": 2, "फ़रवरी": 2, "मार्च": 3, "अप्रैल": 4, "मई": 5, "जून": 6, "जुलाई": 7, "अगस्त": 8,
          "सितंबर": 9, "सितम्बर": 9, "अक्टूबर": 10, "अक्तूबर": 10, "नवंबर": 11, "नवम्बर": 11, "दिसंबर": 12, "दिसम्बर": 12}

_LONG_NAMES = ("January", "February", "March", "April", "August", "September", "October", "November", "December")

_NAME = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|jul(?:y|i)?|aug(?:ust)?|sept?(?:ember)?|"
         r"o[ck]t(?:ober)?|nov(?:ember)?|de[cz](?:ember)?|mai|" + "|".join(_HINDI) + r")")
_YEAR = r"(?:(?:19|20)\d\d|['’]?(?!19\b|20\b)\d\d)"  # "August 1, 19" has lost the end of its year
_DATE = re.compile(
    rf"(?<![\w./\-])(?:"
    rf"(?:19|20)\d\d-\d\d?-\d\d?"                                    # 2024-01-15
    rf"|\d\d?\s?([/.\-])\s?\d\d?\s?\1\s?{_YEAR}"                      # 15/01/24 and "2 -10- 1989"
    rf"|{_NAME}[.,]?\s?\d\d?(?:st|nd|rd|th)?\s?[.,/]?\s?{_YEAR}"      # October 24, 1986, APR 27'95 and JUL06/99
    rf"|\d\d?(?:st|nd|rd|th)?[\s.\-]{{0,2}}{_NAME}[\s.,\-]{{0,2}}{_YEAR}"  # 5th April 2024, 1-Apr-24 and 16.Apr.91
    rf")(?![\w/]|[.\-]\d)", re.IGNORECASE)

# "10 | 15 | 86" in three small boxes. Only believed next to a label.
_BOXES = re.compile(r"(?<![\w./\-])\d\d?[ |!:;]{1,4}\d\d?[ |!:;]{1,4}\d\d(?![\w/.\-])")

_LABELS = ("DATE", "DATED", "DATUM", "DT")
_BEST_BEFORE = ("INVOICE", "BILL", "BILLING", "STATEMENT", "INV", "FAKTUUR")
# "Due date", "Date shipped": the date of something else
_OTHER = ("DUE", "PAYABLE", "PAYMENT", "PAY", "DELIVERY", "DELIVERED", "SHIP", "SHIPPED", "SHIPPING", "ORDER", "EFFECTIVE",
          "EXPIRATION", "EXPIRY", "RECEIVED", "RECD", "CONTRACT", "START", "END", "REQUIRED", "PERIOD", "FROM", "ISSUE",
          "INSERTION", "RUN", "PAID", "PROMISED", "VALID", "PRINTED", "ACKNOWLEDGEMENT")
_ITEMS = ("QUANTITY", "QTY", "DESCRIPTION", "CHARGES", "RATE", "GROSS", "SIZE", "UNITS", "PRICE", "PARTICULARS")


def possible_days(text: str) -> Set[Tuple[int, int, int]]:
    """The days a date can mean, as (year, month, day). 09/01/85 can mean two."""
    found = re.search(_NAME, text, re.IGNORECASE)
    numbers = [int(n) for n in re.findall(r"\d+", text)]
    if found:
        name = found.group().lower()
        month = _HINDI.get(name) or _OTHER_NAMES.get(name[:3]) or _MONTHS.index(name[:3]) + 1
        options = [(numbers[-1], month, numbers[0])] if len(numbers) == 2 else []
    elif len(numbers) == 3:
        a, b, c = numbers
        options = [(a, b, c)] if a > 31 else [(c, a, b), (c, b, a)]
    else:
        options = []
    days = set()
    for year, month, day in options:
        if 1 <= month <= 12 and 1 <= day <= 31:
            days.add((year if year > 99 else year + (1900 if year >= 50 else 2000), month, day))
    return days


def _spelled(text: str) -> str:
    """Put a slightly misread month right, such as "Septeater"."""
    if re.fullmatch(r"Ju[l1I][i1Il][.,]?", text, re.IGNORECASE):  # "Juli" and "Jul1"
        return "July"
    if len(text) < 5 or text.isdigit():
        return text
    ending = text[-1] if text[-1] in ".," else ""
    return next((name + ending for name in _LONG_NAMES
                 if letters_of(text) != name.upper() and nearly(letters_of(text), name.upper())), text)


class _Found(NamedTuple):
    text: str
    box: Word
    row: float          # how far down the page its line is
    before: List[Word]  # the words just left of it
    is_range: bool
    in_boxes: bool      # three numbers that are only a date if a label says so


def _dates_on(words: List[Word]) -> List[_Found]:
    """Every date on the page, with its place."""
    rows: List[List[Word]] = []
    for word in sorted(words, key=lambda w: w.middle):
        if rows and abs(word.middle - rows[-1][-1].middle) < 0.45 * max(word.h, rows[-1][-1].h):
            rows[-1].append(word)
        else:
            rows.append([word])
    found = []
    for row in rows:
        row.sort(key=lambda w: w.x)
        text, owners = "", []
        for i, word in enumerate(row):
            if i:  # a wide gap means that something else begins
                space = " " if word.x - row[i - 1].right < 2.5 * max(word.h, row[i - 1].h) else " | "
                text, owners = text + space, owners + [i] * len(space)
            spelled = _spelled(word.text)
            text, owners = text + spelled, owners + [i] * len(spelled)
        matches = [m for m in _DATE.finditer(text) if possible_days(m.group())]
        if not matches:
            matches = [m for m in _BOXES.finditer(text) if possible_days(m.group())]
        for match in matches:
            first, last = owners[match.start()], owners[match.end() - 1]
            before = []
            for word in reversed(row[:first]):
                if (before[-1] if before else row[first]).x - word.right > 2.5 * word.h:
                    break
                before.append(word)
            around = text[max(0, match.start() - 14):match.start()] + "#" + text[match.end():match.end() + 14]
            is_range = bool(re.search(r"\d\s?(?:-|–|to|thru)\s?#|#\s?(?:-|–|to|thru)\s?\d", around, re.IGNORECASE))
            in_boxes = match.re is _BOXES
            shown = re.sub(r"[ |!:;]+", "/", match.group()) if in_boxes else match.group().strip()
            found.append(_Found(shown, join_words(row[first:last + 1]),
                                min(w.y for w in row), before, is_range, in_boxes))
    return found


def _label_score(words: List[Word], label: Word) -> Optional[float]:
    """0 for "Invoice date", 1 for "Date", and None for the date of something else."""
    line = [w for w in words if abs(w.middle - label.middle) <= 0.7 * max(w.h, label.h)]
    left = [w for w in line if 0 <= label.x - w.right < 1.5 * label.h]
    right, end = [], label.right  # up to two words, as in "date of delivery"
    for word in to_the_right(words, label)[:2]:
        if word.x - end > 1.5 * label.h or re.search(r"\d", word.text):
            break
        right.append(word)
        end = word.right
    above = [w for w in in_column(words, label, down=False) if label.middle - w.middle < 1.8 * label.h]
    if any(is_word(w, *_OTHER) for w in left + right) or any(w.text.upper() in ("IN", "-IN") for w in right) \
            or label.text.upper().endswith("-IN"):
        return None
    if any(is_word(w, *_BEST_BEFORE) for w in left + above):
        return 0
    if sum(is_word(w, *_ITEMS) for w in line) >= 2:
        return 6  # a column of the item table
    return 3 if letters_of(label.text) == "DATED" else 1  # "agreement dated ..."


def find_date(words: List[Word]) -> Optional[str]:
    """Find the date of an invoice, as it is printed, or None."""
    if not words:
        return None
    top, bottom = min(w.y for w in words), max(w.y + w.h for w in words)
    labels = [(w, _label_score(words, w)) for w in words
              if is_word(w, *_LABELS) or re.match(r"date\W|दिनांक|तारीख|తేదీ", w.text, re.IGNORECASE)]
    others = [w for w in words if is_word(w, "DUE", "PAYABLE", "RECEIVED", "RECD")]

    ranked, answered = [], set()
    for date in _dates_on(words):
        box, options = date.box, []
        for label, score in labels:
            gap, drop = box.x - label.right, box.middle - label.middle
            beside = -0.5 * label.h <= gap < 16 * label.h and abs(drop) <= 0.9 * max(label.h, box.h)
            inside = label.x <= box.x < label.right and abs(drop) < 0.5 * label.h  # "Date:5/4/92" is one word
            between = [w for w in to_the_right(words, label) if w.right <= box.x + 2 and is_text(w)]
            under = 0 < drop < 5 * max(label.h, box.h) and box.x < label.right + 2 * label.h and box.right > label.x - 2 * label.h
            if inside or (beside and len(between) <= 3):
                options.append(20 if score is None else score + max(gap, 0) / label.h / 8 + len(between))
                answered.add(label)
            elif under:
                options.append(20 if score is None else score + 1 + drop / label.h / 4)
                answered.add(label)
        best = min(options, default=None)
        if date.in_boxes and (best is None or best > 4):
            continue
        lower = (date.row - top) / max(bottom - top, 1)  # from 0 at the top of the page to 1
        if best is not None:
            best += 4 * lower  # "Date" next to a signature is further down
        else:
            # Without a label: near the top of the page, and not inside a sentence
            best = 5 + 8 * lower + 1.5 * max(0, len(date.before) - 1)
        near = not options and [w for w in others if abs(w.middle - box.middle) < 4 * box.h and w.x < box.right + box.h and w.right > box.x - 8 * box.h]
        if near:
            best += 8
        ranked.append((best + 4 * date.is_range, box.x, date.text))
    if not ranked:
        return None
    best, _, text = min(ranked)
    if best < 5:
        # If two are equally good, the later one is when it is due, with a label that was hard to read
        text = min((min(possible_days(other)), other) for score, _, other in ranked if score < best + 0.8)[1]
    only_one = len({day for _, _, other in ranked for day in possible_days(other)}) <= len(possible_days(text))
    # A label "Date" near the top without a readable date: any other date is the wrong one
    unread = any(score is not None and score <= 1 and label not in answered and label.y < top + 0.45 * (bottom - top)
                 for label, score in labels)
    return text if best < (5 if unread and not only_one else 10) else None


def vote(readings: List[List[Word]]) -> Optional[str]:
    """Find the date in several readings of the same page. More than half of those that found one must agree."""
    found = [text for text in map(find_date, readings) if text]
    days = Counter(day for text in found for day in possible_days(text))
    if not days:
        return None
    day, count = days.most_common(1)[0]
    return next(text for text in found if day in possible_days(text)) if count > len(found) / 2 else None
