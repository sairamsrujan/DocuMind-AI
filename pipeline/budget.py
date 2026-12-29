"""
DocuMind AI - Budget Reader Module
Turns a budget page into a table: its period, items, column names and final total.

A scanned page is read three times. An amount counts as sure if the amounts around
it add up, or if all three readings agree. Any other amount gets a "?" beside it,
so the user knows to check it on the page.
"""

import logging
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from statistics import median
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

from PIL import Image

from . import mac_reader
from .page import (
    GOOD_SIZE, Word, is_text, is_word, join_amounts, join_words, letters_of, nearly, ocr_words, read_with_mac,
    without_lines
)
from .parser import layout_text, read_upright, scanned_pages


logger = logging.getLogger(__name__)


class Cell:
    """One amount in the table, with what each reading of the page saw there."""

    def __init__(self, word: Word, amount: Decimal, readings: int):
        self.is_year = re.fullmatch(_YEAR, word.text.strip(".,:;")) is not None
        self.is_indian = re.search(r"\d,\d\d,\d{3}\b", word.text) is not None
        self.readings = readings  # how often the page was read
        self.x = word.x
        self.end = _last_digit(word)
        self.middle = word.middle
        self.h = word.h
        self.looks = [amount]
        self.proven = False  # the amounts around it add up
        self.cut = False  # it seems to have lost its last digit
        self.parts: List["Cell"] = []  # the amounts that add up to this one

    def overlaps(self, other: "Cell") -> bool:
        """True if two readings saw an amount at the same place."""
        across = min(self.end, other.end) - max(self.x, other.x)
        return (across > 0.5 * min(self.end - self.x, other.end - other.x)
                and abs(self.middle - other.middle) < 0.6 * max(self.h, other.h))

    @property
    def amount(self) -> Decimal:
        return Counter(self.looks).most_common(1)[0][0]

    def same_column(self, other: "Cell") -> bool:
        """True if two amounts are in one column. Most line up on their last digit."""
        across = min(self.end, other.end) - max(self.x, other.x)
        return (abs(self.end - other.end) < 0.9 * self.h
                or across > 0.7 * min(self.end - self.x, other.end - other.x))

    @property
    def sure(self) -> bool:
        return self.proven or (
            not self.cut and len(self.looks) >= self.readings and len(set(self.looks)) == 1)


class Row(NamedTuple):
    name: str
    kind: str  # "item", "part" (a subtotal), "detail" (an item inside a part), "total" or "grand"
    cells: List[Cell]
    middle: float


class Table(NamedTuple):
    texts: List[str]  # the page as text, once for each reading
    rows: List[Row]
    columns: List[float]  # where the last digit of each column's amounts is
    headings: List[str]
    total: Optional[Row]

    def show(self, amount: Decimal) -> str:
        return show(amount, any(c.is_indian for row in self.rows for c in row.cells))


# ---------------------------------------------------------------------------
# Amounts
# ---------------------------------------------------------------------------

_YEAR = r"(?:19\d\d|20[0-3]\d)"
_MONTH = (r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
          r"Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\b\.?")


def as_money(text: str) -> Optional[Decimal]:
    """Read an amount such as "$1,753.20", "(1,753)" or "1,753-", or return None."""
    original = text
    text = text.strip(" |:;'\"[]{}*=~_‘’“”")
    text = re.sub(r"^\.{2,}|\.{2,}$", "", text)  # dots that lead up to the amount
    if text.count("(") != text.count(")"):
        return None
    minus = bool(re.match(r"\$?\(.*\)$|\$?[\-–—]\s*\$?[\d.]|.*\d(?:-|CR)$", text))
    text = re.sub(r"[()]|(?:-|CR)$|\s", "", text)
    text = re.sub(r"^[\-–—]?(?:US)?[$£€₹]?[\-–—]?", "", text)
    text = re.sub(r"(?<=\d)[:+](?=\d{3})", ",", text)  # a faint comma
    text = re.sub(r"^O$", "0", text) if minus or re.search(r"[$£€₹]", original) else text  # "$O"
    # 1,250,000 and the Indian 12,50,000
    match = re.fullmatch(r"(\d{1,3}(?:[,.]\d{3})+|\d{1,2}(?:,\d\d)+,\d{3}|\d{0,7})(?:[.,](\d{1,2}))?[.,]?", text)
    if not match or not (match[1] or match[2]) or re.match(r"0\d", text):
        return None
    whole = re.sub(r"[.,]", "", match[1]) or "0"
    amount = Decimal(whole + (f".{match[2]}" if match[2] else ""))
    return -amount if minus else amount


def show(amount: Decimal, indian: bool = False) -> str:
    """Write an amount as 1,250,000, or as 12,50,000 if the document does that."""
    text = f"{amount:,}"
    if not indian or abs(amount) < 100000:
        return text
    whole, dot, cents = str(abs(amount)).partition(".")
    pairs = re.sub(r"(?<=\d)(?=(?:\d\d)+$)", ",", whole[:-3])
    return ("-" if amount < 0 else "") + f"{pairs},{whole[-3:]}{dot}{cents}"


def _last_digit(word: Word) -> float:
    """Where the last digit ends. A bracket or minus after it is not counted."""
    extra = len(word.text) - len(re.sub(r"[^\dO]+$", "", word.text))  # "$O" is a misread "$0"
    return word.right - extra * word.w / max(1, len(word.text))


# ---------------------------------------------------------------------------
# From words to lines
# ---------------------------------------------------------------------------

def _lines(words: List[Word]) -> List[List[Word]]:
    """Group words into lines, from top to bottom."""
    lines: List[List[Word]] = []
    for word in sorted(words, key=lambda w: w.x):
        best, distance = None, 0.5
        for line in lines:
            last = line[-1]
            off = abs(word.middle - last.middle) / max(word.h, last.h)
            if off < distance and word.x > last.right - 0.7 * word.h:
                best, distance = line, off
        if best is None:
            lines.append([word])
        else:
            best.append(word)
    return sorted(lines, key=lambda line: median(w.middle for w in line))


def _slope(words: List[Word]) -> float:
    """How far lines of text go down for each step to the right, on a crooked scan."""
    slopes = [
        (line[-1].middle - line[0].middle) / (line[-1].x - line[0].x)
        for line in _lines(words) if line[-1].x - line[0].x > 15 * line[0].h
    ]
    return median(slopes) if len(slopes) > 4 else 0.0


def _join_signs(line: List[Word]) -> List[Word]:
    """Join a currency sign with the amount beside it."""
    joined: List[Word] = []
    for word in line:
        last = joined[-1] if joined else None
        if (last is not None and word.x - last.right < 6 * word.h
                and re.fullmatch(r"\(?[$£€₹]\(?", last.text) and re.match(r"[\d(.]", word.text)):
            joined[-1] = join_words([last, word])._replace(text=last.text + word.text)
        else:
            joined.append(word)
    return joined


def _split_line(line: List[Word]) -> Tuple[List[Word], List[Word]]:
    """Split a line into its name and its amounts."""
    name, cells = [], []
    for i, word in enumerate(line):
        left = line[i - 1] if i and word.x - line[i - 1].right < 1.2 * word.h else None
        right = line[i + 1] if i + 1 < len(line) and line[i + 1].x - word.right < 1.2 * word.h else None
        if re.search(r"\d\S*%$", word.text) or (right and right.text.startswith("%")):
            continue
        if as_money(word.text) is None:
            if re.search(r"[A-Za-z0-9&]", word.text):
                name.append(word)
        # "Total 1993", "1100 Administration Division", "12 months" and "May 5, 1993" are names
        elif re.fullmatch(r"\d+[.,]?", word.text) and (
            (re.fullmatch(_YEAR, word.text) and left and (is_text(left) or left in name))
            or (left and re.fullmatch(_MONTH, left.text, re.IGNORECASE))
            or (left and left in name and is_text(left) and re.fullmatch(r"\d", word.text))  # "Quarter 2"
            or (right and as_money(right.text) is None and is_text(right))
        ):
            name.append(word)
        else:
            cells.append(word)
    return name, cells


# ---------------------------------------------------------------------------
# From lines to a table
# ---------------------------------------------------------------------------

def _name(words: List[Word]) -> str:
    # Leave out amounts that could not be read, such as "S8,340" and "752,23€"
    text = " ".join(w.text for i, w in enumerate(words)
                    if not i or w.text.count("(") != w.text.count(")") or not re.fullmatch(r"[S$§€(]*[\dO€]+[.,:][\dO€.,]+\W*|[$§]\S*", w.text))
    text = re.sub(r"(?:[.…·_]\s?){2,}", " ", text)
    return " ".join(text.split()).strip(" -–—•*:=|_.")


def _kind(name: List[Word]) -> str:
    """Tell totals and subtotals from ordinary items."""
    words = [w for w in name if re.search(r"[A-Za-z]", w.text)]
    if len(words) > 1 and is_word(words[-2], "AMT", "AMOUNT", "BALANCE") and is_word(words[-1], "DUE"):
        return "total"
    for i, word in enumerate(words):
        if is_word(word, "SUBTOTAL", "SUBTOTALS", "QUARTER"):
            return "part"
        if is_word(word, "TOTAL", "TOTALS") or re.match(r"TOTALS?\b|.*-TOTALS?$", word.text.upper()):
            if len(words) > 7 or 2 < i < len(words) - 1:
                return "item"  # the word is in a sentence
            before = words[i - 1] if i else None
            if before is not None and is_word(before, "SUB"):
                return "part"
            grand = before is not None and (is_word(before, "GRAND", "OVERALL") or is_word(before, "GR"))
            return "grand" if grand else "total"
    return "item"


def _collect(readings: List[List[Word]]) -> Tuple[List[Row], List[List[List[Word]]]]:
    """Join several readings of a page into one list of rows.

    Also returns the lines of each reading, starting with the clearest one.
    """
    readings = [r for r in readings if r]
    slope = median([_slope(r) for r in readings]) if readings else 0
    readings = [[w._replace(y=w.y - slope * w.x) for w in words] for words in readings]
    readings.sort(key=lambda words: -sum(bool(re.fullmatch(r"[A-Za-z]{3,}", w.text)) for w in words))

    seen: List[Cell] = []
    names: List[Tuple[float, float, List[Word]]] = []
    for words in readings:
        for line in _lines(join_amounts(words)):
            name, amounts = _split_line(_join_signs(line))
            if name:
                names.append((median(w.middle for w in name), median(w.h for w in name), name))
            seen += [Cell(word, as_money(word.text), len(readings)) for word in amounts]

    # The same amount in several readings becomes one cell. The widest comes first,
    # so that "577,952", a piece of "3,577,952", doesn't become a cell of its own.
    cells: List[Cell] = []
    for cell in sorted(seen, key=lambda c: c.x - c.end):
        same = next((c for c in cells if c.overlaps(cell)), None)
        if same is None:
            cells.append(cell)
        elif cell.end - cell.x > 0.7 * (same.end - same.x):
            same.looks += cell.looks

    # Cells side by side make a row
    groups: List[List[Cell]] = []
    for cell in sorted(cells, key=lambda c: c.middle):
        if groups and cell.middle - median(c.middle for c in groups[-1]) < 0.5 * cell.h:
            groups[-1].append(cell)
        else:
            groups.append([cell])

    rows = []
    for group in groups:
        middle, height = median(c.middle for c in group), median(c.h for c in group)
        beside = [n for m, h, n in names if abs(m - middle) < 0.55 * max(h, height)]
        kinds = Counter(_kind(n) for n in beside)
        kind = next((k for k in ("grand", "part", "total") if kinds[k]), "item")
        name = next((_name(n) for n in beside if _kind(n) == kind), "")
        rows.append(Row(name, kind, sorted(group, key=lambda c: c.end), middle))
    return rows, [_lines(words) for words in readings]


def _find_columns(rows: List[Row]) -> List[float]:
    """Find where columns of amounts end. Amounts line up on their last digit."""
    groups: List[List[float]] = []
    for end, height in sorted((c.end, c.h) for row in rows for c in row.cells):
        if groups and end - median(groups[-1]) < 0.9 * height:
            groups[-1].append(end)
        else:
            groups.append([end])
    return [median(group) for group in groups if len(group) > 1]


def _column_of(cell: Cell, columns: List[float]) -> Optional[int]:
    """Which column a cell is in, or None."""
    # In digital text, amounts may line up on the left, so their ends differ by a few letters
    reach = 0.9 if cell.readings > 1 else 2.7
    near = [i for i, end in enumerate(columns) if abs(cell.end - end) < reach * cell.h]
    return min(near, key=lambda i: abs(cell.end - columns[i]), default=None)


def _places(amount: Decimal) -> int:
    return -amount.as_tuple().exponent


def _find_cut_amounts(column: List[Cell]):
    """Spot amounts that lost their last digit, such as 251.7 among 107.75 and 838.10.

    A different number of decimals than the rest of the column gives them away.
    """
    styles = Counter(_places(look) for cell in column for look in cell.looks if look)
    if not styles:
        return
    style, count = styles.most_common(1)[0]
    if count < 0.6 * styles.total():
        return
    for cell in column:
        whole = [look for look in cell.looks if _places(look) == style or not look]
        if whole:
            cell.looks = whole
        elif style != 1 and _places(cell.amount) != 0:
            cell.cut = True


# ---------------------------------------------------------------------------
# Adding up
# ---------------------------------------------------------------------------

def _equal(a: Decimal, b: Decimal) -> bool:
    """Equal, or one apart in the last digit if the amounts are rounded ones without cents."""
    if a == b:
        return a != 0
    places = a.as_tuple().exponent
    if places != b.as_tuple().exponent or places < -1:
        return False
    step = Decimal(1).scaleb(places)
    return abs(a - b) <= step and min(abs(a), abs(b)) >= 1000 * step


def _digits(amount: Decimal) -> int:
    """How many digits an amount has, without the zeros at its ends."""
    return len(str(abs(amount)).replace(".", "").strip("0"))


def _one_digit_apart(a: Decimal, b: Decimal) -> bool:
    a, b = str(a), str(b)
    return len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1


def _doubt(total: Cell, above: List[Tuple[str, Cell]]):
    """Correct or doubt a scanned total that is one wrong digit away from the sum of the items."""
    if total.readings == 1:  # not a scan, so the digits are right
        return
    sums = []
    for wanted in ({"item", "detail"}, {"part"}):
        amounts = [c.amount for kind, c in above if kind in wanted]
        if len(amounts) > 1:
            sums.append(sum(amounts))
    if any(_one_digit_apart(added, total.amount) for added in sums):
        if len(sums) == 2 and sums[0] == sums[1]:  # items and subtotals agree with each other
            total.looks, total.proven = [sums[0]], True
        else:
            total.looks.append(sums[0])  # so it is shown as "?"


def prove(total: Cell, above: List[Tuple[str, Cell]]) -> int:
    """Check if the amounts above a total add up to it, and mark them as proven if so.

    `above` lists (kind, cell) from top to bottom. Returns how many rows the total
    covers, or 0. If the sum is off, another reading of one amount may fix it.
    """
    items, totals = {"item", "detail"}, {"part", "total", "grand"}
    # The last one is for "Total ads, total events, rent": only items after the last subtotal count
    for wanted, loose in ((items, True), (totals, True), (items | totals, True), ({"item", "part"}, True),
                          (items | totals, False)):
        added, used = Decimal(0), []
        best = None
        for rows, (kind, cell) in enumerate(reversed(above), 1):
            if kind not in wanted:
                continue
            if not loose and kind in items and any(k in totals for k, _ in above[len(above) - rows + 1:]):
                continue
            added += cell.amount
            used.append(cell)
            if len(used) < 2:
                continue
            for look in set(total.looks):
                if look != total.amount and not all(c.sure for c in used):
                    continue  # one odd reading needs strong proof
                if _equal(added, look) and (sum(c.amount != 0 for c in used) > 1 or _digits(look) > 1):
                    best = (rows, look, None, None, len(used))
                    break
                fixes = [(c, other) for c in used for other in set(c.looks)
                         if other != c.amount and added - c.amount + other == look and look >= 100]
                if len(fixes) == 1 and (best is None or best[2]):
                    best = (rows, look, *fixes[0], len(used))
        if best:
            rows, look, cell, other, count = best
            if cell:
                cell.looks = [other]
            total.looks = [look]
            total.parts = used[:count]
            for c in total.parts + [total]:
                c.looks, c.proven = [c.amount], True
            return rows
    # Every item is counted twice if each group has its own subtotal
    if len(above) > 3 and _equal(sum(c.amount for _, c in above), 2 * total.amount):
        for c in [c for _, c in above] + [total]:
            c.looks, c.proven = [c.amount], True
        return len(above)
    return 0


def _prove_across(cells: List[Cell]):
    """Mark amounts proven by their own row, such as "budget, actual, difference"."""
    amounts = [c.amount for c in cells]
    groups = [range(len(cells))] if len(cells) > 3 and _equal(sum(amounts[:-1]), amounts[-1]) else []
    for i in range(len(cells) - 2):
        a, b, c = amounts[i:i + 3]
        if min(abs(a), abs(b), abs(c)) >= 100 and (_equal(a - b, c) or _equal(b - a, c) or _equal(a + b, c)):
            groups.append(range(i, i + 3))
    for i in {i for group in groups for i in group}:
        cells[i].looks, cells[i].proven = [cells[i].amount], True


def amounts_above(rows: List[Row], index: int, cell: Cell) -> List[Tuple[str, Cell]]:
    """The amounts above a cell in its column, with the kind of row each is in."""
    return [(row.kind, other) for row in rows[:index] for other in row.cells if cell.same_column(other)]


def _add_up(rows: List[Row], index: int) -> int:
    """Check a row against the rows above it. Returns how many rows it covers."""
    reach = 0
    for cell in rows[index].cells:
        above = amounts_above(rows, index, cell)
        covered = prove(cell, above)
        if covered:
            first = above[len(above) - covered][1]
            reach = max(reach, index - next(i for i, row in enumerate(rows) if first in row.cells))
        elif not cell.proven:
            _doubt(cell, above)
    return reach


def _find_groups(rows: List[Row]) -> List[Row]:
    """Mark groups whose amount is printed first, as in "Staff 300", then "Pay 200" and "Training 100"."""
    rows = list(rows)
    for i, row in enumerate(rows):
        if row.kind != "item":
            continue
        for cell in row.cells:
            added, used = Decimal(0), []
            for j in range(i + 1, len(rows)):
                other = next((c for c in rows[j].cells if cell.same_column(c)), None)
                if rows[j].kind != "item" or other is None:
                    break
                added += other.amount
                used.append(other)
                if _equal(added, cell.amount) and sum(c.amount != 0 for c in used) > 1:
                    for c in [cell, *used]:
                        c.looks, c.proven = [c.amount], True
                    rows[i] = rows[i]._replace(kind="part")
                    rows[i + 1:j + 1] = [r._replace(kind="detail") for r in rows[i + 1:j + 1]]
                    break
            if rows[i].kind == "part":
                break
    return rows


def _without_ratios(cells: List[Cell]) -> List[Cell]:
    """Leave out percentages, such as the 3.5 in "2,168,765  2,177,208  3.5"."""
    decimals = [-c.amount.as_tuple().exponent for c in cells]
    if decimals.count(0) <= len(cells) / 2:
        return cells
    return [c for c, places in zip(cells, decimals) if places != 1]


def _find_total(rows: List[Row]) -> Optional[Row]:
    """Find the row with the final total, or None if the page doesn't make it clear."""
    for row in rows:
        _prove_across(row.cells)
    reach = {i: _add_up(rows, i) for i, row in enumerate(rows) if row.kind in ("part", "total", "grand")}
    # The word "Total" in the first row is the name of a column
    totals = [i for i, row in enumerate(rows) if i and row.kind in ("total", "grand")]
    grand = [i for i in totals if rows[i].kind == "grand"]
    if grand:
        # "GRAND TOTAL  JAN" starts a list of months that ends with its own "TOTAL"
        after = [i for i in totals if i > grand[-1] + 1]
        if not after and re.search(rf"\b{_MONTH}", rows[grand[-1]].name, re.IGNORECASE):
            return None  # the list goes on on the next page
        return rows[after[-1] if after else grand[-1]]
    if len(totals) == 1:
        return rows[totals[0]]
    if totals:  # with several totals, the last one must cover the others
        last = totals[-1]
        if reach[last] >= last - totals[0] or _same_amounts(rows[totals[-2]], rows[last]):
            return rows[last]
        # On a balance sheet, both sides have the same total
        both = len(rows[last].cells) > 1 and any(_same_amounts(rows[i], rows[last]) for i in totals[:-1])
        return rows[last] if both else None
    # Without the word "total", a row counts if everything above it adds up to it
    return next((rows[i] for i in range(len(rows) - 1, 1, -1) if _is_unnamed_total(rows, i)), None)


def _is_unnamed_total(rows: List[Row], index: int) -> bool:
    """True for a row such as "Investment 225,331" that is the sum of all amounts above it."""
    row = rows[index]
    if row.kind != "item":
        return False
    sums = 0
    for cell in row.cells:
        above = amounts_above(rows, index, cell)
        enough = len(above) > 2 and _digits(cell.amount) > 2 if row.name else len(above) > 1
        sums += enough and prove(cell, above) == len(above)
    return sums >= len(row.cells) / 2


def _same_amounts(a: Row, b: Row) -> bool:
    return len(a.cells) == len(b.cells) and all(
        x.amount == y.amount or _equal(x.amount, y.amount) for x, y in zip(a.cells, b.cells))


# ---------------------------------------------------------------------------
# Column names
# ---------------------------------------------------------------------------

def _phrases(line: List[Word]) -> List[Word]:
    """Join the words of a line that belong together."""
    groups: List[List[Word]] = []
    for word in line:
        if groups and word.x - groups[-1][-1].right < 1.2 * word.h:
            groups[-1].append(word)
        else:
            groups.append([word])
    return [join_words(group) for group in groups]


def _headings(lines: List[List[Word]], rows: List[Row], columns: List[float]) -> List[str]:
    """Read the words printed above each column."""
    names: List[List[str]] = [[] for _ in columns]
    if not rows:
        return []
    left = [min(c.x for row in rows for c in row.cells if abs(c.end - end) < 0.9 * c.h) for end in columns]
    below, reach = rows[0].middle, 4.0
    above = [line for line in lines if median(w.middle for w in line) < below - 0.6 * line[0].h]
    # In a digital file, a title is often right above the column names
    most = 1 if rows[0].cells[0].readings == 1 else 5
    for line in reversed(above[-most:]):
        middle, height = median(w.middle for w in line), median(w.h for w in line)
        if below - middle > reach * height:
            break
        for phrase in _phrases([w for w in line if re.search(r"[A-Za-z0-9$%#]", w.text)]):
            over = [i for i, end in enumerate(columns)
                    if min(phrase.right, end) - max(phrase.x, left[i]) > 0.3 * min(phrase.w, end - left[i])]
            width = sum(columns[i] - left[i] for i in over)
            title = len(over) > 3 or phrase.w > 4 * width  # it goes across the table
            text = phrase.text.strip(" -–—_:|.•*")
            if text and not title and not re.search(rf"{_DAY}|{_FULL_DATE}", text, re.IGNORECASE):
                for i in over:
                    names[i].insert(0, text)
        below, reach = middle, 2.5
    return [" ".join(name) for name in names]


# ---------------------------------------------------------------------------
# Period and unit
# ---------------------------------------------------------------------------

_DAY = r"\d{1,2}[/\-.]\d{1,2}[/\-.](?:\d{4}|\d{2})\b"
_FULL_DATE = rf"{_MONTH}\s*\d{{1,2}}\s*,?\s*{_YEAR}"
_TO = r"\s*(?:-+|–|—|to|through|thru)\s*"
_PLAN = (r"(?:budget|plan|forecast|estimate|cost|expen[sd]|spending|schedule|program|proposed|projected|"
         r"recommended|operating|appropriation|contribution|allocation)\w*")

# Tried in order, from the clearest way to write a period to the least clear
_PERIODS = [
    rf"{_DAY}{_TO}{_DAY}",                                               # 01/01/88 TO 12/31/88
    rf"{_FULL_DATE}{_TO}{_FULL_DATE}",                                    # July 1, 2024 - June 30, 2025
    rf"\b{_MONTH}(?:\s+{_YEAR})?{_TO}{_MONTH}\s*[.,]?\s*{_YEAR}\b",       # January - December, 1989
    rf"(?:\d+\s+)?\b(?:period|year|quarter|months?)\s+(?:ended|ending)\s+(?:{_FULL_DATE}|{_DAY})",
    rf"\b(?:FY|fiscal(?:\s+year)?)\s*{_YEAR}(?:\s*[-–/]\s*(?:{_YEAR}|\d\d)\b)?",  # FY2024-2025
    rf"\b{_YEAR}\s*[-–/]\s*(?:{_YEAR}|\d\d)\b(?![-/])",                  # 1978-1979
    rf"\b(?:Q[1-4]|(?:first|second|third|fourth)\s+quarter),?\s+{_YEAR}\b",
    rf"(?<!\d, )(?<!\d )\b{_YEAR}\b(?=.*\b{_PLAN}\b)",                   # 1993 BUDGET REVISION
    rf"\b{_PLAN}\b.*?(?<!\d, )(?<!\d )\b({_YEAR})\b",                   # Proposed budget for 1993
    rf"^\W*({_YEAR})\W*$|\byear:?\s+({_YEAR})\b",                       # 1993, on a line of its own
    rf"\b(?:through|as of|month of)\s+{_MONTH}[\s,]*(?:\d{{1,2}}\s*,?\s*)?{_YEAR}\b",
    rf"\b{_MONTH}\s*,?\s*{_YEAR}\b",                                    # MAY, 1987
]

_UNITS = {
    "thousands": r"[$(]\s*[0O]{3}(?:'?s)?\b|[0OD]{2,}'?s?\W*\s+o\w*itted|\b(?:in|\$)\s*thousands|\bthousands of\b",
    "millions": r"\$\s?MM\b|\b(?:in|\$)\s*millions|\$\s+millions|\bmillions of\b",
    "billions": r"\bin\s+billions|\$\s+billions|\bbillions of\b",
    "lakhs": r"\bin\s+(?:₹\s*|Rs\.?\s*)?lakhs?\b|[₹(]\s*lakhs?\b",
    "crores": r"\bin\s+(?:₹\s*|Rs\.?\s*)?crores?\b|[₹(]\s*crores?\b",
}

# The period and unit are printed near the top of the page
_TOP_LINES = 25


def _top(text: str) -> List[str]:
    return [line.strip() for line in text.split("\n") if line.strip()][:_TOP_LINES]


def _makes_sense(period: str) -> bool:
    """Reject misread periods, such as "01/01/88 to 12/31/80" and "1993-18"."""
    whole_year = re.match(r"0?1/0?1/\d*(\d\d)\D+12/31/\d*(\d\d)$", period)
    two_years = re.search(r"(\d{4})\s*[-–/]\s*(?:\d\d)?(\d\d)$", period)
    if whole_year:
        return whole_year[1] == whole_year[2]
    return not two_years or 0 < (int(two_years[2]) - int(two_years[1])) % 100 < 10


def _period(lines: List[str]) -> Optional[str]:
    for pattern in _PERIODS:
        found = [next(filter(None, m.groups()), m.group(0))
                 for line in lines for m in re.finditer(pattern, line, re.IGNORECASE)]
        found = [f for f in found if _makes_sense(f)]
        if pattern == _PERIODS[0] and len({tuple(re.findall(r"\d+\b(?![/\-.]\d)", f)) for f in found}) > 1:
            continue  # each part of the page has its own dates
        if found:
            return " ".join(found[0].split())
    # Column names that are years, such as "1993  1995"
    for line in lines:
        if re.fullmatch(rf"\W*(?:{_YEAR}\W+)+{_YEAR}\W*", line):
            return " and ".join(sorted(set(re.findall(_YEAR, line))))
    # Or the only year on the page, if it isn't in a line with a day such as "May 5, 1988"
    text = "\n".join(line for line in lines if not re.search(rf"\b{_MONTH}\W*\d|{_DAY}", line, re.IGNORECASE))
    years = set(re.findall(rf"(?<![\w,.\-])({_YEAR})(?![\w,\-]|\.\d)", text))
    return years.pop() if len(years) == 1 else None


def find_period(texts: List[str]) -> Optional[str]:
    """Find the time a budget covers, or None. The day it was printed doesn't count.

    `texts` are readings of the same page. The period most of them agree on wins.
    """
    found = list(filter(None, (_period(_top(text)) for text in texts)))
    return Counter(found).most_common(1)[0][0] if found else None


def find_unit(texts: List[str]) -> Optional[str]:
    """Find a note such as "in thousands", which changes what every amount means."""
    tops = ["\n".join(_top(text)) for text in texts]
    return next((unit for unit, pattern in _UNITS.items()
                 if any(re.search(pattern, top, re.IGNORECASE) for top in tops)), None)


# ---------------------------------------------------------------------------
# The whole page
# ---------------------------------------------------------------------------

def read_table(readings: List[List[Word]]) -> Table:
    """Build a table from one or more readings of a page."""
    rows, pages = _collect(readings)
    rows = [row for row in rows if not all(c.is_year for c in row.cells)]  # column names, such as 1992 and 1993
    columns = _find_columns(rows)

    kept = []
    for row in rows:
        cells = [c for c in row.cells if _column_of(c, columns) is not None
                 or (row.kind in ("total", "grand") and len(c.looks) > 1 and _digits(c.amount) > 1
                     and abs(c.amount) >= 100)]
        if row.kind in ("total", "grand"):
            cells = _without_ratios(cells)
        if cells:
            kept.append(row._replace(cells=cells))
    headings = _headings(pages[0] if pages else [], kept, columns)
    percent = {i for i, name in enumerate(headings) if re.search(r"%|percent|\bpct\b", name, re.IGNORECASE)}
    if percent:
        kept = [row._replace(cells=[c for c in row.cells if _column_of(c, columns) not in percent]) for row in kept]
        kept = [row for row in kept if row.cells]
        headings = [name for i, name in enumerate(headings) if i not in percent]
        columns = [end for i, end in enumerate(columns) if i not in percent]

    texts = ["\n".join(" ".join(w.text for w in line) for line in lines) for lines in pages]
    for i in range(len(columns)):
        _find_cut_amounts([c for row in kept for c in row.cells if _column_of(c, columns) == i])
    kept = _find_groups(kept)
    return Table(texts, kept, columns, headings, _find_total(kept))


# ---------------------------------------------------------------------------
# Scans and digital files
# ---------------------------------------------------------------------------

def _readings(img: Image.Image) -> List[List[Word]]:
    """Read a scanned page three times: with macOS on a Mac, or else with Tesseract."""
    img = img.convert("L")
    if mac_reader.available():
        try:
            page = read_with_mac(img)
            return [page.words, *page.others]
        except RuntimeError as e:
            logger.warning(f"The Mac text reader failed, so Tesseract is used: {e}")

    turn, _ = read_upright(img)
    if turn:
        img = img.rotate(-turn, expand=True)
    clean = without_lines(img)
    scale = min(3, max(1, GOOD_SIZE / max(img.size)))

    def read(look: tuple) -> List[Word]:
        page, size, layout = look
        page = page.resize((round(page.width * size), round(page.height * size)), Image.LANCZOS)
        return [Word(w.text, w.x / size, w.y / size, w.w / size, w.h / size, w.sure) for w in ocr_words(page, layout)]

    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(read, ((clean, scale, 4), (img, scale, 11), (clean, 1.35 * scale, 6))))


def words_of_text(text: str) -> List[Word]:
    """Place the words of a text as if it were printed with letters of equal width."""
    lines = [line.split("\t") for line in text.split("\n")]
    # The cells of a table in a Word file are separated by tabs
    cells = [cell for line in lines if len(line) > 1 for cell in enumerate(line)]
    widths = {i: max(len(text) for j, text in cells if j == i) + 3 for i, _ in cells}
    printed = [
        line[0] if len(line) == 1 else line[0].ljust(widths[0])
        + "".join(cell.rjust(widths[i]) for i, cell in enumerate(line[1:], 1))
        for line in lines
    ]
    return [
        Word(m.group(), m.start(), 3 * number, len(m.group()), 1.5)
        for number, line in enumerate(printed) for m in re.finditer(r"\S+", line)
    ]


def line_up(words: List[Word]) -> List[Word]:
    """Move the amounts at the end of each line into columns, if they are not in columns yet."""
    rows, _ = _collect([words])
    columns = _find_columns(rows)
    cells = [c for row in rows for c in row.cells]
    if sum(any(abs(c.end - end) < 1 for end in columns) for c in cells) > 0.8 * len(cells):
        return words
    moved = []
    for line in _lines(words):
        amounts = _split_line(line)[1]
        last = 0
        while last < len(amounts) and line[-1 - last] is amounts[-1 - last]:
            last += 1
        for place, word in enumerate(reversed(line)):
            moved.append(word._replace(x=1000 - 30 * place - word.w) if place < last else word)
    return moved


def _is_table(table: Table) -> bool:
    """False for plain sentences and forms that happen to have a few numbers in them."""
    if table.total:
        return True
    good = [row for row in table.rows if row.name and len(row.name.split()) < 9 and any(c.sure for c in row.cells)]
    return len(good) > 3 and len(good) > 0.5 * len(table.rows)


def _as_grid(table: Table) -> Dict[str, list]:
    """The table as plain text: the column names, and each row with its name first."""
    rows = []
    for row in table.rows:
        line = [""] * len(table.columns)
        for cell in row.cells:
            place = min(range(len(line)), key=lambda i: abs(cell.end - table.columns[i]), default=None)
            if place is not None and not line[place]:
                line[place] = table.show(cell.amount) + ("" if cell.sure else " ?")
        rows.append([row.name or ("Total" if row is table.total else ""), *line])
    many = len(table.headings) > 1
    names = [name or (f"Amount {i}" if many else "Amount") for i, name in enumerate(table.headings, 1)]
    return {"columns": ["Item", *names], "rows": rows}


def read_budget(text: str, file_bytes: Optional[bytes] = None, filename: str = "") -> Dict[str, Any]:
    """Find the period, unit, final total and items of a budget. Only what is found is returned.

    An amount with a "?" after it was hard to read and should be checked on the page.
    """
    pages = scanned_pages(file_bytes, filename) if file_bytes else []
    if pages:
        tables = [read_table(_readings(page)) for page in pages]
        texts = [t for table in tables for t in table.texts] or [text]
        period, unit = find_period(tables[0].texts), find_unit(texts)
    else:
        layout = layout_text(file_bytes, filename) if file_bytes else ""
        tables = [read_table([line_up(words_of_text(layout or text))])]
        period, unit = find_period([text]), find_unit([text])

    budget: Dict[str, Any] = {}
    if period:
        budget["period"] = period
    if unit:
        budget["amounts_in"] = unit
    with_total = [table for table in tables if table.total]
    if with_total:
        table = with_total[-1]  # the final total is on the last page
        cells = table.total.cells
        named = len(cells) > 1 and any(table.headings)
        budget["total"] = [
            {"column": table.headings[place] if named and place is not None else "",
             "amount": table.show(cell.amount), "sure": cell.sure}
            for cell in cells for place in [_column_of(cell, table.columns)]
        ]
        budget["adds_up"] = all(cell.proven for cell in cells)
    grids = [_as_grid(table) for table in tables if _is_table(table)]
    if grids:
        budget["tables"] = grids
    return budget


def summary(budget: Dict[str, Any]) -> List[Tuple[str, str]]:
    """The main facts of a budget as short lines for people, without the tables."""
    facts = []
    if "period" in budget:
        facts.append(("Period", budget["period"]))
    if "amounts_in" in budget:
        facts.append(("Amounts are in", budget["amounts_in"]))
    if "total" in budget:
        for part in budget["total"]:
            label = f"Total, {part['column']}" if part["column"] else "Total"
            facts.append((label, part["amount"] + ("" if part["sure"] else " ?")))
        facts.append(("Check", "The amounts add up to this total" if budget["adds_up"]
                      else "No items were found that add up to this total, so please check it"))
    return facts
