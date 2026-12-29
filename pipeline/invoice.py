"""
DocuMind AI - Invoice Reader Module
Finds the invoice number and the total on a scanned page, using where each word sits.

On a scan, a value is often under its label or far to the right of it, so plain
text loses the link between the two. Word positions keep it. The total is then
checked by adding up the amounts on the page.
"""

import logging
import re
from decimal import Decimal
from typing import Any, Callable, Dict, List, Optional, Tuple

from PIL import Image

from . import mac_reader
from .india import amounts_in_words
from .budget import Cell, Row, amounts_above, as_money, line_up, prove, read_table, show, words_of_text
from .dates import vote
from .items import find_items
from .page import (
    MIN_SURE, Word, in_column, is_text, is_word, join_amounts, join_words, phrase_from, read_with_mac,
    read_with_tesseract, to_the_right
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Invoice number
# ---------------------------------------------------------------------------

# "No." and the ways OCR misreads it, such as "N°", "NC." and "AC."
_NO = r"[NAM][O0CQoe°º]?[.,:]*|N[Rr][.,:]*|[#№]|N[Oo]\..*"
_DATE = r"\d{1,4}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{1,2}[/\-](?:\d{2}|(?:19|20)\d{2})"

_MONTH = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*[.,]?$|^\d{1,2},?$"

# "Invoice" in English, German, Dutch and French
_INVOICE = ("INVOICE", "RECHNUNG", "FAKTUUR", "FACTURE")


def _as_number(text: str) -> Optional[str]:
    """Return a cleaned invoice number, or None if the text doesn't look like one."""
    text = text.strip(" .,:;#|_'\"()[]{}*=~-—‘’“”»")
    text = re.sub(r"^\$(?=\d{3,}$)", "S", text)   # S1540
    text = re.sub(r"^[Oo](?=\d{3,}$)", "0", text)  # 01790
    if not re.fullmatch(r"[A-Za-z]{0,5}[\-/]?\d[A-Za-z0-9/.\-]*", text):
        return None
    if sum(c.isdigit() for c in text) < 3 or len(text) > 15 or re.fullmatch(_DATE, text):
        return None
    if re.search(r"\d,\d|\.\d{2}$", text):  # an amount
        return None
    if re.fullmatch(r"\d{5}-\d{4}|\d{3}-\d{3}-\d{4}", text):  # a US postcode or phone number
        return None
    return text.upper()


def _just_left(words: List[Word], word: Word, reach: float) -> Optional[Word]:
    """The nearest word to the left on the same line, up to `reach` letter heights away."""
    left = [w for w in words if -0.5 * word.h <= word.x - w.right < reach * word.h
            and abs(w.middle - word.middle) <= 0.7 * max(w.h, word.h)]
    return max(left, key=lambda w: w.right, default=None)


def _belongs_elsewhere(words: List[Word], value: Word, label: List[Word]) -> bool:
    """True if this number is part of something else: "VAT No. 77", "May 5, 1986", "239 1369 50"."""
    left = _just_left(words, value, 3)
    if left is None or left in label:
        return False
    if re.fullmatch(r"(?:19|20)\d\d", value.text) and re.search(_MONTH, left.text, re.IGNORECASE):
        return True
    if is_word(left, "NO", "NUMBER", "DATE", "BOX") or left.text.endswith((":", "#")):
        return True
    first, last = min(w.x for w in label), max(w.right for w in label)
    if first < value.x + value.w / 2 < last:  # right under its label, in a table
        return False
    return value.x - left.right < value.h and re.fullmatch(r"\d+,?|[A-Za-z]{3,9}", left.text) is not None


def find_invoice_number(words: List[Word], confirm: Callable = None) -> Optional[str]:
    """Find the number next to, under or above a label such as "Invoice No.".

    `confirm(word, read)` looks at a word again and returns its value, or None.
    """
    def usable(word: Word) -> bool:
        return confirm is not None or word.sure >= MIN_SURE

    found = []
    for word in words:
        if is_word(word, "NUMBER") or re.fullmatch(_NO, word.text):
            found += _number_without_invoice(words, word)
        if not is_word(word, *_INVOICE, "INV", "BILL"):
            continue
        phrase = phrase_from(words, word)
        after = phrase[1:3]
        if after and (is_word(after[0], "NUMBER", "NUM", "NBR") or re.fullmatch(_NO, after[0].text)):
            label, penalty = join_words(phrase[:2]), 0
        elif "#" in word.text or (after and re.match(r"#.*\d", after[0].text)):
            label, penalty = word, 0
        elif is_word(word, *_INVOICE) and not (after and is_text(after[0])):
            label, penalty = word, 8  # only the word "Invoice"
        else:
            continue

        # "Invoice #806262" is read as two words, with the number inside the label
        inside = _as_number(re.sub(r"^.*?[#:]", "", label.text)) if re.search(r"[#:]", label.text) else None
        if inside:
            found.append((penalty, inside, next(w for w in reversed(phrase[:2]) if re.search(r"\d", w.text))))
        for near in to_the_right(words, label, slack=1.6)[:4]:
            number = _as_number(near.text)
            if number and usable(near) and not _belongs_elsewhere(words, near, phrase):
                gap = (near.x - label.right + 4 * abs(near.middle - label.middle)) / label.h
                if gap < 15:
                    found.append((penalty + gap / 3, number, near))
            if is_text(near) and abs(near.middle - label.middle) < 0.7 * label.h:
                break  # another label starts here
        # Digits beside the label are the value, even if we can't read them
        beside = [w for w in to_the_right(words, label) if w not in phrase[:2]
                  and w.x - label.right < 3 * label.h and re.search(r"\d", w.text)]
        if beside:
            continue
        for down, extra, reach in ((True, 1, 5), (False, 3, 3)):
            if penalty and not down:
                continue
            for near in in_column(words, label, down)[:3]:
                distance = abs(near.middle - label.middle) / label.h
                number = _as_number(near.text)
                if penalty and (distance > 3 or not _is_alone(words, near)):
                    continue  # "Invoice" above "123 Business Avenue"
                if (number and distance < reach and usable(near)
                        and not _belongs_elsewhere(words, near, phrase[:2])):
                    aside = abs(near.x + near.w / 2 - label.x - label.w / 2) / label.h
                    found.append((penalty + extra + distance + aside / 3, number, near))
    if not found:
        return None
    _, number, word = min(found, key=lambda f: f[0])
    if not confirm:
        return number
    return confirm(word, lambda text: _as_number(re.sub(r"^.*?[#:]", "", text)))


def _is_alone(words: List[Word], word: Word) -> bool:
    """True if nothing else is printed close to this word on its line."""
    return not any(w is not word and abs(w.middle - word.middle) <= 0.7 * max(w.h, word.h)
                   and w.x - word.right < 2 * word.h and word.x - w.right < 2 * word.h for w in words)


def _number_without_invoice(words: List[Word], label: Word) -> list:
    """Find a number whose label, such as "No.", doesn't have the word "Invoice" beside it."""
    above = [w for w in in_column(words, label, down=False) if label.middle - w.middle < 2 * label.h]
    if is_word(label, "NUMBER") and any(is_word(w, *_INVOICE) for w in above):
        # A small table: the heading "Invoice", then "Date" and "Number", then the values
        under = [w for w in in_column(words, label)[:1] if w.middle - label.middle < 5 * label.h]
        return [(2, number, w) for w in under for number in [_as_number(w.text)] if number]

    # "No. 1380850" by itself
    if _just_left(words, label, 1.5):
        return []
    # The sign "Nº" is printed on numbered invoices. "No." needs the word "Invoice" on the page.
    if not re.search(r"[º°№]", label.text) and not any(is_word(w, *_INVOICE) for w in words):
        return []
    above = [w for w in in_column(words, label, down=False) if label.middle - w.middle < 3 * label.h]
    if any(is_word(w, "ORDER", "PURCHASE", "ACCOUNT", "CUSTOMER", "CONTRACT") for w in above):
        return []
    for near in to_the_right(words, label)[:1]:
        number = _as_number(near.text)
        if number and len(number) > 3 and near.x - label.right < 6 * label.h:
            return [(9, number, near)]
    return []


# ---------------------------------------------------------------------------
# Total
# ---------------------------------------------------------------------------

def _as_amount(text: str, strict: bool = False) -> Optional[str]:
    """Return an amount such as "1,622.88", or None.

    With `strict`, a number needs cents or a currency sign: 13,850 is not enough.
    """
    text = text.strip(" |:;'\"()[]{}*=~_—‘’“”")
    text = re.sub(r"^[^\d$£€₹]*(?:[.\-]{2,}|…)(?=[\d$£€₹])", "", text)  # dots or dashes before the amount
    text = re.sub(r"(?<=\.\d\d)net$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^\S*\*\S*?S?(?=\d)|^S(?=\d)", "$", text)  # "*****$155,478.50" on a cheque
    money = re.match(r"(?:US)?[$£€₹]", text)
    text = re.sub(r"^(?:US)?[$£€₹]\s*", "", text)
    text = re.sub(r"(?:CR|DR|[\-.,]+)$", "", text)
    text = re.sub(r"(?<=\d)[:+](?=\d{3})", ",", text)  # a faint comma
    if re.fullmatch(r"(?:\d{1,3}(?:[,.]\d{3})+|\d+)[.,]\d{2}", text):
        return re.sub(r"[.,]", "", text[:-3]) + "." + text[-2:]
    if re.fullmatch(r"\d{1,3}(?:,\d{3})+", text) and not (strict and not money):
        return text.replace(",", "")
    if money and re.fullmatch(r"\d{2,}", text):
        return text
    return None


# What may follow "Total" for it to still be the final total
_FINAL = ("DUE", "AMOUNT", "PAYABLE", "BALANCE", "INVOICE", "BILL", "USD", "NOW", "THIS", "TO", "PAY", "NET", "OWED", "OWING", "FOR")


# "Total cartons" is not an amount of money
_NOT_MONEY = r"cartons?|cases|units|hours|hrs|qty|quantity|pieces|pages|copies|inches"


def _total_label(words: List[Word], start: Word):
    """If a total label starts here, return (its box, how sure we are)."""
    text = [start]
    for word in phrase_from(words, start)[1:5]:
        if re.fullmatch(r"[\W\d_]*\d[\W\d_]*", word.text):  # the label ends where its value begins
            break
        if is_text(word):
            text.append(word)
    nxt = text[1:]

    def then(*names):
        return any(is_word(w, *names) for w in nxt[:3])

    if is_word(start, "TOTAL", "TOTALS", "TOTAAL"):
        before = [w for w in words if 0 <= start.x - w.right < 2 * start.h
                  and abs(w.middle - start.middle) <= 0.7 * start.h]
        if any(is_word(w, "SUB") for w in before):
            return None
        under = [w for w in in_column(words, start) if w.middle - start.middle < 2 * start.h]
        if any(re.fullmatch(_NOT_MONEY, w.text, re.IGNORECASE) for w in under):
            return None  # the heading "Total", and "inches" on the line below
        if any(len(w.text) > 2 and is_text(w) and not is_word(w, "GRAND", "INVOICE", "FINAL", "NET", "THE") for w in before):
            return start, 1  # "Page total", "Work code totals"
        if not nxt:
            return start, 2
        if is_word(nxt[0], *_FINAL):
            return join_words(text[:3]), 3 if then("DUE", "PAYABLE", "BILL", "PAY", "INVOICE") else 2
        return join_words(text[:2]), 1  # "Total advertising", "Total hours"
    if is_word(start, "AMOUNT", "BALANCE", "NET") and then("DUE", "PAYABLE", "OWED"):
        return join_words(text[:3]), 3
    if is_word(start, "NET") and then("AMOUNT", "INVOICE"):
        return join_words(text[:4]), 2.5 if then("AFTER", "INVOICE") else 2.2
    if is_word(start, "INVOICE") and nxt and is_word(nxt[0], "AMOUNT", "VALUE"):
        return join_words(text[:2]), 2.5
    if is_word(start, "PAY") and then("AMOUNT"):
        return join_words(text[:3]), 3
    return None


def find_total(words: List[Word], confirm: Callable = None) -> Optional[str]:
    """Find the final total, or None if the page doesn't make it clear.

    `confirm` works as in find_invoice_number().
    """
    def read(word: Word) -> Optional[str]:
        usable = confirm is not None or word.sure >= MIN_SURE
        return _as_amount(word.text.replace(" ", "")) if usable else None

    words = join_amounts(words)
    found, unread = [], False
    for word in words:
        label = _total_label(words, word)
        if not label:
            continue
        box, sure = label
        on_line = to_the_right(words, box, slack=0.9)
        value = next(filter(read, reversed(on_line)), None) or _split_cents(on_line)
        if value is None and sure > 1:
            under = [w for w in in_column(words, box) if read(w)]
            unread = unread or (sure >= 2 and any(re.search(r"\d.*\d", w.text) for w in on_line))
            value = under[0] if under and under[0].middle - box.middle < 4 * max(under[0].h, box.h) else None
            if value and any(w.middle - value.middle < 5 * value.h for w in under[1:]
                             if w.middle - value.middle > 0.7 * value.h):
                value = None  # the label is the heading of a whole column
            unread = unread or (value is None and sure == 3)
            sure -= 0.6
        if value is not None and float(read(value)) > 0:
            found.append((sure, box.y, value))
    if found:
        sure, _, value = max(found, key=lambda f: f[:2])
        if sure >= 1.4:
            return _confirmed(value, confirm)
    if unread:  # the page names the amount to pay, but we can't read it
        return None

    value = _unlabelled_total(words)
    return _confirmed(value, confirm) if value else None


# Lines that are taken off, such as "Less discount 50.00"
_TAKEN_OFF = r"discount|less\b|credit|allowance|commission|deposit|paid|korting|remise"

def check_total(readings: List[List[Word]], total: Optional[str]) -> Tuple[Optional[str], Optional[bool]]:
    """Check a total by adding up the amounts on the page.

    `readings` are readings of the same page, with the best one first. Returns
    the total, and True if the amounts add up to it, False if the subtotal and the
    lines after it give something else, or None if there is nothing to add up.

    A better total may be returned. With no total, one that was hard to read is
    accepted if the amounts prove it.
    """
    table = read_table(readings)
    guess = total or find_total(readings[0])
    if (guess is None and table.total and table.total.cells[-1].parts
            and not re.search(_NOT_MONEY, table.total.name, re.IGNORECASE)):
        guess = str(abs(table.total.cells[-1].amount))
    if guess is None:
        return None, None

    amount, rows, proven, at = Decimal(guess), table.rows, False, None
    for i, row in enumerate(rows):
        for cell in row.cells:
            here = amount in map(abs, cell.looks)
            at = (i, cell) if here else at
            if not (here or proven or total) or not cell.parts and not prove(cell, amounts_above(rows, i, cell)):
                continue
            # "Total 411.65, charge 8.23, to pay 419.88": the last sum is the real total
            goes_on = amount in [abs(part.amount) for part in cell.parts] and abs(cell.amount) > amount
            if here or goes_on:
                amount, proven = abs(cell.amount), True
    if proven:
        return str(amount), True
    return total, _agrees_with_subtotal(rows, *at) if total and at else None


def _agrees_with_subtotal(rows: List[Row], index: int, total: Cell) -> Optional[bool]:
    """Compare a total with the subtotal above it and the lines between them.

    Returns None if there is no subtotal, or if one of the amounts is not sure.
    """
    lines = []
    for row in reversed(rows[:index]):
        cell = next((c for c in row.cells if total.same_column(c)), None)
        if cell is None:
            continue
        lines.append((row, cell))
        if row.kind == "part":
            break
    if len(lines) < 2 or lines[-1][0].kind != "part" or not all(c.sure for _, c in lines) or not total.sure:
        return None
    return total.amount == sum(
        -abs(c.amount) if re.search(_TAKEN_OFF, row.name, re.IGNORECASE) else c.amount for row, c in lines)


def _confirmed(word: Word, confirm: Optional[Callable]) -> Optional[str]:
    if confirm and " " not in word.text:  # "$395 00" is already joined from two columns
        return confirm(word, _as_amount)
    return _as_amount(word.text.replace(" ", ""))


def _in_sentence(words: List[Word], amount: Word) -> bool:
    """True for amounts such as "$125 per day", which are not totals."""
    line = [w for w in words if w is not amount and w.sure > 60 and is_text(w)
            and abs(w.middle - amount.middle) <= 0.7 * max(w.h, amount.h)]
    return any(-2 <= w.x - amount.right < 2 * amount.h or -2 <= amount.x - w.right < 1.5 * amount.h
               for w in line)


def _unlabelled_total(words: List[Word]) -> Optional[Word]:
    """With no label, accept the largest amount if it is the last one in its column."""
    for strict, least in ((True, MIN_SURE), (False, 75)):
        amounts = [
            (float(a), w) for w in words if w.sure >= least for a in [_as_amount(w.text, strict)]
            if a and not _in_sentence(words, w)
        ]
        if not amounts:
            continue
        value, largest = max(amounts, key=lambda x: (x[0], x[1].middle))
        # Any number below it may be the real total, even one we could not read
        below = any(re.search(r"\d{2}", w.text) and not re.search(r"[A-Za-z]", w.text) and w.right > largest.x and w.x < largest.right
                    and 0.7 < (w.middle - largest.middle) / largest.h < 5 for w in words)
        return largest if value > 0 and not below else None
    return None


def _split_cents(line: List[Word]) -> Optional[Word]:
    """Read "$ 395 00", where a printed line separates the cents."""
    for dollars, cents in zip(line, line[1:]):
        before = [w for w in line if w.right <= dollars.x + 2]
        if (dollars.sure >= MIN_SURE and re.fullmatch(r"\d{1,3}(?:,?\d{3})*", dollars.text)
                and re.fullmatch(r"\d{2}", cents.text) and cents.x - dollars.right < 3 * dollars.h
                and any(re.search(r"[$£€₹]", w.text) for w in before)):
            return join_words([dollars, cents])._replace(text=f"{dollars.text} .{cents.text}", sure=dollars.sure)
    return None


# ---------------------------------------------------------------------------
# The whole invoice
# ---------------------------------------------------------------------------

def read_page(img: Image.Image) -> Dict[str, Any]:
    """Return the "number", "total", "adds_up", "date" and "items" of one scanned page.

    Each is None or empty if not found. On a Mac, macOS reads the page first and Tesseract
    looks for what is still missing. On other computers, Tesseract does all of it.
    """
    img = img.convert("L")
    readers = [read_with_mac] if mac_reader.available() else []
    readers.append(read_with_tesseract)

    number = total = adds_up = date = None
    items: List[Dict[str, str]] = []
    for i, reader in enumerate(readers, 1):
        try:
            page = reader(img)
        except Exception as e:
            if i == len(readers) and not (number or total):
                raise
            logger.warning(f"One of the text readers failed: {e}")
            continue
        number = number or find_invoice_number(page.words, page.confirm)
        if not total:
            total, adds_up = check_total(page.readings, find_total(page.words, page.confirm))
        date = date or vote(page.readings)
        items = items or find_items(read_table(page.readings), Decimal(total) if total else None)
        if number and total and date:
            break
    return {"number": number, "total": total, "adds_up": adds_up, "date": date, "items": items}


def read_invoice(pages: List[Image.Image]) -> Dict[str, Any]:
    """Find the invoice number, date and total on scanned pages. Only what is found is returned.

    "adds_up" is True if the amounts on the page add up to the total, and False if
    the subtotal and the lines after it give something else.
    """
    found: Dict[str, Any] = {}
    items: List[Dict[str, str]] = []
    for picture in pages:
        page = read_page(picture)
        if page["number"]:
            found.setdefault("invoice_number", page["number"])
        if page["date"]:
            found.setdefault("invoice_date", page["date"])
        if page["total"]:  # the final total is on the last page
            found.pop("adds_up", None)
            found["total_amount"] = show(Decimal(page["total"]))
            if page["adds_up"] is not None:
                found["adds_up"] = page["adds_up"]
        items += page["items"]
    if items:
        found["items"] = items
    return found


def check_text(text: str, total: str) -> Dict[str, Any]:
    """Check the total of an invoice that is not a scan. Returns "total_amount", "adds_up" and "items"."""
    amount = as_money(total)
    if amount is None:
        return {}
    words = line_up(words_of_text(text))
    better, adds_up = check_total([words], str(amount))
    items = find_items(read_table([words]), Decimal(better or amount))
    checked: Dict[str, Any] = {"items": items} if items else {}
    if adds_up is not None:
        changed = Decimal(better) != amount
        checked.update(total_amount=show(Decimal(better)) if changed else total, adds_up=adds_up)
    return checked


def compare_with_words(found: Dict[str, Any], text: str) -> Dict[str, Any]:
    """Compare the total with an amount in words, such as "Rupees Two Thousand Only".

    Returns what changes: "matches_words", and a "total_amount" if the words show a
    better one. Tax may be written in words too, so the biggest amount counts.
    """
    said = amounts_in_words(text)
    if not said:
        return {}
    total = as_money(found.get("total_amount") or "")
    if total is not None and any(abs(total - amount) < 1 for amount in said):  # often rounded
        return {"matches_words": True}
    amount = max(said)
    in_digits = amount in {as_money(number) for number in re.findall(r"\d[\d,]*(?:\.\d\d)?", text)}
    if total is None or (in_digits and not found.get("adds_up")):
        indian = bool(re.search(r"₹|\b(?:INR|Rs|Rupees|Lakhs?)\b|\d,\d\d,\d{3}", text, re.IGNORECASE))
        better = {"total_amount": show(amount.quantize(Decimal("0.01")), indian)}
        if in_digits:
            better["matches_words"] = True
            if "adds_up" in found:
                better["adds_up"] = None  # that was about the other amount
        return better
    return {"matches_words": False}


def summary(found: Dict[str, Any]) -> List[Tuple[str, Any]]:
    """The details of an invoice as short lines for people, without the items."""
    facts = [(name, value) for name, value in found.items() if name not in ("adds_up", "matches_words", "items", "total_is_guess")]
    if found.get("total_is_guess"):
        facts.append(("total_check", "This total was hard to read, so please check it"))
    if "matches_words" in found:
        facts.append(("total_in_words", "The amount in words is the same" if found["matches_words"] else
                      "The amount in words is different, so please check it"))
    if found.get("adds_up") is not None:
        facts.append(("total_check", "The amounts add up to this total" if found["adds_up"] else
                      "The subtotal and the lines after it do not add up to this total, so please check it"))
    return facts
