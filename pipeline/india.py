"""
DocuMind AI - Indian Documents Module
Amounts written in words, and the numbers used for tax and banks in India.

Both can prove that something was read correctly. An amount in words must be the
same as the amount in digits, and the last letter of a GSTIN must fit the others.
"""

import re
import unicodedata
from difflib import get_close_matches
from decimal import Decimal
from itertools import product
from typing import List, Optional, Tuple

# ---------------------------------------------------------------------------
# Amounts in words
# ---------------------------------------------------------------------------

_SMALL = {name: value for value, name in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split()
)}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "ninty": 90,
}
_BIG = {
    "thousand": 10**3, "lakh": 10**5, "lakhs": 10**5, "lac": 10**5, "lacs": 10**5,
    "million": 10**6, "crore": 10**7, "crores": 10**7, "billion": 10**9,
}
# Hindi has its own word for every number up to 99. Different spellings are split by "/".
_HINDI = (
    "एक दो तीन चार पांच/पाँच छह/छः/छ/छे सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह/पन्द्रह सोलह सत्रह अठारह/अट्ठारह उन्नीस बीस "
    "इक्कीस बाईस/बाइस तेईस/तेइस चौबीस पच्चीस छब्बीस सत्ताईस/सत्ताइस अट्ठाईस/अट्ठाइस/अठाईस उनतीस/उन्तीस तीस "
    "इकतीस/इकत्तीस बत्तीस तैंतीस/तेंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस/उन्तालीस चालीस "
    "इकतालीस बयालीस/ब्यालीस तैंतालीस/तेंतालीस चौवालीस/चवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
    "इक्यावन बावन तिरपन/तिरेपन चौवन/चौअन पचपन छप्पन सत्तावन अट्ठावन/अठावन उनसठ साठ "
    "इकसठ बासठ तिरसठ/तिरेसठ चौंसठ/चौसठ पैंसठ छियासठ सड़सठ/सरसठ अड़सठ/अरसठ उनहत्तर/उनत्तर सत्तर "
    "इकहत्तर/इकत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी/उन्यासी अस्सी "
    "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी/सतासी अट्ठासी/अठासी नवासी नब्बे "
    "इक्यानवे/इक्यानबे बानवे/बानबे तिरानवे/तिरानबे चौरानवे/चौरानबे पंचानवे/पंचानबे/पचानवे छियानवे/छियानबे "
    "सत्तानवे/सत्तानबे अट्ठानवे/अट्ठानबे निन्यानवे/निन्यानबे"
)


def _without_dots(text: str) -> str:
    """Leave out the dot under some Hindi letters. "हज़ार" and "हजार" are the same word."""
    return unicodedata.normalize("NFD", text).replace("\u093c", "")


for _value, _spellings in enumerate(_without_dots(_HINDI).split(), 1):
    _SMALL.update(dict.fromkeys(_spellings.split("/"), _value))
_BIG.update({"हजार": 10**3, "लाख": 10**5, _without_dots("करोड़"): 10**7})
_HUNDRED = {"hundred", "सौ"}
_AND = {"and", "-", ",", "और", "एवं"}
_ONLY = {"only", "मात्र", "केवल"}

_MONEY = {"रुपये", "रुपए", "रूपये", "रूपए", "रुपया", "रु", "rupees", "rupee", "rs", "inr", "dollars", "dollar", "usd", "euros", "euro", "eur", "pounds", "gbp"}
_CENTS = {"paise", "paisa", "cents", "cent", "पैसे", "पैसा"}
_NAMES = [*_SMALL, *_TENS, *_BIG, *_HUNDRED]


def _read_number(words: List[str], at: int) -> Tuple[Optional[int], int]:
    """Read the number that starts at this word. Returns it, or None, and where it ends.

    It stops where the words no longer make one number, as in "seventy five and fifty".
    """
    total = part = 0       # "one lakh | two hundred five"
    last_big = room = None  # `room`: the next small word must be below this
    start = end = at
    while at < len(words):
        word = words[at]
        if word in _AND and end > start:
            at += 1
            continue
        if word in _SMALL or word in _TENS:
            value = _SMALL.get(word, _TENS.get(word))
            if room is not None and value >= room:
                break
            part += value
            room = 10 if word in _TENS else 0
        elif word in _HUNDRED and part < 100 and end > start:
            part *= 100
            room = 100
        elif word in _BIG and end > start:
            size = _BIG[word]
            if last_big and size >= last_big:
                total = (total + part) * size  # "two thousand crore"
            else:
                total += part * size
            part, last_big, room = 0, size, None
        else:
            break
        at += 1
        end = at
    return (total + part, end) if end > start else (None, start)


def amounts_in_words(text: str) -> List[Decimal]:
    """Find amounts such as "Rupees One Lakh Two Thousand and Fifty Paise Only".

    It must be written as on a bill or a cheque: after a currency, before "only", or
    with cents. "They raised three million dollars" is just a sentence.
    """
    words = re.findall(r"\d\d/100|\d\d(?= cents)|[a-z]+|[\u0900-\u0963\u0970-\u097f]+|\S", _without_dots(text.lower()))
    found, at, last_end = [], 0, None
    while at < len(words):
        number, end = _read_number(words, at)
        if number is None:
            at += 1
            continue
        if words[end:end + 1] and words[end] in _CENTS:
            # "Five hundred and fifty paise" is 500.50
            split = next((i for i in range(end - 1, at, -1) if words[i] in ("and", "और", "एवं")), None)
            if split:
                number, end = _read_number(words[:split], at)
        before = [w for w in words[max(0, at - 3):at] if w not in (".", ":", "(", ")", "-")]
        after = words[end:end + 1]
        currency_after = bool(after) and after[0] in _MONEY
        after_that = words[end + currency_after:end + currency_after + 1]
        is_money = bool(before and before[-1] in _MONEY) or (set(after_that) & _ONLY and number >= 100)
        # On a scan, "eighty thousand four hundred" can begin with "bighty". Without
        # that word the amount would be wrong.
        is_broken = bool(before) and bool(get_close_matches(before[-1], _NAMES, 1, 0.7))

        # "... and fifty paise", "... and paise fifty" or "... and 50/100"
        cents, next_word = 0, end
        while next_word < len(words) and words[next_word] in _MONEY | _AND | {"&"}:
            next_word += 1
        if next_word < len(words) and re.match(r"\d\d", words[next_word]):  # 50/100 or 50 cents
            cents, end, is_money = int(words[next_word][:2]), next_word + 1, True
        else:
            named_first = next_word < len(words) and words[next_word] in _CENTS
            value, stop = _read_number(words, next_word + named_first)
            named_after = stop < len(words) and words[stop] in _CENTS
            if value is not None and value < 100 and (named_first or named_after):
                cents, end, is_money = value, stop + (not named_first), True
        # "One two three rupees" is spelled digit by digit, so it isn't an amount
        if is_money and not is_broken and at != last_end and number + cents > 0:
            found.append(Decimal(number) + Decimal(cents) / 100)
        at = last_end = end
    return found


# ---------------------------------------------------------------------------
# Tax and bank numbers
# ---------------------------------------------------------------------------

_LETTERS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_TO_DIGIT = str.maketrans("OQDILZSBG", "000112586")
_TO_LETTER = str.maketrans("0125868", "OIZSBGB")
_ALIKE = {"0": "0O", "O": "O0", "1": "1I", "I": "I1", "2": "2Z", "Z": "Z2", "5": "5S", "S": "S5", "8": "8B", "B": "B8"}


def is_gstin(number: str) -> bool:
    """True if the last character fits the 14 before it."""
    if not re.fullmatch(r"\d\d[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", number):
        return False
    total = 0
    for place, letter in enumerate(number[:14]):
        value = _LETTERS.index(letter) * (1 + place % 2)
        total += value // 36 + value % 36
    return _LETTERS[-total % 36] == number[14]


def _repair_gstin(number: str) -> Optional[str]:
    """Undo mix-ups such as O and 0. Returns None if the last character doesn't fit then."""
    fixed = "".join(
        number[a:b].translate(table)
        for a, b, table in ((0, 2, _TO_DIGIT), (2, 7, _TO_LETTER), (7, 11, _TO_DIGIT), (11, 12, _TO_LETTER))
    )
    fits = [
        fixed + a + "Z" + c
        for a, c in product(_ALIKE.get(number[12], number[12]), _ALIKE.get(number[14], number[14]))
        if is_gstin(fixed + a + "Z" + c)
    ]
    return fits[0] if len(fits) == 1 else None


def find_numbers(text: str) -> List[str]:
    """Find GSTIN, PAN and IFSC numbers, such as "GSTIN 27AAPFU0939F1ZV".

    A GSTIN with a "?" was misread, or is written wrongly in the document.
    """
    found = []
    for match in re.finditer(r"(?<![A-Z0-9])[0-9OQDILZSBG]{2}[A-Z0-9]{13}(?![A-Z0-9])", text):
        number = match.group()
        if is_gstin(number):
            found.append(f"GSTIN {number}")
        elif number[13] in "Z2":
            labelled = re.search(r"GST[A-Z/ ]*(?:No)?[^A-Za-z0-9]*$", text[max(0, match.start() - 30):match.start()], re.I)
            repaired = _repair_gstin(number)
            if repaired:
                found.append(f"GSTIN {repaired}")
            elif labelled:
                found.append(f"GSTIN {number}?")
    found += [f"PAN {number}" for number in re.findall(r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b", text)]
    found += [f"IFSC {number}" for number in re.findall(r"\bIFSC?\b[^\n]{0,15}?\b([A-Z]{4}0[A-Z0-9]{6})\b", text)]
    return list(dict.fromkeys(found))
