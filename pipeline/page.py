"""
DocuMind AI - Page Reader Module
Reads the words of a scanned page and where they are. Invoices and budgets use it.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, NamedTuple, Optional

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from . import mac_reader
from .parser import get_tesseract


logger = logging.getLogger(__name__)

# A value the OCR is less sure of than this needs two matching second looks.
# No answer beats a wrong one.
MIN_SURE = 35


class Word(NamedTuple):
    """One word on the page. x and y are the top left corner, in pixels."""
    text: str
    x: float
    y: float
    w: float
    h: float
    sure: float = 100  # how sure the OCR is, from 0 to 100

    @property
    def right(self):
        return self.x + self.w

    @property
    def middle(self):
        return self.y + self.h / 2


# ---------------------------------------------------------------------------
# Reading words that OCR got slightly wrong
# ---------------------------------------------------------------------------

def letters_of(text: str) -> str:
    """The letters of a label, with digits that OCR confuses with letters put right."""
    return re.sub(r"[^A-Z]", "", text.upper().translate(str.maketrans("0158", "OISB")))


def is_text(word: Word) -> bool:
    """True for real words, and False for numbers, amounts and stray marks."""
    letters = len(re.findall(r"[A-Za-z]", word.text))
    return letters > 1 and letters > sum(c.isdigit() for c in word.text)


def is_word(word: Word, *names: str) -> bool:
    """True if the word is one of the names. Long names may have one or two wrong letters."""
    got = letters_of(word.text)
    return any(got == name or nearly(got, name) for name in names)


def nearly(a: str, b: str) -> bool:
    allowed = 2 if len(b) >= 7 else 1 if len(b) >= 5 else 0
    if abs(len(a) - len(b)) > allowed or not allowed:
        return False
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        last, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            last, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, last + (x != y))
    return row[-1] <= allowed


def merge(readings: List[List[Word]]) -> List[Word]:
    """Join several readings of one page. Where they differ, the surest word wins."""
    kept: List[Word] = []
    for word in sorted((w for r in readings for w in r), key=lambda w: (-w.sure, -len(w.text))):
        same_place = any(
            min(word.right, k.right) - max(word.x, k.x) > 0.3 * min(word.w, k.w)
            and min(word.y + word.h, k.y + k.h) - max(word.y, k.y) > 0.3 * min(word.h, k.h)
            for k in kept
        )
        if not same_place:
            kept.append(word)
    return kept


def join_amounts(words: List[Word]) -> List[Word]:
    """Join amounts that were read in two parts, such as "$5," and "384.03"."""
    joined = list(words)
    for right in words:
        if not re.fullmatch(r"\d{3}(?:[.,]\d{2})?|[.,]?\d{2}", right.text):
            continue
        cents = len(right.text) < 4 and not re.fullmatch(r"\d{3}", right.text)
        for left in joined:
            gap = right.x - left.right
            if (left is not right and -2 <= gap < 0.8 * right.h
                    and abs(left.middle - right.middle) < 0.5 * right.h
                    and re.fullmatch(
                        r"[$£€₹]?(?:[\d,]*\d[.,]|\d{1,3}(?:,\d{3})+)" if len(right.text) < 4
                        else r"[$£€₹]?\d{1,3}[.,]?", left.text)):
                together = left.text[-1].isdigit() and right.text[0].isdigit()
                mark = "" if not together else "." if cents else ","
                both = join_words([left, right])._replace(
                    text=left.text + mark + right.text,
                    sure=min(left.sure, right.sure))
                joined = [w for w in joined if w is not left and w is not right] + [both]
                break
    return joined


# ---------------------------------------------------------------------------
# Where words are
# ---------------------------------------------------------------------------

def to_the_right(words: List[Word], start: Word, slack: float = 0.7) -> List[Word]:
    """Words on the same line as `start`, from left to right."""
    return sorted(
        (w for w in words if w.x >= start.right - 2
         and abs(w.middle - start.middle) <= slack * max(w.h, start.h)),
        key=lambda w: w.x,
    )


def phrase_from(words: List[Word], start: Word) -> List[Word]:
    """`start` and the words that follow it with normal spaces between."""
    phrase = [start]
    for word in to_the_right(words, start):
        if word.x - phrase[-1].right > 2 * start.h:
            break
        phrase.append(word)
    return phrase


def join_words(words: List[Word]) -> Word:
    x, y = min(w.x for w in words), min(w.y for w in words)
    return Word(" ".join(w.text for w in words), x, y,
                max(w.right for w in words) - x, max(w.y + w.h for w in words) - y)


def in_column(words: List[Word], label: Word, down: bool = True) -> List[Word]:
    """Words above or below a label that overlap it from side to side, nearest first."""
    reach = label.h
    found = [
        w for w in words
        if w.x < label.right + reach and w.right > label.x - reach
        and (w.middle - label.middle) * (1 if down else -1) > 0.7 * label.h
    ]
    return sorted(found, key=lambda w: abs(w.middle - label.middle))


# ---------------------------------------------------------------------------
# Reading the page
# ---------------------------------------------------------------------------

# Small scans are enlarged so the longest side has about this many pixels
GOOD_SIZE = 2000

# An upright page of text has at least this many clearly read words
_MIN_CLEAR_WORDS = 15


def _long_runs(black: np.ndarray, length: int) -> np.ndarray:
    """Mark the pixels in each row that belong to a black line of at least `length`."""
    if length >= black.shape[1]:
        return np.zeros_like(black, dtype=bool)
    counts = np.pad(black, ((0, 0), (1, 0))).cumsum(axis=1, dtype=np.int32)
    starts = (counts[:, length:] - counts[:, :-length] == length).astype(np.int32)
    marks = np.zeros(counts.shape, dtype=np.int32)
    marks[:, :starts.shape[1]] += starts
    marks[:, length:] -= starts
    return marks.cumsum(axis=1)[:, :-1] > 0


def without_lines(img: Image.Image) -> Image.Image:
    """Erase the lines of tables and boxes. OCR often reads them as the digit 1."""
    pixels = np.array(img)
    black = pixels < 128
    size = max(pixels.shape)
    pixels[_long_runs(black, size * 6 // 100) | _long_runs(black.T, size * 36 // 1000).T] = 255
    return Image.fromarray(pixels)


def ocr_words(img: Image.Image, layout: int) -> List[Word]:
    """Read the words of a page and where they are. `layout` is Tesseract's page mode."""
    tesseract = get_tesseract()
    data = tesseract.image_to_data(
        img, config=f"--psm {layout}", output_type=tesseract.Output.DICT
    )
    return [
        Word(text, x, y, w, h, float(sure))
        for text, x, y, w, h, sure in zip(
            data["text"], data["left"], data["top"], data["width"], data["height"], data["conf"]
        )
        if re.search(r"[A-Za-z0-9$£€₹#]", text)
    ]


def _clear_words(words: List[Word]) -> int:
    return sum(w.sure > 60 and bool(re.fullmatch(r"[A-Za-z]{3,}[.,:]?", w.text)) for w in words)


def _turn(img: Image.Image) -> int:
    """Ask Tesseract how far the page is turned, in degrees. 0 if it can't tell."""
    tesseract = get_tesseract()
    try:
        return int(tesseract.image_to_osd(img, output_type=tesseract.Output.DICT)["rotate"])
    except Exception:  # too little text to tell
        return 0


def _read_loosely(text: str, read: Callable[[str], Optional[str]]) -> Optional[str]:
    """Read a zoomed word, which may have stray spaces or a stray mark beside it."""
    longest = max(text.split(), key=len, default="")
    return read(text.replace(" ", "")) or read(longest)


class TesseractPage(NamedTuple):
    """A scanned page read by Tesseract: its words, and the picture they came from."""
    words: List[Word]
    img: Image.Image  # upright and in grey
    scale: float      # how much larger the word positions are than the picture

    @property
    def readings(self) -> List[List[Word]]:
        return [self.words]

    def confirm(self, word: Word, read: Callable[[str], Optional[str]]) -> Optional[str]:
        """Zoom in on one word and read it again, twice.

        Returns the value only if every reading of it is the same. On old scans a
        comma is often read as a digit, and that shows up as a disagreement.
        """
        first = read(word.text.replace(" ", ""))
        looks = [_read_loosely(text, read) for text in self._zoom(word)]
        if word.sure < MIN_SURE:  # the first reading was poor, so trust only the two looks
            return looks[0] if looks[0] == looks[1] else None
        return first if set(filter(None, looks)) == {first} else None

    def _zoom(self, word: Word) -> List[str]:
        height = word.h / self.scale
        left, top = word.x / self.scale, word.y / self.scale
        right = left + word.w / self.scale
        crop = self.img.crop((
            max(0, int(left - 0.6 * height)), max(0, int(top - 0.3 * height)),
            min(self.img.width, int(right + 0.6 * height)),
            min(self.img.height, int(top + 1.3 * height)),
        ))

        def look(tall: int, blur: float) -> str:
            size = tall / height
            big = crop.resize((max(1, round(crop.width * size)), max(1, round(crop.height * size))), Image.BICUBIC)
            big = ImageOps.expand(big.filter(ImageFilter.GaussianBlur(blur)) if blur else big, 20, 255)
            return " ".join(get_tesseract().image_to_string(big, config="--psm 7").split())

        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(look, (36, 60), (0, 1.5)))


def read_with_tesseract(img: Image.Image) -> TesseractPage:
    """Read a scanned page twice, in two ways, and join the results.

    The first reading finds scattered words. The second has the table lines
    erased. Each catches words the other misses.
    """
    scale = min(3, max(1, GOOD_SIZE / max(img.size)))

    def read(page: Image.Image) -> List[List[Word]]:
        size = (round(page.width * scale), round(page.height * scale))
        versions = [p.resize(size, Image.LANCZOS) for p in (page, without_lines(page))]
        with ThreadPoolExecutor(2) as pool:
            return list(pool.map(ocr_words, versions, (11, 4)))

    readings = read(img)
    if _clear_words(readings[0]) < _MIN_CLEAR_WORDS:  # perhaps it was scanned sideways
        turn = _turn(img.resize((round(img.width * scale), round(img.height * scale)), Image.LANCZOS))
        if turn:
            turned = img.rotate(-turn, expand=True)
            again = read(turned)
            if _clear_words(again[0]) > _clear_words(readings[0]):
                img, readings = turned, again
    return TesseractPage(merge(readings), img, scale)


class MacPage(NamedTuple):
    """A scanned page read by the Mac's own text reader, at three sizes."""
    words: List[Word]
    others: List[List[Word]]  # the same page read at two other sizes
    img: Image.Image          # upright and in grey
    scale: float = 1          # the word positions fit the picture

    @property
    def readings(self) -> List[List[Word]]:
        return [self.words, *self.others]

    def confirm(self, word: Word, read: Callable[[str], Optional[str]]) -> Optional[str]:
        """Compare one word with the two other readings of the page.

        Returns the value if at least one of them saw the same, and neither saw
        a different value.
        """
        first = read(word.text.replace(" ", ""))
        looks = [_value_at(words, word, read) for words in self.others]
        return first if set(filter(None, looks)) == {first} else None


def _value_at(words: List[Word], place: Word, read: Callable[[str], Optional[str]]) -> Optional[str]:
    """Read the value another reading of the page has at the same place."""
    for word in join_amounts(words):
        across = min(place.right, word.right) - max(place.x, word.x)
        down = min(place.y + place.h, word.y + word.h) - max(place.y, word.y)
        if across > 0.5 * min(place.w, word.w) and down > 0.4 * min(place.h, word.h):
            value = read(word.text.replace(" ", ""))
            if value:
                return value
    return None


def _mac_word(text, x, y, w, h, sure, size: float = 1) -> Word:
    """Tidy one word from the Mac's reader, and undo the resizing of the page."""
    # Specks after a number come out as odd letters, as in "2,380.00źł"
    text = re.sub(r"[^ -~£€₹º°№•·]", "", text) or text
    text = re.sub(r"(?<=\d)[•·](?=\d)", ".", text)
    return Word(text, x / size, y / size, w / size, h / size, sure)


def read_with_mac(img: Image.Image) -> MacPage:
    """Read a scanned page with macOS, turning it the right way up first if needed."""
    words, turn = mac_reader.read(img)
    if turn:
        img = img.rotate(-turn, expand=True)
        words, _ = mac_reader.read(img)

    # Small scans are enlarged. Large ones are made smaller, to save time and memory.
    longest = max(img.size)
    sizes = (2, 3) if longest <= 1400 else (1.5, 0.75) if longest <= 2600 else (0.75, 0.5)
    others = []
    for size in sizes:
        resized = img.resize((round(img.width * size), round(img.height * size)), Image.LANCZOS)
        others.append([_mac_word(*word, size) for word in mac_reader.read(resized)[0]])
    return MacPage([_mac_word(*word) for word in words], others, img)
