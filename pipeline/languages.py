"""
DocuMind AI - Languages Module
Recognises scans in Hindi and Telugu, and reads them in their own language.

Read as English, such a page gives nonsense. Hindi can be read by the text reader
built into macOS. On other computers, and for Telugu, Tesseract needs its language
file. Without it, the user is told so instead of getting nonsense.
"""

import logging
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from typing import List, Optional, Tuple

from . import mac_reader

logger = logging.getLogger(__name__)

# Tesseract's name for the script: language, Tesseract's file, macOS code, letters
_SCRIPTS = {
    "Devanagari": ("Hindi", "hin", "hi-IN", r"[\u0900-\u097F]"),
    "Telugu": ("Telugu", "tel", None, r"[\u0C00-\u0C7F]"),
}

# A page in one of these languages has at least this many of its letters, and this share
_MIN_LETTERS = 15
_MIN_SHARE = 0.3

# Below this, Tesseract is only guessing the script
_MIN_CONFIDENCE = 1.0


# A page that was not recognised needs this many clear words to count as Hindi or Telugu
_MIN_CLEAR_WORDS = 10


class CannotReadLanguage(ValueError):
    """The page is in a language that can't be read on this computer yet."""


@lru_cache(maxsize=1)
def _installed(tesseract) -> set:
    return set(tesseract.get_languages())


def find_script(img, tesseract) -> Tuple[str, float, int]:
    """Which script a page is written in, how sure that is, and how far to turn it clockwise."""
    try:
        # Tesseract wants 50 letters by default, but a list or a few slides have less
        found = tesseract.image_to_osd(img, output_type=tesseract.Output.DICT, config="-c min_characters_to_try=10")
        return found["script"], float(found["script_conf"]), int(found["rotate"])
    except Exception as e:  # too few letters, or the detector isn't installed
        logger.debug(f"The script could not be recognised: {e}")
        return "", 0.0, 0


def is_mostly(text: str, letters: str) -> bool:
    """True if enough of the letters in a text are from one script."""
    count = len(re.findall(letters, text))
    return count >= _MIN_LETTERS and count >= _MIN_SHARE * len(re.findall(r"[^\W\d_]", text) or "x")


def in_lines(words: List[tuple]) -> str:
    """Put words with their places, as (text, x, y, width, height, ...), into lines of text."""
    lines: List[List[tuple]] = []
    for word in sorted(words, key=lambda word: word[2] + word[4] / 2):
        middle = word[2] + word[4] / 2
        if lines and abs(middle - (lines[-1][0][2] + lines[-1][0][4] / 2)) < 0.5 * max(word[4], lines[-1][0][4]):
            lines[-1].append(word)
        else:
            lines.append([word])
    return "\n".join(" ".join(word[0] for word in sorted(line, key=lambda word: word[1])) for line in lines)


def _clear_words(img, tesseract, script: str) -> int:
    """How many words are clearly in this script, if the page is read in its language."""
    _, file, _, letters = _SCRIPTS[script]
    found = tesseract.image_to_data(img, lang=file, output_type=tesseract.Output.DICT)
    return sum(float(sure) > 60 and len(re.findall(letters, word)) >= max(3, 0.7 * len(word))
               for sure, word in zip(found["conf"], found["text"]))


def script_by_reading(img, tesseract, clear_in_english: int) -> str:
    """Hindi or Telugu, if the page is much clearer in it than in English. Otherwise "".

    The detector misses about one page in fifteen, mostly short ones, and English
    nonsense would come out. In tests, real pages had 13 or more clear words in their
    own script, and pages with English handwriting never more than 6.
    """
    scripts = [script for script, (_, file, _, _) in _SCRIPTS.items() if file in _installed(tesseract)]
    if not scripts:
        return ""
    with ThreadPoolExecutor(len(scripts)) as pool:
        counts = dict(zip(scripts, pool.map(lambda script: _clear_words(img, tesseract, script), scripts)))
    best = max(counts, key=counts.get)
    return best if counts[best] >= max(_MIN_CLEAR_WORDS, 2 * clear_in_english) else ""


def read_other_language(img, tesseract, clear_in_english: int = 0) -> Optional[Tuple[int, str]]:
    """Read a page that makes no sense in English.

    Returns how far it was turned clockwise and its text, or None if it isn't in
    Hindi or Telugu. Raises CannotReadLanguage if it is, but can't be read here.
    """
    script, sure, turn = find_script(img, tesseract)
    if script not in _SCRIPTS:
        script, sure, turn = script_by_reading(img, tesseract, clear_in_english), 0.0, 0
    if script not in _SCRIPTS:
        return None
    language, file, mac_code, letters = _SCRIPTS[script]
    upright = img.rotate(-turn, expand=True) if turn else img

    text = None
    if mac_code and mac_reader.available():  # makes half as many mistakes as Tesseract
        try:
            text = in_lines(mac_reader.read(upright, [mac_code, "en-US"])[0])
        except RuntimeError as e:  # it is busy or stuck
            logger.warning(f"The Mac's reader failed: {e}")
    if text is None and file in _installed(tesseract):
        text = tesseract.image_to_string(upright, lang=f"{file}+eng")
    if text is None and sure >= _MIN_CONFIDENCE:
        raise CannotReadLanguage(
            f"This page seems to be in {language}. To read it, install the language file "
            f'"{file}" for Tesseract (docs/HOW_TO_RUN.md says how).'
        )
    return (turn, text) if text and is_mostly(text, letters) else None
