"""
DocuMind AI - Mac Text Reader Module
Reads the words on a picture with Vision, the offline text reader built into macOS.

Nothing has to be installed: Python's ctypes talks to macOS directly. On other
computers available() is False, and the app uses Tesseract instead. To use
Tesseract on a Mac too, set the environment variable DOCUMIND_NO_MAC_READER=1.
"""

import ctypes
import io
import json
import logging
import os
import re
import subprocess
import sys
from collections import Counter
from ctypes import c_bool, c_char_p, c_double, c_float, c_long, c_ulong, c_void_p
from functools import lru_cache
from pathlib import Path
from typing import List, Sequence, Tuple

logger = logging.getLogger(__name__)


class _Point(ctypes.Structure):
    _fields_ = [("x", c_double), ("y", c_double)]


class _Range(ctypes.Structure):
    _fields_ = [("start", c_ulong), ("length", c_ulong)]


@lru_cache(maxsize=1)
def _objc():
    """Load Vision and return the Objective-C runtime, or None if this isn't a recent Mac."""
    if sys.platform != "darwin" or os.environ.get("DOCUMIND_NO_MAC_READER"):
        return None
    try:
        ctypes.CDLL("/System/Library/Frameworks/Vision.framework/Vision")
        objc = ctypes.CDLL("/usr/lib/libobjc.dylib")
    except OSError as e:
        logger.warning(f"The Mac text reader could not be loaded: {e}")
        return None
    for name, result, arguments in (
        ("objc_getClass", c_void_p, [c_char_p]),
        ("sel_registerName", c_void_p, [c_char_p]),
        ("objc_autoreleasePoolPush", c_void_p, []),
        ("objc_autoreleasePoolPop", None, [c_void_p]),
    ):
        function = getattr(objc, name)
        function.restype, function.argtypes = result, arguments
    return objc if objc.objc_getClass(b"VNRecognizeTextRequest") else None


def available() -> bool:
    """True on a Mac with the built-in text reader (macOS 10.15 or newer)."""
    return _objc() is not None


def _send(target, message: str, *arguments, result=c_void_p, types=()):
    """Call an Objective-C method, for example _send(array, "count", result=c_ulong)."""
    objc = _objc()
    call = ctypes.CFUNCTYPE(result, c_void_p, c_void_p, *types)(("objc_msgSend", objc))
    return call(target, objc.sel_registerName(message.encode()), *arguments)


def _items(array) -> list:
    count = _send(array, "count", result=c_ulong) if array else 0
    return [_send(array, "objectAtIndex:", i, types=[c_ulong]) for i in range(count)]


_stuck = False


def read(img, languages: Sequence[str] = ()) -> Tuple[List[tuple], int]:
    """Read a PIL picture. `languages` are codes such as "hi-IN", the main one first.

    Returns the words, each as (text, x, y, width, height, how sure from 0 to 100),
    and how far to turn the picture clockwise to make most of its text upright.

    When the Mac is very busy, macOS may refuse to read a picture. After that it
    refuses every picture from the same program, so a new program is used instead.
    """
    global _stuck
    buffer = io.BytesIO()
    img.convert("L").save(buffer, "PNG", compress_level=1)
    data = buffer.getvalue()
    if not _stuck:
        try:
            return _read_png(data, img.width, img.height, languages)
        except RuntimeError as e:
            logger.warning(f"{e}. Trying again in a new program.")
            _stuck = True
    return _read_in_new_program(data, languages)


def _read_in_new_program(data: bytes, languages: Sequence[str] = ()) -> Tuple[List[tuple], int]:
    try:
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), *languages], input=data, capture_output=True,
            timeout=60, check=True,
        )
        words, turn = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError) as e:
        raise RuntimeError(f"macOS could not read this picture in a new program: {e}") from e
    return [tuple(word) for word in words], turn


def _read_png(data: bytes, width: int, height: int, languages: Sequence[str] = ()) -> Tuple[List[tuple], int]:
    objc = _objc()

    def new(name: str):
        return _send(objc.objc_getClass(name.encode()), "alloc")

    pool = objc.objc_autoreleasePoolPush()
    owned = []
    try:
        request = _send(new("VNRecognizeTextRequest"), "init")
        owned.append(request)
        _send(request, "setRecognitionLevel:", 0, result=None, types=[c_long])  # 0 is accurate
        # Correcting spelling would change invoice numbers
        _send(request, "setUsesLanguageCorrection:", False, result=None, types=[c_bool])

        if languages:
            names = _send(objc.objc_getClass(b"NSMutableArray"), "array")
            for language in languages:
                name = _send(objc.objc_getClass(b"NSString"), "stringWithUTF8String:", language.encode(), types=[c_char_p])
                _send(names, "addObject:", name, result=None, types=[c_void_p])
            _send(request, "setRecognitionLanguages:", names, result=None, types=[c_void_p])

        picture = _send(objc.objc_getClass(b"NSData"), "dataWithBytes:length:", data, len(data),
                        types=[c_char_p, c_ulong])
        options = _send(objc.objc_getClass(b"NSDictionary"), "dictionary")
        handler = _send(new("VNImageRequestHandler"), "initWithData:options:", picture, options,
                        types=[c_void_p, c_void_p])
        owned.append(handler)
        requests = _send(objc.objc_getClass(b"NSArray"), "arrayWithObject:", request, types=[c_void_p])
        error = c_void_p()
        if not _send(handler, "performRequests:error:", requests, ctypes.byref(error), result=c_bool,
                     types=[c_void_p, ctypes.POINTER(c_void_p)]):
            reason = _send(_send(error, "localizedDescription"), "UTF8String", result=c_char_p)
            raise RuntimeError(f"macOS could not read this picture: {(reason or b'').decode()}")

        lines, turns = [], Counter()
        for line in _items(_send(request, "results")):
            for best in _items(_send(line, "topCandidates:", 1, types=[c_ulong])):
                words, turn = _words_of_line(best, width, height)
                lines.append((words, turn))
                turns[turn] += sum(len(word[0]) for word in words)
        page_turn = turns.most_common(1)[0][0] if turns else 0
        # Text running another way, such as a stamp up the margin, is left out
        return [word for words, turn in lines if turn == page_turn for word in words], page_turn
    finally:
        for item in owned:
            _send(item, "release", result=None)
        objc.objc_autoreleasePoolPop(pool)


def _words_of_line(line, width: int, height: int) -> tuple:
    """Split a line of text into words, and work out which way the line runs."""
    text = _send(_send(line, "string"), "UTF8String", result=c_char_p).decode("utf-8")
    sure = 100 * _send(line, "confidence", result=c_float)
    words, across, down = [], 0.0, 0.0
    for match in re.finditer(r"\S+", text):
        # macOS counts letters in UTF-16 units
        start = len(text[:match.start()].encode("utf-16-le")) // 2
        length = len(match.group().encode("utf-16-le")) // 2
        box = _send(line, "boundingBoxForRange:error:", _Range(start, length), None,
                    types=[_Range, c_void_p])
        if not box:
            continue
        # Positions are fractions of the page, counted from the bottom
        corners = [_send(box, name, result=_Point)
                   for name in ("topLeft", "topRight", "bottomLeft", "bottomRight")]
        xs = [c.x * width for c in corners]
        ys = [(1 - c.y) * height for c in corners]
        words.append((match.group(), min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys), sure))
        # From the start to the end of the word, as someone reading it would see it
        across += xs[1] - xs[0]
        down += ys[1] - ys[0]
    if abs(across) >= abs(down):
        return words, 0 if across >= 0 else 180
    return words, 270 if down > 0 else 90


if __name__ == "__main__":  # started by _read_in_new_program()
    from PIL import Image

    picture = sys.stdin.buffer.read()
    print(json.dumps(_read_png(picture, *Image.open(io.BytesIO(picture)).size, sys.argv[1:])))
