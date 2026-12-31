"""
DocuMind AI - Vision Module
Asks a model that can see, when the rest of the app is not enough.

The model (Qwen3-VL 4B, Apache 2.0) runs in Ollama on this computer. It is used in better
mode only, and only if it is installed. It does two things:

The type of a scan, if the app is unsure and the user wants a second look. This is only
a hint. On 171 unsure practice pages it was right on 79, and the app on 113. When both said
the same, they were right on 58 of 74. That is not enough to stop asking the user.

The total of a scanned invoice, if nothing else found it. It finds most of the totals the
other readers miss, but sometimes it reads or picks a wrong one. In tests, its total was
right every time that the text of the page had the same amount. Otherwise it was right
about six times in ten, so then the user is asked to check it.

Invoice numbers are not asked for: it was wrong more often than right.
"""

import base64
import io
import json
import logging
import re
from typing import Any, Dict, Optional

import requests
from PIL import Image

from .budget import as_money, show
from .computer import find_mode, ollama_url

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen3-vl:4b-instruct"
_LONGEST_SIDE = 1600  # sharp enough for small print, and still quick
_SIDE_FOR_TYPE = 896  # the type can be seen without reading the small print

# Ollama remembers every picture, up to 8 GB of memory. So the model is unloaded now and then.
_UNLOAD_EVERY = 12
_asked = 0

_QUESTION = """This is a scanned page. Read two things from it, exactly as printed:
invoice_number: the number of this invoice or bill. Not an order, account, customer, job or phone number.
total: the final amount to pay on this page, only the digits with their commas and points.
Give an empty text for anything that is not printed on the page or that you can't read clearly. Do not calculate and do not guess."""

# How the document types are described to the model. It answers with one letter.
_TYPES = {
    "Email": "an email", "Form": "a form with fields to fill in", "Letter": "a letter", "Memo": "an internal memo",
    "News": "a news article or press clipping", "Note": "a handwritten note", "Report": "a report",
    "Resume": "a resume or CV", "Scientific": "a scientific paper or study", "advertisement": "an advertisement",
    "budget": "a budget or financial table", "invoice": "an invoice, bill or receipt",
    "presentation": "presentation slides", "questionnaire": "a questionnaire or survey",
    "specification": "a specification or product data sheet",
}
_LETTERS = dict(zip("ABCDEFGHIJKLMNO", _TYPES))
_TYPE_QUESTION = "\n".join(["What type of document is this page? Choose one:",
                            *(f"{letter}. {_TYPES[name]}" for letter, name in _LETTERS.items()),
                            "Answer with only the letter."])

_ANSWER = {"type": "object", "properties": {"invoice_number": {"type": "string"}, "total": {"type": "string"}},
           "required": ["invoice_number", "total"]}


def model_name(config: dict) -> str:
    """The model from config.yaml. "" if it is turned off, or if this computer is in light mode."""
    name = ((config or {}).get("vision") or {}).get("model", DEFAULT_MODEL)
    return name if name and find_mode(config) == "better" else ""


def is_ready(config: dict) -> bool:
    """True if Ollama runs and has the model."""
    name = model_name(config)
    if not name:
        return False
    try:
        answer = requests.get(f"{ollama_url(config)}/api/tags", timeout=2)
        return name in {model["name"] for model in answer.json().get("models", [])}
    except (requests.exceptions.RequestException, ValueError):
        return False


def _as_png(img: Image.Image, longest_side: int) -> str:
    img = img.convert("RGB")
    img.thumbnail((longest_side, longest_side), Image.LANCZOS)
    out = io.BytesIO()
    img.save(out, "PNG")
    return base64.b64encode(out.getvalue()).decode()


def _answer(question: str, img: Image.Image, longest_side: int, words: int, config: dict, **more) -> str:
    """Show the model a page and return what it says."""
    global _asked
    _asked += 1
    answer = requests.post(f"{ollama_url(config)}/api/generate", timeout=180, json={
        "model": model_name(config), "prompt": question, "images": [_as_png(img, longest_side)], "stream": False,
        "keep_alive": 0 if _asked % _UNLOAD_EVERY == 0 else "5m",
        "options": {"temperature": 0, "num_predict": words, "num_ctx": 4096}, **more})
    answer.raise_for_status()
    return answer.json()["response"]


def guess_type(page: Image.Image, config: dict) -> Optional[str]:
    """The type of a page, as the model sees it. None if it doesn't answer."""
    try:
        return _LETTERS.get(_answer(_TYPE_QUESTION, page, _SIDE_FOR_TYPE, 1, config).strip())
    except (requests.exceptions.RequestException, ValueError, KeyError, AttributeError) as e:
        logger.warning(f"The model that can see did not answer: {e}")
        return None


def ask(img: Image.Image, config: dict) -> Optional[Dict[str, str]]:
    """What the model reads on the page: {"invoice_number": ..., "total": ...}. None if it doesn't answer."""
    try:
        found = json.loads(_answer(_QUESTION, img, _LONGEST_SIDE, 100, config, format=_ANSWER))
        return {name: str(found.get(name) or "").strip() for name in _ANSWER["properties"]}
    except (requests.exceptions.RequestException, ValueError, KeyError, AttributeError) as e:
        logger.warning(f"The model that can see did not answer: {e}")
        return None


def amounts_in(text: str) -> set:
    """All amounts in a text. Tesseract may split one, so neighbours are also tried together."""
    words = text.split()
    pieces = [number for word in words for number in [word, *re.findall(r"\d[\d.,]*", word)]]
    amounts = (as_money(piece) for piece in pieces + [a + b for a, b in zip(words, words[1:])])
    return {abs(amount) for amount in amounts if amount is not None}


def find_total(page: Image.Image, text: str, config: dict) -> Dict[str, Any]:
    """The total on a page: {"total_amount": ...}, with "total_is_guess" if the text doesn't have it. {} if none."""
    amount = as_money((ask(page, config) or {}).get("total", ""))
    if not amount:
        return {}
    found = {"total_amount": show(abs(amount))}
    if abs(amount) not in amounts_in(text):
        found["total_is_guess"] = True
    return found
