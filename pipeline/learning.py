"""
DocuMind AI - Learning Module
Remembers the types that the user corrects, and types of the user's own.

Each corrected document is kept as numbers: the meaning of its text (from the small
search model) and what SigLIP sees on its first page. The text itself is not kept.
Everything stays in one file on this computer, and can be forgotten again.

A new document is compared with these examples in two ways:
- If it is very similar to one of them, it gets the same type.
- For the user's own types, a small judge learns from three examples on what sets the
  type apart from about 1,150 known pages (known_pages.npz, made by
  train/make_known_pages.py). For the 15 built-in types this did more harm than good:
  corrected pages are unusual ones, so other pages of that type got worse.
"""

import base64
import datetime
import json
import logging
import os
import threading
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

SEARCH_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # known_pages.npz was made with it
KNOWN_PAGES = Path(__file__).resolve().parent / "known_pages.npz"

_SIMILAR = 0.75        # from this likeness on, a corrected document decides
_SAME = 0.95           # nearly the same document, so the user is not asked again
_STEP = 0.03           # how fast the influence grows around _SIMILAR
_ENOUGH = 3            # examples before the judge of an own type starts
_STILL_ASKS = 0.85     # below the limit where the user is asked to check
_LONGEST_NAME = 40


def _unit(rows: np.ndarray) -> np.ndarray:
    return rows / np.maximum(np.linalg.norm(rows, axis=-1, keepdims=True), 1e-9)


def _pack(numbers: Optional[np.ndarray]) -> Optional[str]:
    return None if numbers is None else base64.b64encode(np.asarray(numbers, np.float16).tobytes()).decode()


def _unpack(text: Optional[str]) -> Optional[np.ndarray]:
    return None if text is None else np.frombuffer(base64.b64decode(text), np.float16).astype(np.float32)


class Learned:
    """The user's corrections, and what follows from them."""

    def __init__(self, folder, built_in: List[str]):
        self.file = Path(folder) / "corrections.jsonl"
        self.built_in = list(built_in)
        self._lock = threading.RLock()
        self._known = None
        self._judges: dict = {}
        self.examples: List[dict] = []
        if self.file.exists():
            with open(self.file, encoding="utf-8") as f:
                for line in f:
                    try:
                        self.examples.append(json.loads(line))
                    except ValueError:  # the computer was switched off while it was written
                        logger.warning(f"A damaged line in {self.file} is left out.")

    # -- What is known ------------------------------------------------------

    @property
    def own_types(self) -> List[str]:
        """The types that the user added."""
        return sorted({example["type"] for example in self.examples} - set(self.built_in), key=str.lower)

    def count(self) -> Dict[str, int]:
        """How many examples there are of each type."""
        found: Dict[str, int] = {}
        for example in self.examples:
            found[example["type"]] = found.get(example["type"], 0) + 1
        return found

    def check_name(self, name: str) -> str:
        """The name of a type as it is saved. Raises ValueError with a message for the user."""
        name = " ".join(name.split())
        if not name:
            raise ValueError("Please give the new type a name.")
        if len(name) > _LONGEST_NAME:
            raise ValueError(f"Please choose a shorter name, up to {_LONGEST_NAME} letters.")
        if not all(letter.isalnum() or letter in " -_&()" or ord(letter) > 0x02FF for letter in name) or not name[0].isalnum():
            raise ValueError("Please use only letters, numbers and spaces in the name.")
        known = {known.lower(): known for known in [*self.built_in, *self.own_types]}
        return known.get(name.lower(), name)  # "Invoice" is the type "invoice"

    # -- Learning and forgetting --------------------------------------------

    def add(self, name: str, text: str, picture: Optional[np.ndarray], file: str = "") -> str:
        """Remember a document as an example of a type. Returns the type's name."""
        name = self.check_name(name)
        try:
            meaning = self._meaning(text)
        except Exception as e:  # it is downloaded once, like for questions about documents
            logger.warning(f"The search model can't be loaded: {e}")
            raise ValueError("The small search model is not on this computer yet. "
                             "Please connect to the internet once and try again.") from e
        example = {"id": uuid.uuid4().hex[:12], "type": name, "file": file, "date": datetime.date.today().isoformat(),
                   "text": _pack(meaning), "picture": _pack(picture)}
        with self._lock:
            # The same document again: only the newest answer counts
            same = [old["id"] for old in self.examples if self._likeness(old, meaning, picture) > 0.999]
            self._save([old for old in self.examples if old["id"] not in same] + [example])
        return name

    def forget(self, name: str) -> int:
        """Forget all examples of a type. Returns how many there were."""
        with self._lock:
            left = [example for example in self.examples if example["type"] != name]
            forgotten = len(self.examples) - len(left)
            self._save(left)
        return forgotten

    def _save(self, examples: List[dict]):
        """Write to a new file first, so nothing is lost if the computer stops in between."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        unfinished = self.file.with_suffix(".unfinished")
        with open(unfinished, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(example, ensure_ascii=False) + "\n" for example in examples)
        os.replace(unfinished, self.file)
        self.examples, self._judges = examples, {}

    # -- Using it -------------------------------------------------------------

    def apply(self, scores: Dict[str, float], text: str, picture: Optional[np.ndarray]) -> Dict[str, float]:
        """The scores of the app, changed by what the user taught it. The user's own types are added."""
        examples = self.examples
        if not examples:
            return scores
        scores = {**scores, **{name: 0.0 for name in self.own_types}}
        try:
            meaning = self._meaning(text)
        except Exception as e:  # sorting must go on without it
            logger.warning(f"What was learned can't be used, because the search model can't be loaded: {e}")
            return scores
        sure = {}
        for name in self.own_types:
            sure[name] = self._judge(name, meaning, picture)
            if picture is None:  # words alone were right less than 9 times out of 10
                sure[name] = min(sure[name], _STILL_ASKS)
        likeness = [self._likeness(example, meaning, picture) for example in examples]
        nearest = int(np.argmax(likeness))
        by_likeness = float(1 / (1 + np.exp(-(likeness[nearest] - _SIMILAR) / _STEP)))
        if likeness[nearest] < _SAME:
            by_likeness = min(by_likeness, _STILL_ASKS)
        # Both may point to the same type. They look at the same examples, so they don't add up.
        name = examples[nearest]["type"]
        sure[name] = max(sure.get(name, 0.0), by_likeness)
        for name, share in sure.items():
            scores = {other: score * (1 - share) + share * (other == name) for other, score in scores.items()}
        return scores

    def _meaning(self, text: str) -> np.ndarray:
        from .rag import _load_embedding_model

        return _load_embedding_model(SEARCH_MODEL).encode([text[:6000]], normalize_embeddings=True, convert_to_numpy=True,
                                                          show_progress_bar=False)[0]

    def _load_known(self) -> dict:
        if self._known is None:
            with np.load(KNOWN_PAGES) as saved:
                self._known = {name: saved[name] for name in saved.files}
        return self._known

    def _features(self, meaning: np.ndarray, picture: Optional[np.ndarray]) -> np.ndarray:
        """One row of numbers for a document. Text and picture count alike, as seen from the average page."""
        known, half = self._load_known(), 0 if picture is None else len(picture) // 2
        parts = [_unit(meaning - known["text_average"])]
        if picture is not None:
            parts += [_unit(picture[:half] - known["picture_average"][:half]), _unit(picture[half:] - known["picture_average"][half:])]
        return _unit(np.concatenate(parts))

    def _likeness(self, example: dict, meaning: np.ndarray, picture: Optional[np.ndarray]) -> float:
        """From 0 to 1. Pictures are only compared if both documents have one."""
        seen = _unpack(example["picture"]) if picture is not None else None
        return float(self._features(_unpack(example["text"]), seen) @ self._features(meaning, picture if seen is not None else None))

    def _judge(self, name: str, meaning: np.ndarray, picture: Optional[np.ndarray]) -> float:
        """How likely a document is of one of the user's own types."""
        with_picture = picture is not None and sum(
            example["type"] == name and example["picture"] is not None for example in self.examples) >= _ENOUGH
        key = name, with_picture
        with self._lock:
            if key not in self._judges:
                self._judges[key] = self._train(name, with_picture)
            judge = self._judges[key]
        if judge is None:
            return 0.0
        weights, start = judge
        return float(1 / (1 + np.exp(-(self._features(meaning, picture if with_picture else None) @ weights + start))))

    def _train(self, name: str, with_picture: bool):
        """Teach the judge of a type. Takes a few milliseconds. None if there are too few examples."""
        from sklearn.linear_model import LogisticRegression

        usable = [example for example in self.examples if example["picture"] is not None or not with_picture]
        of_type = np.array([example["type"] == name for example in usable])
        if of_type.sum() < _ENOUGH:
            return None
        known = self._load_known()
        others = [known["text"], known["picture"]] if with_picture else [known["text"]]
        others = _unit(np.concatenate([part.astype(np.float32) for part in others], 1))
        rows = np.array([self._features(_unpack(example["text"]), _unpack(example["picture"]) if with_picture else None)
                         for example in usable])
        yes, no = rows[of_type], np.concatenate([others, rows[~of_type]])
        weight = np.r_[np.full(len(yes), len(no) / len(yes)), np.ones(len(no))]
        judge = LogisticRegression(C=3.0, max_iter=200).fit(
            np.concatenate([yes, no]), np.r_[np.ones(len(yes)), np.zeros(len(no))], sample_weight=weight / weight.mean())
        return judge.coef_[0], judge.intercept_[0]
