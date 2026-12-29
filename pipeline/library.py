"""
DocuMind AI - Library Module
Answers questions about all documents in a folder at once.

What was read is saved in the folder itself, in a hidden folder named .documind.
So each document is read only once, and again only when it changes. Nothing
leaves the computer. Deleting .documind removes everything that was saved.
"""

import json
import logging
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .folder import find_documents
from .parser import parse_document
from .rag import RAGPipeline, _WORD_WEIGHT, _word_scores, _words

logger = logging.getLogger(__name__)

# Raise this number when documents are read or split differently, so old ones are read again
_VERSION = 1

# Every passage is searched together with this many letters from the start of its
# document. "Total: $4,490.10" alone doesn't say which invoice it belongs to.
_START = 200

# With many files, the work so far is saved after this many
_SAVE_EVERY = 20


class Library:
    """All documents of a folder, ready to be searched."""

    def __init__(self, folder, rag: Optional[RAGPipeline] = None):
        """
        Args:
            folder: The folder with the documents.
            rag: Makes the passages and the answers. A new one if None.
        """
        self.folder = Path(folder)
        self.place = self.folder / ".documind"
        self.rag = rag or RAGPipeline()
        self.files: Dict[str, Dict[str, Any]] = {}  # name: its mark, start and passages
        self.vectors: Dict[str, np.ndarray] = {}    # name: one vector for each passage
        self.is_saved = True
        self._load()
        self._prepare()

    # -----------------------------------------------------------------------
    # Saving
    # -----------------------------------------------------------------------

    def _load(self):
        """Load what was read before. Anything that doesn't fit is read again."""
        try:
            saved = json.loads((self.place / "documents.json").read_text(encoding="utf-8"))
            vectors = np.load(self.place / "vectors.npy", allow_pickle=False)
            if (saved["version"], saved["model"]) != (_VERSION, self.rag.embedding_model_name):
                return
            counts = [len(file["passages"]) for file in saved["files"].values()]
            if sum(counts) != len(vectors):
                raise ValueError("the two files don't belong together")
        except FileNotFoundError:
            return
        except (OSError, ValueError, KeyError, TypeError) as e:
            logger.warning(f"The saved index in {self.place} can't be used, so the files are read again: {e}")
            return
        self.files = saved["files"]
        parts = np.split(vectors, np.cumsum(counts)[:-1]) if counts else []
        self.vectors = dict(zip(self.files, parts))

    def _save(self):
        """Save everything, if this folder allows it. Otherwise it is only kept until the app closes."""
        try:
            self._write()
            self.is_saved = True
        except OSError as e:
            logger.warning(f"What was read can't be saved in {self.folder}: {e}")
            self.is_saved = False

    def _write(self):
        """Each file is written next to the old one and then swapped, so a stop does no harm."""
        self.place.mkdir(mode=0o700, exist_ok=True)  # it holds the text of the documents, so only for the owner
        vectors = [part for part in self.vectors.values() if len(part)]
        with open(self.place / "vectors.new", "wb") as f:
            np.save(f, np.concatenate(vectors) if vectors else np.zeros((0, 1), dtype=np.float32))
        saved = {"version": _VERSION, "model": self.rag.embedding_model_name, "files": self.files}
        (self.place / "documents.new").write_text(json.dumps(saved, ensure_ascii=False), encoding="utf-8")
        os.replace(self.place / "vectors.new", self.place / "vectors.npy")
        os.replace(self.place / "documents.new", self.place / "documents.json")

    # -----------------------------------------------------------------------
    # Reading
    # -----------------------------------------------------------------------

    def update(self, progress: Optional[Callable[[int, int, str], None]] = None) -> Dict[str, int]:
        """
        Read new and changed documents, and forget deleted ones.

        Args:
            progress: Called before each file with its number, how many there are, and its name.

        Returns:
            How many files were "read" now, were "known" already, were "removed", and "failed".
        """
        found = {str(path.relative_to(self.folder)): path for path in find_documents(self.folder)}
        gone = [name for name in self.files if name not in found]
        for name in gone:
            del self.files[name], self.vectors[name]

        marks = {}
        for name, path in found.items():
            stat = path.stat()
            marks[name] = [stat.st_mtime_ns, stat.st_size]
        todo = [name for name in found if self.files.get(name, {}).get("mark") != marks[name]]
        count = {"read": 0, "known": len(found) - len(todo), "removed": len(gone), "failed": 0}
        try:
            for number, name in enumerate(todo, 1):
                if progress:
                    progress(number, len(todo), name)
                try:
                    file, vectors = self._read(name, found[name])
                    count["read"] += 1
                except Exception as e:  # one broken file must not stop the others
                    logger.warning(f"Could not read {name}: {e}")
                    file, vectors = {"start": "", "passages": []}, np.zeros((0, 1), dtype=np.float32)
                    count["failed"] += 1
                self.files[name], self.vectors[name] = {"mark": marks[name], **file}, vectors
                if number % _SAVE_EVERY == 0:
                    self._save()
        finally:  # also when the user stops it
            if todo or gone:
                self._save()
            self._prepare()
        return count

    def _read(self, name: str, path: Path) -> tuple:
        """Split one document into passages, and turn each into a vector."""
        text, metadata = parse_document(str(path))
        passages = self.rag.split(text, metadata.get("page_starts"))
        file = {"start": " ".join(text.split())[:_START], "passages": passages}
        if not passages:
            return file, np.zeros((0, 1), dtype=np.float32)
        return file, self.rag._embed([self._with_start(file, i) for i in range(len(passages))])

    @staticmethod
    def _with_start(file: Dict[str, Any], number: int) -> str:
        """A passage, together with the start of its document."""
        text = file["passages"][number]["text"]
        return text if number == 0 else f"{file['start']}\n{text}"

    # -----------------------------------------------------------------------
    # Asking
    # -----------------------------------------------------------------------

    def _prepare(self):
        """Put the passages of all documents into one list for the search."""
        self._passages: List[Dict[str, Any]] = []
        self._passage_words: List[Counter] = []
        for name, file in self.files.items():
            named = re.sub(r"[_\-./\\]+", " ", os.path.splitext(name)[0])
            for i, passage in enumerate(file["passages"]):
                self._passages.append({"file": name, "start": file["start"] if i else "", **passage})
                self._passage_words.append(Counter(_words(f"{named} {self._with_start(file, i)}")))
        vectors = [part for part in self.vectors.values() if len(part)]
        self._matrix = np.concatenate(vectors) if vectors else None

    def search(self, question: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """Find the best passages, best first. Each has its "text", "file", "page" and "score"."""
        if self._matrix is None:
            return []
        scores = self._matrix @ self.rag._embed([question], True)[0]
        scores = scores + _WORD_WEIGHT * _word_scores(question, self._passage_words)
        best = np.argsort(-scores, kind="stable")[:top_k or self.rag.top_k]
        return [{**self._passages[i], "score": float(scores[i])} for i in best]

    def ask(self, question: str) -> Dict[str, Any]:
        """Answer a question. Returns the "answer" and the "sources" it is based on."""
        sources = self.search(question)
        if not sources:
            return {"answer": "There are no documents in this folder that I can read.", "sources": []}
        passages = [
            f"From the file {source['file']}:\n" + (f"{source['start']} ...\n" if source["start"] else "") + source["text"]
            for source in sources
        ]
        return {"answer": self.rag.generate_answer(question, passages), "sources": sources}
