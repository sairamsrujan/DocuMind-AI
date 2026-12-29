"""
DocuMind AI - Meaning Module
Sorts documents in Hindi, Telugu and other languages by type.

The text models only know English. Qwen3-Embedding turns a text in any of 100 languages
into numbers that stand for its meaning, and an invoice in Telugu gets numbers close to
those of an English invoice. So a small layer that has learned the types from English
documents also works for other languages. It is trained by train/train_meaning.py.

The embedding model is a download of 1.2 GB. Without it, documents in other languages
are only a guess, as before. It is never downloaded without being asked for.
"""

import json
import os
from typing import Dict, List

import numpy as np

# The model works best if it is told what the text is for
TASK = "Instruct: Identify what kind of document this is, such as an invoice, a letter or a news article\nQuery: "
_MAX_WORD_PIECES = 512


def load_embedder(name: str):
    """Load the embedding model from this computer. Raises OSError if it isn't there."""
    from .rag import load_local_embedding_model

    return load_local_embedding_model(name)


def embed(embedder, texts: List[str], batch: int = 8) -> np.ndarray:
    """The meaning of each text, as one row of numbers."""
    before = embedder.max_seq_length
    embedder.max_seq_length = _MAX_WORD_PIECES
    try:
        return embedder.encode([TASK + text[:6000] for text in texts], batch_size=batch, normalize_embeddings=True,
                               convert_to_numpy=True, show_progress_bar=False)
    finally:
        embedder.max_seq_length = before


class MeaningClassifier:
    """The trained layer, with the embedding model below it."""

    def __init__(self, path: str):
        with open(os.path.join(path, "meaning.json"), encoding="utf-8") as f:
            saved = json.load(f)
        self.types = saved["types"]
        self.weights, self.bias = np.array(saved["weights"]), np.array(saved["bias"])
        self.embedder = load_embedder(saved["embedding_model"])

    def scores(self, text: str) -> Dict[str, float]:
        """How likely each type is, from 0 to 1."""
        values = embed(self.embedder, [text])[0] @ self.weights.T + self.bias
        values = np.exp(values - values.max())
        return dict(zip(self.types, (values / values.sum()).tolist()))
