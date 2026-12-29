"""
DocuMind AI - RAG (Retrieval-Augmented Generation) Pipeline Module
Combines search by meaning (FAISS) and by exact words with an Ollama LLM for document Q&A.
"""

import logging
import math
import os
import re
import threading
from bisect import bisect_right
from collections import Counter
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import yaml
import requests

from .computer import LANGUAGE_MODELS, best_language_model, find_mode, ollama_url

logger = logging.getLogger(__name__)

# Load configuration
_config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
with open(_config_path, "r") as f:
    _config = yaml.safe_load(f)


def ollama_is_running() -> bool:
    """True if Ollama answers, so that questions can be answered."""
    try:
        return requests.get(f"{ollama_url(_config)}/api/tags", timeout=2).status_code == 200
    except requests.exceptions.RequestException:
        return False


# The embedding model is large and holds no user data, so every pipeline shares
# one copy. The document index is private to each RAGPipeline object.
_embedding_models: Dict[str, Any] = {}
_embedding_lock = threading.Lock()


def load_local_embedding_model(name: str):
    """Load an embedding model that is on this computer. Raises OSError if it isn't."""
    try:
        return _load_embedding_model(name, may_download=False)
    except ValueError as e:
        raise OSError(str(e)) from e


def _load_embedding_model(name: str, may_download: bool = True):
    """Load an embedding model once and reuse it."""
    with _embedding_lock:
        if name not in _embedding_models:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {name}")
            try:  # without this, huggingface.co is asked for a newer version every time
                model = SentenceTransformer(name, local_files_only=True)
            except (OSError, ValueError):
                if not may_download:
                    raise
                logger.info(f"{name} is not on this computer yet, so it is downloaded once.")
                model = SentenceTransformer(name)
            if model.device.type == "cpu":
                model.float()  # the smaller number format of some models is very slow without a GPU
            _embedding_models[name] = model
            logger.info("Embedding model loaded.")
        return _embedding_models[name]


# Words that say little about what a passage is about
_COMMON_WORDS = set(
    "a an the of to in on at is are was were be been do does did what which who whom whose when where "
    "how much many for from by with and or that this it its as into my our your we i you they their he "
    "she his her have has had can may should must will would".split()
)

# How much exact words count, next to the meaning (which counts 1)
_WORD_WEIGHT = 0.75


def _words(text: str) -> List[str]:
    """Split a text into its words, numbers and codes. Hindi and Telugu vowel signs stay in their word."""
    words = re.findall(r"(?:[^\W_]|[\u0900-\u097F\u0C00-\u0C7F])+", text.lower())
    return [word for word in words if word not in _COMMON_WORDS]


def _word_scores(question: str, passages: List[Counter]) -> np.ndarray:
    """Score each passage by the words it shares with the question, from 0 to 1.

    This is BM25: rare words count more, and long passages have no advantage. The
    score is a share of the whole question. So sharing one word of an English
    question doesn't beat a page in Hindi that has the answer.
    """
    scores, best_possible = np.zeros(len(passages)), 0.0
    lengths = np.array([passage.total() for passage in passages], dtype=float)
    average = lengths.mean() or 1
    for word in set(_words(question)):
        counts = np.array([passage[word] for passage in passages], dtype=float)
        found = np.count_nonzero(counts)
        rarity = math.log(1 + (len(passages) - found + 0.5) / (found + 0.5))
        best_possible += 1.5 * rarity
        if found:
            scores += rarity * counts * 2.5 / (counts + 1.5 * (0.25 + 0.75 * lengths / average))
    return np.minimum(scores / best_possible, 1) if best_possible else scores


class RAGPipeline:
    """
    RAG (Retrieval-Augmented Generation) pipeline for document Q&A.

    Each object holds one document. Create one per user or request.

    Pipeline: Text → Chunking → Embedding (MiniLM) → FAISS Index and word counts → Retrieval → Ollama LLM → Answer
    """

    def __init__(self):
        """Initialize the RAG pipeline with configuration settings."""
        self.rag_config = _config.get("rag", {})
        self.chunk_size = self.rag_config.get("chunk_size", 500)
        self.chunk_overlap = self.rag_config.get("chunk_overlap", 50)
        self.top_k = self.rag_config.get("top_k", 3)
        self.llm_model = self.rag_config.get("llm_model") or "auto"
        self.ollama_url = ollama_url(_config)
        self.embedding_model_name = self.rag_config.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Lazy-loaded components
        self._embedding_model = None
        self._faiss_index = None
        self._chunks: List[str] = []
        self._chunk_words: List[Counter] = []
        self._chunk_pages: List[str] = []

    # -----------------------------------------------------------------------
    # Lazy Loading
    # -----------------------------------------------------------------------

    @property
    def embedding_model(self):
        """Lazy-load the sentence transformer embedding model."""
        if self._embedding_model is None:
            self._embedding_model = _load_embedding_model(self.embedding_model_name)
        return self._embedding_model

    # -----------------------------------------------------------------------
    # Text Chunking
    # -----------------------------------------------------------------------

    def _chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.

        Args:
            text: The document text to chunk.

        Returns:
            List of text chunks.
        """
        if not text or not text.strip():
            return []

        chunks = []
        start = 0
        text_length = len(text)

        while start < text_length:
            end = start + self.chunk_size

            # Try to break at a sentence boundary
            if end < text_length:
                # Look for the last sentence-ending punctuation within the chunk
                last_period = max(text.rfind(".", start, end), text.rfind("।", start, end))  # "।" in Hindi
                last_newline = text.rfind("\n", start, end)
                break_point = max(last_period, last_newline)

                if break_point > start + self.chunk_size // 2:
                    end = break_point + 1

            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)

            # Move start forward with overlap
            new_start = end - self.chunk_overlap
            if new_start <= start:
                start = end  # Prevent infinite loop
            else:
                start = new_start

        return chunks

    # -----------------------------------------------------------------------
    # Document Indexing
    # -----------------------------------------------------------------------

    def split(self, text: str, page_starts: Optional[List[int]] = None) -> List[Dict[str, str]]:
        """Split a text into passages. Each has its "text", and its "page" if the text has several pages."""
        chunks = self._chunk_text(text)
        has_pages = page_starts and len(page_starts) > 1
        pages = self._find_pages(text, chunks, page_starts) if has_pages else [""] * len(chunks)
        return [{"text": chunk, "page": page} for chunk, page in zip(chunks, pages)]

    @staticmethod
    def _find_pages(text: str, chunks: List[str], page_starts: List[int]) -> List[str]:
        """Which page each chunk is on, such as "3" or "3-4"."""
        pages, at = [], 0
        for chunk in chunks:
            at = max(at, text.find(chunk, at))
            first, last = (bisect_right(page_starts, place) for place in (at, at + len(chunk) - 1))
            pages.append(str(first) if first == last else f"{first}-{last}")
        return pages

    def index_document(self, text: str, page_starts: Optional[List[int]] = None) -> int:
        """
        Chunk, embed, and index a document for retrieval.

        Args:
            text: The document text to index.
            page_starts: Where each page starts in the text, if it has pages.
                The answers then say which page they come from.

        Returns:
            Number of chunks created.
        """
        import faiss

        # Clear any existing index
        self.clear()

        # Chunk the text
        passages = self.split(text, page_starts)
        self._chunks = [passage["text"] for passage in passages]
        self._chunk_pages = [passage["page"] for passage in passages]
        if not self._chunks:
            logger.warning("No chunks created from document text.")
            return 0

        logger.info(f"Created {len(self._chunks)} chunks from document.")

        # Count the words, and turn the meaning into vectors
        self._chunk_words = [Counter(_words(chunk)) for chunk in self._chunks]
        embeddings = self._embed(self._chunks)

        # Build FAISS index
        dimension = embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatIP(dimension)
        self._faiss_index.add(embeddings)

        logger.info(
            f"FAISS index built with {self._faiss_index.ntotal} vectors "
            f"of dimension {dimension}."
        )

        return len(self._chunks)

    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------

    def _embed(self, texts: List[str], is_question: bool = False) -> np.ndarray:
        """Turn texts into vectors of length 1, so that similar meanings score close to 1."""
        # Some models want a few fixed words before a question
        words_before = getattr(self.embedding_model, "prompts", {}).get("query") if is_question else None
        options = {"prompt": words_before} if words_before else {}
        vectors = self.embedding_model.encode(texts, show_progress_bar=False, convert_to_numpy=True, **options)
        vectors = np.asarray(vectors, dtype=np.float32)
        return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Retrieve the most relevant chunks for a query.

        The search compares the meaning, and also looks for the exact words. That
        finds names, codes and amounts, which have little meaning on their own.

        Args:
            query: The search query.
            top_k: Number of chunks to retrieve (default: config value).

        Returns:
            List of (chunk_text, score) tuples, best first.
        """
        return [(self._chunks[i], score) for i, score in self._search(query, top_k)]

    def _search(self, query: str, top_k: Optional[int] = None) -> List[Tuple[int, float]]:
        """Return the numbers of the best chunks, and their scores."""
        if self._faiss_index is None or not self._chunks:
            logger.warning("No document indexed. Call index_document() first.")
            return []

        k = top_k or self.top_k
        k = min(k, len(self._chunks))  # Don't request more than available

        meaning, order = self._faiss_index.search(self._embed([query], True), len(self._chunks))
        scores = _WORD_WEIGHT * _word_scores(query, self._chunk_words)
        scores[order[0]] += meaning[0]
        best = np.argsort(-scores, kind="stable")[:k]
        return [(int(i), float(scores[i])) for i in best]

    # -----------------------------------------------------------------------
    # Answer Generation (Ollama)
    # -----------------------------------------------------------------------

    def _pick_model(self) -> str:
        """The model from config.yaml, or the best one in Ollama that fits this computer."""
        if self.llm_model != "auto":
            return self.llm_model
        response = requests.get(f"{self.ollama_url}/api/tags", timeout=5)
        response.raise_for_status()
        return best_language_model([model["name"] for model in response.json().get("models", [])], find_mode(_config))

    def generate_answer(
        self, query: str, context_chunks: List[str]
    ) -> str:
        """
        Generate an answer using Ollama LLM with retrieved context.

        Args:
            query: The user's question.
            context_chunks: List of relevant text chunks.

        Returns:
            Generated answer string.
        """
        # Build the prompt
        context = "\n\n---\n\n".join(context_chunks)
        prompt = (
            "You are a helpful document assistant. Answer the question based ONLY on "
            "the provided context. If the answer is not in the context, say "
            "\"I cannot find the answer in the document.\"\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )

        try:
            model = self._pick_model()
            if not model:
                return ("❌ Ollama has no model to write answers with yet. "
                        f"Get one with: `ollama pull {LANGUAGE_MODELS['light'][0]}`")
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": model,
                    "prompt": prompt,
                    "stream": False,
                    # Temperature 0 means no randomness: the same question gets the same answer
                    "options": {"temperature": 0, "num_predict": 512},
                },
                timeout=180,  # a large model needs a while to load the first time
            )
            response.raise_for_status()
            result = response.json()
            return result.get("response", "No response generated.")

        except requests.exceptions.ConnectionError:
            return (
                "❌ Could not connect to Ollama. "
                "Please make sure Ollama is running: `ollama serve`"
            )
        except requests.exceptions.Timeout:
            return "❌ Ollama request timed out. The model may be loading."
        except Exception as e:
            return f"❌ Error generating answer: {str(e)}"

    # -----------------------------------------------------------------------
    # Full Q&A Pipeline
    # -----------------------------------------------------------------------

    def query(self, question: str) -> Dict[str, Any]:
        """
        Run the full RAG pipeline: retrieve relevant chunks and generate an answer.

        Args:
            question: The user's question about the document.

        Returns:
            Dictionary with 'answer', 'sources' (chunks), 'pages' (the page of
            each source, or "" if the document has no pages), and 'num_chunks'.
        """
        if self._faiss_index is None or not self._chunks:
            return {
                "answer": "No document has been indexed. Please upload a document first.",
                "sources": [],
                "pages": [],
                "num_chunks": 0,
            }

        # Retrieve relevant chunks
        best = [i for i, _ in self._search(question)]
        context_chunks = [self._chunks[i] for i in best]

        # Generate answer
        answer = self.generate_answer(question, context_chunks)

        return {
            "answer": answer,
            "sources": context_chunks,
            "pages": [self._chunk_pages[i] for i in best],
            "num_chunks": len(context_chunks),
        }

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def clear(self):
        """Reset the indexed document data."""
        self._faiss_index = None
        self._chunks = []
        self._chunk_words = []
        self._chunk_pages = []

    def is_indexed(self) -> bool:
        """Check if a document is currently indexed."""
        return self._faiss_index is not None and len(self._chunks) > 0

    def get_chunk_count(self) -> int:
        """Get the number of indexed chunks."""
        return len(self._chunks)
