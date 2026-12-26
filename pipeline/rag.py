"""
DocuMind AI - RAG (Retrieval-Augmented Generation) Pipeline Module
Combines FAISS vector search with Ollama LLM for document Q&A.
"""

import os
import logging
import threading
from typing import List, Tuple, Optional, Dict, Any

import numpy as np
import yaml
import requests

logger = logging.getLogger(__name__)

# Load configuration
_config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
with open(_config_path, "r") as f:
    _config = yaml.safe_load(f)


# The embedding model is large and holds no user data, so every pipeline shares
# one copy. The document index is private to each RAGPipeline object.
_embedding_models: Dict[str, Any] = {}
_embedding_lock = threading.Lock()


def _load_embedding_model(name: str):
    """Load an embedding model once and reuse it."""
    with _embedding_lock:
        if name not in _embedding_models:
            from sentence_transformers import SentenceTransformer

            logger.info(f"Loading embedding model: {name}")
            _embedding_models[name] = SentenceTransformer(name)
            logger.info("Embedding model loaded.")
        return _embedding_models[name]


class RAGPipeline:
    """
    RAG (Retrieval-Augmented Generation) pipeline for document Q&A.

    Each object holds one document. Create one per user or request.

    Pipeline: Text → Chunking → Embedding (MiniLM) → FAISS Index → Retrieval → Ollama LLM → Answer
    """

    def __init__(self):
        """Initialize the RAG pipeline with configuration settings."""
        self.rag_config = _config.get("rag", {})
        self.chunk_size = self.rag_config.get("chunk_size", 500)
        self.chunk_overlap = self.rag_config.get("chunk_overlap", 50)
        self.top_k = self.rag_config.get("top_k", 3)
        self.llm_model = self.rag_config.get("llm_model", "qwen2:1.5b")
        self.ollama_url = self.rag_config.get("ollama_url", "http://localhost:11434")
        self.embedding_model_name = self.rag_config.get(
            "embedding_model", "sentence-transformers/all-MiniLM-L6-v2"
        )

        # Lazy-loaded components
        self._embedding_model = None
        self._faiss_index = None
        self._chunks: List[str] = []
        self._chunk_embeddings: Optional[np.ndarray] = None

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
                last_period = text.rfind(".", start, end)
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

    def index_document(self, text: str) -> int:
        """
        Chunk, embed, and index a document for retrieval.

        Args:
            text: The document text to index.

        Returns:
            Number of chunks created.
        """
        import faiss

        # Clear any existing index
        self.clear()

        # Chunk the text
        self._chunks = self._chunk_text(text)
        if not self._chunks:
            logger.warning("No chunks created from document text.")
            return 0

        logger.info(f"Created {len(self._chunks)} chunks from document.")

        # Generate embeddings
        self._chunk_embeddings = self.embedding_model.encode(
            self._chunks,
            show_progress_bar=False,
            convert_to_numpy=True,
        )

        # Build FAISS index
        dimension = self._chunk_embeddings.shape[1]
        self._faiss_index = faiss.IndexFlatL2(dimension)
        self._faiss_index.add(self._chunk_embeddings.astype(np.float32))

        logger.info(
            f"FAISS index built with {self._faiss_index.ntotal} vectors "
            f"of dimension {dimension}."
        )

        return len(self._chunks)

    # -----------------------------------------------------------------------
    # Retrieval
    # -----------------------------------------------------------------------

    def retrieve(self, query: str, top_k: Optional[int] = None) -> List[Tuple[str, float]]:
        """
        Retrieve the most relevant chunks for a query.

        Args:
            query: The search query.
            top_k: Number of chunks to retrieve (default: config value).

        Returns:
            List of (chunk_text, distance_score) tuples.
        """
        if self._faiss_index is None or not self._chunks:
            logger.warning("No document indexed. Call index_document() first.")
            return []

        k = top_k or self.top_k
        k = min(k, len(self._chunks))  # Don't request more than available

        # Embed the query
        query_embedding = self.embedding_model.encode(
            [query], convert_to_numpy=True
        ).astype(np.float32)

        # Search FAISS
        distances, indices = self._faiss_index.search(query_embedding, k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self._chunks):
                results.append((self._chunks[idx], float(distances[0][i])))

        return results

    # -----------------------------------------------------------------------
    # Answer Generation (Ollama)
    # -----------------------------------------------------------------------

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
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self.llm_model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": 0.3,
                        "top_p": 0.9,
                        "num_predict": 512,
                    },
                },
                timeout=60,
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
            Dictionary with 'answer', 'sources' (chunks), and 'num_chunks'.
        """
        if self._faiss_index is None or not self._chunks:
            return {
                "answer": "No document has been indexed. Please upload a document first.",
                "sources": [],
                "num_chunks": 0,
            }

        # Retrieve relevant chunks
        results = self.retrieve(question)
        context_chunks = [chunk for chunk, _ in results]

        # Generate answer
        answer = self.generate_answer(question, context_chunks)

        return {
            "answer": answer,
            "sources": context_chunks,
            "num_chunks": len(context_chunks),
        }

    # -----------------------------------------------------------------------
    # Utility
    # -----------------------------------------------------------------------

    def clear(self):
        """Reset the indexed document data."""
        self._faiss_index = None
        self._chunks = []
        self._chunk_embeddings = None

    def is_indexed(self) -> bool:
        """Check if a document is currently indexed."""
        return self._faiss_index is not None and len(self._chunks) > 0

    def get_chunk_count(self) -> int:
        """Get the number of indexed chunks."""
        return len(self._chunks)
