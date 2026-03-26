"""
DocuMind AI Pipeline Modules
- parser: Document parsing (PDF, EML, images)
- classifier: RoBERTa-based document classification
- extractor: Rule-based entity extraction
- rag: RAG pipeline (embeddings, FAISS, LLM)
"""

from .parser import parse_document, parse_uploaded_file
from .classifier import DocumentClassifier
from .extractor import EntityExtractor
from .rag import RAGPipeline
