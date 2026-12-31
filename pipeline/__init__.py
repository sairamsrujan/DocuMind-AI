"""
DocuMind AI Pipeline Modules
- parser: Document parsing (PDF, EML, images)
- classifier: RoBERTa-based document classification
- extractor: Rule-based entity extraction
- invoice: Invoice number and total, using word positions, with the total checked by adding up
- budget: Period, total and items of a budget, checked by adding up
- page: The words of a scanned page and where they are, used by invoice and budget
- mac_reader: The text reader built into macOS (Tesseract is used on other computers)
- folder: One line about every document in a folder, as a CSV file
- library: Questions about all documents of a folder
- look, siglip: Models that look at the page of a scan or photo
- learning: Remembers the types that the user corrects, and the user's own types
- meaning: Documents in Hindi, Telugu and other languages
- vision: Asks a model that can see for what was missed on an invoice, or for a second look at the type
- rag: RAG pipeline (embeddings, FAISS, LLM)
"""

# Loaded only when they are used. Reading a page needs no trained model, and loading
# those takes seconds and a lot of memory.
_PLACES = {
    "parse_document": "parser",
    "parse_uploaded_file": "parser",
    "DocumentClassifier": "classifier",
    "EntityExtractor": "extractor",
    "RAGPipeline": "rag",
}
__all__ = list(_PLACES)


def __getattr__(name):
    if name not in _PLACES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f".{_PLACES[name]}", __name__), name)
