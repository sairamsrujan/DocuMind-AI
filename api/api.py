"""
DocuMind AI - FastAPI REST Backend
Exposes all pipeline features as HTTP endpoints for programmatic access.

By default only this computer can reach it. Before sharing it on a network, set
a password in the DOCUMIND_API_KEY environment variable. Callers then send it in
the X-API-Key header.
"""

import os
import sys
import logging
import secrets
from typing import Optional

import yaml
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import requests as http_requests

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.parser import parse_uploaded_file
from pipeline.classifier import DocumentClassifier
from pipeline.extractor import EntityExtractor
from pipeline.rag import RAGPipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

with open(os.path.join(PROJECT_ROOT, "config.yaml"), "r") as f:
    _config = yaml.safe_load(f).get("api") or {}

MAX_UPLOAD_BYTES = int(_config.get("max_upload_mb", 25) * 1024 * 1024)
MAX_TEXT_LENGTH = 2_000_000


def check_password(x_api_key: Optional[str] = Header(None)):
    """Refuse callers without the right key, if a key has been set."""
    expected = os.environ.get("DOCUMIND_API_KEY")
    if expected and not secrets.compare_digest((x_api_key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or wrong X-API-Key header.")


app = FastAPI(
    title="DocuMind AI API",
    description="REST API for DocuMind AI document intelligence pipeline.",
    version="1.0.0",
    dependencies=[Depends(check_password)],
)

# Only the websites listed in config.yaml may call the API from a browser
app.add_middleware(
    CORSMiddleware,
    allow_origins=_config.get("allowed_origins", []),
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_classifier: Optional[DocumentClassifier] = None
_extractor: Optional[EntityExtractor] = None


def get_classifier() -> DocumentClassifier:
    global _classifier
    if _classifier is None:
        _classifier = DocumentClassifier()
    return _classifier


def get_extractor() -> EntityExtractor:
    global _extractor
    if _extractor is None:
        _extractor = EntityExtractor()
    return _extractor




# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TextRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_LENGTH)


class ExtractTextRequest(TextRequest):
    doc_type: Optional[str] = None


class QuestionRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_LENGTH)
    question: str


def read_upload(file: UploadFile) -> tuple:
    """Return the text and metadata of an uploaded file, or a clear error."""
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        limit = MAX_UPLOAD_BYTES // (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"The file is larger than {limit} MB.")

    try:
        text, metadata = parse_uploaded_file(content, file.filename or "upload")
    except ValueError as e:  # an unsupported file type
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.warning(f"Could not read an uploaded file: {e}")
        if type(e).__name__ == "TesseractNotFoundError":
            raise HTTPException(status_code=503, detail="OCR (Tesseract) is not installed on the server.")
        raise HTTPException(status_code=400, detail="The file could not be read. It may be damaged.")

    if not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the file.")
    return text, metadata


def check_doc_type(doc_type: Optional[str]) -> Optional[str]:
    """Refuse a document type that does not exist, so typos are not ignored."""
    if not doc_type:
        return None
    categories = get_classifier().get_categories()
    if categories and doc_type.lower() not in [c.lower() for c in categories]:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown doc_type '{doc_type}'. Use one of: {', '.join(categories)}",
        )
    return doc_type


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health_check():
    """Health-check endpoint."""
    classifier = get_classifier()
    ollama_ok = False
    try:
        r = http_requests.get("http://localhost:11434/api/tags", timeout=2)
        ollama_ok = r.status_code == 200
    except Exception:
        pass

    return {
        "status": "ok",
        "classifier_loaded": classifier.is_loaded,
        "ollama_connected": ollama_ok,
    }


@app.post("/api/classify")
def classify_file(file: UploadFile = File(...)):
    """Classify an uploaded document."""
    classifier = get_classifier()
    if not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Classifier model not trained.")

    text, metadata = read_upload(file)

    all_scores = classifier.predict_with_scores(text)
    category, confidence = next(iter(all_scores.items()))

    return {
        "filename": file.filename,
        "category": category,
        "confidence": confidence,
        "needs_review": classifier.needs_review(confidence),
        "scores": dict(list(all_scores.items())[:5]),
        "metadata": metadata,
    }


@app.post("/api/classify-text")
def classify_text(req: TextRequest):
    """Classify raw text."""
    classifier = get_classifier()
    if not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Classifier model not trained.")

    category, confidence = classifier.predict(req.text)
    return {
        "category": category,
        "confidence": confidence,
        "needs_review": classifier.needs_review(confidence),
    }


@app.post("/api/extract")
def extract_entities(
    file: UploadFile = File(...), doc_type: Optional[str] = Form(None)
):
    """Extract entities from an uploaded document.

    Send doc_type (for example "invoice") to also get details for that type.
    """
    doc_type = check_doc_type(doc_type)
    text, metadata = read_upload(file)

    extractor = get_extractor()
    entities = extractor.extract_all(text, doc_type)
    return {"filename": file.filename, "entities": entities, "metadata": metadata}


@app.post("/api/extract-text")
def extract_entities_text(req: ExtractTextRequest):
    """Extract entities from raw text. doc_type works as in /api/extract."""
    doc_type = check_doc_type(req.doc_type)
    extractor = get_extractor()
    entities = extractor.extract_all(req.text, doc_type)
    return {"entities": entities}





@app.post("/api/ask")
def ask_question(req: QuestionRequest):
    """Answer a question about a document using RAG."""
    rag = RAGPipeline()  # one per request, so users never share a document
    num_chunks = rag.index_document(req.text)
    if num_chunks == 0:
        raise HTTPException(status_code=400, detail="No text chunks could be created.")

    result = rag.query(req.question)
    return {
        "answer": result.get("answer", "No answer generated."),
        "sources": result.get("sources", []),
    }


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
