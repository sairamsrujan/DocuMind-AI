"""
DocuMind AI - FastAPI REST Backend
Exposes all pipeline features as HTTP endpoints for programmatic access.
"""

import os
import sys
import logging
import tempfile
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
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

app = FastAPI(
    title="DocuMind AI API",
    description="REST API for DocuMind AI document intelligence pipeline.",
    version="1.0.0",
)

# Enable CORS for external access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Lazy-loaded singletons
# ---------------------------------------------------------------------------

_classifier: Optional[DocumentClassifier] = None
_extractor: Optional[EntityExtractor] = None
_rag: Optional[RAGPipeline] = None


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


def get_rag() -> RAGPipeline:
    global _rag
    if _rag is None:
        _rag = RAGPipeline()
    return _rag




# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------

class TextRequest(BaseModel):
    text: str


class QuestionRequest(BaseModel):
    text: str
    question: str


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
async def classify_file(file: UploadFile = File(...)):
    """Classify an uploaded document."""
    classifier = get_classifier()
    if not classifier.is_loaded:
        raise HTTPException(status_code=503, detail="Classifier model not trained.")

    content = await file.read()
    text, metadata = parse_uploaded_file(content, file.filename or "upload")

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted from the file.")

    category, confidence = classifier.predict(text)
    all_scores = classifier.predict_with_scores(text)

    return {
        "filename": file.filename,
        "category": category,
        "confidence": confidence,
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
    return {"category": category, "confidence": confidence}


@app.post("/api/extract")
async def extract_entities(file: UploadFile = File(...)):
    """Extract entities from an uploaded document."""
    content = await file.read()
    text, metadata = parse_uploaded_file(content, file.filename or "upload")

    if not text or not text.strip():
        raise HTTPException(status_code=400, detail="No text could be extracted.")

    extractor = get_extractor()
    entities = extractor.extract_all(text)
    return {"filename": file.filename, "entities": entities, "metadata": metadata}


@app.post("/api/extract-text")
def extract_entities_text(req: TextRequest):
    """Extract entities from raw text."""
    extractor = get_extractor()
    entities = extractor.extract_all(req.text)
    return {"entities": entities}





@app.post("/api/ask")
def ask_question(req: QuestionRequest):
    """Answer a question about a document using RAG."""
    rag = get_rag()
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
    uvicorn.run(app, host="0.0.0.0", port=8000)
