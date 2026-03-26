"""
DocuMind AI - Document Parser Module
Handles parsing of PDF, EML, DOCX, and Image files for text extraction.
"""

import os
import io
import yaml
import logging
from typing import Tuple, Dict, Any, Optional

# Optional imports with graceful degradation
try:
    import pytesseract
    from PIL import Image
except ImportError:
    pytesseract = None
    Image = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None

logger = logging.getLogger(__name__)

# Load configuration
_config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
try:
    with open(_config_path, "r") as f:
        _config = yaml.safe_load(f)
except Exception as e:
    logger.error(f"Error loading config: {e}")
    _config = {}


def _get_tesseract_path() -> str:
    """Get Tesseract OCR executable path from config."""
    return _config.get("models", {}).get("tesseract_path", "/usr/local/bin/tesseract")


# ---------------------------------------------------------------------------
# PDF Parsing
# ---------------------------------------------------------------------------

def parse_pdf(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a PDF file on disk."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")

    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    
    metadata = {
        "filename": os.path.basename(file_path),
        "format": "pdf",
        "page_count": len(reader.pages),
        "file_size": os.path.getsize(file_path),
    }
    return text, metadata


def parse_pdf_bytes(file_bytes: bytes, filename: str = "unknown.pdf") -> Tuple[str, Dict[str, Any]]:
    """Parse a PDF from raw bytes."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")

    reader = PdfReader(io.BytesIO(file_bytes))
    text = ""
    for page in reader.pages:
        text += (page.extract_text() or "") + "\n"
    
    metadata = {
        "filename": filename,
        "format": "pdf",
        "page_count": len(reader.pages),
        "file_size": len(file_bytes),
    }
    return text, metadata


# ---------------------------------------------------------------------------
# EML (Email) Parsing
# ---------------------------------------------------------------------------

def parse_eml(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Parse an EML email file from disk."""
    from email import message_from_file
    from email.policy import default

    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        msg = message_from_file(f, policy=default)
    
    return _process_eml_message(msg, os.path.basename(file_path), os.path.getsize(file_path))


def parse_eml_bytes(file_bytes: bytes, filename: str = "unknown.eml") -> Tuple[str, Dict[str, Any]]:
    """Parse an EML email file from raw bytes."""
    from email import message_from_bytes
    from email.policy import default

    msg = message_from_bytes(file_bytes, policy=default)
    return _process_eml_message(msg, filename, len(file_bytes))


def _process_eml_message(msg, filename: str, file_size: int) -> Tuple[str, Dict[str, Any]]:
    """Helper to extract text and metadata from an email message object."""
    text = ""
    if msg.is_multipart():
        for part in msg.walk():
            content_type = part.get_content_type()
            if content_type == "text/plain":
                text += part.get_content()
    else:
        text = msg.get_content()
    
    metadata = {
        "filename": filename,
        "format": "eml",
        "subject": msg.get("Subject", "No Subject"),
        "from": msg.get("From", "Unknown"),
        "to": msg.get("To", "Unknown"),
        "date": msg.get("Date", "Unknown"),
        "file_size": file_size,
    }
    return text, metadata


# ---------------------------------------------------------------------------
# Image Parsing (OCR)
# ---------------------------------------------------------------------------

def parse_image(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from an image using OCR."""
    if pytesseract is None or Image is None:
        raise ImportError("pytesseract and Pillow (PIL) must be installed for image parsing.")

    pytesseract.pytesseract.tesseract_cmd = _get_tesseract_path()
    img = Image.open(file_path)
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    text = pytesseract.image_to_string(img)
    metadata = {
        "filename": os.path.basename(file_path),
        "format": "image",
        "image_size": img.size,
        "image_mode": img.mode,
        "file_size": os.path.getsize(file_path),
    }
    return text, metadata


def parse_image_bytes(file_bytes: bytes, filename: str = "unknown.png") -> Tuple[str, Dict[str, Any]]:
    """Extract text from image bytes using OCR."""
    if pytesseract is None or Image is None:
        raise ImportError("pytesseract and Pillow (PIL) must be installed for image parsing.")

    pytesseract.pytesseract.tesseract_cmd = _get_tesseract_path()
    img = Image.open(io.BytesIO(file_bytes))
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    text = pytesseract.image_to_string(img)
    metadata = {
        "filename": filename,
        "format": "image",
        "image_size": img.size,
        "image_mode": img.mode,
        "file_size": len(file_bytes),
    }
    return text, metadata


# ---------------------------------------------------------------------------
# DOCX Parsing
# ---------------------------------------------------------------------------

def parse_docx(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a DOCX file on disk."""
    if Document is None:
        raise ImportError("python-docx must be installed for DOCX parsing.")

    doc = Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    metadata = {
        "filename": os.path.basename(file_path),
        "format": "docx",
        "file_size": os.path.getsize(file_path),
        "paragraph_count": len(doc.paragraphs),
    }
    return text, metadata


def parse_docx_bytes(file_bytes: bytes, filename: str = "unknown.docx") -> Tuple[str, Dict[str, Any]]:
    """Extract text from DOCX bytes."""
    if Document is None:
        raise ImportError("python-docx must be installed for DOCX parsing.")

    doc = Document(io.BytesIO(file_bytes))
    text = "\n".join([para.text for para in doc.paragraphs])
    metadata = {
        "filename": filename,
        "format": "docx",
        "file_size": len(file_bytes),
        "paragraph_count": len(doc.paragraphs),
    }
    return text, metadata


# ---------------------------------------------------------------------------
# Universal Parsers
# ---------------------------------------------------------------------------

def parse_document(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Parse a document from disk based on its extension."""
    ext = os.path.splitext(file_path)[1].lower()
    
    if ext == ".pdf":
        return parse_pdf(file_path)
    elif ext == ".eml":
        return parse_eml(file_path)
    elif ext == ".docx":
        return parse_docx(file_path)
    elif ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"):
        return parse_image(file_path)
    else:
        raise ValueError(f"Unsupported format: {ext}. Supported: .pdf, .eml, .docx, images")


def parse_uploaded_file(file_or_bytes, filename: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """Parse an uploaded file.

    Accepts two calling conventions:
      1. parse_uploaded_file(streamlit_uploaded_file)
         — A Streamlit UploadedFile object with .name and .read() attributes.
      2. parse_uploaded_file(raw_bytes, filename)
         — Raw file bytes and a filename string.
    """
    # Determine file_bytes and filename
    if isinstance(file_or_bytes, bytes):
        # Called as: parse_uploaded_file(raw_bytes, "file.pdf")
        file_bytes = file_or_bytes
        if filename is None:
            filename = "unknown"
    else:
        # Called as: parse_uploaded_file(streamlit_uploaded_file)
        filename = file_or_bytes.name
        file_bytes = file_or_bytes.read()

    file_extension = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''

    if file_extension == 'pdf':
        return parse_pdf_bytes(file_bytes, filename)
    elif file_extension == 'eml':
        return parse_eml_bytes(file_bytes, filename)
    elif file_extension == 'docx':
        return parse_docx_bytes(file_bytes, filename)
    elif file_extension in ('png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'):
        return parse_image_bytes(file_bytes, filename)
    else:
        raise ValueError(f"Unsupported format: {file_extension}. Supported: .pdf, .eml, .docx, images")

