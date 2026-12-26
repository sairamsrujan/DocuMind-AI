"""
DocuMind AI - Document Parser Module
Handles parsing of PDF, EML, DOCX, and Image files for text extraction.
"""

import os
import io
import re
import shutil
import yaml
import logging
from html.parser import HTMLParser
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
    """Get the Tesseract path from config, or find it on the system."""
    configured = (_config.get("tesseract") or {}).get("path")
    if configured and os.path.isfile(configured):
        return configured
    return shutil.which("tesseract") or configured or "tesseract"


def _ocr_image(img) -> str:
    """Run Tesseract OCR on a PIL image and return the text."""
    if pytesseract is None or Image is None:
        raise ImportError("pytesseract and Pillow (PIL) must be installed to read scans.")

    pytesseract.pytesseract.tesseract_cmd = _get_tesseract_path()
    if img.mode != "RGB":
        img = img.convert("RGB")
    return pytesseract.image_to_string(img)


# ---------------------------------------------------------------------------
# PDF Parsing
# ---------------------------------------------------------------------------

# A page with fewer visible characters than this is treated as a possible scan.
_MIN_PAGE_CHARS = 20

# Images smaller than this on either side are logos or icons, not scanned text.
_MIN_SCAN_PIXELS = 200


def _ocr_pdf_page(page) -> str:
    """OCR the pictures stored in a PDF page. Returns "" if there are none."""
    texts = []
    for picture in page.images:
        img = picture.image
        if img is None or min(img.size) < _MIN_SCAN_PIXELS:
            continue
        if page.rotation:
            img = img.rotate(-page.rotation, expand=True)
        texts.append(_ocr_image(img))
    return "\n".join(texts)


def _extract_pdf_text(reader) -> Tuple[str, int]:
    """Get text from every page, using OCR only on pages that have no text.

    Returns the text and the number of pages that were read with OCR.
    One bad page is skipped, but if nothing at all is read the error is raised.
    """
    text = ""
    ocr_pages = 0
    ocr_error = None
    for number, page in enumerate(reader.pages, 1):
        page_text = page.extract_text() or ""
        if len("".join(page_text.split())) < _MIN_PAGE_CHARS:
            try:
                ocr_text = _ocr_pdf_page(page)
            except Exception as e:
                logger.warning(f"OCR failed on page {number}: {e}")
                ocr_text, ocr_error = "", e
            if ocr_text.strip():
                page_text = f"{page_text}\n{ocr_text}".strip()
                ocr_pages += 1
        text += page_text + "\n"

    if ocr_error is not None and not text.strip():
        raise ocr_error
    return text, ocr_pages


def parse_pdf(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a PDF file on disk."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")

    reader = PdfReader(file_path)
    text, ocr_pages = _extract_pdf_text(reader)

    metadata = {
        "filename": os.path.basename(file_path),
        "format": "pdf",
        "page_count": len(reader.pages),
        "ocr_pages": ocr_pages,
        "file_size": os.path.getsize(file_path),
    }
    return text, metadata


def parse_pdf_bytes(file_bytes: bytes, filename: str = "unknown.pdf") -> Tuple[str, Dict[str, Any]]:
    """Parse a PDF from raw bytes."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")

    reader = PdfReader(io.BytesIO(file_bytes))
    text, ocr_pages = _extract_pdf_text(reader)

    metadata = {
        "filename": filename,
        "format": "pdf",
        "page_count": len(reader.pages),
        "ocr_pages": ocr_pages,
        "file_size": len(file_bytes),
    }
    return text, metadata


# ---------------------------------------------------------------------------
# EML (Email) Parsing
# ---------------------------------------------------------------------------

def parse_eml(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Parse an EML email file from disk."""
    with open(file_path, "rb") as f:
        return parse_eml_bytes(f.read(), os.path.basename(file_path))


def parse_eml_bytes(file_bytes: bytes, filename: str = "unknown.eml") -> Tuple[str, Dict[str, Any]]:
    """Parse an EML email file from raw bytes."""
    from email import message_from_bytes
    from email.policy import default

    msg = message_from_bytes(file_bytes, policy=default)
    return _process_eml_message(msg, filename, len(file_bytes))


class _HtmlToText(HTMLParser):
    """Keep the words of a web page and drop the tags, styles and scripts."""

    NEW_LINE = {"p", "br", "div", "tr", "li", "table", "ul", "ol", "h1", "h2", "h3", "h4"}
    HIDDEN = {"script", "style", "head", "title"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.hidden = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden += 1
        elif tag in self.NEW_LINE:
            self.parts.append("\n")
        elif tag in ("td", "th"):
            self.parts.append("\t")

    def handle_endtag(self, tag):
        if tag in self.HIDDEN:
            self.hidden = max(0, self.hidden - 1)
        elif tag in self.NEW_LINE:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(re.sub(r"\s+", " ", data))


def _html_to_text(html: str) -> str:
    page = _HtmlToText()
    page.feed(html)
    page.close()
    lines = (line.strip() for line in "".join(page.parts).split("\n"))
    return "\n".join(line for line in lines if line)


def _email_part_text(part) -> str:
    """Get the text of one part of an email, even if its encoding is unknown."""
    try:
        text = part.get_content()
    except (LookupError, UnicodeError):
        text = (part.get_payload(decode=True) or b"").decode("utf-8", errors="replace")
    return _html_to_text(text) if part.get_content_type() == "text/html" else text


def _process_eml_message(msg, filename: str, file_size: int) -> Tuple[str, Dict[str, Any]]:
    """Helper to extract text and metadata from an email message object."""
    # Put the details on top, so classification, extraction and Q&A can use them
    names = ("From", "To", "Cc", "Date", "Subject")
    text = "\n".join(f"{name}: {msg[name]}" for name in names if msg[name])

    # Plain text is best. The HTML version is used when there is no plain text.
    bodies = (msg.get_body(preferencelist=(kind,)) for kind in ("plain", "html"))
    body = next((t for t in (_email_part_text(b) for b in bodies if b) if t.strip()), "")
    attached = [
        _email_part_text(part) for part in msg.iter_attachments()
        if part.get_content_type() == "text/plain"
    ] if msg.is_multipart() else []
    text = "\n\n".join([text, body, *attached]).strip()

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

    img = Image.open(file_path)
    text = _ocr_image(img)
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

    img = Image.open(io.BytesIO(file_bytes))
    text = _ocr_image(img)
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

def _docx_text(part) -> str:
    """Get text from paragraphs and tables, in the order they appear."""
    lines = []
    for block in part.iter_inner_content():
        if hasattr(block, "rows"):
            for row in block.rows:
                # A merged cell is listed once for each column it covers
                cells = {id(cell._tc): cell for cell in row.cells}.values()
                lines.append("\t".join(" ".join(_docx_text(cell).split()) for cell in cells))
        else:
            lines.append(block.text)
    return "\n".join(lines)


def parse_docx(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a DOCX file on disk."""
    if Document is None:
        raise ImportError("python-docx must be installed for DOCX parsing.")

    doc = Document(file_path)
    text = _docx_text(doc)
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
    text = _docx_text(doc)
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

