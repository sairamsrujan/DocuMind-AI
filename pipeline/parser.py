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
from concurrent.futures import ThreadPoolExecutor
from html.parser import HTMLParser
from typing import Tuple, Dict, Any, List, Optional

# Optional imports with graceful degradation
try:
    import pytesseract
    from PIL import Image, ImageOps
except ImportError:
    pytesseract = None
    Image = None
    ImageOps = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    from docx import Document
except ImportError:
    Document = None

from .languages import read_other_language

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


def get_tesseract():
    """Return pytesseract, set up to use the Tesseract program on this computer."""
    if pytesseract is None or Image is None:
        raise ImportError("pytesseract and Pillow (PIL) must be installed to read scans.")
    pytesseract.pytesseract.tesseract_cmd = _get_tesseract_path()
    return pytesseract


# A page with fewer clear words than this, or a smaller share of clear words,
# may have been scanned sideways.
_MIN_CLEAR_WORDS = 10
_MIN_CLEAR_SHARE = 0.15


def _count_words(table: str) -> Tuple[int, int]:
    """Count the words Tesseract is fairly sure of, and all words, in its table of results."""
    rows = [line.split("\t") for line in table.split("\n")[1:]]
    words = [(float(row[-2]), row[-1]) for row in rows if len(row) == 12 and row[-1].strip()]
    clear = sum(sure > 60 and bool(re.fullmatch(r"[^\W\d_]{3,}[.,:]?", word)) for sure, word in words)
    return clear, len(words)


def _read_turned(img, turn: int = 0) -> Tuple[int, int, str]:
    """Turn a picture clockwise and OCR it. Returns its clear words, all words and the text."""
    if turn:
        img = img.rotate(-turn, expand=True)
    text, table = get_tesseract().run_and_get_multiple_output(img, extensions=["txt", "tsv"])
    return (*_count_words(table), text)


# Tesseract expects letters as large as on a sharp scan. Pictures sent by phone
# and many scans are much smaller. In tests, enlarging them first gave over a third
# more real words.
_SMALL = 2000
_LARGE = 3000
_MOST_TIMES = 4


def _enlarge(img):
    """Make a small picture of a page as large as a sharp scan."""
    longest = max(img.size)
    if not _MIN_SCAN_PIXELS <= longest < _SMALL:
        return img
    times = min(_LARGE / longest, _MOST_TIMES)
    return img.resize((round(img.width * times), round(img.height * times)), Image.LANCZOS)


def read_upright(img) -> Tuple[int, str]:
    """OCR a picture the right way up. Returns how far it was turned clockwise, and the text.

    A page scanned sideways or upside down is read as nonsense. So if few words
    are clear, the page is also read turned each way, and the clearest reading is
    kept. Asking Tesseract for the direction instead is often wrong on old scans.
    A page in Hindi or Telugu also has few clear words, so that is checked first.
    """
    get_tesseract()  # stops here with a clear message if OCR isn't installed
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = _enlarge(img)
    clear, words, text = _read_turned(img)
    if clear < max(_MIN_CLEAR_WORDS, _MIN_CLEAR_SHARE * words):
        other = read_other_language(img, get_tesseract(), clear)
        if other:
            return other
        turns = (90, 270, 180)
        with ThreadPoolExecutor(3) as pool:
            readings = zip(turns, pool.map(lambda turn: _read_turned(img, turn), turns))
            turn, (turned_clear, _, turned_text) = max(readings, key=lambda reading: reading[1][0])
        if turned_clear > max(2 * clear, clear + 3):
            return turn, turned_text
    return 0, text


def _ocr_image(img) -> str:
    """Run Tesseract OCR on a PIL image and return the text."""
    return read_upright(img)[1]


def _open_image(source):
    """Open a picture. Phone photos are turned the way the phone was held."""
    return ImageOps.exif_transpose(Image.open(source))


# ---------------------------------------------------------------------------
# PDF Parsing
# ---------------------------------------------------------------------------

# A page with fewer visible characters than this is treated as a possible scan.
_MIN_PAGE_CHARS = 20

# Images smaller than this on either side are logos or icons, not scanned text.
_MIN_SCAN_PIXELS = 200


def _drawn_pictures(part, seen: set) -> list:
    """The pictures that a page, or a part of it, really draws. Each one only once.

    A page may list all pictures of the whole document, and so may each of its
    parts. Following all of them, as page.images does, can take forever.
    """
    resources = part.get("/Resources")
    listed = resources.get_object().get("/XObject") if resources is not None else None
    if listed is None:
        return []
    listed = listed.get_object()
    drawing = part.get_contents() if hasattr(part, "get_contents") else part
    pictures = []
    for name in re.findall(rb"/([^\s/<>\[\]()]+)\s+Do\b", drawing.get_data() if drawing is not None else b""):
        found = listed.get("/" + name.decode("latin-1"))
        found = found.get_object() if found is not None else None
        if found is None or id(found) in seen:
            continue
        seen.add(id(found))
        if found.get("/Subtype") == "/Image":
            pictures.append(found)
        elif found.get("/Subtype") == "/Form":
            pictures += _drawn_pictures(found, seen)
    return pictures


def _page_scans(page) -> list:
    """Return the scanned pictures of a PDF page, the right way up."""
    scans, problem = [], None
    pictures = _drawn_pictures(page, set())
    if not pictures and "/XObject" not in (page.get("/Resources") or {}):
        pictures = page.images  # stored in the drawing itself
    for picture in pictures:
        try:
            img = picture.decode_as_image() if hasattr(picture, "decode_as_image") else picture.image
        except Exception as e:  # one broken picture must not hide the others
            logger.warning(f"A picture in the PDF can't be opened: {e}")
            problem = e
            continue
        if img is None or min(img.size) < _MIN_SCAN_PIXELS:
            continue
        if page.rotation:
            img = img.rotate(-page.rotation, expand=True)
        scans.append(img)
    if problem and not scans:
        raise problem
    return scans


def _is_scan(page_text: str) -> bool:
    return len("".join(page_text.split())) < _MIN_PAGE_CHARS


def _ocr_pdf_page(page) -> str:
    """OCR the pictures stored in a PDF page. Returns "" if there are none."""
    return "\n".join(_ocr_image(img) for img in _page_scans(page))


def _is_wide(page) -> bool:
    """True for a page like a slide, wider than high as it is shown."""
    width, height = float(page.mediabox.width), float(page.mediabox.height)
    if page.rotation % 180:
        width, height = height, width
    return width >= 1.2 * height


def _read_pdf(reader, filename: str, file_size: int) -> Tuple[str, Dict[str, Any]]:
    """Get text from every page, using OCR only on pages that have no text.

    Returns the text and what is known about the file, such as the number of pages
    that were read with OCR, and the place in the text where each page starts.
    One bad page is skipped, but if nothing at all is read the error is raised.
    """
    text = ""
    ocr_pages = wide_pages = 0
    ocr_error = None
    page_starts = []
    for number, page in enumerate(reader.pages, 1):
        page_text = page.extract_text() or ""
        if _is_scan(page_text):
            try:
                ocr_text = _ocr_pdf_page(page)
            except Exception as e:
                logger.warning(f"OCR failed on page {number}: {e}")
                ocr_text, ocr_error = "", e
            if ocr_text.strip():
                page_text = f"{page_text}\n{ocr_text}".strip()
                ocr_pages += 1
        page_starts.append(len(text))
        text += page_text + "\n"
        wide_pages += _is_wide(page)

    if ocr_error is not None and not text.strip():
        raise ocr_error
    return text, {
        "filename": filename,
        "format": "pdf",
        "page_count": len(reader.pages),
        "ocr_pages": ocr_pages,
        "wide_pages": wide_pages,
        "page_starts": page_starts,
        "file_size": file_size,
    }


def parse_pdf(file_path: str) -> Tuple[str, Dict[str, Any]]:
    """Extract text from a PDF file on disk."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")
    return _read_pdf(PdfReader(file_path), os.path.basename(file_path), os.path.getsize(file_path))


def parse_pdf_bytes(file_bytes: bytes, filename: str = "unknown.pdf") -> Tuple[str, Dict[str, Any]]:
    """Parse a PDF from raw bytes."""
    if PdfReader is None:
        raise ImportError("pypdf must be installed for PDF parsing.")
    return _read_pdf(PdfReader(io.BytesIO(file_bytes)), filename, len(file_bytes))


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

    img = _open_image(file_path)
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

    img = _open_image(io.BytesIO(file_bytes))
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
# Scanned Pages
# ---------------------------------------------------------------------------

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def scanned_pages(file_bytes: bytes, filename: str, limit: int = 5) -> List:
    """Return the first scanned pages of a file as pictures.

    Pages that already contain text are left out, so most PDFs return nothing.
    """
    ext = os.path.splitext(filename)[1].lower()
    if ext in IMAGE_EXTENSIONS and Image is not None:
        return [_open_image(io.BytesIO(file_bytes))]
    if ext == ".pdf" and PdfReader is not None:
        pages = []
        for page in PdfReader(io.BytesIO(file_bytes)).pages:
            if len(pages) >= limit:
                break
            if _is_scan(page.extract_text() or ""):
                pages += _page_scans(page)
        return pages[:limit]
    return []


def first_page_picture(file_bytes: Optional[bytes], filename: str):
    """The first page as a picture, if it is a scan or a photo. Otherwise None."""
    if not file_bytes:
        return None
    try:
        if filename.lower().endswith(".pdf"):
            page = PdfReader(io.BytesIO(file_bytes)).pages[0]
            pictures = _page_scans(page) if _is_scan(page.extract_text() or "") else []
        else:
            pictures = scanned_pages(file_bytes, filename, 1)
        return pictures[0] if pictures else None
    except Exception as e:  # the text is enough to go on
        logger.warning(f"The first page of {filename} can't be shown as a picture: {e}")
        return None


def layout_text(file_bytes: bytes, filename: str) -> str:
    """Return the text of a PDF with its columns kept apart by spaces. "" for other files."""
    if not filename.lower().endswith(".pdf") or PdfReader is None:
        return ""
    try:
        pages = PdfReader(io.BytesIO(file_bytes)).pages
        return "\n".join(page.extract_text(extraction_mode="layout") for page in pages)
    except Exception as e:  # the plain text is used instead
        logger.warning(f"Could not read the layout of this PDF: {e}")
        return ""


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

