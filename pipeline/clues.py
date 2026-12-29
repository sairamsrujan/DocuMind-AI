"""
DocuMind AI - Clues Module
What a file says about its type besides its words: its format, its pages and their shape.

The text models read only the first 512 word pieces. In a long document that may be
just a title page with names, or a certificate. So a long document is also read further
on, and the opinions are averaged.
"""

from typing import Any, Dict, List, Optional

# From this many pages on, a document is also read further on
_LONG = 4
# A first page with fewer words than this is a title page, if a fuller page follows
_FEW_WORDS = 60

# Slides: nearly all pages are wide, with few words on each
_MIN_SLIDES = 3
_MIN_WIDE_SHARE = 0.7
_MAX_WORDS_ON_A_SLIDE = 130
_MAX_DIGITS = 0.25  # wide pages with more digits are tables

# How often such clues are right. The words decide about the rest.
SURE = 0.95


def parts_to_read(text: str, metadata: Optional[Dict[str, Any]] = None) -> List[str]:
    """The text, and for long documents also the text from later pages on."""
    starts = (metadata or {}).get("page_starts") or [0]
    if len(starts) < 2:
        return [text]
    parts = [text]
    if len(starts) >= _LONG:
        for share in (0.3, 0.6):
            parts.append(text[starts[round(share * (len(starts) - 1))]:])
    elif len(text[:starts[1]].split()) < _FEW_WORDS <= len(text[starts[1]:].split()):
        parts.append(text[starts[1]:])
    # Empty or nearly empty pages say nothing
    return [part for number, part in enumerate(parts) if number == 0 or len(part.split()) >= _FEW_WORDS // 2]


def type_from_file(text: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """The type, if the kind of file nearly proves it: an email file, or slides. Otherwise None."""
    metadata = metadata or {}
    if metadata.get("format") == "eml":
        return "Email"
    pages, wide = metadata.get("page_count", 0), metadata.get("wide_pages", 0)
    if pages >= _MIN_SLIDES and wide >= _MIN_WIDE_SHARE * pages:
        letters = [letter for letter in text if not letter.isspace()]
        digits = sum(letter.isdigit() for letter in letters)
        if letters and len(text.split()) <= _MAX_WORDS_ON_A_SLIDE * pages and digits <= _MAX_DIGITS * len(letters):
            return "presentation"
    return None
