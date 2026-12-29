"""
DocuMind AI - Entity Extractor Module
Rule-based entity extraction for different document types.
"""

import logging
import re
from typing import Dict, List, Any, Optional

from .computer import settings
from .india import find_numbers

logger = logging.getLogger(__name__)


class EntityExtractor:
    """
    Rule-based entity extractor for documents.

    Extracts common entities (dates, amounts, emails, phones) from all documents,
    plus document-specific entities based on the classified document type.
    """

    # -----------------------------------------------------------------------
    # Common Regex Patterns
    # -----------------------------------------------------------------------

    _MONTH = (
        r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|"
        r"Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
    )
    _INDIAN_MONTH = (
        r"(?:जनवरी|फ़रवरी|फरवरी|मार्च|अप्रैल|मई|जून|जुलाई|अगस्त|सितंबर|सितम्बर|अक्टूबर|अक्तूबर|"
        r"नवंबर|नवम्बर|दिसंबर|दिसम्बर|"
        r"జనవరి|ఫిబ్రవరి|మార్చి|ఏప్రిల్|మే|జూన్|జూలై|ఆగస్టు|సెప్టెంబర్|అక్టోబర్|నవంబర్|డిసెంబర్)"
    )
    # "\\d" also matches the digits of Hindi and Telugu
    DATE_PATTERNS = [
        # 2024-01-15
        r"(?<![\d\-])\d{4}-\d{1,2}-\d{1,2}(?![\d\-])",
        # 01/15/2024, 15-01-2024, 15.01.2024
        r"(?<![\d./\-])\d{1,2}([/.\-])\d{1,2}\1\d{4}(?![\d/\-]|\.\d)",
        # 15/01/24
        r"(?<![\d./\-])\d{1,2}/\d{1,2}/\d{2}(?![\d/\-]|\.\d)",
        # 15.03.24 and 15-03-24
        r"(?<![\w./\-])\d{2}([.\-])\d{2}\1\d{2}(?![\w/\-]|\.\d)",
        # January 15, 2024 and Jan 15th 2024
        r"\b" + _MONTH + r"\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}\b",
        # 15 January 2024, 15-Jan-2024 and 3rd March, 2024
        r"\b\d{1,2}(?:st|nd|rd|th)?[\s\-]" + _MONTH + r",?[\s\-]\d{4}\b",
        # 5 अप्रैल 2024 and ५ अप्रैल २०२४
        r"(?<!\d)\d{1,2}\s+" + _INDIAN_MONTH + r",?\s+\d{4}(?!\d)",
        # 1-Apr-24, and 5th Apr 24 unless words follow, as in "5 May 20 people"
        r"\b\d{1,2}-" + _MONTH + r"-\d{2}(?![\w\-])",
        r"\b\d{1,2}(?:st|nd|rd|th)?[ ]" + _MONTH + r",?[ ]'?\d{2}(?![\w:%\-]|[.,]\d|[ ](?-i:[a-z]))",
    ]

    _CURRENCY = r"(?:[$€£¥₹]|(?<![A-Za-z])(?:USD|EUR|GBP|INR|Rs)\b\.?|(?:रु|रू|రూ)\.?)"
    _NUMBER = r"(\d+(?:,\d+)*(?:\.\d+)?)"
    AMOUNT_PATTERNS = [
        # $1,500.00, Rs. 2,000, ₹5 crore, Rs 2.5 Cr and $2.5M
        _CURRENCY + r"\s?" + _NUMBER
        + r"(?:\s?(?:million|billion|trillion|lakhs?|lacs?|crores?|(?-i:Cr|L))\b|[MBK]\b)?",
        # 1,450/-
        r"(?<![\d.,/\-])" + _NUMBER + r"/[\-–](?!\d)",
        # 500 रुपये
        r"(?<![\d.,])" + _NUMBER + r"\s?(?:रुपये|रुपए|रूपये|రూపాయలు)",
        # 2,000 INR
        r"(?<![\d.,])" + _NUMBER + r"\s?(?:USD|EUR|GBP|INR)\b",
    ]

    EMAIL_PATTERN = r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"

    # Anything shaped like a phone number. _is_phone() then decides.
    PHONE_CANDIDATE = (
        r"(?<![\w.\-/])(?:\+\d{1,3}[ .\-]?)?(?:\(\d{2,5}\)[ .\-]?)?"
        r"\d{2,5}(?:[ .\-]?\d{2,5}){0,4}(?![\w/]|[.\-,]\d)"
    )
    PHONE_LABEL = (
        r"\b(?:phone|telephone|tel|mobile|mob|cell|fax|call|ph|contact|whatsapp)\b[^\d\n+(]{0,15}$"
    )
    PHONE_SHAPES = [
        r"(?:(?:91|0)[ \-]?)?[6-9]\d{4}[ \-]?\d{5}",        # Indian mobile
        r"0\d{2,4}[ \-]\d{3,4}[ \-]?\d{3,4}",              # Indian landline
        r"(?:1[.\-])?\d{3}[.\-]\d{3}[.\-]\d{4}",          # 713-555-0234
    ]

    # Lines that start a new part of a resume
    RESUME_HEADING = (
        r"(?:(?:professional|career|executive)\s+)?(?:summary|profile|objective)|"
        r"(?:(?:work|professional|relevant)\s+)?experience|employment(?:\s+history)?|"
        r"education|(?:academic\s+)?qualifications?|"
        r"(?:(?:technical|key|core|professional)\s+)?(?:skills|competencies)|"
        r"(?:(?:academic|personal)\s+)?projects?|certifications?|achievements?|awards?|"
        r"publications?|languages?|interests?|hobbies|references?|declaration|"
        r"personal\s+(?:details|information)|contact|activities|internships?|training"
    )

    # Tried in order. A match only counts if it contains a digit.
    INVOICE_NUMBER_PATTERNS = [
        # "Invoice Number: INV-001", "Invoice No. 45", "Invoice #45"
        r"\binv(?:oice)?\s*(?:(?:number|num|no|id)\b\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9/\-]*)",
        # "INV-2024-001" anywhere in the text
        r"\b(INV[\-/]?[A-Z0-9/\-]*\d[A-Z0-9/\-]*)",
        # "Invoice: 45" on one line
        r"\binvoice[ \t]*:?[ \t]*([A-Z0-9/\-]*\d[A-Z0-9/\-]*)",
        # "Bill No: 457"
        r"\b(?:bill|cash\s+memo)\s*(?:(?:number|num|no)\b\.?|#)\s*[:#\-]?\s*([A-Z0-9][A-Z0-9/\-]*)",
    ]

    # Tried in order. "Subtotal" and "Sub Total" are never accepted.
    TOTAL_LABELS = [
        r"(?:grand\s+total|invoice\s+total|total\s+invoice\s+(?:value|amount)|total\s+amount(?:\s+(?:due|payable))?|total\s+(?:due|payable))",
        r"(?<!sub)(?<!sub[\s\-])total",
        r"(?:amount\s+(?:due|payable)|balance\s+due|net\s+payable)",
        r"(?:net|bill)\s+amount",
    ]

    # Hindi and Telugu. "\\b" can't be used, because vowel signs don't count as letters.
    INDIAN_INVOICE_NUMBER = (
        r"(?:बिल|चालान|इनवॉइस|బిల్లు|రసీదు)\s*(?:नंबर|नम्बर|नं|संख्या|क्रमांक|నంబర్|నెం)\.?\s*[:\-]?\s*"
        r"([A-Za-z0-9/\-]*\d[A-Za-z0-9/\-]*)"
    )
    INDIAN_TOTAL = (
        r"(?:कुल(?:\s+(?:राशि|योग|रकम|देय))?|మొత్తం)[ \t]*[:\-]?[ \t]*" + _CURRENCY + r"?[ \t]*" + _NUMBER
    )

    def extract_all(
        self,
        text: str,
        doc_type: Optional[str] = None,
        file_bytes: Optional[bytes] = None,
        filename: str = "",
    ) -> Dict[str, Any]:
        """
        Extract all entities from text, including document-specific ones.

        Args:
            text: The document text.
            doc_type: Optional document type for type-specific extraction.
            file_bytes, filename: The original file, if there is one. Scanned
                invoices and all budgets are read again from it, which finds
                much more.

        Returns:
            Dictionary of extracted entities.
        """
        entities: Dict[str, Any] = {}

        # Common entities
        entities["dates"] = self._extract_dates(text)
        entities["monetary_amounts"] = self._extract_amounts(text)
        entities["email_addresses"] = self._extract_emails(text)
        entities["phone_numbers"] = self._extract_phones(text)
        entities["tax_and_bank_numbers"] = find_numbers(text)

        # Document-specific entities
        if doc_type:
            doc_type_lower = doc_type.lower()
            if doc_type_lower == "invoice":
                entities["invoice_entities"] = self._read_invoice(text, file_bytes, filename)
            elif doc_type_lower == "budget":
                entities["budget_entities"] = self._extract_budget_entities(text, file_bytes, filename)
            elif doc_type_lower == "email":
                entities["email_entities"] = self._extract_email_entities(text)
            elif doc_type_lower == "resume":
                entities["resume_entities"] = self._extract_resume_entities(text)
            elif doc_type_lower == "letter":
                entities["letter_entities"] = self._extract_letter_entities(text)
            elif doc_type_lower == "memo":
                entities["memo_entities"] = self._extract_memo_entities(text)

        return entities

    # -----------------------------------------------------------------------
    # Common Entity Extractors
    # -----------------------------------------------------------------------

    @staticmethod
    def _find_all(patterns: List[str], text: str) -> List[str]:
        """Find every match, in reading order, without repeats."""
        matches = [m for p in patterns for m in re.finditer(p, text, re.IGNORECASE)]
        matches.sort(key=lambda m: (m.start(), -m.end()))
        found, end = [], -1
        for m in matches:
            if m.start() >= end:  # skip a match inside a longer one
                end = m.end()
                found.append(m.group(0))
        return list(dict.fromkeys(found))

    @staticmethod
    def _is_real_date(date: str) -> bool:
        """Reject numbers such as 99/99/2024. Dates with a month name are fine."""
        parts = re.split(r"[/.\-]", date)
        if len(parts) != 3 or not all(p.isdigit() for p in parts):
            return True
        if len(parts[0]) == 4:
            month, day = int(parts[1]), int(parts[2])
            return 1 <= month <= 12 and 1 <= day <= 31
        low, high = sorted((int(parts[0]), int(parts[1])))  # 15/01 or 01/15
        return 1 <= low <= 12 and high <= 31

    def _extract_dates(self, text: str) -> List[str]:
        """Extract date strings from text."""
        return [d for d in self._find_all(self.DATE_PATTERNS, text) if self._is_real_date(d)]

    def _extract_amounts(self, text: str) -> List[str]:
        """Extract monetary amounts from text."""
        return self._find_all(self.AMOUNT_PATTERNS, text)

    def _extract_emails(self, text: str) -> List[str]:
        """Extract email addresses from text."""
        return self._find_all([self.EMAIL_PATTERN], text)

    def _is_phone(self, number: str, has_label: bool) -> bool:
        """Tell a phone number from a date, an IP address or an ID."""
        if any(re.fullmatch(p, number, re.IGNORECASE) for p in self.DATE_PATTERNS):
            return False
        if re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", number):
            return False
        digits = len(re.sub(r"\D", "", number))
        if number.startswith("+"):
            return 8 <= digits <= 15
        if has_label:
            return 7 <= digits <= 15
        if "(" in number:
            return 10 <= digits <= 11
        return any(re.fullmatch(shape, number) for shape in self.PHONE_SHAPES)

    def _extract_phones(self, text: str) -> List[str]:
        """Extract phone numbers from text."""
        phones = []
        for match in re.finditer(self.PHONE_CANDIDATE, text):
            before = text[max(0, match.start() - 30):match.start()]
            has_label = bool(re.search(self.PHONE_LABEL, before, re.IGNORECASE))
            if self._is_phone(match.group(0), has_label):
                phones.append(match.group(0))
        return list(dict.fromkeys(phones))

    # -----------------------------------------------------------------------
    # Document-Specific Entity Extractors
    # -----------------------------------------------------------------------

    def _extract_invoice_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract invoice-specific entities.

        Extracts: invoice number, total amount, due date, line items, vendor info.
        """
        entities: Dict[str, Any] = {}

        # Invoice number
        invoice_number = self._find_invoice_number(text)
        if invoice_number:
            entities["invoice_number"] = invoice_number

        # Who sent it, only if the page says so. The name in the letterhead was wrong
        # for more than half of the old scans, so it is not guessed.
        vendor = self._find_label(text, "Vendor", "Seller", "Supplier", "Sold by", "Billed by")
        if vendor and re.search(r"[^\W\d_]{3}", vendor):
            entities["vendor"] = vendor

        # Total / Grand Total
        total = self._find_total(text)
        if total and not re.search(r"\d{8}", total):  # "92141864" is a number stamped on the page
            entities["total_amount"] = total

        # Due date
        due_patterns = [
            r"(?:Due\s*Date|Payment\s*Due|Date\s*Due)[:\s]*([\w\s,\-/]+?)(?:\n|$)",
        ]
        for pattern in due_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                entities["due_date"] = match.group(1).strip()
                break

        return entities

    def _read_invoice(self, text: str, file_bytes: Optional[bytes], filename: str) -> Dict[str, Any]:
        """Get the details of an invoice, and check its total by adding up.

        A scan is read again from the file itself, which finds much more.
        """
        from .budget import words_of_text
        from .dates import find_date
        from .invoice import check_text, compare_with_words, read_invoice
        from .parser import layout_text, scanned_pages
        from .vision import find_total, is_ready

        entities, pages = self._extract_invoice_entities(text), []
        try:
            pages = scanned_pages(file_bytes, filename) if file_bytes else []
            if pages:
                entities.update(read_invoice(pages))
            else:
                layout = (layout_text(file_bytes, filename) if file_bytes else "") or text
                date = find_date(words_of_text(layout))
                if date:
                    entities["invoice_date"] = date
                if "total_amount" in entities:
                    entities.update(check_text(layout, entities["total_amount"]))
        except Exception as e:  # the details found in the text are still shown
            logger.warning(f"Could not check the invoice against the file itself: {e}")
        entities.update(compare_with_words(entities, text))
        if pages and "total_amount" not in entities and is_ready(settings()):
            entities.update(find_total(pages[-1], text, settings()))
        return {name: value for name, value in entities.items() if value is not None}

    @staticmethod
    def _extract_budget_entities(
        text: str, file_bytes: Optional[bytes] = None, filename: str = ""
    ) -> Dict[str, Any]:
        """
        Extract budget-specific entities.

        Extracts: period, unit (such as thousands), total, and the table of items.
        """
        from .budget import read_budget

        try:
            return read_budget(text, file_bytes, filename)
        except Exception as e:  # the plain text is still useful
            logger.warning(f"Could not read the budget from the file itself: {e}")
            return read_budget(text)

    def _find_invoice_number(self, text: str) -> Optional[str]:
        """Find the invoice number, or None if there isn't a believable one."""
        for pattern in self.INVOICE_NUMBER_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                candidate = match.group(1).rstrip("-/")
                is_date = re.fullmatch(r"\d{1,4}[/\-]\d{1,2}[/\-]\d{2,4}", candidate)
                if re.search(r"\d", candidate) and not is_date:
                    return candidate
        indian = re.search(self.INDIAN_INVOICE_NUMBER, text)
        return indian.group(1) if indian else None

    def _find_total(self, text: str) -> Optional[str]:
        """Find the final total, never the subtotal.

        The last match wins, because the final total is printed at the bottom.
        """
        gap = r"\b[ \t]*(?:\([^)\n]*\))?[ \t]*[:\-]?"
        same_line = gap + r"[ \t]*" + self._CURRENCY + r"?[ \t]*" + self._NUMBER
        # On the next line, a currency sign is needed: a bare "1" may be a row number.
        next_line = gap + r"\s*" + self._CURRENCY + r"[ \t]*" + self._NUMBER

        for label in self.TOTAL_LABELS:
            for ending in (same_line, next_line):
                matches = re.findall(r"\b" + label + ending, text, re.IGNORECASE)
                if matches:
                    return matches[-1]
        indian = re.findall(self.INDIAN_TOTAL, text)
        return indian[-1] if indian else None

    @staticmethod
    def _find_label(text: str, *names: str) -> Optional[str]:
        """Find the value in a line such as "Subject: Budget".

        A label counts at the start of a line, even after a stray scan mark.
        Later in a line it needs a capital letter and a colon, as in
        "To: Asha   DATE: 5 May 1983". Words inside sentences don't count.
        """
        any_case = "|".join(map(re.escape, names))
        capitals = "|".join(re.escape(n) for name in names for n in (name.capitalize(), name.upper()))
        match = (
            re.search(rf"^[^\w\n]{{0,4}}(?:{any_case})[ \t]*(?::|[ \t]{{2,}})[ \t]*(\S.*)$",
                      text, re.IGNORECASE | re.MULTILINE)
            or re.search(rf"(?<=[ \t])(?:{capitals})[ \t]*:[ \t]*(\S.*)$", text, re.MULTILINE)
        )
        if not match:
            return None
        # Stop where the next label on the same line begins
        value = re.split(r"\s+(?:To|TO|From|FROM|Date|DATE|Subject|SUBJECT|Cc|CC)[ \t]*:", match.group(1))[0]
        return value.strip() or None

    def _find_labels(self, text: str, labels: Dict[str, tuple]) -> Dict[str, Any]:
        """Look for several labels and keep the ones that were found."""
        found = {field: self._find_label(text, *names) for field, names in labels.items()}
        return {field: value for field, value in found.items() if value}

    def _extract_email_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract email-specific entities.

        Extracts: from, to, subject, date, cc.
        """
        return self._find_labels(text, {
            "from": ("From", "Sender"),
            "to": ("To", "Recipient"),
            "subject": ("Subject",),
            "date": ("Date", "Sent"),
            "cc": ("Cc",),
        })

    def _find_candidate_name(self, lines: List[str]) -> Optional[str]:
        """Find the person's name near the top, or None if it isn't clear."""
        for line in lines[:8]:
            label = re.match(r"(?:full\s+)?name\s*[:\-]\s*(.+)", line, re.IGNORECASE)
            if label:
                return label.group(1)
            line = re.sub(
                r"^(?:resume|curriculum\s+vitae|cv|bio-?data|biographical\s+sketch)\b(?:\s+of\b)?[\s:\-]*",
                "", line, flags=re.IGNORECASE,
            )
            words = line.split()
            if (
                2 <= len(words) <= 5
                and not re.fullmatch(self.RESUME_HEADING, line, re.IGNORECASE)
                and all(w[0].isalpha() and not w[0].islower() for w in words)
                and all(c.isalpha() or c in " .'-" or c.isspace() for c in line)
            ):
                return line
        return None

    def _find_section(self, text: str, heading: str, stop_at_blank: bool = False) -> List[str]:
        """Return the lines of one part of a resume, up to the next heading."""
        lines = [line.strip() for line in text.split("\n")]
        for i, line in enumerate(lines):
            start = re.match(rf"(?:{heading})[ \t]*(?::[ \t]*(.*))?$", line, re.IGNORECASE)
            if not start:
                continue
            section = [start.group(1)] if start.group(1) else []
            for following in lines[i + 1:]:
                if re.fullmatch(rf"(?:{self.RESUME_HEADING})\s*:?", following, re.IGNORECASE):
                    break
                if following:
                    section.append(following)
                elif stop_at_blank and section:
                    break
            return section
        return []

    def _extract_resume_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract resume-specific entities.

        Extracts: candidate name, contact info, skills, experience sections.
        """
        entities: Dict[str, Any] = {}

        name = self._find_candidate_name([line.strip() for line in text.split("\n") if line.strip()])
        if name:
            entities["candidate_name"] = name

        emails = self._extract_emails(text)
        if emails:
            entities["email"] = emails[0]

        phones = self._extract_phones(text)
        if phones:
            entities["phone"] = phones[0]

        skills = []
        heading = r"(?:(?:technical|key|core|professional)\s+)?(?:skills|competencies)"
        for line in self._find_section(text, heading, stop_at_blank=True):
            line = re.sub(r"^[\-*•·▪]\s*", "", line)               # bullet
            line = re.sub(r"^[A-Za-z][A-Za-z &/]{1,30}:\s*", "", line)  # "Languages:"
            skills += [skill.strip(" .") for skill in re.split(r"[,;•·|]", line)]
        skills = [s for s in dict.fromkeys(skills) if len(s) > 1 or s in ("C", "R")]
        if skills:
            entities["skills"] = skills[:20]

        experience = self._find_section(
            text, r"(?:(?:work|professional|relevant)\s+)?experience|employment(?:\s+history)?"
        )
        if experience:
            entities["experience_section"] = "\n".join(experience)[:500]

        return entities

    def _extract_letter_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract letter-specific entities.

        Extracts: sender, recipient, date, subject/reference.
        """
        entities: Dict[str, Any] = {}

        # The name printed under "Sincerely,"
        closing = re.search(
            r"^[ \t]*(?:yours\s+\w+|\w+\s+yours|sincerely|respectfully|"
            r"(?:(?:best|kind|warm|with)\s+)?regards|best(?:\s+wishes)?|thanks|thank\s+you)"
            r"[ \t]*,?[ \t]*\n\s*(\S.*?)[ \t]*$",
            text, re.IGNORECASE | re.MULTILINE,
        )
        sender = self._find_label(text, "From") or (closing and closing.group(1))
        if sender:
            entities["sender"] = sender

        greeting = re.search(
            r"^[ \t]*Dear[ \t]+(\S.*?)[ \t]*[,:]?[ \t]*$", text, re.IGNORECASE | re.MULTILINE
        )
        if greeting:
            recipient = greeting.group(1)
        elif re.search(r"^[ \t]*To Whom It May Concern", text, re.IGNORECASE | re.MULTILINE):
            recipient = "To Whom It May Concern"
        else:
            recipient = self._find_label(text, "To", "Attention", "Attn")
        if recipient:
            entities["recipient"] = recipient

        reference = self._find_label(
            text, "Re", "Ref", "Ref.", "Ref No", "Ref. No.", "Reference", "Sub", "Subject"
        )
        if reference:
            entities["reference"] = reference

        # The letter's own date is the first one on the page
        dates = self._extract_dates(text)
        if dates:
            entities["date"] = dates[0]

        return entities

    def _extract_memo_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract memo-specific entities.

        Extracts: to, from, subject, date.
        """
        return self._find_labels(text, {
            "to": ("To",),
            "from": ("From",),
            "subject": ("Subject", "Re"),
            "date": ("Date",),
        })
