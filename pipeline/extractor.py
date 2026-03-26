"""
DocuMind AI - Entity Extractor Module
Rule-based entity extraction for different document types.
"""

import re
from typing import Dict, List, Any, Optional


class EntityExtractor:
    """
    Rule-based entity extractor for documents.

    Extracts common entities (dates, amounts, emails, phones) from all documents,
    plus document-specific entities based on the classified document type.
    """

    # -----------------------------------------------------------------------
    # Common Regex Patterns
    # -----------------------------------------------------------------------

    DATE_PATTERNS = [
        # ISO format: 2024-01-15
        r"\b(\d{4}-\d{1,2}-\d{1,2})\b",
        # US format: 01/15/2024, 1/15/2024
        r"\b(\d{1,2}/\d{1,2}/\d{4})\b",
        # Long format: January 15, 2024
        r"\b((?:January|February|March|April|May|June|July|August|September|"
        r"October|November|December)\s+\d{1,2},?\s+\d{4})\b",
        # Short month: Jan 15, 2024
        r"\b((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[.\s]+\d{1,2},?\s+\d{4})\b",
        # DD-Mon-YYYY: 15-Jan-2024
        r"\b(\d{1,2}-(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)-\d{4})\b",
    ]

    AMOUNT_PATTERNS = [
        # $1,500.00 or USD 2,000
        r"[\$€£¥]\s?[\d,]+\.?\d*",
        r"\b(?:USD|EUR|GBP|INR)\s?[\d,]+\.?\d*\b",
        r"\b[\d,]+\.?\d*\s?(?:USD|EUR|GBP|INR)\b",
    ]

    EMAIL_PATTERN = r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"

    PHONE_PATTERNS = [
        # International: +1-555-123-4567
        r"\+?\d{1,3}[-.\s]?\(?\d{1,4}\)?[-.\s]?\d{1,4}[-.\s]?\d{1,9}",
        # US format: (555) 123-4567
        r"\(\d{3}\)\s?\d{3}[-.\s]\d{4}",
    ]

    INVOICE_NUMBER_PATTERNS = [
        r"\b(?:INV|Invoice|Inv)[#\-.\s]?\s*([A-Za-z0-9\-]+)\b",
        r"\b(?:Invoice\s*(?:No|Number|#)[.:]\s*)([A-Za-z0-9\-]+)\b",
    ]

    def extract_all(self, text: str, doc_type: Optional[str] = None) -> Dict[str, Any]:
        """
        Extract all entities from text, including document-specific ones.

        Args:
            text: The document text.
            doc_type: Optional document type for type-specific extraction.

        Returns:
            Dictionary of extracted entities.
        """
        entities: Dict[str, Any] = {}

        # Common entities
        entities["dates"] = self._extract_dates(text)
        entities["monetary_amounts"] = self._extract_amounts(text)
        entities["email_addresses"] = self._extract_emails(text)
        entities["phone_numbers"] = self._extract_phones(text)

        # Document-specific entities
        if doc_type:
            doc_type_lower = doc_type.lower()
            if doc_type_lower == "invoice":
                entities["invoice_entities"] = self._extract_invoice_entities(text)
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

    def _extract_dates(self, text: str) -> List[str]:
        """Extract date strings from text."""
        dates = []
        for pattern in self.DATE_PATTERNS:
            matches = re.findall(pattern, text, re.IGNORECASE)
            dates.extend(matches)
        return list(set(dates))

    def _extract_amounts(self, text: str) -> List[str]:
        """Extract monetary amounts from text."""
        amounts = []
        for pattern in self.AMOUNT_PATTERNS:
            matches = re.findall(pattern, text)
            amounts.extend(matches)
        return list(set(amounts))

    def _extract_emails(self, text: str) -> List[str]:
        """Extract email addresses from text."""
        return list(set(re.findall(self.EMAIL_PATTERN, text)))

    def _extract_phones(self, text: str) -> List[str]:
        """Extract phone numbers from text."""
        phones = []
        for pattern in self.PHONE_PATTERNS:
            matches = re.findall(pattern, text)
            phones.extend(matches)
        # Filter out very short matches (false positives)
        phones = [p for p in phones if len(re.sub(r"\D", "", p)) >= 7]
        return list(set(phones))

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
        for pattern in self.INVOICE_NUMBER_PATTERNS:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                entities["invoice_number"] = match.group(1) if match.lastindex else match.group(0)
                break

        # Total / Grand Total
        total_patterns = [
            r"(?:Total|Grand\s*Total|Amount\s*Due|Balance\s*Due)[:\s]*[\$€£]?\s*([\d,]+\.?\d*)",
            r"(?:Total|Grand\s*Total)[:\s]*(?:USD|EUR|GBP)?\s*([\d,]+\.?\d*)",
        ]
        for pattern in total_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                entities["total_amount"] = match.group(1)
                break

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

    def _extract_email_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract email-specific entities.

        Extracts: from, to, subject, date, cc.
        """
        entities: Dict[str, Any] = {}

        patterns = {
            "from": r"(?:From|Sender)[:\s]+(.+?)(?:\n|$)",
            "to": r"(?:To|Recipient)[:\s]+(.+?)(?:\n|$)",
            "subject": r"Subject[:\s]+(.+?)(?:\n|$)",
            "date": r"Date[:\s]+(.+?)(?:\n|$)",
            "cc": r"(?:Cc|CC)[:\s]+(.+?)(?:\n|$)",
        }

        for field, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                entities[field] = match.group(1).strip()

        return entities

    def _extract_resume_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract resume-specific entities.

        Extracts: candidate name, contact info, skills, experience sections.
        """
        entities: Dict[str, Any] = {}

        # Try to get candidate name (usually the first non-empty line)
        lines = [line.strip() for line in text.split("\n") if line.strip()]
        if lines:
            # First meaningful line is often the name
            candidate_name = lines[0]
            # Simple heuristic: name is usually short and has no special chars
            if len(candidate_name) < 60 and not re.search(r"[#@$%^&*(){}]", candidate_name):
                entities["candidate_name"] = candidate_name

        # Extract emails and phones (using common extractors)
        emails = self._extract_emails(text)
        if emails:
            entities["email"] = emails[0]

        phones = self._extract_phones(text)
        if phones:
            entities["phone"] = phones[0]

        # Skills section
        skills_match = re.search(
            r"(?:Skills|Technical\s*Skills|Core\s*Competencies)[:\s]*\n((?:.+\n?)+?)(?:\n\n|\Z)",
            text,
            re.IGNORECASE,
        )
        if skills_match:
            skills_text = skills_match.group(1)
            # Split by common delimiters
            skills = re.split(r"[,;•·\-|\n]", skills_text)
            skills = [s.strip() for s in skills if s.strip() and len(s.strip()) > 1]
            entities["skills"] = skills[:20]  # Limit to 20 skills

        # Experience section keywords
        exp_match = re.search(
            r"(?:Experience|Work\s*Experience|Professional\s*Experience)[:\s]*\n((?:.+\n?)+?)(?:\n\n|\Z)",
            text,
            re.IGNORECASE,
        )
        if exp_match:
            entities["experience_section"] = exp_match.group(1).strip()[:500]

        return entities

    def _extract_letter_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract letter-specific entities.

        Extracts: sender, recipient, date, subject/reference.
        """
        entities: Dict[str, Any] = {}

        patterns = {
            "sender": r"(?:From|Sincerely|Regards|Best)[,:\s]+(.+?)(?:\n|$)",
            "recipient": r"(?:Dear|To|Attention)[:\s]+(.+?)(?:\n|$)",
            "reference": r"(?:Re|Ref|Subject|Reference)[:\s]+(.+?)(?:\n|$)",
        }

        for field, pattern in patterns.items():
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                entities[field] = match.group(1).strip()

        # Dates from common extractor
        dates = self._extract_dates(text)
        if dates:
            entities["date"] = dates[0]

        return entities

    def _extract_memo_entities(self, text: str) -> Dict[str, Any]:
        """
        Extract memo-specific entities.

        Extracts: to, from, subject, date.
        """
        entities: Dict[str, Any] = {}

        patterns = {
            "to": r"(?:TO|To)[:\s]+(.+?)(?:\n|$)",
            "from": r"(?:FROM|From)[:\s]+(.+?)(?:\n|$)",
            "subject": r"(?:SUBJECT|Subject|RE|Re)[:\s]+(.+?)(?:\n|$)",
            "date": r"(?:DATE|Date)[:\s]+(.+?)(?:\n|$)",
        }

        for field, pattern in patterns.items():
            match = re.search(pattern, text)
            if match:
                entities[field] = match.group(1).strip()

        return entities
