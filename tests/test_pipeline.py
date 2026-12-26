"""
Automated tests for the DocuMind AI pipeline.

Run from the project folder:
    python -m unittest tests.test_pipeline -v

No dataset, trained model or Ollama is needed. The OCR tests are skipped
when Tesseract is not installed.
"""

import io
import shutil
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import parser
from pipeline.classifier import DocumentClassifier
from pipeline.extractor import EntityExtractor
from pipeline.rag import RAGPipeline

SAMPLES = PROJECT_ROOT / "tests" / "test_samples"
HAS_TESSERACT = bool(
    shutil.which("tesseract") or Path("/opt/homebrew/bin/tesseract").exists()
)


def page_image(*lines):
    """Draw text on a white page, like a scan."""
    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=44)
    for i, line in enumerate(lines):
        draw.text((100, 120 + i * 90), line, fill="black", font=font)
    return img


def to_bytes(img, fmt, **kwargs):
    buf = io.BytesIO()
    img.save(buf, fmt, **kwargs)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Bug 1: image upload
# ---------------------------------------------------------------------------

class TesseractPathTests(unittest.TestCase):
    def test_uses_the_path_from_config(self):
        with mock.patch.object(parser, "_config", {"tesseract": {"path": sys.executable}}):
            self.assertEqual(parser._get_tesseract_path(), sys.executable)

    def test_searches_the_system_when_the_config_path_is_missing(self):
        with mock.patch.object(parser, "_config", {"tesseract": {"path": "/no/such/file"}}), \
             mock.patch("shutil.which", return_value="/found/tesseract"):
            self.assertEqual(parser._get_tesseract_path(), "/found/tesseract")


@unittest.skipUnless(HAS_TESSERACT, "Tesseract is not installed")
class OcrTests(unittest.TestCase):
    def test_image_upload_is_read(self):
        data = to_bytes(page_image("Quarterly Budget Report"), "PNG")
        text, meta = parser.parse_uploaded_file(data, "photo.png")
        self.assertIn("Quarterly Budget Report", text)
        self.assertEqual(meta["format"], "image")

    # Bug 2: scanned PDFs

    def test_scanned_pdf_is_read(self):
        pages = [page_image("First page alpha"), page_image("Second page beta")]
        data = to_bytes(pages[0], "PDF", save_all=True, append_images=pages[1:])
        text, meta = parser.parse_uploaded_file(data, "scan.pdf")
        self.assertIn("First page alpha", text)
        self.assertIn("Second page beta", text)
        self.assertLess(text.index("alpha"), text.index("beta"))
        self.assertEqual(meta["page_count"], 2)
        self.assertEqual(meta["ocr_pages"], 2)

    def test_sideways_scan_is_turned_the_right_way(self):
        from pypdf import PdfReader, PdfWriter

        sideways = page_image("Rotated page gamma").rotate(90, expand=True)
        writer = PdfWriter()
        writer.append(PdfReader(io.BytesIO(to_bytes(sideways, "PDF"))))
        writer.pages[0].rotate(90)
        buf = io.BytesIO()
        writer.write(buf)
        text, _ = parser.parse_uploaded_file(buf.getvalue(), "rotated.pdf")
        self.assertIn("Rotated page gamma", text)


class PdfTests(unittest.TestCase):
    def test_normal_pdf_does_not_use_ocr(self):
        with mock.patch.object(parser, "_ocr_image", side_effect=AssertionError("OCR was used")):
            text, meta = parser.parse_document(
                str(SAMPLES / "invoice" / "invoice_consulting.pdf")
            )
        self.assertIn("INV-2024-05291", text)
        self.assertEqual(meta["ocr_pages"], 0)

    def test_one_unreadable_page_does_not_lose_the_others(self):
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.append(str(SAMPLES / "invoice" / "invoice_consulting.pdf"))
        writer.append(io.BytesIO(to_bytes(page_image("Scan"), "PDF")))
        buf = io.BytesIO()
        writer.write(buf)
        with mock.patch.object(parser, "_ocr_image", side_effect=RuntimeError("bad scan")):
            with self.assertLogs("pipeline.parser", "WARNING"):
                text, _ = parser.parse_uploaded_file(buf.getvalue(), "mixed.pdf")
        self.assertIn("INV-2024-05291", text)

    def test_ocr_error_is_reported_when_nothing_was_read(self):
        data = to_bytes(page_image("Scan"), "PDF")
        with mock.patch.object(parser, "_ocr_image", side_effect=RuntimeError("no Tesseract")):
            with self.assertLogs("pipeline.parser", "WARNING"), self.assertRaises(RuntimeError):
                parser.parse_uploaded_file(data, "scan.pdf")

    def test_blank_pdf_gives_no_text_and_no_error(self):
        from pypdf import PdfWriter

        writer = PdfWriter()
        writer.add_blank_page(width=595, height=842)
        buf = io.BytesIO()
        writer.write(buf)
        text, _ = parser.parse_uploaded_file(buf.getvalue(), "blank.pdf")
        self.assertEqual(text.strip(), "")


# ---------------------------------------------------------------------------
# Bug 3: users must never see each other's documents
# ---------------------------------------------------------------------------

class FakeEmbedder:
    """Stands in for the real embedding model so tests are fast and offline."""

    def encode(self, texts, **_):
        return np.array([[len(t), t.count("a"), t.count("e")] for t in texts], dtype=np.float32)


class FakeRAG(RAGPipeline):
    """Real indexing and search, with a fake embedder and no LLM."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._embedding_model = FakeEmbedder()

    def generate_answer(self, query, context_chunks):
        return " ".join(context_chunks)


class SeparateUsersTests(unittest.TestCase):
    def test_api_requests_at_the_same_time_stay_separate(self):
        import api.api as api

        both_indexed = threading.Barrier(2, timeout=10)

        class SlowRAG(FakeRAG):
            def index_document(self, text):
                count = super().index_document(text)
                both_indexed.wait()  # neither user asks until both have uploaded
                return count

        answers = {}

        def ask(user, text):
            request = api.QuestionRequest(text=text, question="What is this?")
            answers[user] = api.ask_question(request)["answer"]

        with mock.patch.object(api, "RAGPipeline", SlowRAG):
            threads = [
                threading.Thread(target=ask, args=("ravi", "Ravi payslip")),
                threading.Thread(target=ask, args=("priya", "Priya contract")),
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

        self.assertEqual(answers, {"ravi": "Ravi payslip", "priya": "Priya contract"})

    def test_website_visitors_stay_separate(self):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        class NoClassifier:
            is_loaded = False

        def visitor(text):
            page = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
            page.session_state["document_text"] = text
            page.session_state["document_metadata"] = {"filename": "doc.pdf", "format": "pdf"}
            return page.run()

        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        with mock.patch("pipeline.classifier.DocumentClassifier", NoClassifier), \
             mock.patch("pipeline.rag.RAGPipeline", FakeRAG):
            ravi = visitor("Ravi payslip")
            visitor("Priya contract")
            ravi.chat_input[0].set_value("What is this?").run()

        self.assertEqual(ravi.session_state["chat_history"][-1]["content"], "Ravi payslip")

    def test_embedding_model_is_loaded_once_and_shared(self):
        with mock.patch("sentence_transformers.SentenceTransformer") as loader:
            first, second = RAGPipeline(), RAGPipeline()
            first.embedding_model_name = second.embedding_model_name = "fake-model-for-test"
            self.assertIs(first.embedding_model, second.embedding_model)
        self.assertEqual(loader.call_count, 1)


# ---------------------------------------------------------------------------
# Bugs 4 and 5: invoice number and total
# ---------------------------------------------------------------------------

class InvoiceTests(unittest.TestCase):
    def setUp(self):
        self.extract = EntityExtractor()._extract_invoice_entities

    def test_sample_invoices(self):
        expected = {
            "invoice_consulting.pdf": ("INV-2024-05291", "23,300.00", "April 20, 2024"),
            "invoice_equipment.pdf": ("INV-EQ-78432", "4,490.10", "April 24, 2024"),
            "invoice_web_services.pdf": ("INV-2024-03847", "14,421.00", "April 17, 2024"),
        }
        for name, (number, total, due) in expected.items():
            with self.subTest(name):
                text, _ = parser.parse_document(str(SAMPLES / "invoice" / name))
                found = self.extract(text)
                self.assertEqual(found.get("invoice_number"), number)
                self.assertEqual(found.get("total_amount"), total)
                self.assertEqual(found.get("due_date"), due)

    def test_invoice_number_formats(self):
        cases = {
            "INVOICE\nInvoice No: INV-77": "INV-77",
            "Invoice #12345": "12345",
            "Tax Invoice No. GST/24-25/001": "GST/24-25/001",
            "Invoice Number:\nA-1009": "A-1009",
            "Your reference INV2024001, thank you": "INV2024001",
            "Invoice: 5567": "5567",
            "Inv No 88": "88",
        }
        for text, number in cases.items():
            with self.subTest(text):
                self.assertEqual(self.extract(text).get("invoice_number"), number)

    def test_no_invoice_number_is_better_than_a_wrong_one(self):
        for text in (
            "INVOICE\nThank you for your business",
            "INVOICE\n123 Business Avenue",
            "Invoice Date: 2024-01-15",
            "The investment grew",
        ):
            with self.subTest(text):
                self.assertNotIn("invoice_number", self.extract(text))

    def test_total_is_not_the_subtotal(self):
        cases = {
            "Subtotal: $1,000.00\nTax: $180.00\nTotal: $1,180.00": "1,180.00",
            "Sub Total: 900\nSub-total: 900\nTotal: 950": "950",
            "Total: $100.00\nShipping: $20.00\nGrand Total: $120.00": "120.00",
            "Total: $1,000\nPaid: $400\nBalance Due: $600": "1,000",
            "Amount Due: $75.50": "75.50",
            "Grand Total: ₹1,50,000": "1,50,000",
            "Total Amount (INR): Rs. 2,500.00": "2,500.00",
            "Item Qty Total\n1 Pen 20.00\nTotal: 20.00": "20.00",
            "Total Tax: $18.00\nTotal: $118.00": "118.00",
            "TOTAL DUE:\n$42.00": "42.00",
            "Total: $100.00\nGrand Total\n$120.00": "120.00",
        }
        for text, total in cases.items():
            with self.subTest(text):
                self.assertEqual(self.extract(text).get("total_amount"), total)

    def test_only_a_subtotal_gives_no_total(self):
        self.assertNotIn("total_amount", self.extract("Subtotal: $1,000.00"))


# ---------------------------------------------------------------------------
# Asking the user to check the type when the model is unsure
# ---------------------------------------------------------------------------

INVOICE_TEXT = "Invoice No: INV-77\nTotal: $1,180.00"


def fake_classifier(**scores):
    """A classifier with fixed scores, so no trained model is needed."""

    class FakeClassifier(DocumentClassifier):
        def _load_model(self):
            self.label_map = {name: i for i, name in enumerate(scores)}
            self.is_loaded = True

        def predict_with_scores(self, text):
            return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

        def predict(self, text):
            return next(iter(self.predict_with_scores(text).items()))

    return FakeClassifier


UNSURE = fake_classifier(Resume=0.05, budget=0.55, invoice=0.40)
SURE = fake_classifier(Resume=0.01, budget=0.02, invoice=0.97)


class TwoModelTests(unittest.TestCase):
    """Two tiny models with fixed answers stand in for the trained ones."""

    def classifier(self, *models, missing=()):
        import torch

        def load_one(clf, path):
            if path in missing:
                return None
            names, scores = models[int(path)]
            clf.label_map = clf.label_map or {name: i for i, name in enumerate(names)}
            logits = torch.log(torch.tensor([scores]))
            return (lambda text, **_: {}), (lambda **_: mock.Mock(logits=logits)), dict(enumerate(names))

        config = {"model": {"classifier_path": "0", "second_classifier_path": "1", "max_length": 512}}
        with mock.patch("pipeline.classifier._config", config), \
                mock.patch("pipeline.classifier.os.path.join", lambda *parts: parts[-1]), \
                mock.patch.object(DocumentClassifier, "_load_one", load_one):
            return DocumentClassifier()

    def test_scores_are_averaged_by_name(self):
        # The second model lists its types in another order
        clf = self.classifier((["Memo", "invoice"], [0.6, 0.4]), (["invoice", "Memo"], [0.9, 0.1]))
        scores = clf.predict_with_scores("text")
        self.assertEqual(list(scores), ["invoice", "Memo"])
        self.assertAlmostEqual(scores["invoice"], 0.65, places=5)
        self.assertAlmostEqual(scores["Memo"], 0.35, places=5)
        self.assertEqual(clf.predict("text"), ("invoice", scores["invoice"]))

    def test_works_when_the_second_model_is_missing(self):
        clf = self.classifier((["Memo", "invoice"], [0.6, 0.4]), missing=("1",))
        self.assertTrue(clf.is_loaded)
        self.assertEqual(clf.predict("text")[0], "Memo")
        self.assertAlmostEqual(clf.predict("text")[1], 0.6, places=5)

    def test_not_loaded_when_both_are_missing(self):
        clf = self.classifier(missing=("0", "1"))
        self.assertFalse(clf.is_loaded)
        with self.assertRaises(RuntimeError):
            clf.predict("text")

    def test_a_named_folder_is_used_alone(self):
        with mock.patch.object(DocumentClassifier, "_load_one", return_value=None):
            clf = DocumentClassifier.__new__(DocumentClassifier)
            with mock.patch.object(DocumentClassifier, "_load_model"):
                clf.__init__("some/folder")
        self.assertEqual(clf.model_paths, ["some/folder"])


class ReviewLimitTests(unittest.TestCase):
    def test_low_confidence_needs_a_check(self):
        clf = SURE()
        clf.review_threshold = 0.9
        self.assertTrue(clf.needs_review(0.89))
        self.assertFalse(clf.needs_review(0.90))

    def test_limit_comes_from_config(self):
        import yaml

        config = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text())
        self.assertEqual(SURE().review_threshold, config["model"]["review_threshold"])


class WebsiteTypeCheckTests(unittest.TestCase):
    def open_site(self, classifier):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        for target, fake in (
            ("pipeline.classifier.DocumentClassifier", classifier),
            ("pipeline.rag.RAGPipeline", FakeRAG),
        ):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)

        page = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=30)
        page.session_state["document_text"] = INVOICE_TEXT
        page.session_state["document_metadata"] = {"filename": "a.pdf", "format": "pdf"}
        return page.run()

    def click(self, page, label):
        next(b for b in page.button if label in b.label).click()
        page.run()
        self.assertFalse(page.exception)

    def shown(self, page):
        return " ".join(w.value for w in page.warning)

    def test_unsure_result_asks_and_uses_the_users_choice(self):
        page = self.open_site(UNSURE)
        self.click(page, "Classify Document")
        self.assertIn("not sure", self.shown(page))
        # Most likely types come first, so the right one is easy to find
        self.assertEqual(page.selectbox[0].options, ["Budget", "Invoice", "Resume"])

        # Until the user checks, no type-specific details are shown
        self.click(page, "Extract Entities")
        self.assertNotIn("invoice_entities", page.session_state["entities"])

        page.selectbox[0].select("invoice")
        self.click(page, "Confirm")
        self.assertNotIn("not sure", self.shown(page))
        self.assertEqual(page.session_state["classification_result"]["class"], "invoice")
        self.assertIsNone(page.session_state["entities"])  # old results are cleared

        self.click(page, "Extract Entities")
        self.assertEqual(
            page.session_state["entities"]["invoice_entities"],
            {"invoice_number": "INV-77", "total_amount": "1,180.00"},
        )

    def test_user_can_accept_the_guess(self):
        page = self.open_site(UNSURE)
        self.click(page, "Classify Document")
        self.click(page, "Confirm")
        self.assertEqual(page.session_state["classification_result"]["class"], "budget")
        self.assertNotIn("not sure", self.shown(page))

    def test_sure_result_does_not_ask_but_can_be_changed(self):
        page = self.open_site(SURE)
        self.click(page, "Classify Document")
        self.assertNotIn("not sure", self.shown(page))
        self.click(page, "Extract Entities")
        self.assertIn("invoice_entities", page.session_state["entities"])

        page.selectbox[0].select("Resume")
        self.click(page, "Confirm")
        self.assertEqual(page.session_state["classification_result"]["class"], "Resume")


class TerminalTypeCheckTests(unittest.TestCase):
    def classify(self, classifier, *typed):
        import main

        with mock.patch.object(main, "get_classifier", return_value=classifier()), \
             mock.patch("builtins.input", side_effect=typed) as asked, \
             mock.patch("sys.stdout", io.StringIO()):
            result = main.do_classify(INVOICE_TEXT)
        return result["class"], asked.call_count

    def test_unsure_asks_and_accepts_a_number(self):
        self.assertEqual(self.classify(UNSURE, "2"), ("invoice", 1))

    def test_enter_keeps_the_guess(self):
        self.assertEqual(self.classify(UNSURE, ""), ("budget", 1))

    def test_bad_input_asks_again(self):
        self.assertEqual(self.classify(UNSURE, "99", "abc", "0", "3"), ("Resume", 4))

    def test_sure_does_not_ask(self):
        self.assertEqual(self.classify(SURE), ("invoice", 0))


class ApiTypeCheckTests(unittest.TestCase):
    def client(self, classifier):
        import api.api as api
        from fastapi.testclient import TestClient

        patcher = mock.patch.object(api, "get_classifier", return_value=classifier())
        patcher.start()
        self.addCleanup(patcher.stop)
        return TestClient(api.app)

    def test_classify_says_when_a_check_is_needed(self):
        for classifier, expected in ((UNSURE, True), (SURE, False)):
            with self.subTest(expected):
                reply = self.client(classifier).post("/api/classify-text", json={"text": "x"})
                self.assertEqual(reply.json()["needs_review"], expected)

    def test_extract_uses_the_chosen_type(self):
        client = self.client(UNSURE)
        reply = client.post(
            "/api/extract-text", json={"text": INVOICE_TEXT, "doc_type": "invoice"}
        )
        self.assertEqual(reply.json()["entities"]["invoice_entities"]["invoice_number"], "INV-77")

        with open(SAMPLES / "invoice" / "invoice_equipment.pdf", "rb") as f:
            reply = client.post(
                "/api/extract", files={"file": ("a.pdf", f)}, data={"doc_type": "invoice"}
            )
        self.assertEqual(reply.json()["entities"]["invoice_entities"]["total_amount"], "4,490.10")

    def test_unknown_type_is_refused(self):
        reply = self.client(UNSURE).post(
            "/api/extract-text", json={"text": INVOICE_TEXT, "doc_type": "invoce"}
        )
        self.assertEqual(reply.status_code, 400)
        self.assertIn("invoice", reply.json()["detail"])

    def test_type_is_optional(self):
        reply = self.client(UNSURE).post("/api/extract-text", json={"text": INVOICE_TEXT})
        self.assertEqual(reply.status_code, 200)
        self.assertNotIn("invoice_entities", reply.json()["entities"])


# ---------------------------------------------------------------------------
# Dates, amounts and phone numbers
# ---------------------------------------------------------------------------

class CommonDetailsTests(unittest.TestCase):
    def setUp(self):
        self.extractor = EntityExtractor()

    def check(self, method, cases):
        for text, expected in cases.items():
            with self.subTest(text):
                self.assertEqual(getattr(self.extractor, method)(text), expected)

    def test_phone_numbers(self):
        self.check("_extract_phones", {
            "Phone: (555) 234-5678": ["(555) 234-5678"],
            "Call +1-212-555-0147 now": ["+1-212-555-0147"],
            "Mobile: +91 98765 43210": ["+91 98765 43210"],
            "9876543210 or 98765-43210": ["9876543210", "98765-43210"],
            "Office: 040-23456789": ["040-23456789"],
            "Tel: 555-0199": ["555-0199"],
            "713.555.0234": ["713.555.0234"],
        })

    def test_other_numbers_are_not_phone_numbers(self):
        for text in (
            "Date: 2024-01-15", "15-01-2024", "Invoice INV-2024-05291", "Account #: 4829-7731",
            "IP 192.168.100.200", "Order 1234567890123", "Total 1,50,000.00", "2019 - 2024",
            "Phone bill dated 2024-01-15",
        ):
            with self.subTest(text):
                self.assertEqual(self.extractor._extract_phones(text), [])

    def test_amounts(self):
        self.check("_extract_amounts", {
            "Paid $1,500.00.": ["$1,500.00"],
            "Total ₹1,50,000 today": ["₹1,50,000"],
            "Rs. 2,500 and Rs 300/-": ["Rs. 2,500", "Rs 300"],
            "INR 4,000 or 4,000 INR": ["INR 4,000", "4,000 INR"],
            "raised $180 Billion": ["$180 Billion"],
            "saved $2.5M and ₹5 crore": ["$2.5M", "₹5 crore"],
            "from $42 to $31, then $42": ["$42", "$31"],
            "$, nothing here": [],
        })

    def test_dates(self):
        self.check("_extract_dates", {
            "Due 15 January 2024": ["15 January 2024"],
            "3rd March, 2024 and March 4th, 2024": ["3rd March, 2024", "March 4th, 2024"],
            "15/01/2024, 15-01-2024, 15.01.2024": ["15/01/2024", "15-01-2024", "15.01.2024"],
            "Bill 15/01/24": ["15/01/24"],
            "2024-01-15 and 15-Jan-2024": ["2024-01-15", "15-Jan-2024"],
            "May 5, 2024": ["May 5, 2024"],
            "99/99/2024 and 2024-13-40": [],
            "IP 10.10.20.2024": [],
        })

    def test_results_stay_in_reading_order(self):
        text = "\n".join(f"{day} March 2024" for day in range(1, 29))
        self.assertEqual(self.extractor._extract_dates(text), text.split("\n"))


# ---------------------------------------------------------------------------
# Resumes, letters, memos and emails
# ---------------------------------------------------------------------------

class SampleDocumentTests(unittest.TestCase):
    maxDiff = None

    def check(self, folder, expected):
        extractor = EntityExtractor()
        for name, details in expected.items():
            with self.subTest(name):
                text, _ = parser.parse_document(str(SAMPLES / folder / name))
                found = extractor.extract_all(text, folder)[f"{folder.lower()}_entities"]
                self.assertEqual({k: found.get(k) for k in details}, details)

    def test_resumes(self):
        self.check("Resume", {
            "resume_data_analyst.pdf": {
                "candidate_name": "JAMES WILSON", "phone": "(555) 321-9876",
                "email": "james.wilson@email.com",
                "skills": ["Python", "R", "SQL", "Tableau", "Power BI", "Excel", "Spark"],
            },
            "resume_product_manager.pdf": {
                "candidate_name": "ALEX MARTINEZ", "phone": "(555) 456-7890",
                "skills": ["Product Strategy", "Agile/Scrum", "SQL", "A/B Testing", "Figma", "JIRA"],
            },
            "resume_software_engineer.pdf": {
                "candidate_name": "PRIYA SHARMA", "phone": "(555) 987-6543",
                "skills": ["Python", "Java", "Go", "TypeScript", "SQL", "AWS", "GCP",
                           "Kubernetes", "Docker", "Terraform"],
            },
        })

    def test_letters(self):
        self.check("Letter", {
            "letter_complaint_response.pdf": {
                "sender": "Maria Gonzalez", "recipient": "Mr. Thompson",
                "reference": "Complaint Reference #CR-2024-08819", "date": "March 25, 2024",
            },
            "letter_job_offer.pdf": {
                "sender": "David Kim", "recipient": "Ms. Watson",
                "reference": "Offer of Employment - Senior Data Scientist", "date": "April 1, 2024",
            },
            "letter_property_acquisition.pdf": {
                "sender": "Jennifer Anderson, Esq.", "recipient": "Mr. Chen",
                "date": "March 18, 2024",
            },
        })

    def test_memos(self):
        self.check("Memo", {
            "memo_budget_freeze.pdf": {
                "to": "Department Directors", "from": "CFO, Robert Hayes",
                "date": "March 28, 2024",
                "subject": "Q2 Budget Freeze - Immediate Action Required",
            },
            "memo_security_update.pdf": {"to": "All Employees", "from": "IT Security Team"},
            "memo_wfh_policy.pdf": {
                "to": "All Department Heads", "from": "Linda Martinez, Chief Operating Officer",
            },
        })

    def test_emails(self):
        self.check("Email", {
            "email_marketing_review.pdf": {
                "from": "sarah.johnson@techcorp.com", "to": "marketing-team@techcorp.com",
                "cc": "david.lee@techcorp.com", "date": "March 15, 2024",
                "subject": "Q1 Marketing Campaign Performance Review",
            },
            "email_meeting_followup.pdf": {"cc": "ceo@globalcorp.com", "date": "February 28, 2024"},
            "email_project_update.pdf": {"from": "mike.chen@devteam.io", "cc": None},
        })


class TrickyTextTests(unittest.TestCase):
    def setUp(self):
        self.extractor = EntityExtractor()

    def test_words_inside_sentences_are_not_labels(self):
        text = "I want to thank you.\nWe sincerely regret the delay.\nThe date from Monday is fine."
        for kind in ("letter", "memo", "email"):
            with self.subTest(kind):
                self.assertEqual(self.extractor.extract_all(text, kind)[f"{kind}_entities"], {})

    def test_scanned_memos(self):
        text = "‘FROM: Robert Hockett\nTo: WRA DATE: August 11, 1994\n| RE: Site visit\n"
        self.assertEqual(self.extractor._extract_memo_entities(text), {
            "from": "Robert Hockett", "to": "WRA", "date": "August 11, 1994",
            "subject": "Site visit",
        })

    def test_label_without_a_value_does_not_take_the_next_label(self):
        found = self.extractor._extract_memo_entities("TO:\nFROM: Asha\nSUBJECT:\n")
        self.assertEqual(found, {"from": "Asha"})

    def test_reply_subject_is_kept_whole(self):
        found = self.extractor._extract_email_entities("Subject: RE: paper update")
        self.assertEqual(found["subject"], "RE: paper update")

    def test_letter_to_nobody_in_particular(self):
        found = self.extractor._extract_letter_entities("TO WHOM IT MAY CONCERN:\nThis is to certify")
        self.assertEqual(found["recipient"], "To Whom It May Concern")

    def test_skills_keep_their_hyphens(self):
        found = self.extractor._extract_resume_entities(
            "Asha Rao\nSkills:\n- scikit-learn, CI-CD\n- C, C++\nEducation\nB.Tech, JNTU"
        )
        self.assertEqual(found["candidate_name"], "Asha Rao")
        self.assertEqual(found["skills"], ["scikit-learn", "CI-CD", "C", "C++"])

    def test_no_name_is_better_than_a_wrong_one(self):
        for text in ("RESUME\nEmail: a@b.com", "Curriculum Vitae\n2024", ""):
            with self.subTest(text):
                self.assertNotIn("candidate_name", self.extractor._extract_resume_entities(text))

    def test_name_with_a_label(self):
        found = self.extractor._extract_resume_entities("BIODATA\nName: K. Venkata Rao\nAge: 22")
        self.assertEqual(found["candidate_name"], "K. Venkata Rao")


# ---------------------------------------------------------------------------
# Word files, emails and re-uploads
# ---------------------------------------------------------------------------

def email_bytes(content_type, body, extra=""):
    return (
        "From: Ravi <ravi@example.com>\r\nTo: priya@example.com\r\nCc: hr@example.com\r\n"
        "Subject: Budget\r\nDate: Mon, 15 Jan 2024 10:00:00 +0530\r\nMIME-Version: 1.0\r\n"
        f"{extra}Content-Type: {content_type}\r\n\r\n{body}"
    ).encode()


class FileReadingTests(unittest.TestCase):
    def test_word_tables_are_read_in_order(self):
        from docx import Document

        doc = Document()
        doc.add_paragraph("Invoice No: INV-5")
        table = doc.add_table(2, 2)
        for row, values in zip(table.rows, (("Subtotal", "$4,000"), ("Grand Total", "$5,000"))):
            for cell, value in zip(row.cells, values):
                cell.text = value
        doc.add_paragraph("Thank you")
        buf = io.BytesIO()
        doc.save(buf)
        text, _ = parser.parse_uploaded_file(buf.getvalue(), "a.docx")
        self.assertLess(text.index("INV-5"), text.index("Grand Total"))
        self.assertLess(text.index("$5,000"), text.index("Thank you"))
        found = EntityExtractor()._extract_invoice_entities(text)
        self.assertEqual(found, {"invoice_number": "INV-5", "total_amount": "5,000"})

    def test_merged_word_cells_are_not_repeated(self):
        from docx import Document

        doc = Document()
        table = doc.add_table(1, 3)
        table.cell(0, 0).merge(table.cell(0, 2)).text = "Heading"
        buf = io.BytesIO()
        doc.save(buf)
        text, _ = parser.parse_uploaded_file(buf.getvalue(), "a.docx")
        self.assertEqual(text.count("Heading"), 1)

    def test_email_details_reach_the_extractor(self):
        text, _ = parser.parse_uploaded_file(email_bytes("text/plain", "Hello"), "a.eml")
        found = EntityExtractor().extract_all(text, "email")["email_entities"]
        self.assertEqual(found["from"], "Ravi <ravi@example.com>")
        self.assertEqual(found["to"], "priya@example.com")
        self.assertEqual(found["subject"], "Budget")
        self.assertEqual(found["cc"], "hr@example.com")
        self.assertTrue(text.rstrip().endswith("Hello"))

    def test_html_emails_become_plain_text(self):
        html = (
            "<html><head><style>p{color:red}</style></head><body><p>Hello <b>team</b></p>"
            "<p>Pay &#8377;500 &amp; go</p><script>x()</script></body></html>"
        )
        multipart = f"--q\r\nContent-Type: text/html\r\n\r\n{html}\r\n--q--\r\n"
        for name, data in (
            ("html only", email_bytes("text/html", html)),
            ("inside multipart", email_bytes('multipart/alternative; boundary="q"', multipart)),
        ):
            with self.subTest(name):
                text, _ = parser.parse_uploaded_file(data, "a.eml")
                self.assertIn("Hello team", text)
                self.assertIn("Pay ₹500 & go", text)
                for unwanted in ("<", "color", "x()"):
                    self.assertNotIn(unwanted, text.split("\n\n", 1)[1])

    def test_plain_text_is_preferred_over_html(self):
        body = (
            "--q\r\nContent-Type: text/plain\r\n\r\nPlain words\r\n"
            "--q\r\nContent-Type: text/html\r\n\r\n<p>HTML words</p>\r\n--q--\r\n"
        )
        text, _ = parser.parse_uploaded_file(
            email_bytes('multipart/alternative; boundary="q"', body), "a.eml"
        )
        self.assertIn("Plain words", text)
        self.assertNotIn("HTML words", text)

    def test_email_in_an_unknown_encoding_is_still_read(self):
        data = email_bytes("text/plain; charset=made-up", "Hello")
        self.assertIn("Hello", parser.parse_uploaded_file(data, "a.eml")[0])


# ---------------------------------------------------------------------------
# API protection
# ---------------------------------------------------------------------------

class ApiProtectionTests(unittest.TestCase):
    def setUp(self):
        import api.api as api
        from fastapi.testclient import TestClient

        self.api = api
        self.client = TestClient(api.app)

    def upload(self, name, data, **kwargs):
        return self.client.post("/api/extract", files={"file": (name, data)}, **kwargs)

    def test_big_files_are_refused(self):
        with mock.patch.object(self.api, "MAX_UPLOAD_BYTES", 1000):
            self.assertEqual(self.upload("a.pdf", b"x" * 1001).status_code, 413)

    def test_bad_files_get_a_clear_answer(self):
        self.assertEqual(self.upload("a.xyz", b"hello").status_code, 400)
        self.assertEqual(self.upload("a.pdf", b"this is not a pdf").status_code, 400)

    def test_password_is_checked_when_one_is_set(self):
        pdf = (SAMPLES / "invoice" / "invoice_equipment.pdf").read_bytes()
        self.assertEqual(self.upload("a.pdf", pdf).status_code, 200)
        with mock.patch.dict("os.environ", {"DOCUMIND_API_KEY": "test-key"}):
            self.assertEqual(self.upload("a.pdf", pdf).status_code, 401)
            wrong = self.upload("a.pdf", pdf, headers={"X-API-Key": "wrong"})
            self.assertEqual(wrong.status_code, 401)
            right = self.upload("a.pdf", pdf, headers={"X-API-Key": "test-key"})
            self.assertEqual(right.status_code, 200)

    def test_other_websites_cannot_call_it(self):
        def allowed(origin):
            reply = self.client.get("/openapi.json", headers={"Origin": origin})
            return reply.headers.get("access-control-allow-origin")

        self.assertIsNone(allowed("https://evil.example"))
        self.assertEqual(allowed("http://localhost:8501"), "http://localhost:8501")


if __name__ == "__main__":
    unittest.main()
