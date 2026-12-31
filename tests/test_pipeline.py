"""
Automated tests for the DocuMind AI pipeline.

Run from the project folder:
    python -m unittest tests.test_pipeline -v

No dataset, trained model or Ollama is needed. The OCR tests are skipped
when Tesseract is not installed.
"""

import base64
import contextlib
import csv
import io
import json
import re
import shutil
import sys
import tempfile
import threading
import time
import unittest
import zipfile
import zlib
from decimal import Decimal
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from pipeline import budget, clues, computer, dates, folder, get_models, highlight, india, invoice, languages, learning, library, look, mac_reader, meaning, page as page_reader, parser, siglip, vision
from pipeline.classifier import DocumentClassifier
from pipeline.extractor import EntityExtractor
from pipeline.items import find_items
from pipeline import rag as rag_module
from pipeline.rag import RAGPipeline
from train import pack_models

SAMPLES = PROJECT_ROOT / "tests" / "test_samples"
# Seconds before a page of the website counts as stuck. GitHub's computers are slow at reading scans.
PATIENCE = 120
HAS_TESSERACT = bool(
    shutil.which("tesseract") or Path("/opt/homebrew/bin/tesseract").exists()
)


def setUpModule():
    """The tests never ask a real model that can see, even if this computer has one."""
    unittest.addModuleCleanup(mock.patch.stopall)
    mock.patch.object(vision, "is_ready", return_value=False).start()
    # Nor do they read or change what the user of this computer taught the app
    mock.patch.dict("pipeline.classifier._config", {"learning": {"folder": ""}}).start()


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

    # Pages scanned sideways, with nothing in the file that says so

    LETTER = ("Dear Mr Harris", "Thank you for your letter about the garden project",
              "We would like to meet you next Monday morning",
              "Please bring the drawings and the price list")

    def test_turned_pages_are_read(self):
        for turn in (90, 180, 270):
            for name, fmt in (("scan.png", "PNG"), ("scan.pdf", "PDF")):
                with self.subTest(turn=turn, file=name):
                    data = to_bytes(page_image(*self.LETTER).rotate(turn, expand=True), fmt)
                    text, _ = parser.parse_uploaded_file(data, name)
                    self.assertIn("Thank you for your letter about the garden project", text)
                    self.assertLess(text.index("Dear"), text.index("price list"))

    def test_phone_photo_is_turned_the_way_the_phone_was_held(self):
        # The file holds a sideways picture and a note saying how to turn it
        photo = page_image("Phone photo delta").rotate(90, expand=True)
        exif = Image.Exif()
        exif[0x0112] = 6  # turn 90 degrees clockwise
        data = to_bytes(photo, "JPEG", exif=exif)
        text, meta = parser.parse_uploaded_file(data, "photo.jpg")
        self.assertIn("Phone photo delta", text)
        self.assertEqual(meta["image_size"], (1240, 1754))
        self.assertEqual(parser.scanned_pages(data, "photo.jpg")[0].size, (1240, 1754))

    def test_clear_page_is_read_only_once(self):
        with mock.patch.object(parser, "_read_turned", wraps=parser._read_turned) as read:
            text = parser._ocr_image(page_image(*self.LETTER))
        self.assertIn("Dear Mr Harris", text)
        self.assertEqual(read.call_count, 1)


class TurnedPageTests(unittest.TestCase):
    """Choosing between the four ways a page can be turned."""

    def read(self, words=20, **clear_words):
        readings = {turn: clear_words.get(f"at_{turn}", 0) for turn in (0, 90, 180, 270)}
        with mock.patch.object(parser, "get_tesseract"), \
             mock.patch.object(parser, "_read_turned",
                               side_effect=lambda img, turn=0: (readings[turn], words, f"turned {turn}")):
            return parser._ocr_image(Image.new("RGB", (10, 10)))

    def test_the_clearest_reading_is_kept(self):
        self.assertEqual(self.read(at_0=1, at_90=5, at_270=40), "turned 270")

    def test_a_full_page_with_hardly_any_clear_words_is_turned(self):
        self.assertEqual(self.read(words=264, at_0=18, at_90=174), "turned 90")
        self.assertEqual(self.read(words=100, at_0=18, at_90=174), "turned 0")  # clear enough

    def test_a_page_with_little_text_is_not_turned_for_a_few_extra_words(self):
        self.assertEqual(self.read(at_0=0, at_90=3), "turned 0")
        self.assertEqual(self.read(at_0=8, at_180=16), "turned 0")

    def test_an_empty_page_stays_as_it_is(self):
        self.assertEqual(self.read(), "turned 0")

    def test_only_sure_words_are_counted(self):
        rows = [("95.1", "Dear"), ("96", "reader,"), ("30", "blurry"), ("99", "12345"),
                ("99", "of"), ("-1", ""), ("95", " ")]
        table = "\n".join(["header"] + ["\t".join(["5"] * 10 + list(row)) for row in rows]) + "\n"
        self.assertEqual(parser._count_words(table), (2, 5))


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
            page = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=PATIENCE)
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

    def test_the_internet_is_only_used_for_the_first_download(self):
        with mock.patch("sentence_transformers.SentenceTransformer") as loader:
            rag_module._load_embedding_model("model-on-this-computer")
            loader.assert_called_once_with("model-on-this-computer", local_files_only=True)
        with mock.patch("sentence_transformers.SentenceTransformer", side_effect=[OSError("not here"), mock.Mock()]) as loader:
            rag_module._load_embedding_model("model-to-download")
            self.assertEqual(loader.call_args_list[1], mock.call("model-to-download"))


# ---------------------------------------------------------------------------
# Search: names, codes and amounts are found by their exact words
# ---------------------------------------------------------------------------

class SearchTests(unittest.TestCase):
    def search(self, question, *passages):
        rag = FakeRAG()
        rag._chunk_text = lambda text: list(passages)
        rag.index_document("the text is already split")
        return [passage for passage, _ in rag.retrieve(question)]

    def test_exact_words_decide_when_the_meaning_is_alike(self):
        passages = [f"Invoice INV-{n} is due in May" for n in range(1001, 1021)]
        for n in (1003, 1017):
            with self.subTest(n):
                self.assertEqual(self.search(f"When is INV-{n} due?", *passages)[0], f"Invoice INV-{n} is due in May")

    def test_rare_words_count_more_than_common_ones(self):
        scores = rag_module._word_scores("Which report names Thompson?", [
            rag_module.Counter(rag_module._words(text)) for text in
            ("report report report", "report by Thompson", "report on sales", "nothing here")
        ])
        self.assertEqual(scores.argmax(), 1)
        self.assertEqual(scores[3], 0)
        self.assertGreater(scores[1], 1.5 * scores[0])
        self.assertLessEqual(scores.max(), 1)

    def test_one_shared_word_is_only_a_small_part_of_the_question(self):
        # Otherwise any English page beats the Hindi page that has the answer
        few, all_words = rag_module._word_scores("monthly rent of the flat in Jaipur", [
            rag_module.Counter(rag_module._words(text)) for text in ("a monthly report", "monthly rent, flat, Jaipur")
        ])
        self.assertLess(few, 0.3)
        self.assertGreater(all_words, 3 * few)

    def test_some_models_want_a_marked_question(self):
        rag, seen = FakeRAG(), []
        encode = rag._embedding_model.encode

        def record(texts, prompt=None, **options):
            seen.append(prompt)
            return encode(texts, **options)

        rag._embedding_model.encode, rag._embedding_model.prompts = record, {"query": "Question: "}
        rag.index_document("Rent is 500.")
        rag.retrieve("How much is the rent?")
        self.assertEqual(seen, [None, "Question: "])

    def test_hindi_sentences_stay_whole(self):
        sentence = "यह एक वाक्य है जो पूरा रहना चाहिए।"
        for chunk in FakeRAG()._chunk_text(" ".join([sentence] * 40))[:-1]:
            self.assertTrue(chunk.endswith("।"))

    def test_no_shared_words(self):
        self.assertEqual(rag_module._word_scores("hello", [rag_module.Counter()]).tolist(), [0])
        self.assertEqual(len(self.search("zebra", "one", "two")), 2)  # the meaning still decides

    def test_hindi_and_telugu_words_stay_whole(self):
        self.assertEqual(rag_module._words("\u0915\u0941\u0932 \u0930\u093e\u0936\u093f \u20b95,000"),
                         ["\u0915\u0941\u0932", "\u0930\u093e\u0936\u093f", "5", "000"])
        self.assertEqual(rag_module._words("\u0c2e\u0c4a\u0c24\u0c4d\u0c24\u0c02"), ["\u0c2e\u0c4a\u0c24\u0c4d\u0c24\u0c02"])


class PageNumberTests(unittest.TestCase):
    def three_pages(self):
        """A PDF of three sample documents, and its text and details."""
        from pypdf import PdfWriter

        writer = PdfWriter()
        for name in ("Memo/memo_wfh_policy.pdf", "Report/report_incident_analysis.pdf", "budget/budget_marketing.pdf"):
            writer.append(str(SAMPLES / name))
        buf = io.BytesIO()
        writer.write(buf)
        return parser.parse_uploaded_file(buf.getvalue(), "a.pdf")

    def test_every_source_says_its_page(self):
        text, metadata = self.three_pages()
        starts = metadata["page_starts"]
        self.assertEqual((len(starts), starts[0]), (3, 0))
        self.assertTrue(text[starts[1]:].lstrip().startswith("INCIDENT REPORT"))

        rag = FakeRAG()
        rag.index_document(text, starts)
        for question, answer, page in (
            ("How many days per week can employees work remotely?", "3 days per week", "1"),
            ("Which misconfigured database pool caused the outage?", "misconfigured database", "2"),
            ("What is planned for Google Ads?", "$150,000", "3"),
        ):
            with self.subTest(question):
                result = rag.query(question)
                self.assertIn(answer, result["sources"][0])
                self.assertIn(page, result["pages"][0].split("-"))

    def test_documents_without_pages(self):
        rag = FakeRAG()
        rag.index_document("Rent is 500")
        self.assertEqual(rag.query("rent?")["pages"], [""])
        rag.index_document("Rent is 500", [0])  # one page needs no number
        self.assertEqual(rag.query("rent?")["pages"], [""])

    def test_a_passage_over_two_pages(self):
        rag = FakeRAG()
        rag.index_document("Rent is 500\nPower is 90", [0, 12])
        self.assertEqual(rag.query("rent?")["pages"], ["1-2"])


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

        def predict_with_scores(self, text, page=None, metadata=None):
            return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

        def predict(self, text, page=None, metadata=None):
            return next(iter(self.predict_with_scores(text).items()))

    return FakeClassifier


UNSURE = fake_classifier(Resume=0.05, budget=0.55, invoice=0.40)
SURE = fake_classifier(Resume=0.01, budget=0.02, invoice=0.97)


class TwoModelTests(unittest.TestCase):
    """Two tiny models with fixed answers stand in for the trained ones."""

    def classifier(self, *models, missing=(), config=None):
        import torch

        def load_one(clf, path):
            if path in missing:
                return None
            names, scores = models[int(path)]
            clf.label_map = clf.label_map or {name: i for i, name in enumerate(names)}
            logits = torch.log(torch.tensor([scores]))
            return (lambda text, **_: {}), (lambda **_: mock.Mock(logits=logits)), dict(enumerate(names))

        config = config or {"mode": "better", "model": {"classifier_path": "0", "second_classifier_path": "1", "max_length": 512}}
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

    def test_the_look_of_a_scan_counts_too(self):
        clf = self.classifier((["Memo", "Note"], [0.6, 0.4]), missing=("1",))
        clf.look = look.LookClassifier.__new__(look.LookClassifier)
        clf.look.weights, clf.look.scores = (0.5, 0.5), lambda page: {"Note": 0.9, "Memo": 0.1}
        clf.look.knows = lambda page: True
        self.assertEqual(clf.predict("text")[0], "Memo")  # no picture, so only the words count
        name, sure = clf.predict("a longer text", "a picture")
        self.assertEqual(name, "Note")
        self.assertAlmostEqual(sure, 0.36 ** 0.5 / (0.36 ** 0.5 + 0.06 ** 0.5), places=3)
        self.assertAlmostEqual(sum(clf.predict_with_scores("a longer text", "a picture").values()), 1, places=5)
        # Hardly any text, so only the look counts
        self.assertAlmostEqual(clf.predict("Hi", "a picture")[1], 0.9, places=5)
        # The text models can't read Hindi, so only the look counts, and the user is always asked
        name, sure = clf.predict("यह एक हिंदी का पृष्ठ है", "a picture")
        self.assertEqual(name, "Note")
        self.assertAlmostEqual(sure, 0.9 / 2 + 0.25, places=5)
        # A photo or a coloured page: the model has never seen one, so only the words count
        clf.look.knows = lambda page: False
        self.assertEqual(clf.predict("a longer text", "a picture"), clf.predict("a longer text"))
        self.assertAlmostEqual(clf.predict("Hi", "a picture")[1], 0.9 / 2 + 0.25, places=5)

    def test_siglip_counts_for_every_kind_of_page(self):
        clf = self.classifier((["Memo", "Note"], [0.6, 0.4]), missing=("1",))
        clf.siglip = siglip.SiglipClassifier.__new__(siglip.SiglipClassifier)
        clf.siglip.weights, clf.siglip.judge = (0.5, 0.5), lambda seen: {"Note": 0.9, "Memo": 0.1}
        clf.siglip.see = lambda page: np.zeros(4)
        self.assertEqual(clf.predict("a longer text")[0], "Memo")  # no picture, so only the words count
        name, sure = clf.predict("a longer text", "a picture")
        self.assertEqual(name, "Note")
        self.assertAlmostEqual(sure, 0.36 ** 0.5 / (0.36 ** 0.5 + 0.06 ** 0.5), places=3)
        # Together with the other page model, on an old scan
        clf.look = look.LookClassifier.__new__(look.LookClassifier)
        clf.look.weights, clf.look.scores = (1, 1), lambda page: {"Note": 0.5, "Memo": 0.5}
        clf.look.knows = lambda page: True
        self.assertAlmostEqual(clf.predict("a longer text", "a picture")[1], sure, places=3)
        # It was only tested with English pages
        hindi = "यह एक हिंदी का पृष्ठ है"
        scores = clf.predict_with_scores(hindi, "a picture")
        clf.siglip = None
        self.assertEqual(scores, clf.predict_with_scores(hindi, "a picture"))

    def test_the_file_itself_counts_too(self):
        clf = self.classifier((["Memo", "presentation"], [0.9, 0.1]), missing=("1",))
        slides = {"format": "pdf", "page_count": 3, "wide_pages": 3, "page_starts": [0, 5, 9]}
        self.assertEqual(clf.predict("a longer text", None, slides)[0], "presentation")
        self.assertEqual(clf.predict("a longer text")[0], "Memo")
        clf = self.classifier((["Memo", "Note"], [0.9, 0.1]), missing=("1",))
        self.assertEqual(clf.predict("a longer text", None, slides)[0], "Memo")  # it doesn't know that type

    def test_a_second_model_is_only_for_better_mode(self):
        config = {"mode": "light", "model": {"classifier_path": "0", "second_classifier_path": "1", "max_length": 512}}
        clf = self.classifier((["Memo", "Note"], [0.9, 0.1]), (["Memo", "Note"], [0.1, 0.9]), config=config)
        self.assertEqual(clf.predict("a longer text")[0], "Memo")

    def test_other_languages_have_their_own_model(self):
        saved = {"embedding_model": "tiny", "types": ["Memo", "Note"], "weights": [[1.0, 0.0], [0.0, 4.0]], "bias": [0.0, 0.0]}
        seen = []

        class Embedder:
            max_seq_length = 9000

            def encode(self, texts, **options):
                seen.append((texts, self.max_seq_length))
                return np.array([[0.0, 1.0]] * len(texts))

        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        (folder / "meaning.json").write_text(json.dumps(saved))
        clf = self.classifier((["Memo", "Note"], [0.9, 0.1]), missing=("1",))
        hindi = "यह एक हिंदी का पृष्ठ है"
        clf.meaning_path = str(folder)
        with mock.patch.object(meaning, "load_embedder", return_value=Embedder()):
            name, sure = clf.predict(hindi)
        self.assertEqual(name, "Note")
        self.assertAlmostEqual(sure, np.exp(4) / (np.exp(4) + 1), places=5)
        self.assertIn(hindi, seen[0][0][0])
        self.assertEqual((seen[0][1], clf._meaning.embedder.max_seq_length), (512, 9000))  # put back afterwards
        self.assertEqual(clf.predict("an English text")[0], "Memo")
        self.assertEqual(len(seen), 1)  # English texts don't need it

        # The embedding model isn't on this computer: a guess, and the user is always asked
        clf = self.classifier((["Memo", "Note"], [0.9, 0.1]), missing=("1",))
        clf.meaning_path = str(folder)
        with mock.patch.object(meaning, "load_embedder", side_effect=OSError("not there")) as load:
            self.assertAlmostEqual(clf.predict(hindi)[1], 0.9 / 2 + 0.25, places=5)
            clf.predict(hindi)
        load.assert_called_once()  # not tried again for every document

    def test_the_better_judge_counts_more(self):
        import torch

        right = torch.tensor([0, 1] * 50)
        good = torch.where(torch.nn.functional.one_hot(right, 2).bool(), 0.8, 0.2)
        good[:10] = good[:10].flip(1)  # wrong for some
        guess = torch.full((100, 2), 0.5)
        words, looks = look.fit_mix(guess, good, right)
        self.assertGreater(looks, abs(words))
        # Right 9 times out of 10, so it should say about 90%
        self.assertAlmostEqual(float(look.mix(guess, good, (words, looks)).max(1).values.mean()), 0.9, places=2)

    def test_the_look_model_knows_only_black_and_white_pages(self):
        spotless = scanned_invoice()
        self.assertFalse(look.is_familiar(spotless))  # made on a computer
        old_scan = spotless.copy()
        ImageDraw.Draw(old_scan).ellipse((600, 1500, 604, 1504), fill="black")  # a speck of dust
        self.assertTrue(look.is_familiar(old_scan))
        self.assertFalse(look.is_familiar(old_scan.point(lambda level: level * 0.8)))  # a photo in dim light
        grainy = np.asarray(old_scan.convert("L"), float) - np.random.default_rng(1).uniform(0, 12, old_scan.size[::-1])
        self.assertFalse(look.is_familiar(Image.fromarray(grainy.clip(0, 255).astype("uint8"))))  # a modern scan
        with_logo = old_scan.copy()
        ImageDraw.Draw(with_logo).rectangle((100, 100, 500, 300), fill=(220, 30, 40))
        self.assertFalse(look.is_familiar(with_logo))

    def test_every_scan_is_made_equally_sharp(self):
        page = Image.new("RGB", (2544, 3300), "white")
        self.assertEqual((look.shrink(page).size, look.shrink(page).mode), ((336, 448), "L"))

    def test_only_a_scanned_first_page_is_a_picture(self):
        scan = io.BytesIO()
        Image.new("L", (300, 400), 255).save(scan, "PNG")
        self.assertEqual(parser.first_page_picture(scan.getvalue(), "a.png").size, (300, 400))
        letter = next((PROJECT_ROOT / "tests" / "test_samples").glob("*/*.pdf"))
        self.assertIsNone(parser.first_page_picture(letter.read_bytes(), letter.name))
        for data, name in ((b"broken", "a.pdf"), (b"broken", "a.png"), (b"From: a@b.com", "a.eml"), (None, "")):
            with self.subTest(name):
                self.assertIsNone(parser.first_page_picture(data, name))

    def test_a_named_folder_is_used_alone(self):
        with mock.patch.object(DocumentClassifier, "_load_one", return_value=None):
            clf = DocumentClassifier.__new__(DocumentClassifier)
            with mock.patch.object(DocumentClassifier, "_load_model"):
                clf.__init__("some/folder")
        self.assertEqual(clf.model_paths, ["some/folder"])


class SiglipTests(unittest.TestCase):
    """The model that looks at every kind of page, here a tiny one that has learned nothing."""

    BODY = {"hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
            "image_size": 512, "patch_size": 128}

    def setUp(self):
        from safetensors.torch import save_file
        from transformers import SiglipVisionConfig, SiglipVisionModel

        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        model = siglip.SiglipModel(SiglipVisionModel(SiglipVisionConfig(**self.BODY)), 2)
        save_file({name: value.half().contiguous() for name, value in model.state_dict().items()},
                  self.folder / "model.safetensors")
        (self.folder / "config.json").write_text(json.dumps({"words_weight": 0.5, "look_weight": 0.6, "body": self.BODY}))
        (self.folder / "label_map.yaml").write_text("Memo: 0\nNote: 1\n")

    def classifier(self, path, types=("Memo", "Note")):
        class Words(DocumentClassifier):
            def _load_model(self):
                self.label_map, self.is_loaded = {name: i for i, name in enumerate(types)}, True

        config = {"mode": "better", "model": {"classifier_path": "0", "siglip_path": str(path)}}
        with mock.patch("pipeline.classifier._config", config):
            return Words()

    def test_it_gives_scores_for_any_picture(self):
        clf = self.classifier(self.folder)
        self.assertEqual((clf.siglip.weights, clf.model_paths[-1]), ((0.5, 0.6), str(self.folder)))
        for page in (Image.new("RGB", (3000, 4000), "white"), Image.new("1", (90, 40)), Image.new("RGBA", (700, 700)),
                     page_image("Memo")):
            scores = clf.siglip.scores(page)
            self.assertEqual(set(scores), {"Memo", "Note"})
            self.assertAlmostEqual(sum(scores.values()), 1, places=5)

    def test_the_app_works_without_it(self):
        self.assertIsNone(self.classifier("").siglip)
        self.assertIsNone(self.classifier(self.folder / "missing").siglip)
        with self.assertLogs("pipeline.classifier", "WARNING"):
            self.assertIsNone(self.classifier(self.folder, ("Memo", "invoice")).siglip)  # it knows other types
        (self.folder / "config.json").write_text("broken")
        with self.assertLogs("pipeline.classifier", "ERROR"):
            self.assertIsNone(self.classifier(self.folder).siglip)

    def test_every_page_gets_the_same_size_and_sharpness(self):
        page = Image.effect_noise((2000, 2600), 90)
        self.assertEqual(siglip.shrink(page).shape, (512, 512))
        softer = page.resize((769, 1000), Image.BOX)
        self.assertLess(np.abs(siglip.shrink(page).astype(int) - siglip.shrink(softer)).max(), 3)


def blank_pdf(*sizes, turn=0):
    """A PDF with one empty page for each (width, height)."""
    from pypdf import PdfWriter

    writer, out = PdfWriter(), io.BytesIO()
    for width, height in sizes:
        page = writer.add_blank_page(width, height)
        if turn:
            page.rotate(turn)
    writer.write(out)
    return out.getvalue()


class ClueTests(unittest.TestCase):
    """What a file says about its type besides its words."""

    PROSE = "The pump was tested for three weeks and the results were good. " * 12

    def pages(self, *texts, **more):
        starts = [sum(len(text) + 1 for text in texts[:i]) for i in range(len(texts))]
        return "\n".join(texts), {"format": "pdf", "page_count": len(texts), "page_starts": starts, **more}

    def test_a_long_document_is_also_read_further_on(self):
        text, metadata = self.pages("My Project\nBy Asha", *(f"Chapter {i}. {self.PROSE}" for i in range(1, 10)))
        parts = clues.parts_to_read(text, metadata)
        self.assertEqual([part[:10] for part in parts], ["My Project", "Chapter 3.", "Chapter 5."])

    def test_a_title_page_is_skipped_in_a_second_reading(self):
        text, metadata = self.pages("My Project\nBy Asha", self.PROSE)
        self.assertEqual(clues.parts_to_read(text, metadata), [text, self.PROSE])

    def test_short_documents_are_read_once(self):
        for texts in (["one page"], [self.PROSE, "Yours sincerely"], ["Title", "a few words"]):
            text, metadata = self.pages(*texts)
            self.assertEqual(clues.parts_to_read(text, metadata), [text])
        self.assertEqual(clues.parts_to_read("typed text"), ["typed text"])

    def test_empty_later_pages_say_nothing(self):
        text, metadata = self.pages(self.PROSE, "", "", "", "", "")
        self.assertEqual(clues.parts_to_read(text, metadata), [text])

    def test_slides_and_email_files_are_known(self):
        slides = self.pages(*["Our plan\n• Faster\n• Cheaper"] * 5, wide_pages=5)
        self.assertEqual(clues.type_from_file(*slides), "presentation")
        self.assertEqual(clues.type_from_file("From: a@b.com", {"format": "eml"}), "Email")
        for text, metadata in (
            self.pages(*["Our plan\n• Faster"] * 5, wide_pages=1),  # normal pages
            self.pages(*["Our plan\n• Faster"] * 2, wide_pages=2),  # may be a flyer
            self.pages(*[self.PROSE] * 5, wide_pages=5),  # full of text
            self.pages(*["Rent 12000 13500 1500\nPay 40000 42000 2000"] * 5, wide_pages=5),  # tables
            ("", {"format": "pdf", "page_count": 4, "wide_pages": 4}),
            ("typed text", None),
        ):
            with self.subTest(text[:20]):
                self.assertIsNone(clues.type_from_file(text, metadata))

    def test_the_parser_counts_wide_pages(self):
        for turn, wide in ((0, 1), (90, 2)):
            _, metadata = parser.parse_pdf_bytes(blank_pdf((960, 540), (595, 842), (595, 842), turn=turn))
            self.assertEqual((metadata["wide_pages"], metadata["page_count"]), (wide, 3))


class ComputerTests(unittest.TestCase):
    """Light or better mode."""

    def test_the_mode_fits_the_memory(self):
        self.assertGreater(computer.memory_gb(), 1)
        for memory, mode in ((7.8, "light"), (15.6, "better"), (32, "better"), (0, "light")):
            with mock.patch.object(computer, "memory_gb", return_value=memory):
                self.assertEqual(computer.find_mode({"mode": "auto"}), mode)
                self.assertEqual(computer.find_mode({}), mode)
                self.assertEqual(computer.find_mode({"mode": "Light"}), "light")
                self.assertEqual(computer.find_mode({"mode": "better"}), "better")

    def test_the_best_installed_model_is_used(self):
        both = ["llama3:latest", "qwen2:1.5b", "qwen2.5:7b"]
        self.assertEqual(computer.best_language_model(both, "better"), "qwen2.5:7b")
        self.assertEqual(computer.best_language_model(both, "light"), "qwen2:1.5b")
        self.assertEqual(computer.best_language_model(both[:2], "better"), "qwen2:1.5b")
        self.assertEqual(computer.best_language_model(["llama3:latest"], "better"), "")

    def test_answers_come_from_that_model(self):
        rag = RAGPipeline()
        sent = mock.Mock(**{"json.return_value": {"response": "42"}})
        with mock.patch.object(rag_module.requests, "get") as tags, \
                mock.patch.object(rag_module.requests, "post", return_value=sent) as post, \
                mock.patch.object(rag_module, "find_mode", return_value="better"):
            tags.return_value.json.return_value = {"models": [{"name": "qwen2.5:7b"}]}
            self.assertEqual(rag.generate_answer("How many?", ["42 pages"]), "42")
            self.assertEqual(post.call_args.kwargs["json"]["model"], "qwen2.5:7b")
            tags.return_value.json.return_value = {"models": []}
            self.assertIn("ollama pull", rag.generate_answer("How many?", ["42 pages"]))
            rag.llm_model = "my-model"  # named in config.yaml
            rag.generate_answer("How many?", ["42 pages"])
            self.assertEqual(post.call_args.kwargs["json"]["model"], "my-model")


class VisionTests(unittest.TestCase):
    """A model that can see looks for a total nobody else found."""

    CONFIG = {"mode": "better"}

    def found(self, says, text):
        with mock.patch.object(vision, "ask", return_value=says):
            return vision.find_total(Image.new("RGB", (60, 80)), text, self.CONFIG)

    def test_a_total_that_the_text_has_too_is_used(self):
        for says, text in (("4,235.78", "Amount $4,235.78 net"), ("419,88", "DM 419.88"), ("15,000.00", "Rs 15 ,000.00")):
            with self.subTest(says):
                self.assertEqual(set(self.found({"total": says}, text)), {"total_amount"})

    def test_any_other_total_must_be_checked(self):
        self.assertEqual(self.found({"total": "1,750.00"}, "3,750.00 and 17"), {"total_amount": "1,750.00", "total_is_guess": True})
        for nothing in (None, {"total": ""}, {"total": "see above"}, {"total": "0.00"}):
            self.assertEqual(self.found(nothing, "17"), {})

    def test_the_user_is_told(self):
        found = {"total_amount": "1,750.00", "total_is_guess": True}
        self.assertIn(("total_check", "This total was hard to read, so please check it"), invoice.summary(found))
        self.assertNotIn("total_is_guess", dict(invoice.summary(found)))
        self.assertEqual(folder._describe("invoice", {"invoice_entities": found})["please_check"], "the total was hard to read")
        self.assertEqual([mark.colour for mark in highlight.invoice_marks(found)], [highlight.RED])

    def test_it_is_only_asked_if_the_total_is_missing(self):
        page = to_bytes(page_image("INVOICE", "Thank you"), "PNG")
        whole = to_bytes(scanned_invoice(), "PNG")
        with mock.patch.object(vision, "is_ready", return_value=True), \
                mock.patch.object(vision, "ask", return_value={"total": "500.00"}) as ask:
            details = EntityExtractor().extract_all("INVOICE 500.00", "invoice", page, "a.png")["invoice_entities"]
            self.assertEqual(details["total_amount"], "500.00")
            ask.assert_called_once()
            EntityExtractor().extract_all("INVOICE", "invoice", whole, "a.png")
            ask.assert_called_once()

    def test_light_mode_goes_without(self):
        self.assertEqual(vision.model_name({"mode": "light"}), "")
        self.assertEqual(vision.model_name({"mode": "better"}), vision.DEFAULT_MODEL)
        self.assertEqual(vision.model_name({"mode": "better", "vision": {"model": ""}}), "")

    def test_the_question_and_a_broken_answer(self):
        page = Image.new("RGB", (3000, 200))
        with mock.patch.object(vision.requests, "post") as post:
            post.return_value.json.return_value = {"response": '{"invoice_number": "7", "total": " 12.50 "}'}
            self.assertEqual(vision.ask(page, self.CONFIG)["total"], "12.50")
            sent = Image.open(io.BytesIO(base64.b64decode(post.call_args.kwargs["json"]["images"][0])))
            self.assertEqual(max(sent.size), 1600)
            waits = [post.call_args.kwargs["json"]["keep_alive"] for _ in range(12) if vision.ask(page, self.CONFIG)]
            self.assertEqual(waits.count(0), 1)  # Ollama gives its memory back now and then
            post.return_value.json.return_value = {"response": "I can't"}
            self.assertIsNone(vision.ask(page, self.CONFIG))
            post.side_effect = vision.requests.exceptions.ConnectionError()
            self.assertIsNone(vision.ask(page, self.CONFIG))


class SmallPictureTests(unittest.TestCase):
    """Pictures sent by phone are enlarged before they are read."""

    def test_only_small_pages_are_enlarged(self):
        for before, after in (((700, 1000), (2100, 3000)), ((1240, 1754), (2121, 3000)), ((500, 300), (2000, 1200)),
                              ((1700, 2200), (1700, 2200)), ((90, 60), (90, 60))):
            self.assertEqual(parser._enlarge(Image.new("RGB", before)).size, after)

    def test_a_small_page_can_be_read(self):
        page = page_image("Water supply will stop on Monday", "Please store enough for the day", "The office will be closed")
        small = page.resize((page.width * 2 // 5, page.height * 2 // 5), Image.LANCZOS)
        text = parser.read_upright(small)[1]
        self.assertIn("Water supply will stop on Monday", text)


class StampedNumberTests(unittest.TestCase):
    def test_a_number_stamped_on_the_page_is_not_a_total(self):
        find = EntityExtractor()._extract_invoice_entities
        self.assertNotIn("total_amount", find("INVOICE\nTotal\n92141864\n"))
        for amount in ("1,250,000.00", "1250000"):
            self.assertIn("total_amount", find(f"INVOICE\nTotal: {amount}\n"))


class GetModelsTests(unittest.TestCase):
    """The published models are packed, fetched and checked without the internet."""

    def setUp(self):
        import torch
        from safetensors.torch import save_file

        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        trained = self.folder / "trained" / "tiny"
        trained.mkdir(parents=True)
        save_file({"weight": torch.ones(4, 4)}, trained / "model.safetensors")
        (trained / "label_map.yaml").write_text("Memo: 0\n")
        (trained / "training_history.csv").write_text("round\n")
        self.model = pack_models.pack(trained, self.folder)
        self.address = self.folder.as_uri()

    def test_a_model_is_downloaded_once(self):
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(get_models.get_model(self.model, self.address, self.folder))
            self.assertFalse(get_models.get_model(self.model, self.address, self.folder))
        found = sorted(path.name for path in (self.folder / "models" / "tiny").iterdir())
        self.assertEqual(found, ["label_map.yaml", "model.safetensors"])
        self.assertEqual([path.name for path in (self.folder / "models").iterdir()], ["tiny"])

    def test_the_layer_for_other_languages_is_packed_too(self):
        layer = self.folder / "trained" / "meaning"
        layer.mkdir()
        (layer / "meaning.json").write_text("{}")
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertTrue(get_models.get_model(pack_models.pack(layer, self.folder), self.address, self.folder))
        self.assertEqual((self.folder / "models" / "meaning" / "meaning.json").read_text(), "{}")

    def test_every_model_in_the_settings_can_be_downloaded(self):
        import yaml

        settings = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))["model"]
        needed = {settings[key] for key in settings if key.endswith("_path") and settings[key]}
        published = json.loads(get_models.LIST.read_text(encoding="utf-8"))
        self.assertEqual({f"models/{model['name']}" for model in published["models"]}, needed)
        self.assertEqual(published["address"], pack_models.ADDRESS)

    def test_the_licence_travels_with_the_model(self):
        import yaml

        settings = yaml.safe_load((PROJECT_ROOT / "config.yaml").read_text(encoding="utf-8"))["model"]
        borrowed = {key for key in settings if key.endswith("_path")} - {"second_classifier_path", "other_languages_path"}
        self.assertEqual(set(pack_models.ORIGINS), borrowed)
        for origin, licence in ((pack_models.ORIGINS["siglip_path"], "Apache License"), (pack_models.ORIGINS["classifier_path"], "MIT License")):
            pack_models.pack(self.folder / "trained" / "tiny", self.folder, origin)
            with zipfile.ZipFile(self.folder / "tiny.zip") as packed:
                self.assertIn("Changed by DocuMind AI", packed.read("NOTICE.txt").decode())
                self.assertIn(licence, packed.read("LICENSE.txt").decode())

    def test_a_changed_file_is_refused(self):
        with open(self.folder / self.model["file"], "ab") as f:
            f.write(b"changed")
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit):
            get_models.get_model(self.model, self.address, self.folder)
        self.assertEqual(list((self.folder / "models").iterdir()), [])

    def test_a_failed_download_leaves_nothing_behind(self):
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaisesRegex(SystemExit, "check the internet"):
            get_models.get_model({**self.model, "file": "missing.zip"}, self.address, self.folder)
        self.assertEqual(list((self.folder / "models").iterdir()), [])

    def test_the_server_is_checked_with_a_list_that_is_always_there(self):
        self.assertGreater(len(get_models.secure().get_ca_certs()), 50)

    def test_nothing_is_unpacked_outside_the_folder(self):
        with zipfile.ZipFile(self.folder / "bad.zip", "w") as packed:
            packed.writestr("../outside.txt", "x")
        with self.assertRaises(ValueError):
            get_models.unpack(self.folder / "bad.zip", self.folder / "models" / "bad")
        self.assertFalse((self.folder / "models" / "outside.txt").exists())
        self.assertFalse((self.folder / "models" / "bad").exists())


class SecondLookTests(unittest.TestCase):
    """If the type of a scan is unsure, the user can ask a model that can see."""

    PAGE = Image.new("RGB", (1200, 1600), "white")

    def test_the_question_and_its_answers(self):
        from evaluation.evaluate import categories

        self.assertEqual(sorted(vision._LETTERS.values()), categories())  # every type can be chosen
        with mock.patch.object(vision.requests, "post") as post:
            for says, expected in (("L", "invoice"), (" A\n", "Email"), ("Z", None), ("", None)):
                post.return_value.json.return_value = {"response": says}
                self.assertEqual(vision.guess_type(self.PAGE, {"mode": "better"}), expected)
            sent = post.call_args.kwargs["json"]
            self.assertIn("L. an invoice, bill or receipt", sent["prompt"])
            self.assertEqual(max(Image.open(io.BytesIO(base64.b64decode(sent["images"][0]))).size), 896)
            post.side_effect = vision.requests.exceptions.ReadTimeout()
            self.assertIsNone(vision.guess_type(self.PAGE, {"mode": "better"}))


def by_words(text):
    """A stand-in for the search model: texts with the same words get similar numbers."""
    words = [np.random.default_rng(zlib.crc32(word.encode())).normal(size=384) for word in text.lower().split() or ["empty"]]
    total = np.sum(words, 0)
    return (total / np.linalg.norm(total)).astype(np.float32)


class LearningTests(unittest.TestCase):
    """The app remembers what the user corrects, and types of the user's own."""

    RENT = "rental agreement between landlord and tenant for the flat monthly rent deposit notice period "

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        patch = mock.patch.object(learning.Learned, "_meaning", lambda self, text: by_words(text))
        patch.start()
        self.addCleanup(patch.stop)
        self.learned = self.load()

    def load(self):
        return learning.Learned(self.folder / "mine", ["Letter", "invoice"])

    def best(self, text, letter=0.95, picture=None):
        scores = self.learned.apply({"Letter": letter, "invoice": 1 - letter}, text, picture)
        self.assertAlmostEqual(sum(scores.values()), 1, places=5)
        return max(scores.items(), key=lambda item: item[1])

    def teach(self, count, **more):
        for number in range(count):
            self.learned.add("Rental agreement", self.RENT + f"signed by person{number} in town{number}", None, **more)

    def test_a_corrected_document_is_right_the_next_time(self):
        self.assertEqual(self.best("water bill for march number 17")[0], "Letter")
        self.learned.add("invoice", "water bill for march number 17", None)
        name, sure = self.best("water bill for march number 17")
        self.assertEqual(name, "invoice")
        self.assertGreater(sure, 0.9)  # the same document, so no question
        self.assertAlmostEqual(self.best("dear aunt thank you for the lovely flowers")[1], 0.95, places=2)

    def test_an_own_type_is_recognised_from_a_few_examples(self):
        self.teach(2)
        self.assertEqual(self.best("the tenant pays rent to the landlord")[0], "Letter")  # too few so far
        self.teach(8)
        name, sure = self.best(self.RENT + "with a garden and two parking places near the station")
        self.assertEqual(name, "Rental agreement")
        self.assertLess(sure, 0.9)  # by its words alone, so the user is still asked
        self.assertEqual(self.best("dear aunt thank you for the lovely flowers")[0], "Letter")
        self.assertEqual((self.learned.own_types, self.learned.count()), (["Rental agreement"], {"Rental agreement": 8}))

    def test_pictures_count_too(self):
        chance = np.random.default_rng(1)
        page = chance.normal(size=1536).astype(np.float32)
        for number in range(5):
            self.learned.add("Certificate", f"scan{number}", page + chance.normal(size=1536) * 0.2)
        self.assertEqual(self.best("unreadable", picture=page)[0], "Certificate")
        self.assertEqual(self.best("unreadable", picture=chance.normal(size=1536).astype(np.float32))[0], "Letter")

    def test_it_is_kept_on_this_computer_without_the_text(self):
        self.teach(4, file="flat.pdf")
        saved = self.learned.file.read_text(encoding="utf-8")
        self.assertNotIn("landlord", saved)
        self.assertIn("flat.pdf", saved)
        with open(self.learned.file, "a", encoding="utf-8") as f:
            f.write('{"id": "cut o')  # the computer was switched off
        with self.assertLogs("pipeline.learning", "WARNING"):
            self.learned = self.load()
        self.assertEqual(self.best(self.RENT + "for a house")[0], "Rental agreement")

    def test_sorting_goes_on_without_the_search_model(self):
        self.learned.add("invoice", "water bill", None)
        with mock.patch.object(learning.Learned, "_meaning", side_effect=OSError("not there")), \
                self.assertLogs("pipeline.learning", "WARNING"):
            self.assertEqual(self.best("water bill")[0], "Letter")
            with self.assertRaisesRegex(ValueError, "connect to the internet once"):
                self.learned.add("invoice", "gas bill", None)
        self.assertEqual(self.learned.count(), {"invoice": 1})

    def test_forgetting(self):
        self.teach(4)
        self.learned.add("invoice", "water bill", None)
        self.assertEqual(self.learned.forget("Rental agreement"), 4)
        self.assertEqual((self.learned.own_types, self.load().count()), ([], {"invoice": 1}))
        self.assertEqual(self.best(self.RENT)[0], "Letter")

    def test_the_newest_answer_for_a_document_counts(self):
        self.learned.add("invoice", "water bill", None)
        self.learned.add("Water bill", "water bill", None)
        self.assertEqual(self.learned.count(), {"Water bill": 1})

    def test_names(self):
        self.assertEqual(self.learned.check_name("  INVOICE "), "invoice")
        self.teach(1)
        self.assertEqual(self.learned.check_name("rental  Agreement"), "Rental agreement")
        self.assertEqual(self.learned.check_name("किराया समझौता"), "किराया समझौता")
        for wrong in ("", "   ", "x" * 41, "=HYPERLINK(1)", "<b>bold</b>", "../../etc"):
            with self.subTest(wrong), self.assertRaises(ValueError):
                self.learned.check_name(wrong)

    def test_the_classifier_uses_it(self):
        class Letters(DocumentClassifier):
            def _load_model(self):
                self.label_map, self.is_loaded = {"Letter": 0, "invoice": 1}, True

            def _read(self, texts):
                return {"Letter": 0.95, "invoice": 0.05}

        config = {"mode": "light", "model": {"classifier_path": "0"}, "learning": {"folder": str(self.folder / "mine")}}
        with mock.patch("pipeline.classifier._config", config):
            clf = Letters()
        self.assertEqual(clf.learn("Water bill", "water bill for march", file="a.pdf"), "Water bill")
        self.assertEqual(clf.predict("water bill for march")[0], "Water bill")
        self.assertEqual(clf.get_categories(), ["Letter", "invoice", "Water bill"])
        with self.assertRaisesRegex(ValueError, "Only English"):
            clf.learn("invoice", "यह एक हिंदी का पृष्ठ है")
        clf.learned = None
        with self.assertRaisesRegex(ValueError, "turned off"):
            clf.learn("invoice", "water bill")

    def test_the_known_pages(self):
        known = self.learned._load_known()
        self.assertEqual(known["text"].shape, (len(known["picture"]), 384))
        self.assertEqual(known["picture"].shape[1], 1536)
        self.assertGreater(len(known["text"]), 1000)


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

        page = AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=PATIENCE)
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

    def second_look(self, says, classifier=UNSURE, filename="a.png", ready=True):
        """Classify a scan and take the second look, if it is offered. Returns the page and if it was."""
        with mock.patch.object(vision, "is_ready", return_value=ready), \
                mock.patch.object(vision, "guess_type", return_value=says) as asked:
            page = self.open_site(classifier)
            page.session_state["document_file"] = (to_bytes(page_image("Invoice No: INV-77"), "PNG"), filename)
            self.click(page, "Classify Document")
            asked.assert_not_called()  # it takes time, so only on request
            offered = any("second look" in button.label for button in page.button)
            if offered:
                self.click(page, "second look")
                self.assertFalse(any("second look" in button.label for button in page.button))
                page.run()
                asked.assert_called_once()  # the answer is kept
        return page, offered

    def test_a_second_look_is_only_a_hint(self):
        for says, hint in (("invoice", "says **Invoice**"), ("budget", "also says **Budget**"), (None, "no answer")):
            with self.subTest(says):
                page, offered = self.second_look(says)
                self.assertTrue(offered)
                self.assertIn(hint, " ".join(box.value for box in page.info))
                self.assertIn("not sure", self.shown(page))  # the user still decides
                result = page.session_state["classification_result"]
                self.assertEqual((result["class"], result["confirmed"]), ("budget", False))

    def test_a_second_look_is_only_offered_when_it_can_help(self):
        for case in ({"classifier": SURE}, {"ready": False}, {"filename": "a.docx"}):
            with self.subTest(case):
                self.assertFalse(self.second_look("invoice", **case)[1])

    def learning_site(self, address=None):
        """The website with an empty memory in a folder of its own."""
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder)
        memory = learning.Learned(folder, ["Resume", "budget", "invoice"])
        memory._meaning = by_words

        class Teachable(UNSURE):
            def __init__(self):
                super().__init__()
                self.learned = memory

        with mock.patch("streamlit.runtime.context.ContextProxy.ip_address", new_callable=mock.PropertyMock, return_value=address):
            page = self.open_site(Teachable)
            self.click(page, "Classify Document")
            yield page, memory

    def test_the_user_names_a_new_type_and_it_is_remembered(self):
        for page, memory in self.learning_site():
            page.selectbox[0].select_index(len(page.selectbox[0].options) - 1).run()
            self.click(page, "Confirm")
            self.assertIn("give the new type a name", " ".join(box.value for box in page.error))
            page.text_input[0].input("Rental agreement").run()
            self.click(page, "Confirm")
            self.assertEqual(memory.count(), {"Rental agreement": 1})
            self.assertEqual(page.session_state["classification_result"]["class"], "Rental agreement")
            self.assertIn("I'll remember this", " ".join(box.value for box in page.success))
            self.click(page, "Forget")
            self.assertEqual(memory.count(), {})

    def test_nothing_is_remembered_without_the_tick(self):
        for page, memory in self.learning_site():
            page.checkbox[0].uncheck().run()
            page.selectbox[0].select("invoice")
            self.click(page, "Confirm")
            self.assertEqual((page.session_state["classification_result"]["class"], memory.count()), ("invoice", {}))

    def test_visitors_from_other_computers_cannot_teach(self):
        for page, memory in self.learning_site("192.168.1.7"):
            self.assertEqual((len(page.checkbox), page.selectbox[0].options), (0, ["Budget", "Invoice", "Resume"]))
            self.click(page, "Confirm")
            self.assertEqual(memory.count(), {})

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
# Whole folders
# ---------------------------------------------------------------------------

class FolderTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.out = self.folder / "list.csv"

    def add(self, name, content):
        path = self.folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def add_email(self, name, subject="Hello"):
        self.add(name, f"From: a@b.com\nTo: c@d.com\nSubject: {subject}\n\nSee you on May 5, 2024.".encode())

    def read(self, classifier=SURE):
        count = folder.read_folder(self.folder, self.out, classifier(), EntityExtractor())
        with open(self.out, encoding="utf-8-sig", newline="") as f:
            return count, {row["file"]: row for row in csv.DictReader(f)}

    def test_invoices_in_a_folder_and_its_subfolders(self):
        for name in ("invoice_equipment.pdf", "invoice_consulting.pdf"):
            self.add(f"2024/{name}", (SAMPLES / "invoice" / name).read_bytes())
        self.add("notes.xyz", b"not a document")
        self.add(".hidden/a.pdf", b"")
        count, rows = self.read()
        self.assertEqual(count, {"read": 2, "skipped": 0, "failed": 0, "check": 0})
        row = rows["2024/invoice_equipment.pdf"]
        self.assertEqual((row["type"], row["confidence"], row["total"]), ("invoice", "97%", "4,490.10"))
        self.assertIn("invoice number: INV-EQ-78432", row["details"])

    def test_going_on_after_a_stop(self):
        self.add_email("a.eml")
        self.read()
        self.add_email("b.eml")
        count, rows = self.read()
        self.assertEqual((count["read"], count["skipped"], len(rows)), (1, 1, 2))

    def test_one_broken_file_does_not_stop_the_others(self):
        self.add("a.pdf", b"broken")
        self.add_email("b.eml")
        count, rows = self.read()
        self.assertEqual((count["read"], count["failed"], count["check"]), (1, 1, 1))
        self.assertIn("could not be read", rows["a.pdf"]["please_check"])

    def test_a_page_without_text_still_gets_a_type_from_its_look(self):
        page = io.BytesIO()
        Image.new("L", (300, 400), 255).save(page, "PNG")
        self.add("blank.png", page.getvalue())
        _, rows = self.read()
        self.assertEqual((rows["blank.png"]["type"], rows["blank.png"]["please_check"]), ("", "no text could be read"))

        class Looking(SURE):
            def __init__(self):
                super().__init__()
                self.look = mock.Mock()

        self.out.unlink()
        _, rows = self.read(Looking)
        self.assertEqual(rows["blank.png"]["type"], "invoice")
        self.assertIn("a guess from the look", rows["blank.png"]["please_check"])

    def test_an_unsure_type_is_marked(self):
        self.add_email("a.eml")
        count, rows = self.read(UNSURE)
        self.assertEqual((rows["a.eml"]["type"], rows["a.eml"]["please_check"]), ("budget", "the type is a guess"))
        self.assertEqual((rows["a.eml"]["total"], rows["a.eml"]["details"]), ("", ""))

    def test_a_budget_total_and_period(self):
        name = "budget_marketing.pdf"
        self.add(name, (SAMPLES / "budget" / name).read_bytes())
        _, rows = self.read(fake_classifier(Resume=0.01, budget=0.97, invoice=0.02))
        self.assertEqual((rows[name]["total"], rows[name]["details"]), ("850,000", "Period: April - June 2024"))

    def test_other_files_are_never_overwritten(self):
        self.out.write_text("my,own,list\n1,2,3\n")
        self.add_email("a.eml")
        with self.assertRaises(ValueError):
            self.read()
        self.assertEqual(self.out.read_text(), "my,own,list\n1,2,3\n")

    def test_a_document_cannot_start_a_formula_in_a_spreadsheet(self):
        self.assertEqual(folder._safe("=HYPERLINK(1)"), "'=HYPERLINK(1)")
        self.assertEqual(folder._safe("-1,753.20"), "-1,753.20")
        self.add_email("=evil.eml")
        self.read()
        self.assertEqual(self.read()[0]["skipped"], 1)

    def test_terminal_command(self):
        import main

        self.add_email("a.eml")
        with mock.patch.object(main, "get_classifier", SURE), mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.argv", ["main.py", "--folder", str(self.folder)]), self.assertRaises(SystemExit) as end:
            main.main()
        self.assertEqual(end.exception.code, 0)
        self.assertIn("1 documents read", out.getvalue())
        self.assertTrue((self.folder / "documind_results.csv").exists())


class LibraryTests(unittest.TestCase):
    """Questions about a whole folder."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder)
        self.write("ravi.eml", "Payslip of Ravi", "Net pay is 41,000.")
        self.write("2024/priya.eml", "Payslip of Priya", "Net pay is 52,000.")

    def write(self, name, subject, body):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        # The amount is far from the name, so it lands in another passage
        path.write_text(f"From: a@b.com\nTo: c@d.com\nSubject: {subject}\n\n{'Please keep this safe. ' * 30}\n{body}")

    def open(self):
        return library.Library(self.folder, FakeRAG())

    def test_a_passage_knows_which_document_it_is_from(self):
        books = self.open()
        self.assertEqual(books.update(), {"read": 2, "known": 0, "removed": 0, "failed": 0})
        for name, file, pay in (("Ravi", "ravi.eml", "41,000"), ("Priya", "2024/priya.eml", "52,000")):
            with self.subTest(name):
                best = books.search(f"What is the net pay of {name}?")[0]
                self.assertEqual(best["file"], file)
                self.assertIn(pay, best["text"])
                self.assertNotIn(f"Payslip of {name}", best["text"])
        result = books.ask("What is the net pay of Priya?")
        self.assertIn("From the file 2024/priya.eml:", result["answer"])  # the fake model repeats its passages

    def test_only_new_and_changed_documents_are_read_again(self):
        self.open().update()
        books = self.open()
        self.assertEqual(len(books.search("Ravi")), 3)  # ready without reading anything
        with mock.patch.object(library, "parse_document") as parse:
            self.assertEqual(books.update()["known"], 2)
        parse.assert_not_called()

        self.write("ravi.eml", "Payslip of Ravi", "Net pay is 43,500 now.")
        (self.folder / "2024" / "priya.eml").unlink()
        self.assertEqual(books.update(), {"read": 1, "known": 0, "removed": 1, "failed": 0})
        for opened in (books, self.open()):
            self.assertEqual({p["file"] for p in opened.search("net pay", 10)}, {"ravi.eml"})
            self.assertIn("43,500", opened.search("What is the net pay of Ravi?")[0]["text"])

    def test_a_broken_document_does_not_stop_the_others(self):
        (self.folder / "a.pdf").write_bytes(b"broken")
        books = self.open()
        self.assertEqual((books.update()["failed"], len(books.files)), (1, 3))
        self.assertEqual(self.open().update()["known"], 3)  # and it is not tried again and again

    def test_stopping_keeps_what_was_read(self):
        def stop(number, total, name):
            if number == 2:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.open().update(stop)
        self.assertEqual(self.open().update()["known"], 1)

    def test_a_folder_where_nothing_can_be_saved(self):
        self.folder.chmod(0o500)
        self.addCleanup(self.folder.chmod, 0o700)
        books = self.open()
        self.assertEqual(books.update()["read"], 2)
        self.assertFalse(books.is_saved)
        self.assertIn("41,000", books.search("What is the net pay of Ravi?")[0]["text"])

    def test_a_damaged_index_is_made_again(self):
        self.open().update()
        for name, content in (("documents.json", "{"), ("vectors.npy", "x"), ("documents.json", "[]")):
            with self.subTest(name + content):
                (self.folder / ".documind" / name).write_text(content)
                books = self.open()
                self.assertEqual(books.files, {})
                self.assertEqual(books.update()["read"], 2)

    def test_an_empty_folder(self):
        with tempfile.TemporaryDirectory() as empty:
            books = library.Library(empty, FakeRAG())
            books.update()
            self.assertEqual(books.search("anything"), [])
            self.assertIn("no documents", books.ask("anything")["answer"])
            self.assertFalse((Path(empty) / ".documind").exists())

    def test_terminal_without_ollama_still_shows_the_place(self):
        import main

        with mock.patch("pipeline.library.RAGPipeline", FakeRAG), mock.patch.object(main, "check_ollama", lambda: False), \
             mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
             mock.patch("sys.argv", ["main.py", "--folder", str(self.folder), "--ask", "net pay of Ravi"]), \
             self.assertRaises(SystemExit) as end:
            main.main()
        self.assertEqual(end.exception.code, 0)
        self.assertIn("[1] ravi.eml", out.getvalue())


class WebsiteFolderTests(unittest.TestCase):
    """The website's Folder tab."""

    def open_site(self, address=None):
        import streamlit as st
        from streamlit.testing.v1 import AppTest

        class NoClassifier:
            is_loaded = False

        for target, fake in (
            ("pipeline.classifier.DocumentClassifier", NoClassifier),
            ("pipeline.library.RAGPipeline", FakeRAG),
        ):
            patcher = mock.patch(target, fake)
            patcher.start()
            self.addCleanup(patcher.stop)
        patcher = mock.patch("streamlit.runtime.context.ContextProxy.ip_address", new_callable=mock.PropertyMock, return_value=address)
        patcher.start()
        self.addCleanup(patcher.stop)
        st.cache_resource.clear()
        self.addCleanup(st.cache_resource.clear)
        return AppTest.from_file(str(PROJECT_ROOT / "app" / "app.py"), default_timeout=PATIENCE).run()

    def fill(self, page, label, value, button):
        next(box for box in page.text_input if box.label == label).set_value(value)
        next(b for b in page.button if b.label == button).click()
        page.run()
        self.assertFalse(page.exception)

    def test_asking_a_folder(self):
        with tempfile.TemporaryDirectory() as place:
            (Path(place) / "ravi.eml").write_text("From: a@b.com\nSubject: Payslip\n\nNet pay is $41,000 and tax $900. ![x](http://evil.example/a.png)")
            page = self.open_site()
            self.fill(page, "Folder on this computer", place, "Open folder")
            self.assertIn("1 documents, 1 of them new", page.success[-1].value)
            self.fill(page, "Your question", "What is the net pay?", "Ask")
            answer = next(m.value for m in page.markdown if "41,000" in m.value)
            self.assertIn("\\$41,000 and tax \\$900", answer)  # not turned into a formula
            self.assertNotIn("![", answer)  # and no picture is loaded from the internet

    def test_a_folder_that_does_not_exist(self):
        page = self.open_site()
        self.fill(page, "Folder on this computer", "/no/such/folder", "Open folder")
        self.assertIn("Folder not found", page.error[0].value)

    def test_other_computers_cannot_read_folders(self):
        for address, allowed in ((None, True), ("127.0.0.1", True), ("::1", True), ("192.168.1.20", False)):
            with self.subTest(address):
                page = self.open_site(address)
                self.assertEqual("Folder on this computer" in [box.label for box in page.text_input], allowed)

    def test_the_website_loads_nothing_from_the_internet(self):
        for place in ("app", "api", "pipeline"):
            for file in (PROJECT_ROOT / place).glob("*.py"):
                addresses = set(re.findall(r"https?://[^/\s\"')]+", file.read_text(encoding="utf-8")))
                self.assertEqual({a for a in addresses if "localhost" not in a}, set(), file.name)


# ---------------------------------------------------------------------------
# Indian documents
# ---------------------------------------------------------------------------

INDIAN_BILL = """CASH BILL
Bill No: 457   Date: 15.03.24
GSTIN: 27AAPFU0939F1ZV
Rice 25kg  1,450/-
Oil 5L  Rs. 725/-
Net Amount  2,175/-
Rupees Two Thousand One Hundred and Seventy Five Only
"""


class IndianDocumentTests(unittest.TestCase):
    def setUp(self):
        self.extractor = EntityExtractor()

    def invoice(self, text):
        return self.extractor.extract_all(text, "invoice")["invoice_entities"]

    def test_a_cash_bill(self):
        found = self.extractor.extract_all(INDIAN_BILL, "invoice")
        self.assertEqual(found["dates"], ["15.03.24"])
        self.assertEqual(found["monetary_amounts"], ["1,450/-", "Rs. 725", "2,175/-"])
        self.assertEqual(found["tax_and_bank_numbers"], ["GSTIN 27AAPFU0939F1ZV"])
        self.assertEqual(found["invoice_entities"]["invoice_number"], "457")
        self.assertEqual(found["invoice_entities"]["total_amount"], "2,175")
        self.assertTrue(found["invoice_entities"]["matches_words"])

    def test_lakhs_and_crores_are_not_lost(self):
        for text in ("Rs 2.5 Cr", "₹40 L", "₹ 12.75 lacs", "₹5 crore"):
            with self.subTest(text):
                self.assertEqual(self.extractor._extract_amounts(f"It costs {text}, he said."), [text])

    def test_short_years(self):
        for date in ("1-Apr-24", "5th Apr 24", "15.03.24", "15-03-24"):
            with self.subTest(date):
                self.assertEqual(self.extractor._extract_dates(f"Paid on {date}, by cheque"), [date])
        for text in ("On 5 May 20 people came", "server 10.12.24.1", "GST/23-24/0012", "99.99.24", "at 5 May 10:30"):
            with self.subTest(text):
                self.assertEqual(self.extractor._extract_dates(text), [])

    def test_amounts_in_words(self):
        for text, amount in (
            ("INR One Lakh Thirty Six Thousand Five Hundred Eighty Five Only", "136585"),
            ("Rupees One Crore Five Lakh Only", "10500000"),
            ("Rupees Two Thousand One Hundred Seventy Five and Fifty Paise Only", "2175.5"),
            ("Rs. Five Hundred and paise twenty five only", "500.25"),
            ("Rupees Five Hundred and Fifty Paise Only", "500.5"),
            ("Seven hundred twenty-three dollars and 75 cents", "723.75"),
            ("Forty-Two and 50/100 dollars", "42.5"),
            ("US Dollars One Million Two Hundred\nFifty Thousand Only", "1250000"),
            ("two thousand crore rupees only", "20000000000"),
        ):
            with self.subTest(text):
                self.assertEqual(india.amounts_in_words(text), [Decimal(amount)])
        for text in ("They raised three million dollars.", "thirty days only", "within ten days",
                     "One two three rupees only", "the only one", "the top three only",
                     # Scanned badly: "eighty thousand ..." and "eighty seven ..."
                     "bighty thousand four hundred fifty and 00/100 dollars", "righty seven and 97/100 dollars", ""):
            with self.subTest(text):
                self.assertEqual(india.amounts_in_words(text), [])

    def test_amounts_in_hindi_words(self):
        self.assertEqual(len(india._HINDI.split()), 99)
        for text, amount in (
            ("दो हजार एक सौ पचहत्तर रुपये मात्र", "2175"),
            ("रुपये एक लाख छत्तीस हज़ार पाँच सौ पचासी मात्र", "136585"),
            ("रुपये तीन करोड़ पचास लाख", "35000000"),
            ("रुपये पांच सौ और पचास पैसे मात्र", "500.5"),
        ):
            with self.subTest(text):
                self.assertEqual(india.amounts_in_words(text), [Decimal(amount)])
        for text in ("मुझे तीन दिन का अवकाश चाहिए", "एक दो तीन रुपये मात्र", "दो घर"):
            with self.subTest(text):
                self.assertEqual(india.amounts_in_words(text), [])
        found = self.invoice("बिल नंबर: 457\nकुल राशि ₹ 2,175.00\nदो हजार एक सौ पचहत्तर रुपये मात्र")
        self.assertTrue(found["matches_words"])

    def test_the_amount_in_words_checks_the_total(self):
        words = "Rupees Nine Thousand Eight Hundred Only"
        same = self.invoice(f"Invoice No: 77\nTotal 9,800.00\n{words}")
        self.assertEqual((same["total_amount"], same["matches_words"]), ("9,800.00", True))
        wrong = self.invoice(f"Invoice No: 77\nTotal 980.00\nTo pay 9,800.00\n{words}")
        self.assertEqual((wrong["total_amount"], wrong["matches_words"]), ("9,800.00", True))
        different = self.invoice(f"Invoice No: 77\nTotal 9,300.00\n{words}")
        self.assertEqual((different["total_amount"], different["matches_words"]), ("9,300.00", False))
        self.assertIn("please check", dict(invoice.summary(different))["total_in_words"])
        missing = self.invoice(f"Invoice No: 77\nINR One Lakh Fifty Only")
        self.assertEqual(missing["total_amount"], "1,00,050.00")
        # The tax is often written in words as well
        tax = self.invoice(f"Total 9,800.00\nTax Amount (in words): INR One Hundred Only\n{words}")
        self.assertTrue(tax["matches_words"])

    def test_a_different_amount_in_words_must_be_checked(self):
        row = folder._describe("invoice", {"invoice_entities": {"total_amount": "9,300.00", "matches_words": False}})
        self.assertEqual(row["please_check"], "the amount in words is different")

    def test_gstin(self):
        self.assertTrue(india.is_gstin("27AAPFU0939F1ZV"))
        for text, found in (
            ("GSTIN: 27AAPFU0939F1ZV", ["GSTIN 27AAPFU0939F1ZV"]),
            ("GSTIN 27AAPFUO939F1ZV", ["GSTIN 27AAPFU0939F1ZV"]),   # the scan had O for 0
            ("GSTIN/UIN: 27AAPFU0939F1ZX", ["GSTIN 27AAPFU0939F1ZX?"]),  # doesn't fit
            ("code 27AAPFU0939F1ZX", []),
            ("PAN: AAPFU0939F", ["PAN AAPFU0939F"]),
            ("Branch & IFS Code : SBIN0000943", ["IFSC SBIN0000943"]),
            ("SBIN0000943", []),
        ):
            with self.subTest(text):
                self.assertEqual(india.find_numbers(text), found)


class PdfPictureTests(unittest.TestCase):
    """PDFs where every page and every part lists the pictures of the whole document."""

    def make(self, drawn, parts=40):
        from pypdf import PdfReader, PdfWriter
        from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject, NumberObject

        writer = PdfWriter()
        page = writer.add_blank_page(600, 800)
        listed = DictionaryObject()
        resources = writer._add_object(DictionaryObject({NameObject("/XObject"): listed}))

        def add(name, data, **details):
            stream = DecodedStreamObject()
            stream.set_data(data)
            for key, value in details.items():
                stream[NameObject("/" + key)] = value
            listed[NameObject("/" + name)] = writer._add_object(stream)

        for number in range(parts):
            add(f"P{number}", b"\x00" * (300 * 300), Type=NameObject("/XObject"), Subtype=NameObject("/Image"), Width=NumberObject(300),
                Height=NumberObject(300), ColorSpace=NameObject("/DeviceGray"), BitsPerComponent=NumberObject(8))
            add(f"F{number}", f"q /P{number} Do /F{(number + 1) % parts} Do Q".encode() if number in (1, 2) else f"q /P{number} Do Q".encode(),
                Type=NameObject("/XObject"), Subtype=NameObject("/Form"), Resources=resources)
        page[NameObject("/Resources")] = resources
        contents = DecodedStreamObject()
        contents.set_data(drawn)
        page[NameObject("/Contents")] = writer._add_object(contents)
        out = io.BytesIO()
        writer.write(out)
        return PdfReader(io.BytesIO(out.getvalue())).pages[0]

    def test_only_the_pictures_that_are_drawn_and_each_once(self):
        started = time.time()
        self.assertEqual(len(parser._page_scans(self.make(b"q /F7 Do Q"))), 1)
        self.assertEqual(len(parser._page_scans(self.make(b"q /P3 Do /P3 Do /F3 Do Q"))), 1)
        self.assertEqual(len(parser._page_scans(self.make(b"q /F1 Do Q"))), 3)  # F1 draws F2, and F2 draws F3
        self.assertEqual(parser._page_scans(self.make(b"q Q")), [])
        self.assertLess(time.time() - started, 20)


class LanguageTests(unittest.TestCase):
    """Scans in Hindi and Telugu."""

    HINDI = "यह एक हिंदी का पृष्ठ है जिसे पढ़ा जा सकता है"

    def read(self, script, sure=5.0, installed=("eng",), mac=True, text=HINDI, turn=0, broken=False,
             clear_words=None, english=0):
        """Read a page on a pretend computer."""
        clear_words = clear_words or {}
        class Tesseract:
            class Output:
                DICT = "dict"

            def image_to_osd(self, img, output_type, config):
                return {"script": script, "script_conf": sure, "rotate": turn}

            def get_languages(self):
                return list(installed)

            def image_to_string(self, img, lang):
                return f"{lang}: {text}"

            def image_to_data(self, img, lang, output_type):
                words = clear_words.get(lang, [])
                return {"conf": ["91.5"] * len(words) + ["-1"], "text": [*words, ""]}

        def mac_read(img, languages):
            if broken:
                raise RuntimeError("busy")
            return [(word, 50 * i, 10, 40, 12, 90) for i, word in enumerate(text.split())], 0

        with mock.patch.object(languages.mac_reader, "available", lambda: mac), \
             mock.patch.object(languages.mac_reader, "read", mac_read):
            return languages.read_other_language(Image.new("RGB", (60, 40)), Tesseract(), english)

    def test_the_language_file_is_used_if_there_is_one(self):
        self.assertEqual(self.read("Devanagari", installed=("eng", "hin"), mac=False)[1], f"hin+eng: {self.HINDI}")
        telugu = "ఇది తెలుగులో ఉన్న పేజీ మరియు దీన్ని చదవవచ్చు"
        self.assertEqual(self.read("Telugu", installed=("eng", "tel"), text=telugu, turn=90), (90, f"tel+eng: {telugu}"))

    def test_a_page_the_detector_misses_is_found_by_reading_it(self):
        words = self.HINDI.split()
        hindi = {"hin": [word for word in words if len(word) > 2] * 4, "tel": ["పేజీ"]}
        both = ("eng", "hin", "tel")
        for wrong in ("Latin", "Bengali", ""):
            self.assertEqual(self.read(wrong, installed=both, clear_words=hindi), (0, self.HINDI))
        # Not enough clear words, clearer in English, or English letters: it stays as it is
        self.assertIsNone(self.read("Latin", installed=both, clear_words={"hin": hindi["hin"][:6]}))
        self.assertIsNone(self.read("Latin", installed=both, clear_words=hindi, english=len(hindi["hin"])))
        self.assertIsNone(self.read("Latin", installed=both, clear_words={"hin": ["Total"] * 30}))
        self.assertIsNone(self.read("Latin", clear_words=hindi))  # the language files are missing

    def test_a_mac_reads_hindi_without_it(self):
        self.assertEqual(self.read("Devanagari"), (0, self.HINDI))
        # It reads Hindi better than Tesseract, so it is used even if the file is there
        self.assertEqual(self.read("Devanagari", installed=("eng", "hin")), (0, self.HINDI))

    def test_tesseract_takes_over_if_the_mac_reader_fails(self):
        self.assertEqual(self.read("Devanagari", installed=("eng", "hin"), broken=True)[1], f"hin+eng: {self.HINDI}")
        with self.assertRaises(languages.CannotReadLanguage):
            self.read("Devanagari", broken=True)

    def test_the_user_is_told_what_is_missing(self):
        for script, mac, file in (("Telugu", True, "tel"), ("Devanagari", False, "hin")):
            with self.subTest(script), self.assertRaisesRegex(languages.CannotReadLanguage, f'"{file}"'):
                self.read(script, mac=mac)

    def test_english_pages_go_on_as_before(self):
        self.assertIsNone(self.read("Latin"))
        self.assertIsNone(self.read(""))
        self.assertIsNone(self.read("Telugu", sure=0.4))  # only a guess
        self.assertIsNone(self.read("Devanagari", text="Total amount due by the end of the month"))

    def test_words_are_put_into_lines(self):
        words = [("725.00", 300, 52, 40, 12, 90), ("तेल", 10, 50, 30, 16, 90), ("कुल", 10, 90, 30, 16, 90)]
        self.assertEqual(languages.in_lines(words), "तेल 725.00\nकुल")

    def test_details_in_hindi_and_telugu(self):
        extractor = EntityExtractor()
        self.assertEqual(extractor._extract_dates("दिनांक: ५ अप्रैल २०२४ को"), ["५ अप्रैल २०२४"])
        self.assertEqual(extractor._extract_amounts("शुल्क रु. 150 और 500 रुपये"), ["रु. 150", "500 रुपये"])
        for text, number, total in (
            ("बिल नंबर: 457\nतेल 725.00\nकुल राशि ₹ 2,175.00\nधन्यवाद", "457", "2,175.00"),
            ("బిల్లు నంబర్: 812\nమొత్తం: ₹ 2,240.00", "812", "2,240.00"),
        ):
            with self.subTest(text):
                found = extractor.extract_all(text, "invoice")["invoice_entities"]
                self.assertEqual((found["invoice_number"], found["total_amount"]), (number, total))

    def test_the_type_of_a_hindi_page_is_always_a_guess(self):
        from pipeline import classifier

        self.assertTrue(classifier._is_english("Total due: 500"))
        self.assertTrue(classifier._is_english("12345"))
        self.assertFalse(classifier._is_english(self.HINDI))

    @unittest.skipUnless(mac_reader.available(), "only a Mac can read Hindi without a language file")
    def test_a_real_hindi_bill(self):
        text, _ = parser.parse_document(str(PROJECT_ROOT / "tests" / "hindi_bill.png"))
        self.assertIn("शर्मा जनरल स्टोर", text)
        found = EntityExtractor().extract_all(text, "invoice")["invoice_entities"]
        self.assertEqual((found["invoice_number"], found["total_amount"]), ("457", "2,175.00"))


class HighlightTests(unittest.TestCase):
    """The details are marked where they are on the page."""

    def words(self, *lines):
        return [page_reader.Word(text, 100 * x, 30 * y, 9 * len(text), 12)
                for y, line in enumerate(lines) for x, text in enumerate(line.split()) if text != "."]

    def test_finds_values_as_they_are_printed(self):
        words = self.words("Date October 24, 1986", "Total $4,490.10", "Paid . . $4,490.10")
        self.assertEqual(highlight.find_value(words, "4,490.10").y, 30)
        self.assertEqual(highlight.find_value(words, "4,490.10", last=True).y, 60)
        self.assertIsNone(highlight.find_value(words, "4,490.19"))
        self.assertIsNone(highlight.find_value(words, "490.10"))
        self.assertIsNone(highlight.find_value(words, ""))
        close = [page_reader.Word(t, x, 0, 9 * len(t), 12) for t, x in (("Septeater", 0), ("30,", 90), ("1977", 125))]
        box = highlight.find_value(close, "September 30, 1977")
        self.assertEqual((box.x, box.right), (0, 161))

    def test_marks_a_scan_that_lies_on_its_side(self):
        pages = highlight.mark_file([scanned_invoice(90)], highlight.invoice_marks(ScannedInvoiceTests.expected))
        self.assertEqual(len(pages), 1)
        picture, marked = pages[0]
        self.assertEqual(marked, ["🟪 invoice number", "🟩 date", "🟦 total"])
        self.assertEqual(picture.size, scanned_invoice().size)  # upright again
        colours = {colour for _, colour in picture.getcolors(1 << 24)}
        for colour in (highlight.PURPLE, highlight.GREEN, highlight.BLUE):
            self.assertIn(tuple(bytes.fromhex(colour[1:])), colours)

    def test_red_always_means_please_check(self):
        for check in ({"adds_up": False}, {"matches_words": False}):
            self.assertEqual(highlight.invoice_marks({"total_amount": "50.00", **check}),
                             [("🟥 total, please check", "50.00", highlight.RED, True)])

    def test_a_page_without_the_values_is_left_out(self):
        marks = highlight.invoice_marks({"total_amount": "77,777.77"})
        self.assertEqual(highlight.mark_file([scanned_invoice()], marks), [])
        self.assertEqual(highlight.mark_file([scanned_invoice()], []), [])

    def test_amounts_of_a_budget_that_were_hard_to_read_are_red(self):
        marks = highlight.budget_marks({
            "total": [{"column": "", "amount": "9,800", "sure": True}, {"column": "", "amount": "7,100", "sure": False}],
            "tables": [{"columns": ["", "1994"], "rows": [["Travel?", "1,250 ?"], ["Paper", "300"], ["Pens", "5 ?"]]}],
        })
        self.assertEqual([(mark.value, mark.colour) for mark in marks],
                         [("9,800", highlight.BLUE), ("7,100", highlight.RED), ("1,250", highlight.RED)])
        many = {"tables": [{"columns": [""], "rows": [[f"{n},250 ?"] for n in range(1, 30)]}]}
        self.assertEqual(highlight.budget_marks(many), [])  # boxes would cover the page

    def test_total_inches_is_not_money(self):
        words = [page_reader.Word(*w) for w in (
            ("TOTAL", 100, 0, 50, 12), ("INCHES", 100, 15, 60, 12), ("42.00", 100, 50, 50, 12), ("Rate", 200, 8, 40, 12), ("112.02", 200, 50, 50, 12))]
        self.assertIsNone(invoice._total_label(words, words[0]))


class InvoiceItemTests(unittest.TestCase):
    """What was bought. Only shown if the amounts add up."""

    def find(self, text, total=None):
        table = budget.read_table([budget.line_up(budget.words_of_text(text))])
        return [list(item.values()) for item in find_items(table, Decimal(total) if total else None)]

    def test_items_with_quantity_and_price(self):
        path = SAMPLES / "invoice" / "invoice_equipment.pdf"
        text, _ = parser.parse_document(str(path))
        found = EntityExtractor().extract_all(text, "invoice", path.read_bytes(), path.name)["invoice_entities"]
        self.assertEqual([list(item.values()) for item in found["items"]], [
            ["Pneumatic Drill Set (HD-500)", "2", "1,250.00", "2,500.00"],
            ["Safety Goggles (Box of 50)", "3", "89.00", "267.00"],
            ["Steel Pipe (10ft, Grade A)", "20", "45.00", "900.00"],
            ["Welding Rods (5kg box)", "5", "62.00", "310.00"],
        ])
        self.assertNotIn("items", dict(invoice.summary(found)))  # they get a table of their own

    def test_the_vendor_only_with_a_label(self):
        find = EntityExtractor()._extract_invoice_entities
        self.assertEqual(find("INVOICE\nVENDOR: Industrial Supply Co.\nSHIP TO: MegaCorp")["vendor"], "Industrial Supply Co.")
        self.assertNotIn("vendor", find("ACME Inc.\nINVOICE\nVendor: 4711\nThe vendor agrees to the terms"))

    def test_nothing_is_shown_if_the_items_do_not_add_up(self):
        self.assertEqual(self.find("Paper        500.00\nPens         120.00\nInk           80.00\nTotal        900.00"), [])
        self.assertEqual(len(self.find("Paper        500.00\nPens         120.00\nInk           80.00\nTotal        700.00")), 3)

    def test_a_subtotal_is_not_an_item(self):
        for name in ("Subtotal", "Sub Total", "Totaal", "Balance"):
            with self.subTest(name):
                self.assertEqual(self.find(f"{name}      411.65\nCharge        8.23\nTo pay      419.88"), [])

    def test_a_small_sum_somewhere_on_the_page_does_not_count(self):
        page = "Rooms          12.00\nGuests         18.00\nNights         30.00\nStay        4,500.00\nTotal       4,500.00"
        self.assertEqual(self.find(page, "4500"), [])


class InvoiceDateTests(unittest.TestCase):
    """The date of a bill, among all the dates on it."""

    def find(self, text):
        return dates.find_date(budget.words_of_text(text))

    def test_the_label_decides(self):
        for text, date in (
            ("Shipped 11/08/87\nInvoice Date: 12/08/87\nDue Date: 27/08/87", "12/08/87"),
            ("Due Date: 24 April 2024\nDate: 25 March 2024", "25 March 2024"),
            ("Date of delivery 1-Apr-24\nOrder date 2-Apr-24\nBill date 5-Apr-24", "5-Apr-24"),
            ("INVOICE DATE   DATE SHIPPED   TERMS\n08/12/87       08/11/87       Net 15", "08/12/87"),
            ("बिल नंबर: 457 दिनांक: 15/03/2024", "15/03/2024"),
        ):
            with self.subTest(text):
                self.assertEqual(self.find(text), date)

    def test_without_a_label_the_top_of_the_page_counts(self):
        letter = "Montreal, July 5th, 2001\n\nINVOICE\n" + "one line\n" * 20 + "for the meeting on March 17, 2000"
        self.assertEqual(self.find(letter), "July 5th, 2001")

    def test_the_date_at_the_signature_is_not_the_date_of_the_bill(self):
        text = "Date                  08/30/94\n" + "one line\n" * 20 + "Approved by  Ravi  Date: 9/1/94"
        self.assertEqual(self.find(text), "08/30/94")

    def test_when_a_due_date_can_not_be_told_apart_the_earlier_one_wins(self):
        self.assertEqual(self.find("DATE         D?E DATE\n05/22/81     06/25/81"), "05/22/81")

    def test_a_label_without_a_readable_date_is_not_filled_with_another(self):
        text = "Date: ##/##/85\n" + "one line\n" * 5 + "Omaha 11/03/85\nDallas 12/03/85"
        self.assertIsNone(self.find(text))

    def test_many_ways_to_write_a_date(self):
        for text, day in (
            ("October 24, 1986", (1986, 10, 24)), ("JUL06/99", (1999, 7, 6)), ("16.Apr.91", (1991, 4, 16)),
            ("10 okt.91", (1991, 10, 10)), ("APR 27'95", (1995, 4, 27)), ("2024-01-15", (2024, 1, 15)),
            ("५ अप्रैल २०२४", (2024, 4, 5)), ("99/99/99", None),
        ):
            with self.subTest(text):
                self.assertIn(day, dates.possible_days(text) or {None})
        self.assertEqual(dates.possible_days("09/01/85"), {(1985, 9, 1), (1985, 1, 9)})
        self.assertEqual(self.find("Date: Septeater 30, 1977"), "September 30, 1977")  # misread
        self.assertEqual(self.find("Invoice date\n 10 | 15 | 86"), "10/15/86")          # in small boxes
        self.assertIsNone(self.find("Rooms 10 15 86"))

    def test_readings_of_the_same_page_vote(self):
        pages = [budget.words_of_text(f"Date: {day}") for day in ("11/06/85", "11/06/85", "11/25/35")]
        self.assertEqual(dates.vote(pages), "11/06/85")
        self.assertIsNone(dates.vote(pages[1:]))  # one against one
        self.assertIsNone(dates.vote([[], []]))

    def test_the_list_of_a_folder_shows_the_date_of_the_bill(self):
        text = "Delivered 01/02/2024\nInvoice No: 77\nInvoice date: 05/02/2024\nTotal: $50.00"
        found = EntityExtractor().extract_all(text, "invoice")
        self.assertEqual(found["dates"][0], "01/02/2024")
        self.assertEqual(found["invoice_entities"]["invoice_date"], "05/02/2024")


# ---------------------------------------------------------------------------
# Scanned invoices: the number and total are found from where words sit
# ---------------------------------------------------------------------------

def word(text, x, y, sure=95):
    """A word as OCR returns it. Letters are about 12 pixels wide and 20 high."""
    return page_reader.Word(text, x, y, 12 * len(text), 20, sure)


def scanned_invoice(turn=0):
    """A made-up scan where every value sits under its label or in a far column."""
    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    for text, x, y in (
        ("Sunrise Paper Mills", 100, 100), ("INVOICE", 850, 100),
        ("Please send your payment within thirty days", 100, 220),
        ("Invoice Date", 500, 400), ("Invoice No.", 850, 400),
        ("12/03/2024", 500, 460), ("48213", 860, 460),
        ("Printing paper and office supplies", 100, 700), ("1,250.00", 950, 700),
        ("Delivery to your office", 100, 780), ("85.50", 995, 780),
        ("Total Amount Due", 500, 1000), ("$1,335.50", 930, 1000),
        ("Thank you for your business", 100, 1300),
    ):
        draw.text((x, y), text, fill="black", font=font)
    draw.rectangle((480, 380, 1120, 530), outline="black", width=3)
    draw.line((810, 380, 810, 530), fill="black", width=3)
    return img.rotate(turn, expand=True)


class InvoiceLayoutTests(unittest.TestCase):
    def test_number_beside_under_or_above_its_label(self):
        label = [word("Invoice", 100, 100), word("No.", 195, 100)]
        for name, place in {"beside": (260, 100), "under": (120, 140), "above": (120, 60)}.items():
            with self.subTest(name):
                words = label + [word("48213", *place), word("555-0101", 900, 900)]
                self.assertEqual(invoice.find_invoice_number(words), "48213")

    def test_another_labels_number_is_not_used(self):
        words = [word("Invoice", 100, 100), word("No.", 195, 100),
                 word("VAT", 20, 140), word("No.", 66, 140), word("2391369", 110, 140)]
        self.assertIsNone(invoice.find_invoice_number(words))

    def test_dates_amounts_and_postcodes_are_not_invoice_numbers(self):
        for text in ("09/01/85", "1,250.00", "27216-2196"):
            with self.subTest(text):
                words = [word("Invoice", 100, 100), word("No.", 195, 100), word(text, 260, 100)]
                self.assertIsNone(invoice.find_invoice_number(words))
        self.assertNotIn(
            "invoice_number",
            EntityExtractor()._extract_invoice_entities("Invoice No: 09/01/85"),
        )

    def test_final_total_wins(self):
        words = [word("Subtotal", 100, 100), word("900.00", 500, 100),
                 word("Total", 100, 140), word("before", 170, 140), word("tax", 250, 140),
                 word("950.00", 500, 140),
                 word("TOTAL", 100, 180), word("DUE:", 175, 180), word("$1,062.00", 500, 180)]
        self.assertEqual(invoice.find_total(words), "1062.00")

    def test_total_without_a_label(self):
        items = [word("Paper", 100, 100), word("160.00", 500, 100),
                 word("Postage", 100, 140), word("10.64", 500, 140)]
        self.assertEqual(invoice.find_total(items + [word("170.64", 500, 180)]), "170.64")
        # The last number can't be read, so 160.00 must not be shown as the total
        self.assertIsNone(invoice.find_total(items + [word("17O.6)4", 500, 180)]))

    def test_price_inside_a_sentence_is_not_a_total(self):
        words = [word("at", 100, 100), word("$125.00", 130, 100), word("per", 225, 100)]
        self.assertIsNone(invoice.find_total(words))

    def test_amounts_read_in_two_parts_are_joined(self):
        for parts, total in ((("$5,", "384.03"), "$5,384.03"), (("17,605", ".82"), "17,605.82")):
            first = word(parts[0], 100, 100)
            joined = page_reader.join_amounts([first, word(parts[1], first.right + 8, 100)])
            self.assertEqual([w.text for w in joined], [total])

    def test_a_value_is_dropped_when_the_second_look_disagrees(self):
        page = page_reader.TesseractPage([], Image.new("L", (600, 200), 255), 1)
        for looks, sure, expected in (
            (["$73,629.00", "73, 629.00"], 90, "73629.00"),
            (["731629.00", "73,629.00"], 90, None),
            (["", ""], 90, None),
            (["73,629.00", "73,629.00"], 10, "73629.00"),  # a faint word, but both looks agree
            (["73,629.00", ""], 10, None),
        ):
            with self.subTest(looks=looks, sure=sure), \
                 mock.patch.object(page_reader.TesseractPage, "_zoom", return_value=looks):
                value = page.confirm(word("73,629.00", 100, 100, sure), invoice._as_amount)
                self.assertEqual(value, expected)


    def test_two_mac_readings_must_agree(self):
        first = word("$150.00", 100, 100)
        for others, expected in (
            (["$150.00", "$150.00"], "150.00"),
            (["$150.00", None], "150.00"),
            (["$150.00", "5150.00"], None),
            ([None, None], None),
        ):
            with self.subTest(others):
                page = page_reader.MacPage([first], [[word(t, 101, 99)] if t else [] for t in others], None)
                self.assertEqual(page.confirm(first, invoice._as_amount), expected)

    def test_specks_read_as_letters_are_removed(self):
        for text, clean in (("2,380.00źł", "2,380.00"), ("447•37CR", "447.37CR"), ("₹1,180", "₹1,180")):
            with self.subTest(text):
                self.assertEqual(page_reader._mac_word(text, 2, 2, 8, 4, 100, 2), (clean, 1, 1, 4, 2, 100))

    def test_total_with_the_digits_0_and_1_right_after_its_label(self):
        # These digits were once taken for the letters O and I
        words = [word("TOTAL", 100, 100), word("$1,100.10", 175, 100), word("$2,000.00", 175, 60)]
        self.assertEqual(invoice.find_total(words), "1100.10")

    def test_heading_of_a_column_is_not_the_total(self):
        words = [word("Total", 500, 100)] + [word(t, 500, 130 + 30 * i) for i, t in
                                             enumerate(("267.50", "26.75", "64.20"))]
        self.assertIsNone(invoice.find_total(words))

    def test_number_in_a_small_table_headed_invoice(self):
        words = [word("INVOICE", 200, 100), word("DATE", 130, 125), word("NUMBER", 260, 125),
                 word("4/7/83", 130, 160), word("7676", 270, 160)]
        self.assertEqual(invoice.find_invoice_number(words), "7676")


class InvoiceCheckTests(unittest.TestCase):
    """The total is checked by adding up the amounts on the page."""

    def check(self, total, *lines, others=()):
        return invoice.check_total([table_words(*lines), *(table_words(*other) for other in others)], total)

    def test_a_total_that_adds_up(self):
        lines = (("Paper", "1,250.00"), ("Delivery", "85.50"), ("Total", "1,335.50"))
        self.assertEqual(self.check("1335.50", *lines), ("1335.50", True))

    def test_nothing_to_add_up(self):
        self.assertEqual(self.check("85.50", ("Delivery", "85.50"), ("Total", "85.50")), ("85.50", None))
        self.assertEqual(self.check(None, ("Delivery", "85.50")), (None, None))

    def test_the_sum_after_the_total_is_the_real_total(self):
        lines = (("Goods", "411.65"), ("Total", "411.65"), ("Credit charge", "8.23"), ("To pay", "419.88"))
        self.assertEqual(self.check("411.65", *lines), ("419.88", True))

    def test_a_total_that_was_hard_to_read_is_accepted_if_it_adds_up(self):
        lines = (("Paper", "1,250.00"), ("Delivery", "85.50"), ("Total", "1,335.50"))
        self.assertEqual(self.check(None, *lines), ("1335.50", True))
        self.assertEqual(self.check(None, *lines[:2], ("Total", "1,935.50")), (None, None))

    def test_one_odd_reading_does_not_beat_the_others(self):
        good = (("Lane", "7"), ("Fee", "25,000.00"), ("Amount due", "25,000.00"))
        odd = (("Lane", ""), ("Fee", "25,000.00"), ("Amount due", "25,007.00"))
        total, _ = self.check("25000.00", *good, others=(good, odd))
        self.assertEqual(total, "25000.00")

    def test_warns_if_the_subtotal_and_tax_give_something_else(self):
        lines = (("Pens", "1,000.00"), ("Subtotal", "1,000.00"), ("Tax", "180.00"), ("Total", "1,280.00"))
        self.assertEqual(self.check("1280.00", *lines), ("1280.00", False))

    def test_discounts_are_taken_off(self):
        lines = (("Pens", "1,000.00"), ("Subtotal", "1,000.00"), ("Less discount", "100.00"), ("Tax", "162.00"),
                 ("Total", "1,062.00"))
        self.assertEqual(self.check("1062.00", *lines), ("1062.00", True))

    def test_total_cartons_is_not_money(self):
        self.assertEqual(self.check(None, ("Kings", "200"), ("Lights", "140"), ("Total cartons", "340")), (None, None))

    def test_digital_invoices(self):
        for path in sorted((SAMPLES / "invoice").glob("*.pdf")):
            with self.subTest(path.name):
                text, _ = parser.parse_document(str(path))
                found = EntityExtractor().extract_all(text, "invoice", path.read_bytes(), path.name)
                self.assertTrue(found["invoice_entities"]["adds_up"])

        text = "Invoice No: 9\nPens 1,000.00\nSubtotal 1,000.00\nTax 180.00\nTotal 1,280.00"
        found = EntityExtractor().extract_all(text, "invoice")["invoice_entities"]
        self.assertEqual((found["total_amount"], found["adds_up"]), ("1,280.00", False))
        self.assertIn("do not add up", dict(invoice.summary(found))["total_check"])


@unittest.skipUnless(HAS_TESSERACT, "Tesseract is not installed")
class ScannedInvoiceTests(unittest.TestCase):
    expected = {
        "invoice_number": "48213", "invoice_date": "12/03/2024", "total_amount": "1,335.50", "adds_up": True,
        "items": [
            {"item": "Printing paper and office supplies", "quantity": "", "price": "", "amount": "1,250.00"},
            {"item": "Delivery to your office", "quantity": "", "price": "", "amount": "85.50"},
        ],
    }

    def test_upright_and_sideways_scans(self):
        for turn in (0, 90, 180, 270):
            with self.subTest(turn=turn):
                self.assertEqual(invoice.read_invoice([scanned_invoice(turn)]), self.expected)

    def test_other_computers_use_tesseract(self):
        with mock.patch.object(mac_reader, "available", return_value=False), \
             mock.patch.object(mac_reader, "read") as read:
            for turn in (0, 90, 270):
                with self.subTest(turn=turn):
                    self.assertEqual(invoice.read_invoice([scanned_invoice(turn)]), self.expected)
        read.assert_not_called()

    def test_tesseract_takes_over_if_the_mac_reader_fails(self):
        with mock.patch.object(mac_reader, "available", return_value=True), \
             mock.patch.object(mac_reader, "read", side_effect=RuntimeError("busy")):
            self.assertEqual(invoice.read_invoice([scanned_invoice()]), self.expected)

    def test_scanned_pdf(self):
        pdf = to_bytes(scanned_invoice(), "PDF")
        self.assertEqual(invoice.read_invoice(parser.scanned_pages(pdf, "a.PDF")), self.expected)

    def test_api_and_website_use_the_scan(self):
        png = to_bytes(scanned_invoice(), "PNG")
        reply = ApiTypeCheckTests.client(self, SURE).post(
            "/api/extract", files={"file": ("a.png", png)}, data={"doc_type": "invoice"}
        )
        self.assertEqual(reply.json()["entities"]["invoice_entities"], self.expected)

        page = WebsiteTypeCheckTests.open_site(self, SURE)
        page.session_state["document_text"] = "nothing useful"
        page.session_state["document_file"] = (png, "a.png")
        for label in ("Classify Document", "Extract Entities"):
            next(b for b in page.button if label in b.label).click()
            page.run()
            self.assertFalse(page.exception)
        self.assertEqual(page.session_state["entities"]["invoice_entities"], self.expected)
        shown = [row for table in page.dataframe for row in table.value.values.tolist()]
        self.assertIn(["Total check", "The amounts add up to this total"], shown)
        self.assertIn(["Delivery to your office", "", "", "85.50"], shown)

    def test_a_scan_that_cannot_be_read_again_keeps_the_text_details(self):
        found = EntityExtractor().extract_all("Invoice No: 77", "invoice", b"broken", "a.png")
        self.assertEqual(found["invoice_entities"], {"invoice_number": "77"})


@unittest.skipUnless(mac_reader.available(), "Needs a Mac")
class MacReaderTests(unittest.TestCase):
    def test_words_places_and_turn(self):
        for turn, clockwise in ((0, 0), (90, 90), (180, 180), (270, 270)):
            with self.subTest(turn=turn):
                words, found = mac_reader.read(scanned_invoice(turn))
                self.assertEqual(found, clockwise)
                self.assertIn("48213", [w[0] for w in words])

        words, _ = mac_reader.read(scanned_invoice())
        text, x, y, w, h, sure = next(w for w in words if w[0] == "48213")
        self.assertAlmostEqual(x, 860, delta=12)
        self.assertAlmostEqual(y, 465, delta=15)
        self.assertGreater(w, h)

    def test_blank_page(self):
        self.assertEqual(mac_reader.read(Image.new("L", (400, 300), 255)), ([], 0))

    def test_mac_reader_alone_is_enough(self):
        with mock.patch.object(invoice, "read_with_tesseract") as tesseract:
            self.assertEqual(invoice.read_invoice([scanned_invoice()]), ScannedInvoiceTests.expected)
        tesseract.assert_not_called()

    def test_a_new_program_helps_when_macos_refuses(self):
        self.addCleanup(setattr, mac_reader, "_stuck", False)
        expected = mac_reader.read(scanned_invoice())
        with mock.patch.object(mac_reader, "_read_png", side_effect=RuntimeError("busy")) as here:
            self.assertEqual(mac_reader.read(scanned_invoice()), expected)
            self.assertEqual(mac_reader.read(scanned_invoice()), expected)
            here.assert_called_once()  # it stays refused, so it is not tried again

            with mock.patch("subprocess.run", side_effect=OSError("no memory")):
                with self.assertRaises(RuntimeError):  # Tesseract takes over
                    mac_reader.read(scanned_invoice())

    def test_can_be_switched_off(self):
        mac_reader._objc.cache_clear()
        self.addCleanup(mac_reader._objc.cache_clear)
        with mock.patch.dict("os.environ", {"DOCUMIND_NO_MAC_READER": "1"}):
            self.assertFalse(mac_reader.available())


class ScannedPagesTests(unittest.TestCase):
    def test_only_scans_are_read_again(self):
        pdf = (SAMPLES / "invoice" / "invoice_equipment.pdf").read_bytes()
        self.assertEqual(parser.scanned_pages(pdf, "a.pdf"), [])
        self.assertEqual(parser.scanned_pages(b"hello", "a.eml"), [])


# ---------------------------------------------------------------------------
# Budgets: the table is rebuilt from where words sit, and checked by adding up
# ---------------------------------------------------------------------------

def table_words(*lines, right=600, step=200):
    """Words of a table as OCR returns them. Each line is a name and its amounts."""
    words = []
    for i, (name, *amounts) in enumerate(lines):
        y = 100 + 40 * i
        x = 50
        for part in name.split():
            words.append(word(part, x, y))
            x = words[-1].right + 8
        for k, amount in enumerate(amounts):
            if amount:
                words.append(word(amount, right + k * step - 12 * len(amount.rstrip(")-")), y))
    return words


def scanned_budget(turn=0):
    img = Image.new("RGB", (1240, 1754), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=36)
    for i, (name, *amounts) in enumerate((
        ("Travel department budget for 1994",), ("All amounts are in thousands",), ("",),
        ("Account", "Budget", "Actual"), ("Hotels and meals", "1,250", "1,375"),
        ("Train tickets", "840", "796"), ("Conference fees", "2,315", "2,460"),
        ("Total", "$4,405", "$4,631"),
    )):
        y = 150 + 90 * i
        draw.text((100, y), name, fill="black", font=font)
        for right, amount in zip((800, 1100), amounts):
            draw.text((right - draw.textlength(amount, font=font), y), amount, fill="black", font=font)
    return img.rotate(turn, expand=True)


class BudgetTests(unittest.TestCase):
    def total(self, *readings):
        """The final total of a page as [(amount, sure)], or None."""
        total = budget.read_table(list(readings)).total
        return total and [(str(c.amount), c.sure) for c in total.cells]

    def test_amounts(self):
        cases = {
            "$1,753.20": "1753.20", "(1,753)": "-1753", "1,753.20-": "-1753.20", "-35000": "-35000",
            "$4.2": "4.2", ".00": "0.00", "12,50,000": "1250000", "4661,25": "4661.25", "$O": "0",
            "2.187": "2187",
        }
        for text, amount in cases.items():
            with self.subTest(text):
                self.assertEqual(budget.as_money(text), Decimal(amount))
        for text in ("$2\u20ac,177", "$150)", "0063642", "59821526", "Total", "12/31/88", "100'S", "-", ""):
            with self.subTest(text):
                self.assertIsNone(budget.as_money(text))

    def test_amounts_keep_the_indian_style(self):
        found = budget.read_budget("Hiring 3,00,000\nMarketing 12,50,000\nTotal 15,50,000")
        self.assertEqual(found["total"], [{"column": "", "amount": "15,50,000", "sure": True}])
        self.assertTrue(found["adds_up"])
        self.assertEqual(budget.show(Decimal("-1234567.50"), indian=True), "-12,34,567.50")
        self.assertEqual(budget.show(Decimal("1234567")), "1,234,567")

    def test_adding_up_settles_a_misread_digit(self):
        good = table_words(("Rent", "1,250"), ("Travel", "840"), ("Total", "2,090"))
        bad_item = table_words(("Rent", "1,260"), ("Travel", "840"), ("Total", "2,090"))
        bad_total = table_words(("Rent", "1,250"), ("Travel", "840"), ("Total", "2,690"))
        for readings in ((good, bad_item, bad_item), (good, bad_total, bad_total)):
            self.assertEqual(self.total(*readings), [("2090", True)])

    def test_an_amount_the_readings_disagree_on_is_not_sure(self):
        a = table_words(("Rent", "1,250"), ("Travel", "8?0"), ("Total", "2,090"))
        b = table_words(("Rent", "1,250"), ("Travel", "8?0"), ("Total", "2,690"))
        self.assertEqual(self.total(a, a, b), [("2090", False)])
        self.assertEqual(self.total(a, a, a), [("2090", True)])

    def test_a_total_one_digit_off_is_not_sure(self):
        page = table_words(("Rent", "1,250"), ("Travel", "840"), ("Total", "2,690"))
        self.assertEqual(self.total(page, page, page), [("2690", False)])

    def test_a_crooked_scan(self):
        lines = [(f"Cost number {name}", "1,000", "2,000") for name in "ABCDEF"] + [("Total", "6,000", "12,000")]
        page = [w._replace(y=w.y + 0.02 * w.x) for w in table_words(*lines)]
        self.assertEqual(self.total(page, page, page), [("6000", True), ("12000", True)])

    def test_total_without_a_label(self):
        page = table_words(("Rent", "1,250"), ("Travel", "840"), ("", "2,090"))
        self.assertEqual(self.total(page, page, page), [("2090", True)])
        page = table_words(("Rent", "1,250"), ("Travel", "840"), ("", "5,000"))
        self.assertIsNone(self.total(page, page, page))

    def test_parts_with_their_own_totals(self):
        parts = [("Rent", "1,250"), ("Power", "310"), ("Total", "1,560"),
                 ("Hotels", "700"), ("Trains", "95"), ("Total", "795")]
        page = table_words(*parts)
        self.assertIsNone(self.total(page, page, page))  # no total for the whole page
        for name in ("Total", "Grand total"):
            page = table_words(*parts, (name, "2,355"))
            self.assertEqual(self.total(page, page, page), [("2355", True)])

    def test_totals_with_other_names(self):
        for name in ("Amount due", "AMT DUE", "Investment"):
            with self.subTest(name):
                page = table_words(("Rent", "1,250"), ("Travel", "840"), ("Power", "95"), (name, "2,185"))
                self.assertEqual(self.total(page, page, page), [("2185", True)])

    def test_subtotals_and_a_loose_item(self):
        page = table_words(("Radio", "1,250"), ("Print", "840"), ("Total ads", "2,090"), ("Tennis", "700"),
                           ("Golf", "95"), ("Total events", "795"), ("Rent", "60"), ("Total spending", "2,945"))
        self.assertEqual(self.total(page, page, page), [("2945", True)])

    def test_a_lost_last_digit_never_adds_up(self):
        page = table_words(("Rent", "1,250.25"), ("Travel", "840.13"), ("Power", "95.10"), ("Total", "2,185.4"))
        self.assertEqual(self.total(page, page, page), [("2185.4", False)])

    def test_a_grand_total_that_goes_on_on_the_next_page(self):
        page = table_words(("Ads JAN", "1,250"), ("FEB", "840"), ("TOTAL", "2,090"), ("GRAND TOTAL JAN", "1,250"),
                           ("FEB", "840"))
        self.assertIsNone(self.total(page, page, page))

    def test_percentages_are_left_out_of_the_total(self):
        page = table_words(("Rent", "1,250", "1,100", "13.6"), ("Travel", "840", "900", "-6.7"),
                           ("Total", "2,090", "2,000", "4.5"))
        self.assertEqual(self.total(page, page, page), [("2090", True), ("2000", True)])

    def test_sentences_with_the_word_total_are_not_totals(self):
        page = table_words(("Rent", "1,250"), ("Travel", "840"), ("Total", "2,090"),
                           ("Note that the equipment total will never be more than", "", "900"))
        self.assertEqual(self.total(page, page, page), [("2090", True)])

    def test_sample_budgets(self):
        expected = {
            "budget_it_department.pdf": ("July 1, 2024 - June 30, 2025", "4,250,000", False),
            "budget_marketing.pdf": ("April - June 2024", "850,000", True),
            "budget_project_proposal.pdf": (None, "210,649", True),
        }
        for name, (period, total, adds_up) in expected.items():
            with self.subTest(name):
                path = SAMPLES / "budget" / name
                text, _ = parser.parse_document(str(path))
                found = EntityExtractor().extract_all(text, "budget", path.read_bytes(), name)["budget_entities"]
                self.assertEqual(found.get("period"), period)
                self.assertEqual(found["total"], [{"column": "", "amount": total, "sure": True}])
                # The parts of the IT budget are 252,000 less than its total
                self.assertEqual(found["adds_up"], adds_up)
                self.assertIn(total, found["tables"][0]["rows"][-1])

    def test_table_from_a_word_file(self):
        found = budget.read_budget(
            "Plan for 2025-26\n(in lakhs)\nItem\tBudget\tActual\nSalaries\t1,250.50\t1,200.00\n"
            "Rent\t300.00\t310.00\nTotal\t1,550.50\t1,510.00"
        )
        self.assertEqual((found["period"], found["amounts_in"]), ("2025-26", "lakhs"))
        self.assertEqual([t["column"] for t in found["total"]], ["Budget", "Actual"])
        self.assertEqual(found["tables"][0]["columns"], ["Item", "Budget", "Actual"])
        self.assertEqual(found["tables"][0]["rows"][1], ["Rent", "300.00", "310.00"])

    def test_period(self):
        cases = {
            "DATE 10/28/88\nPERIOD 01/01/88 TO 12/31/88": "01/01/88 TO 12/31/88",
            "1993 BUDGET REVISION 2\n04/09/93": "1993",
            "PROPOSED BUDGET FOR 1978-1979": "1978-1979",
            "FY 2024-2025 plan": "FY 2024-2025",
            "Period Ended November 30, 1992\nPrinted 12/17/92": "Period Ended November 30, 1992",
            "Harley Promotion Costs\n1993": "1993",
            "Printed May 5, 1993": None,
            "PERIOD 01/01/88 TO 12/31/80": None,  # misread
            "Rent 1,993": None,
        }
        for text, period in cases.items():
            with self.subTest(text):
                self.assertEqual(budget.find_period([text]), period)

    def test_unit(self):
        cases = {"($000 OMITTED)": "thousands", "(In Millions)": "millions", "$MM": "millions",
                 "amounts in \u20b9 crores": "crores", "Total $1,000": None, "Sold 5,000 units": None}
        for text, unit in cases.items():
            with self.subTest(text):
                self.assertEqual(budget.find_unit([text]), unit)

    def test_plain_sentences_give_no_table(self):
        self.assertEqual(budget.read_budget("Dear Asha, bring 2 copies at 5 on May 3, 2024."), {})
        self.assertEqual(budget.read_budget(""), {})

    def test_a_broken_file_keeps_the_text_details(self):
        found = EntityExtractor().extract_all("Rent 100\nPower 50\nTotal 150", "budget", b"broken", "a.png")
        self.assertEqual(found["budget_entities"]["total"][0]["amount"], "150")


@unittest.skipUnless(HAS_TESSERACT, "Tesseract is not installed")
class ScannedBudgetTests(unittest.TestCase):
    def check(self, found):
        self.assertEqual((found["period"], found["amounts_in"], found["adds_up"]), ("1994", "thousands", True))
        self.assertEqual(found["total"], [
            {"column": "Budget", "amount": "4,405", "sure": True},
            {"column": "Actual", "amount": "4,631", "sure": True},
        ])
        self.assertEqual(found["tables"], [{"columns": ["Item", "Budget", "Actual"], "rows": [
            ["Hotels and meals", "1,250", "1,375"], ["Train tickets", "840", "796"],
            ["Conference fees", "2,315", "2,460"], ["Total", "4,405", "4,631"],
        ]}])

    def test_upright_and_sideways_scans(self):
        for turn in (0, 90):
            with self.subTest(turn=turn):
                self.check(budget.read_budget("", to_bytes(scanned_budget(turn), "PNG"), "a.png"))

    def test_other_computers_use_tesseract(self):
        with mock.patch.object(mac_reader, "available", return_value=False), \
             mock.patch.object(mac_reader, "read") as read:
            for turn in (0, 90):
                with self.subTest(turn=turn):
                    self.check(budget.read_budget("", to_bytes(scanned_budget(turn), "PNG"), "a.png"))
        read.assert_not_called()

    def test_tesseract_takes_over_if_the_mac_reader_fails(self):
        with mock.patch.object(mac_reader, "available", return_value=True), \
             mock.patch.object(mac_reader, "read", side_effect=RuntimeError("busy")):
            self.check(budget.read_budget("", to_bytes(scanned_budget(), "PNG"), "a.png"))

    def test_api_and_website_show_the_budget(self):
        pdf = to_bytes(scanned_budget(), "PDF")
        reply = ApiTypeCheckTests.client(self, SURE).post(
            "/api/extract", files={"file": ("a.pdf", pdf)}, data={"doc_type": "budget"}
        )
        self.check(reply.json()["entities"]["budget_entities"])

        page = WebsiteTypeCheckTests.open_site(self, fake_classifier(Resume=0.01, budget=0.97, invoice=0.02))
        page.session_state["document_file"] = (pdf, "a.pdf")
        for label in ("Classify Document", "Extract Entities"):
            next(b for b in page.button if label in b.label).click()
            page.run()
            self.assertFalse(page.exception)
        self.check(page.session_state["entities"]["budget_entities"])
        facts, items = (table.value for table in list(page.dataframe)[-2:])
        self.assertIn(["Total, Budget", "4,405"], facts.values.tolist())
        self.assertIn(["Train tickets", "840", "796"], items.values.tolist())
        self.assertIn("See the budget table above", [c.value for c in page.caption])

    def test_terminal_prints_the_budget(self):
        import main

        path = SAMPLES / "budget" / "budget_marketing.pdf"
        text, _ = parser.parse_document(str(path))
        with mock.patch.dict(main.state, {
            "document_text": text, "document_path": str(path),
            "classification_result": {"class": "budget"},
        }), mock.patch("sys.stdout", new_callable=io.StringIO) as out:
            main.do_extract()
        self.assertIn("The amounts add up to this total", out.getvalue())
        self.assertIn("Webinar Series", out.getvalue())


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
