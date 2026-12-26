# DocuMind AI: analysis and roadmap

Written 26 December 2026, after reading all the project code, the docs, the college paper and report, and running tests on the saved model.

> Doing the quiz? Try [QUIZ.md](QUIZ.md) first. This file gives away several answers.

## 1. What the product is

DocuMind AI reads a document, works out what type it is, pulls out key details, and answers questions about it. Everything runs on your own computer, so private documents are not sent to a cloud service.

## 2. How it works

| Step | File | What happens |
|---|---|---|
| 1. Read | `pipeline/parser.py` | Gets text out of PDF, DOCX, EML and images. Images go through Tesseract OCR. |
| 2. Classify | `pipeline/classifier.py` | Two fine-tuned RoBERTa models read the first 512 tokens. Their scores are averaged to pick one of 15 types with a confidence score. |
| 3. Extract | `pipeline/extractor.py` | Regex patterns find dates, amounts, emails and phones, plus extra fields for invoice, email, resume, letter and memo. |
| 4. Ask | `pipeline/rag.py` | Splits text into 500-character chunks, turns them into vectors, finds the 3 closest to the question, and asks a local LLM to answer from them. |

Three ways to use it: the Streamlit website (`app/app.py`), the terminal menu (`main.py`) and the REST API (`api/api.py`). All three call the same `pipeline/` code.

`train/train_classifier.py` made both models by fine-tuning `roberta-base` on OCR text: up to 200 images per type for the first, up to 500 for the second.

## 3. Tech stack

| Job | Tool |
|---|---|
| Classification | PyTorch, Hugging Face Transformers, `roberta-base` |
| OCR | Tesseract through pytesseract |
| File reading | pypdf, python-docx, Python `email` |
| Extraction | Python `re` (no machine learning) |
| Embeddings | `all-MiniLM-L6-v2` (384 numbers per chunk) |
| Vector search | FAISS `IndexFlatL2` |
| Answering | Qwen2 1.5B through Ollama |
| Interfaces | Streamlit, FastAPI, colorama and tabulate |
| Data | 40,952 images from RVL-CDIP and Tobacco3482 |

## 4. Measured results

### Classification

| Test | Accuracy |
|---|---|
| **Locked test set: 1,445 unseen images, both models together** | **77.9%** (95% range: 76% to 80%) |
| Same test set, first model alone | 72.4% (95% range: 70% to 75%) |
| First quick check of the first model: 600 images outside the training pool | 70.7% (95% range: 67% to 74%) |
| First model, the 150 images used by the evaluation notebook | 82.7% |
| First model, the 45 sample PDFs in `tests/test_samples` | 75.6% (34 of 45) |
| Both models together, same 45 PDFs | 77.8% (35 of 45) |
| First model, same 45 PDFs with the title line removed | 62.2% (28 of 45) |

How the 600-image check was done: I rebuilt the training script's pool (seed 42, 200 per type), excluded it, and sampled 40 other images per type. If the original training run used a different sample, a few of these images may have been seen in training. That would make the true figure slightly lower, not higher.

**About earlier accuracy figures**

Earlier documents for this project quote figures from 76% up to 95.6%. Some of them came from small tests of 30 to 45 documents, run at different times, so they can't be compared with each other or with the result above.

The project now uses one figure: **77.9%** on the locked test set. Those 1,445 images are never used for training, and anyone with the dataset can repeat the test with one command.

**What the second model added (27 December 2026)**

| Model | Practice set (1,420) | Final test (1,445) | Asks the user | Right when it does not ask |
|---|---|---|---|---|
| First, up to 200 images per type | 73.3% | 72.4% | 49% | 93.6% |
| Second, up to 500 images per type | 75.5% | not run | 26% (practice set) | 89.4% (practice set) |
| **Both, scores averaged** | **77.4%** | **77.9%** | **43%** | **94.6%** |

- The second model alone was better on average but caught fewer reports (13 of 20, down from 18). Reports have only 200 training images against 500 for the others. Averaging brought that back to 16 of 20.
- On the final test, 12 types improved and `questionnaire` stayed at 81%. Two dropped slightly: `Resume` from 98 to 97 of 100, and `Report` from 34 to 31 of 45. The biggest gains were `Note` (50% to 64%), `Letter` (65% to 76%), `budget`, `News` and `invoice` (10 points each).
- The cost is about 0.1 seconds more per document on an Apple M4, and 0.4 GB more memory. Set `second_classifier_path` to `""` in `config.yaml` to use one model.

**Accuracy by type on the 600 unseen images (first model):**

| Strong | Middle | Weak |
|---|---|---|
| Resume 93%, Email 88%, specification 85%, Report 82% | Memo 78%, questionnaire 75%, Scientific 72%, advertisement 72%, News 68%, invoice 68% | Form 62%, Note 57%, budget 57%, Letter 53%, presentation 50% |

- Pages with little text are the main problem: 49% correct below 200 characters, 76% above.
- Confidence is useful. When the model is at least 90% sure (51% of documents), it is right 94.7% of the time.

### Question answering

Small test: all 45 sample PDFs joined into one long document, 16 questions with known answers and 4 with no answer.

| Measure | Result |
|---|---|
| Right chunk in the top 3 | 14 of 16 |
| Correct answer, Qwen2 1.5B (current) | 12 of 16 |
| Correct answer, Qwen2.5 3B | 13 of 16 |
| Correctly said "cannot find" | 4 of 4 for both |
| Right chunk ranked first, current search | 11 of 16 |
| Right chunk ranked first, with a reranker added | 14 of 16 |

The bigger LLM helped less than better search did.

## 5. Bugs found

Line numbers are from before the fixes.

### Serious (all 5 fixed on 26 December 2026, tests in `tests/test_pipeline.py`)

1. **Image upload fails.** `parser.py:44` looks for `models.tesseract_path`, but `config.yaml` calls it `tesseract.path`. It falls back to `/usr/local/bin/tesseract`, which does not exist on this Mac. Every image upload ends in an error.
2. **Scanned PDFs return nothing.** There is no OCR fallback (`parser.py:58`). The website shows no error either.
3. **Users can see each other's documents.** The website shares one search index between all visitors (`app.py:234`), and the API does the same (`api.py:72`). With two users at once, 25 of 30 requests got the wrong document or failed.
4. **Invoice number is wrong on all 3 sample invoices.** It returns `OICE`, because `INV` matches the start of the word `INVOICE` (`extractor.py:53`).
5. **Invoice total can return the subtotal.** This was wrong on 2 of the 3 sample invoices: 3,977.00 instead of 4,490.10, and 13,200.00 instead of 14,421.00 (`extractor.py:147`).

### Medium (all fixed on 26 December 2026, except 14)

6. Dates and invoice numbers are reported as phone numbers, such as `2024-01-15` (`extractor.py:47`).
7. No support for `₹`, `Rs.`, or dates like `15 January 2024`.
8. Resume name comes out as `RESUME` on all 3 samples, and `scikit-learn` splits into two skills.
9. A letter's date can change between runs on the same file, because `list(set(...))` has no fixed order (`extractor.py:102`).
10. Tables in DOCX files are skipped. HTML-only emails come out empty or full of tags.
11. For `.eml` files, From, To and Subject are read but never reach the extractor.
12. `/api/extract` never passes the document type, so API users never get invoice or resume fields. *Fixed: callers can now send `doc_type`.*
13. Uploading a changed file with the same name shows the old result (`app.py:331`).
14. Long documents are judged on their first 512 tokens only. *Still open: it changes how the model is used, so it must be measured. It is step 3 of Phase 2.*
15. The API has no login, no file size limit, and accepts requests from any website.

### Small

16. The model runs twice for every classification. *Fixed.*
17. The chunker adds a small duplicate chunk at the end of most documents.
18. Training cleans OCR text but the app does not. On the 600 images this made little difference (70.7% raw, 68.7% cleaned).
19. "100% offline" is not fully true: the website loads Google Fonts, and the embedding library contacts Hugging Face at startup. No document content is sent. *Partly fixed: Streamlit's usage statistics are now off, and the website only opens on your own computer.*
20. `fpdf2` is missing from `requirements.txt`, and there are no automated tests for the parser, extractor or RAG.
21. **`main.py` is not in git**, and about 30 other changes are uncommitted.

## 6. Decisions (quiz Part A, 26 December 2026)

| Question | Decision |
|---|---|
| Purpose | Open source first. Startup stays open for later. |
| Users | General purpose, not one profession |
| Document types | Keep all 15. Detailed extraction starts with invoices and budgets. |
| Privacy | Fully offline |
| Computer | Two modes: light (8 GB) and better (16 GB) |
| Languages | English, Hindi and Telugu first, more later |
| When unsure | Ask the user to check |
| Version 1.0 target | At least 90% classification accuracy on unseen English documents |
| Usage | One file, and whole folders |
| Time and hardware | About 3 hours a day, on one MacBook |

What these decisions mean:

- **90% needs page layout.** Text-only RoBERTa reaches about 90% only with the full 320,000-image training set. The plan is LiLT, which adds layout to RoBERTa, is MIT licensed, and reports 95.68% on RVL-CDIP with full training data. Expect less with our 40,952 images.
- **LayoutLMv3 is out.** Its non-commercial licence would restrict both open-source users and a later startup.
- **Training fits the MacBook.** Fine-tuning RoBERTa on its GPU ran at 5.3 documents per second at 512 tokens. That is about 2 hours for 7,500 documents over 5 epochs. LiLT has not been timed and will be slower. Reading 30,000 images with OCR takes about 1 to 2 hours, once.
- **`Report` is a weak spot.** It has only 265 images, against about 2,400 or more for every other type.
- **Hindi and Telugu have no training data yet.** Reading and question answering can come first. Classification needs labelled documents, and I found no ready-made set. The Tesseract packs for both languages are also not installed yet.
- **All 15 types and all users need a plug-in design.** One file per document type, so contributors can add a type without touching the rest.

## 7. Roadmap

### Phase 0: Fix what is broken
Done. Every fix has an automated test in `tests/test_pipeline.py`. Bug 14 moves to Phase 2.
**Done when:** images and scanned PDFs work, and all 15 invoice, email, letter, memo and resume samples extract correctly.

### Phase 1: Measure honestly
- **Done:** a locked test set. `evaluation/splits.csv` holds 1,445 test images, 1,420 validation images, and 432 to skip because they are copies or placeholders. Everything else is for training, and the training script respects this.
- **Done:** `python -m evaluation.evaluate` scores a model and records it in `evaluation/results.csv`.
- Label about 100 documents for extraction and about 100 question-answer pairs.

**Done when:** any change can be judged by a number.

### Phase 2: Improve classification
In this order, measuring after each step:

1. **Use more data.** Done on 27 December 2026: a second model trained on up to 500 images per type, averaged with the first. The final test went from 72.4% to 77.9%. There are about 2,500 images per type, so more is possible.
2. **Train on the Mac's GPU** instead of CPU, and run OCR once and save it. Done: about 3 hours for 6,957 images.
3. **Read more than the first 512 tokens** of long documents.
4. **Add layout with LiLT** (`SCUT-DLVCLab/lilt-roberta-en-base`), using the word positions Tesseract already produces.
5. **Send low-confidence documents to a person** instead of guessing. Done on 26 December 2026: below 90% confidence, the app asks the user to check the type.

**Done when:** at least 90% on the locked English test set.

One caution: some labels are wrong, so no model can reach 100%. Published research estimates about 8% wrong labels in the RVL-CDIP test set. In 60 of our test images checked by eye, at least 3 were clearly wrong, such as a hotel invoice filed under `budget`. So 90% here is close to the best possible. If the labels are ever corrected, that makes a new test set, and every model must be scored again on it.

### Phase 3: Improve extraction
Why it is needed: the rules now work on clean documents, but on 100 old scanned invoices they found an invoice number in only 7 and a total in 7.

Start with invoices and budgets, one plug-in file per type.

- Keep regex for fixed formats such as emails and GST numbers.
- Use a local LLM that returns JSON for names, vendors, line items and totals.
- Check the results with rules, for example subtotal + tax = total.
- Show where on the page each value came from.

### Phase 4: Improve question answering
- Add a reranker (`bge-reranker-v2-m3` is already downloaded on this Mac).
- Combine keyword search with vector search, for things like invoice numbers.
- Chunk by headings and paragraphs, and show page numbers in answers.
- Process a whole folder and ask across all of it, with an index saved to disk.
- Offer the light and better modes, each with its own model sizes.

Technical warning: FAISS and PyTorch each bundle their own OpenMP library. The current app ran fine in repeated tests, but adding a reranker on CPU crashed Python. Setting `OMP_NUM_THREADS=1` or running it on the GPU avoids this.

### Phase 5: Hindi and Telugu
- Install the OCR packs and switch to a multilingual embedding model (`Qwen3-Embedding-0.6B` is already downloaded).
- Support `₹`, Indian dates and Indian number formats.
- Collect and label Hindi and Telugu documents, then train a multilingual classifier.

### Phase 6: Open-source release
Clean install steps, a contributor guide, "how to add a document type", automated tests on every change, Docker, and the trained model published separately with its real scores. Check the dataset terms before publishing any images.

### Later, if it becomes a startup
Accounts, per-user storage, an audit log, and one paying group of users to focus on.

## 8. Sources

- Text-only and layout results on RVL-CDIP: [StructuralLM](https://arxiv.org/pdf/2105.11210), [LayoutLM](https://arxiv.org/pdf/1912.13318), [VLCDoC](https://arxiv.org/pdf/2205.12029)
- Label errors in RVL-CDIP: [Larson et al., 2023](https://arxiv.org/html/2306.12550v1)
- LiLT: [paper](https://arxiv.org/pdf/2202.13669), [model and MIT licence](https://huggingface.co/SCUT-DLVCLab/lilt-roberta-en-base)
- LayoutLMv3 licence: [Hugging Face](https://huggingface.co/microsoft/layoutlmv3-base/commits/main/README.md)
