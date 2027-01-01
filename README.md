# DocuMind AI: Offline Document Intelligence System

[![Tests](https://github.com/sairamsrujan/DocuMind-AI/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/sairamsrujan/DocuMind-AI/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama)](https://ollama.ai)

**DocuMind sorts your documents, finds the important details and answers questions about them. Nothing you open leaves your computer.** It only needs the internet to get its models: during the setup, and a small search model with your first question.

| On documents it had never seen | Result |
|---|---|
| Sorting modern documents | **96.6% right** (501 pages, 12 types). When unsure it asks you, which is 6% of the time. When it doesn't ask, it is right 99.6% of the time |
| Sorting old, poor scans | **93.7% right** (1,342 pages, 15 types, scored with corrected labels) |
| Answering questions | **45 of 50 right**, with the small model on short, clean documents |
| Totals of old invoice scans | 20 of 31 right on a Mac, 13 of 31 elsewhere. Please check these yourself |

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/found_on_the_page.jpg" alt="A slanted scan of an invoice. Boxes mark the invoice number, the date and the total"><br>It marks where it found the number, the date and the total</td>
    <td width="50%"><img src="docs/screenshots/invoice_details.png" alt="Tables with the invoice number, vendor, total, dates and four items"><br>The details and the items, checked by adding up</td>
  </tr>
  <tr>
    <td><img src="docs/screenshots/document_type.png" alt="The app names the document an invoice and is 99.7% sure"><br>The type of the document, and how sure it is</td>
    <td><img src="docs/screenshots/question.png" alt="The question when the invoice has to be paid, with the answer and the text it comes from"><br>An answer, with the text it comes from</td>
  </tr>
</table>

*The invoice is made up. It was turned into a slanted, noisy picture to look like a scan.*

**Who it is for:** anyone with many private documents to sort, such as a small office, an accountant or a clinic. It does the first pass, and a person checks the result.

**What it can't do well yet:** read amounts on poor scans reliably. Hindi and Telugu were only tried with made-up documents, and photos from a phone were not tested. More under [Performance](#-performance).

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Document Classification** | Sorts documents into **15 types** (invoice, resume, memo, etc.) from their words, and for scans also from how the page looks. When it is not sure, it asks |
| **Entity Extraction** | Automated extraction of dates, monetary amounts, emails, phones, and document-specific entities. Scanned invoices are read several times, and invoice totals are checked by adding up. The website marks on the page where the number, date and total were found. The items are listed if they add up. Budgets become a table with their period, items and total, checked by adding up. On a Mac, the text reader built into macOS helps too |
| **RAG-Powered Q&A** | Ask natural language questions about uploaded documents using search by meaning (FAISS) and by exact words + Ollama LLM. Answers say which page they come from |
| **Whole Folders** | `python main.py --folder PATH` reads every document in a folder into one CSV file |
| **Indian Documents** | Lakhs and crores, `1-Apr-24`, GSTIN, totals in words, and Hindi scans (on a Mac without extra files) |
| **Ask a Folder** | Answers questions from all documents of a folder, and names the file and page |
| **REST API** | FastAPI backend for programmatic access to all pipeline features |
| **Learns from you** | Correct a wrong type and it remembers similar documents. [Teach it types of your own](#teach-it-your-own-types), such as a rental agreement |
| **100% Offline** | Runs entirely on local hardware — no cloud dependencies, full data privacy |

---

## 🏗️ Architecture

```
  ┌──────────────────────┐     ┌────────────────────────┐
  │   Terminal CLI       │     │   Streamlit Web UI     │
  │   python main.py     │     │   bash start.sh        │
  └──────────┬───────────┘     └──────────┬─────────────┘
             │                            │
             └──────────┬─────────────────┘
                        │  (same backend)
             ┌──────────▼───────────┐
             │   Document Parser    │
             │   PDF · EML · DOCX   │
             │   Images (OCR)       │
             └──────────┬───────────┘
                        │
        ┌───────────────┼────────────────┐
        │               │                │
   ┌────▼────────┐ ┌────▼──────┐  ┌──────▼────────┐
   │  Classifier │ │  Entity   │  │  RAG Pipeline │
   │ words, look │ │  Extractor│  │  FAISS + LLM  │
   └─────────────┘ └───────────┘  └───────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Classification by words | RoBERTa (`roberta-base`) fine-tuned |
| Classification by look | SigLIP 2 (`google/siglip2-base-patch16-512`) with one trained layer, for scans and photos, and DINOv2 (`facebook/dinov2-small`) fine-tuned, for old scans |
| Search | By meaning with `all-MiniLM-L6-v2` and FAISS, and by exact words (BM25) |
| LLM | Qwen2:1.5b via Ollama, or Qwen2.5:7b on computers with 16 GB |
| Web UI | Streamlit |
| REST API | FastAPI |
| OCR | Tesseract, and the text reader of macOS on a Mac |

### Licences of the models

All of them allow open-source and business use:

| Model | Licence |
|---|---|
| `roberta-base` | MIT |
| `facebook/dinov2-small`, `google/siglip2-base-patch16-512`, `all-MiniLM-L6-v2`, `Qwen2 1.5B`, `Qwen2.5 7B` | Apache 2.0 |
| `Qwen3-Embedding-0.6B` (optional, for Hindi and Telugu), `Qwen3-VL 4B` (optional, for bad scans) | Apache 2.0 |

**DocuMind's own models** (`models.json`) can be downloaded for free. What was added here is under the MIT licence of this project, and the models they are built on keep the licences above. They learned from:

- RVL-CDIP and Tobacco3482: old scans from the [Industry Documents Library](https://www.industrydocuments.ucsf.edu/), which shares them for research and teaching as fair use. Neither collection has a clear licence of its own.
- the [corrected labels](https://huggingface.co/datasets/stefan-hf/rvlcdip-label-fixes) of RVL-CDIP by Larson and Leach (2026), CC BY 4.0
- 252 pages of [RVL-CDIP-N](https://huggingface.co/datasets/jordyvl/RVL-CDIP-N) by Larson and others (2022), CC BY 3.0
- practice documents written by Qwen2.5 7B

The pages themselves are not part of this project or of the models' files. If you want to use the models in a business, check first whether that is enough for you.

---

## 🚀 Quick Start

### The short way (Mac and Linux)

You need Python 3.10 or newer and [Tesseract](https://github.com/tesseract-ocr/tesseract) (`brew install tesseract`). Then:

```bash
git clone https://github.com/sairamsrujan/DocuMind-AI.git
cd DocuMind-AI
bash install.sh
bash start.sh
```

`install.sh` gets the Python packages and the trained models, and says which answer model fits your computer. `start.sh` opens the website at http://localhost:8501.

To ask questions about documents, also install [Ollama](https://ollama.com/download) and get one model:

| Your computer | Mode | Get it with |
|---|---|---|
| 8 GB of memory | light | `ollama pull qwen2:1.5b` (1 GB) |
| 16 GB or more | better | `ollama pull qwen2.5:7b` (4.7 GB) |
| 16 GB or more, with many bad scans | better | also `ollama pull qwen3-vl:4b-instruct` (3.3 GB) |

DocuMind chooses the mode by itself. You can change it in `config.yaml`.

### With Docker

```bash
docker build -t documind .
docker run -p 127.0.0.1:8501:8501 documind
```

This way has not been tested yet.

### Step by step

```bash
python3 -m venv venv
source venv/bin/activate          # on Windows: venv\Scripts\activate
pip install -r requirements.txt
python -m pipeline.get_models     # the trained models
```

### Train the Classifier Yourself (Optional)

> **Note**: Add your dataset images to the `DATASETS/` folder first (15 category subfolders).

```bash
python train/train_classifier.py
```

This took about 3 hours for 6,957 images on a Mac with an M4 chip.

### Run the Application

```bash
# Start Ollama (required for Q&A feature)
ollama serve
```

#### Option A — Terminal Mode (no browser needed)

```bash
source venv/bin/activate
python main.py
```

An interactive menu lets you parse, classify, extract entities, and ask questions — all inside the terminal.

#### Option B — Web UI Mode

```bash
source venv/bin/activate
streamlit run app/app.py
```

- **Streamlit UI**: http://localhost:8501

> **Both modes call the same `pipeline/` backend, so accuracy and results are identical.**

- **FastAPI docs**: http://localhost:8000/docs (optional — run `uvicorn api.api:app --port 8000`)

---

## 📂 Project Structure

```
DocuMind-AI/
├── main.py                   # ★ Terminal CLI entry point (python main.py)
├── app/app.py                # Streamlit web application (5 tabs)
├── api/api.py                # FastAPI REST backend
├── pipeline/
│   ├── parser.py             # PDF, EML, DOCX, image parsing + OCR (turns sideways pages)
│   ├── classifier.py         # Document types, from the words and the look of a page
│   ├── look.py               # The model that looks at old scans
│   ├── siglip.py             # SigLIP 2, the model that looks at every scan and photo
│   ├── learning.py           # Remembers your corrections and your own types
│   ├── clues.py              # What the file itself says: slides, email files, title pages
│   ├── meaning.py            # Types of documents in Hindi, Telugu and other languages
│   ├── vision.py             # Asks a model that can see for a total nobody else found
│   ├── computer.py           # Light or better mode
│   ├── get_models.py         # Downloads the trained models
│   ├── highlight.py          # Marks on a scan where the details were found
│   ├── extractor.py          # Rule-based entity extraction
│   ├── invoice.py            # Invoice number and total from scanned pages
│   ├── dates.py              # Finds the date of an invoice among all dates
│   ├── items.py              # Items of an invoice, if they add up
│   ├── budget.py             # Period, items and total of a budget
│   ├── page.py               # Words of a scanned page and where they are
│   ├── folder.py             # One line about every document in a folder
│   ├── library.py            # Questions about a whole folder
│   ├── india.py              # Amounts in words, GSTIN, PAN and IFSC
│   ├── languages.py          # Recognises and reads Hindi and Telugu scans
│   ├── mac_reader.py         # Text reader built into macOS (Tesseract is used elsewhere)
│   └── rag.py                # RAG pipeline (FAISS + Ollama)
├── train/train_classifier.py # Trains the models that read the words
├── train/train_look.py       # Trains the model that looks at the page
├── train/train_siglip.py     # Teaches our document types to SigLIP 2
├── train/make_modern.py      # Writes modern practice documents
├── train/train_modern.py     # Teaches modern documents to a trained model
├── train/train_meaning.py    # Trains the types for Hindi, Telugu and other languages
├── install.sh, start.sh      # Set up and open DocuMind
├── models/siglip/            # Optional stronger page model, see Configuration
├── models/look_clean/        # Optional page model, see Configuration
├── models/modern_clean/      # The text model that sorts documents
├── models/meaning/           # Sorts Hindi, Telugu and other languages
├── DATASETS/                 # Training data (user-provided)
├── evaluation/               # Locked test pages, and the programs that score
├── tests/                    # Automatic tests, and 45 made-up sample PDFs
├── docs/                     # How to run it, the full analysis, and the plan
├── config.yaml               # Configuration
└── requirements.txt          # Python dependencies
```

---

## ⚙️ Configuration

Edit `config.yaml` to customize:

- `mode`: `light`, `better`, or `auto`, which looks at how much memory your computer has
- Tesseract OCR path
- Model parameters (max token length, batch size)
- `second_classifier_path`: a second trained model, if you have one. In better mode, both read each document and their scores are averaged
- `look_path`: a small model that looks at the page itself, for old scans. It needs only about 0.1 GB
- `siglip_path`: SigLIP 2, a stronger model that looks at the page, for every kind of scan and photo. It needs about 0.5 GB of memory and 0.2 to 0.3 seconds a page
- `learning`: the folder where DocuMind remembers the types you correct and types of your own. Leave it empty to turn this off
- `llm_model`: the model that writes the answers. `auto` picks the best one that fits your computer
- `vision`: a model that can see. It looks for the total of a scanned invoice when nothing else found it. On the website, it can also take a second look at a scan when the app is unsure of its type
- `embedding_model`: the search model. Another one finds Hindi and Telugu pages much better, but is slower
- `review_threshold`: below this confidence, the user is asked to check the document type
- RAG settings (chunk size, top-K, LLM model)
- Training hyperparameters (epochs, learning rate)

---

## 🌐 REST API

Start the FastAPI backend for programmatic access:

```bash
uvicorn api.api:app --host 127.0.0.1 --port 8000
```

Only your own computer can reach it. To share it on a network, set a password first and use `--host 0.0.0.0`:

```bash
export DOCUMIND_API_KEY="choose-a-long-password"
```

Callers then send it in the `X-API-Key` header. The upload size limit is in `config.yaml`.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/classify` | POST | Classify uploaded file (`needs_review` is true when unsure) |
| `/api/classify-text` | POST | Classify raw text |
| `/api/extract` | POST | Extract entities from file (optional `doc_type`, e.g. `invoice`) |
| `/api/extract-text` | POST | Extract entities from text (optional `doc_type`) |
| `/api/ask` | POST | Q&A over text |

---

## 📊 Performance

The pages that test the sorting were locked away before training, and each finished version was scored on them once. So the numbers show how DocuMind does with pages it has never seen.

| Metric | Value |
|--------|-------|
| Sorting real modern pages | **96.6%** ± 2.0% (501 unseen pages of 12 types). It asks you to check 6% of them, and is right 99.6% of the time when it doesn't ask |
| Sorting old scans | **93.7%** ± 1.4% with corrected labels (1,342 unseen pages of all 15 types), or 87.1% ± 1.8% with the original labels, about a tenth of which are wrong (1,445 pages) |
| Sorting Hindi and Telugu scans | 27 of 30 and 23 of 30 short, made-up documents. Needs an optional model |
| Answering questions | 45 of 50 unseen questions about short, made-up PDFs, with the small model (Qwen2 1.5B) |
| Totals of scanned invoices | 20 of 31 on unseen old scans with the text reader of macOS, 13 of 31 with Tesseract. The app said that the amounts add up on 39 of 230 invoices, most of them used while building it, and 38 of those totals were right |
| Totals of scanned budgets | 8 of 14 on unseen old scans with the text reader of macOS, 7 of 14 with Tesseract |

How long it takes on a MacBook with an M4 chip and 16 GB of memory:

| Work | Usual time | Longest |
|------|-----------|---------|
| Read and sort a digital PDF of one page, and find its details (45 files) | 0.04 seconds | 0.1 seconds |
| The same for an old scan (20 pages) | 1.3 seconds | 2.5 seconds |
| The same for a scanned invoice, which is read several times (8 pages) | 3.3 seconds | 18 seconds |
| Answer a question in better mode, Qwen2.5 7B (6 questions) | 2 seconds | 7 seconds, for the first one |
| Answer a question in light mode, Qwen2 1.5B (6 questions) | 0.4 seconds | 2 seconds, for the first one |

It has not been timed on a computer with 8 GB yet.

Documents in languages other than English, Hindi and Telugu can't be read yet, and may get a wrong type.

---

### Teach it your own types

If a type is wrong, change it on the website and leave "Remember this for similar documents" ticked. You can also add a type of your own, such as "Rental agreement": open **Teach me your own types** below the classification, and add a few documents. It starts to recognise a new type from 3 examples on, and 10 to 20 are better.

What it learned stays in `my_corrections/` on your computer: the type, the file name, the date, and numbers that stand for the document, but not its text. **Forget** removes it again. This works for English documents so far.

### Check the accuracy yourself

Some pages are locked away in `evaluation/splits.csv` (old scans) and `evaluation/public_splits.csv` (real modern pages), and training never uses them.

```bash
# While you work: compare ideas as often as you like
python -m evaluation.evaluate --name "what you changed"

# The final exam: only for a finished model
python -m evaluation.evaluate --split test --name "what you changed"

# The same with real modern pages (--help says where to get them)
python -m evaluation.evaluate_modern --name "what you changed"
python -m evaluation.evaluate_modern --part exam --name "what you changed"
```

To see how well DocuMind sorts **your own documents**, put them in folders named after their type, such as `my_test/invoice/` and `my_test/Letter/`:

```bash
python -m evaluation.evaluate_own ~/Documents/my_test
```

Nothing leaves your computer. The rest of this section is about the old scans.

About one in ten labels of the old scans is wrong, so their score is given twice: with the old and with the right labels. The right ones are in `evaluation/label_fixes.csv`. They come from [rvlcdip-label-fixes](https://huggingface.co/datasets/stefan-hf/rvlcdip-label-fixes) by Larson and Leach (2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), cut down to the pages and types used here.

Every score is added to `evaluation/results.csv`. The first run reads the images with OCR and takes several minutes. This needs the images in `DATASETS/`.

---

## 🔮 Future Enhancements

- [ ] Real reports, slides and advertisements to test with
- [ ] Real documents in Hindi and Telugu to test with
- [ ] AI-powered document summarization

The full plan is in [docs/ANALYSIS_AND_ROADMAP.md](docs/ANALYSIS_AND_ROADMAP.md). Help is welcome: see [CONTRIBUTING.md](CONTRIBUTING.md).

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
