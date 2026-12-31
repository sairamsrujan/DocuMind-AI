# DocuMind AI — Project Overview & Steps to Run

## 📖 What is DocuMind AI?

**DocuMind AI** is an **offline document intelligence system** that processes PDFs and emails on your local machine — no cloud services required.

### Key Features

| Feature | Description |
|---------|-------------|
| **Document Classification** | RoBERTa-based model classifies documents into 15 categories (invoice, resume, memo, etc.) |
| **Entity Extraction** | Automatically extracts dates, monetary amounts, emails, phone numbers, and document-specific entities |
| **RAG-Powered Q&A** | Ask questions about uploaded documents using FAISS vector search + Ollama LLM |
| **REST API** | FastAPI backend for programmatic access |

### Technology Stack

| Component | Technology |
|-----------|-----------|
| Classification Model | RoBERTa (fine-tuned via HuggingFace Transformers) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 |
| Vector Store | FAISS (Facebook AI Similarity Search) |
| LLM | Ollama (qwen2:1.5b or qwen2.5:7b — runs locally) |
| OCR | Tesseract OCR |
| Web UI | Streamlit |
| Language | Python 3.10+ |

---

## 📂 Project Structure

```
DocuMind-AI/
├── app/
│   └── app.py                 # Streamlit web application (4 tabs)
├── api/
│   └── api.py                 # FastAPI REST backend
├── pipeline/
│   ├── __init__.py            # Module exports
│   ├── parser.py              # PDF / EML / DOCX / Image parsing
│   ├── classifier.py          # RoBERTa document classifier
│   ├── extractor.py           # Rule-based entity extraction
│   ├── invoice.py             # Invoice number and total from scanned pages
│   ├── dates.py               # Finds the date of an invoice among all dates
│   ├── items.py               # Items of an invoice, if they add up
│   ├── highlight.py           # Marks on a scan where the details were found
│   ├── look.py                # The model that looks at the page
│   ├── clues.py               # Slides, email files and title pages
│   ├── meaning.py             # Types for Hindi, Telugu and other languages
│   ├── vision.py              # Asks a model that can see for a missing total
│   ├── computer.py            # Light or better mode
│   ├── get_models.py          # Downloads the trained models
│   ├── budget.py              # Period, items and total of a budget
│   ├── page.py                # Words of a scanned page and where they are
│   ├── folder.py              # One line about every document in a folder
│   ├── library.py             # Questions about a whole folder
│   ├── india.py               # Amounts in words, GSTIN, PAN and IFSC
│   ├── languages.py           # Recognises and reads Hindi and Telugu scans
│   ├── mac_reader.py          # Text reader built into macOS
│   └── rag.py                 # RAG pipeline (FAISS + Ollama)
├── train/
│   ├── __init__.py
│   ├── train_classifier.py    # Trains a model on old scans
│   ├── train_modern.py        # Teaches it modern documents
│   ├── make_modern.py         # Writes modern practice documents
│   ├── train_look.py          # Trains the model that looks at the page
│   └── train_meaning.py       # Types for Hindi, Telugu and other languages
├── models/
│   └── classifier/            # Trained model (after training)
├── DATASETS/                  # Training datasets (user-provided)
├── test_samples/              # Sample documents for testing
├── config.yaml                # Project configuration
├── requirements.txt           # Python dependencies
├── README.md                  # Project readme
├── ABSTRACT.md                # Academic abstract
└── HOW_TO_RUN.md              # This file
```

---

## 🚀 Steps to Run

### Step 1: Prerequisites

Make sure you have these installed:

```bash
# Check Python version (need 3.10+)
python3 --version

# Install Homebrew (if not installed)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install Tesseract OCR (required for training)
brew install tesseract

# Optional: language files, for Telugu scans (and for Hindi on other computers)
brew install tesseract-lang
# On Ubuntu or Debian:  sudo apt install tesseract-ocr-hin tesseract-ocr-tel

# Install Ollama (required for Q&A feature)
# Download from: https://ollama.com/download
# Or via Homebrew:
brew install ollama
```

### Step 2: Install DocuMind

```bash
bash install.sh
```

It makes the virtual environment, gets the Python packages and the trained models, and says which answer model fits your computer. You can run it again at any time: what is there is kept.

### Step 3: Get a model for answers

DocuMind looks at the memory of your computer and chooses **light mode** (8 GB) or **better mode** (16 GB or more). `mode` in `config.yaml` changes that.

```bash
# Start the Ollama server (in a separate terminal)
ollama serve

# Light mode
ollama pull qwen2:1.5b

# Better mode
ollama pull qwen2.5:7b

# Better mode, optional: finds totals on bad scans of invoices, and takes a second look at unsure types
ollama pull qwen3-vl:4b-instruct
```

### Step 4: Run the Application

```bash
# Make sure venv is activated
cd ~/Desktop/Projects/DocuMind-AI
source venv/bin/activate

# Launch the app (or simply: bash start.sh)
streamlit run app/app.py

# Terminal mode
python main.py

# A whole folder: one line per document in documind_results.csv
python main.py --folder ~/Documents/bills

# Ask a question about all documents of a folder (needs Ollama for a written answer)
python main.py --folder ~/Documents/bills --ask "How much did we pay for paper?"

```

The app will open at **http://localhost:8501**.

---

## 🎯 How to Use the App

### Upload Tab
1. Click **"Browse files"** or drag & drop a **PDF**, **EML**, **DOCX**, or **image** file
2. The document text will be extracted and displayed

### Classification Tab
1. Upload a document first
2. Click **"Classify Document"**
3. View the predicted category and confidence scores
> ⚠️ **Note:** This requires a trained model. See "Training the Classifier" below.

### Entities Tab
1. Upload a document first
2. Click **"Extract Entities"**
3. View extracted dates, amounts, emails, phone numbers, and document-specific entities

### Q&A Tab
1. Upload a document first
2. The document is automatically indexed using FAISS
3. Type your question in the chat box
4. The RAG pipeline finds the best passages by meaning and by exact words, and generates an answer via Ollama
5. Open "Source Chunks" to see the passages and their pages
> ⚠️ **Note:** Requires Ollama to be running with one of the models from step 3.

---

## 🏋️ Training the Classifier (Optional)

### Prepare Datasets

Create subfolders in `DATASETS/` for each document category:

```
DATASETS/
├── Email/
├── Form/
├── Letter/
├── Memo/
├── News/
├── Note/
├── Report/
├── Resume/
├── Scientific/
├── advertisement/
├── budget/
├── invoice/
├── presentation/
├── questionnaire/
└── specification/      (15 categories)
```

Each folder should contain document images (TIFF, PNG, JPG) from:
- **RVL-CDIP** dataset
- **Tobacco3482** dataset

### Run Training

```bash
source venv/bin/activate
python train/train_classifier.py
```

Training takes **2–3 hours on CPU** (for ~1,575 images at 75 per category).

The trained model is saved to `models/classifier/`. An existing model is never overwritten.

To teach a trained model modern documents too:

```bash
python train/make_modern.py                      # writes practice documents, needs Ollama
python train/train_modern.py --start models/classifier --out models/modern
```

The models in use were then made with the corrected labels of the old scans (`evaluation/labels.py`), which training now always uses. This took about 4 hours on a Mac with an M4 chip:

```bash
python train/train_look.py --out models/look_clean
python train/train_modern.py --start models/modern --out models/modern_clean --rounds 3 --old-each 400 --repeat 2
```

The last model, SigLIP 2, looks at the page. Only one small layer is trained, which takes about 30 minutes. The first run downloads 1.5 GB:

```bash
python train/train_siglip.py --out models/siglip
```

The app uses the model that `classifier_path` in `config.yaml` names.

---

## ⚙️ Configuration

All settings are in `config.yaml`:

```yaml
# Tesseract OCR path
tesseract:
  path: "/opt/homebrew/bin/tesseract"

# Model settings
model:
  classifier_path: "models/modern_clean"
  max_length: 512
  batch_size: 8

# RAG settings
rag:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  chunk_size: 500
  chunk_overlap: 50
  top_k: 3
  llm_model: "auto"
  ollama_url: "http://localhost:11434"

# Dataset settings
dataset:
  path: "DATASETS"
  samples_per_category: 1000

# Training settings
training:
  epochs: 5
  learning_rate: 2.0e-5
```

---

## 🔧 Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError` | Make sure venv is activated: `source venv/bin/activate` |
| Tesseract not found | Install: `brew install tesseract` |
| Ollama not connected | Run `ollama serve` in a separate terminal |
| Classifier "Not trained" | Run `python -m pipeline.get_models` to get the trained models |
| Port 8501 in use | Kill existing: `lsof -ti:8501 | xargs kill` then relaunch |
| Slow first load | Embedding model downloads on first use (~90MB) — be patient |

---

## 🌐 REST API (FastAPI)

Start the FastAPI backend to access DocuMind AI programmatically:

```bash
source venv/bin/activate
uvicorn api.api:app --host 127.0.0.1 --port 8000
```

API documentation: http://localhost:8000/docs

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/health` | GET | Health check |
| `/api/classify` | POST | Classify uploaded file |
| `/api/classify-text` | POST | Classify raw text |
| `/api/extract` | POST | Extract entities from file |
| `/api/extract-text` | POST | Extract entities from text |
| `/api/ask` | POST | Q&A over text |

---

## 👥 Authors

- Developed as part of the DocuMind AI project
- Adapted for macOS compatibility

---

## 📄 License

This project is for educational and research purposes.
