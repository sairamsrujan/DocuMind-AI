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
| LLM | Ollama (qwen2:1.5b — runs locally) |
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
│   └── rag.py                 # RAG pipeline (FAISS + Ollama)
├── train/
│   ├── __init__.py
│   └── train_classifier.py    # Model training script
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

# Install Ollama (required for Q&A feature)
# Download from: https://ollama.com/download
# Or via Homebrew:
brew install ollama
```

### Step 2: Setup Virtual Environment

```bash
cd ~/Desktop/Projects/DocuMind-AI

# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Step 3: Start Ollama & Pull Model

```bash
# Start the Ollama server (in a separate terminal)
ollama serve

# Pull the Q&A model
ollama pull qwen2:1.5b
```

### Step 4: Run the Application

```bash
# Make sure venv is activated
cd ~/Desktop/Projects/DocuMind-AI
source venv/bin/activate

# Launch the app
streamlit run app/app.py
```
# Terminal mode (what your ma'am wants)
python main.py

# Web UI mode (still available)
streamlit run app/app.py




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
4. The RAG pipeline retrieves relevant chunks and generates an answer via Ollama
> ⚠️ **Note:** Requires Ollama to be running with the `qwen2:1.5b` model pulled.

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

To add a second model, train again with `--out models/classifier_2`. The app then averages both.

---

## ⚙️ Configuration

All settings are in `config.yaml`:

```yaml
# Tesseract OCR path
tesseract:
  path: "/opt/homebrew/bin/tesseract"

# Model settings
model:
  classifier_path: "models/classifier"
  max_length: 256
  batch_size: 4

# RAG settings
rag:
  embedding_model: "sentence-transformers/all-MiniLM-L6-v2"
  chunk_size: 500
  chunk_overlap: 50
  top_k: 3
  llm_model: "qwen2:1.5b"
  ollama_url: "http://localhost:11434"

# Dataset settings
dataset:
  path: "DATASETS"
  samples_per_category: 200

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
| Classifier "Not trained" | Run `python train/train_classifier.py` after adding datasets |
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
