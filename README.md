# DocuMind AI: Offline Document Intelligence System

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Ollama](https://img.shields.io/badge/Ollama-Local%20LLM-000000?logo=ollama)](https://ollama.ai)

An end-to-end, **fully offline** document intelligence system powered by RoBERTa classification, rule-based entity extraction, and RAG-powered Q&A — all running on your local machine with zero cloud dependencies.

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| **Document Classification** | Fine-tuned RoBERTa model classifies documents into **15 categories** (invoice, resume, memo, etc.) |
| **Entity Extraction** | Automated extraction of dates, monetary amounts, emails, phones, and document-specific entities |
| **RAG-Powered Q&A** | Ask natural language questions about uploaded documents using FAISS vector search + Ollama LLM |
| **REST API** | FastAPI backend for programmatic access to all pipeline features |
| **100% Offline** | Runs entirely on local hardware — no cloud dependencies, full data privacy |

---

## 🏗️ Architecture

```
  ┌──────────────────────┐     ┌────────────────────────┐
  │   Terminal CLI       │     │   Streamlit Web UI     │
  │   python main.py     │     │   streamlit run app.py │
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
   │  (RoBERTa)  │ │  Extractor│  │  FAISS + LLM  │
   └─────────────┘ └───────────┘  └───────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|------------|
| Classification | RoBERTa (`roberta-base`) fine-tuned |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Store | FAISS (CPU) |
| LLM | Qwen2:1.5b via Ollama |
| Web UI | Streamlit |
| REST API | FastAPI |
| OCR | Tesseract |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+
- [Tesseract OCR](https://github.com/tesseract-ocr/tesseract)
- [Ollama](https://ollama.ai/download)

### Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/DocuMind-AI.git
cd DocuMind-AI

# Install Tesseract (macOS)
brew install tesseract

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Pull the LLM model for Q&A
ollama pull qwen2:1.5b
```

### Train the Classifier (One-Time)

> **Note**: Add your dataset images to the `DATASETS/` folder first (15 category subfolders).

```bash
python train/train_classifier.py
```

Expected duration: ~2–3 hours on CPU for 1,575 images.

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
├── app/app.py                # Streamlit web application (4 tabs)
├── api/api.py                # FastAPI REST backend
├── pipeline/
│   ├── parser.py             # PDF, EML, DOCX, image parsing + OCR
│   ├── classifier.py         # RoBERTa document classification
│   ├── extractor.py          # Rule-based entity extraction
│   └── rag.py                # RAG pipeline (FAISS + Ollama)
├── train/train_classifier.py # Model training script
├── models/classifier/        # Saved model files (after training)
├── models/classifier_2/      # Optional second model, see Configuration
├── DATASETS/                 # Training data (user-provided)
├── test_samples/             # Test PDFs organized by category
├── config.yaml               # Configuration
└── requirements.txt          # Python dependencies
```

---

## ⚙️ Configuration

Edit `config.yaml` to customize:

- Tesseract OCR path
- Model parameters (max token length, batch size)
- `second_classifier_path`: a second trained model. Both read each document and their scores are averaged, which is more accurate but uses about 0.4 GB more memory. The app also works with one model.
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

| Metric | Value |
|--------|-------|
| Classification Accuracy | 77.9% ± 2.1% (15 categories, 1,445 unseen images, two models together) |
| Entity Extraction | Sub-second |
| Q&A Response Time | 2–10 seconds |
| Hardware | Intel i5 CPU, 8GB RAM (no GPU needed) |

---

### Check the accuracy yourself

Some images are locked away in `evaluation/splits.csv`, and training never uses them.

```bash
# While you work: compare ideas as often as you like
python -m evaluation.evaluate --name "what you changed"

# The final exam: only for a finished model
python -m evaluation.evaluate --split test --name "what you changed"
```

Every score is added to `evaluation/results.csv`. The first run reads the images with OCR and takes several minutes. This needs the images in `DATASETS/`.

---

## 🔮 Future Enhancements

- [ ] AI-powered document summarization
- [ ] Batch processing for bulk document analysis
- [ ] GPU-accelerated training for higher accuracy
- [ ] Multi-language document support
- [ ] Docker containerization

---

## 📄 License

This project is licensed under the [MIT License](LICENSE).
