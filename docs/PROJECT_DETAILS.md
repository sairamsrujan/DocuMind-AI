# DocuMind AI: Offline Document Intelligence System
## Complete Project Documentation

---

## 1. Project Overview

### 1.1 Project Title
**"DocuMind AI: An Offline Document Intelligence System with RoBERTa Classification, Entity Extraction, and RAG-Powered Q&A"**

### 1.2 Problem Statement
Organizations handle massive volumes of documents daily—invoices, emails, memos, reports, forms, resumes, and technical specifications. Manual document processing is:
- **Time-consuming**: Requires human review for classification and data extraction
- **Error-prone**: Manual handling leads to misclassification and data entry errors
- **Privacy-risky**: Cloud-based solutions expose sensitive data to external servers
- **Dependency-heavy**: Reliance on internet connectivity limits operational flexibility

### 1.3 Proposed Solution
An **end-to-end, fully offline document intelligence system** that:
1. **Automatically classifies** documents into 15 predefined categories using a fine-tuned RoBERTa transformer model.
2. **Extracts key entities** (dates, monetary amounts, email addresses, phone numbers, invoice numbers, resume skills, etc.) via rule-based regex engines.
3. **Enables natural language Q&A** about document content using Retrieval-Augmented Generation (RAG) powered by FAISS and a local LLM via Ollama.

Built for standard enterprise hardware without GPU or cloud dependencies, supporting **macOS**, **Linux**, and **Windows**.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              USER INTERFACES                                    │
│  ┌───────────────────────────┐  ┌────────────────────────┐  ┌────────────────┐  │
│  │   Streamlit Web Interface │  │ Terminal CLI Interface │  │ REST API Engine│  │
│  │       (app/app.py)        │  │       (main.py)        │  │  (api/api.py)  │  │
│  └─────────────┬─────────────┘  └───────────┬────────────┘  └───────┬────────┘  │
└────────────────┼────────────────────────────┼───────────────────────┼───────────┘
                 │                            │                       │
                 └────────────────────────────┼───────────────────────┘
                                              ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                             PROCESSING PIPELINE                                 │
│                                                                                 │
│  ┌───────────────────────────┐    ┌───────────────────┐    ┌─────────────────┐  │
│  │     Document Parser       │───▶│Doc Classifier     │───▶│Entity Extractor │  │
│  │ (PDF / EML / Image / TXT) │    │  (RoBERTa - 15)   │    │  (Rule-Based)   │  │
│  └─────────────┬─────────────┘    └───────────────────┘    └─────────────────┘  │
│                │                                                                │
│                ▼                                                                │
│  ┌───────────────────────────────────────────────────────────────────────────┐  │
│  │                           RAG PIPELINE                                    │  │
│  │  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │  │
│  │  │   Chunking   │─▶│ Embeddings   │─▶│ FAISS Index  │─▶│ Local Ollama  │  │  │
│  │  │ (500 chars)  │  │ (all-MiniLM) │  │ + word search│  │ (Qwen2:1.5b)  │  │  │
│  │  └──────────────┘  └──────────────┘  └──────────────┘  └───────────────┘  │  │
│  └───────────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────┬───────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────────┐
│                              DATA & MODEL LAYER                                 │
│  ┌──────────────────────────────┐        ┌───────────────────────────────────┐  │
│  │     Trained Classifier       │        │         DATASETS Directory        │  │
│  │     (models/classifier/)     │        │     (RVL-CDIP + Tobacco3482)      │  │
│  │ - model.safetensors          │        │      (15 Category Subfolders)     │  │
│  │ - label_map.yaml             │        │                                   │  │
│  └──────────────────────────────┘        └───────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Technologies & Algorithms

### 3.1 Document Classification

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Base Model** | RoBERTa (`roberta-base`) | Pre-trained transformer with optimized self-attention architecture |
| **Fine-Tuning** | Hugging Face Transformers | Sequence classification head configured for 15 categories |
| **Framework** | PyTorch 2.2.0 | Deep learning execution and inference engine |
| **OCR Engine** | Tesseract OCR (`pytesseract`) | Text extraction from scanned document images during training & OCR parsing |

**Why RoBERTa?**
- Outperforms DistilBERT and BERT for document text classification.
- Robust pre-training with larger batch sizes and byte-pair encoding (BPE).
- Excellent transfer learning performance on domain-specific documents.

### 3.2 Entity Extraction

| Entity Category | Detection Engine | Extracted Fields / Examples |
|-----------------|------------------|-----------------------------|
| **General Entities** | Regex Pattern Matching | Dates (`2024-01-15`), Amounts (`$1,500.00`), Emails (`user@domain.com`), Phones (`+1-555-0199`) |
| **Invoices** | Document-Specific Extractor | Invoice Number (`INV-2024-001`), Total Amount checked by adding up, Due Date, Vendor |
| **Budgets** | Document-Specific Extractor | Period, Unit (such as thousands), Table of Items, Final Total checked by adding up |
| **Emails** | Email Header Parser | From, To, Subject, Date, Body |
| **Resumes** | Pattern & Keyword Extractor | Candidate Name, Email, Phone, Technical Skills, Experience Keywords |
| **Letters** | Structural Parser | Sender Name, Recipient Name, Date, Salutation |
| **Memos** | Contextual Extractor | To, From, Subject, Date |

### 3.3 RAG (Retrieval-Augmented Generation)

| Stage | Technology / Setting | Configuration Details |
|-------|----------------------|-----------------------|
| **Text Chunking** | Custom Overlapping Chunker | 500 characters chunk size, 50 characters overlap |
| **Embeddings** | `sentence-transformers/all-MiniLM-L6-v2` | Dense 384-dimensional vector embeddings |
| **Vector Store** | FAISS (`faiss-cpu`) | IndexFlatIP on normalised vectors (cosine similarity) |
| **Word Search** | BM25 | Finds names, codes and amounts by their exact words |
| **LLM Inference** | Ollama local server | `qwen2:1.5b` in light mode, `qwen2.5:7b` in better mode (4-bit quantized GGUF) |
| **Context Retrieval** | Top-K Similarity Search | Retrieves top 3 most relevant document chunks per prompt |

**RAG Workflow:**
```
User Prompt ──▶ Text Embedding ──▶ FAISS and Word Search ──▶ Top 3 Chunks Retrieved ──▶ Context Injection ──▶ Ollama LLM Response
```

### 3.4 Document Parsing

| File Type | Library / Tool | Functionality |
|-----------|----------------|---------------|
| **PDF** | `pypdf` | Native text extraction, page aggregation, metadata extraction |
| **EML (Email)** | Python `email` standard library | Header parsing (From, To, Subject), plain text & HTML body extraction |
| **Images (PNG/JPG/TIFF)** | `pytesseract` + `Pillow` | Optical Character Recognition (OCR) for scanned document text |
| **TXT / Plain Text** | Standard I/O | Direct Unicode text reading |

---

## 4. Dataset Information

### 4.1 Training Datasets
The training corpus is compiled from two benchmark document datasets:
1. **RVL-CDIP**: Industry-standard dataset of scanned document images across various business document classes.
2. **Tobacco3482**: Litigation document dataset containing real-world business communications, letters, and memos.

### 4.2 Document Categories (15 Predefined Classes)

| # | Category Name | Source | Description |
|---|---------------|--------|-------------|
| 1 | `advertisement` | RVL-CDIP | Promotional materials, print ads, and flyers |
| 2 | `budget` | RVL-CDIP | Financial statements, budget plans, and accounting sheets |
| 3 | `Email` | Tobacco3482 | Electronic mail correspondence and header threads |
| 4 | `Form` | Tobacco3482 | Structured fillable application and survey forms |
| 5 | `invoice` | RVL-CDIP | Financial billing, commercial receipts, and payment statements |
| 6 | `Letter` | Tobacco3482 | Formal business letters and personal correspondence |
| 7 | `Memo` | Tobacco3482 | Internal organizational memorandums |
| 8 | `News` | Tobacco3482 | Press releases and media clippings |
| 9 | `Note` | Tobacco3482 | Short informal notes and handwritten/typed memos |
| 10 | `presentation` | RVL-CDIP | Slide decks and presentation handouts |
| 11 | `questionnaire` | RVL-CDIP | Completed survey forms and questionnaires |
| 12 | `Report` | Tobacco3482 | Multi-page enterprise, audit, and status reports |
| 13 | `Resume` | Tobacco3482 | Resumes and Curriculum Vitae (CVs) |
| 14 | `Scientific` | Tobacco3482 | Research articles and technical papers |
| 15 | `specification` | RVL-CDIP | Product and engineering specifications |

### 4.3 Training & Configuration Parameters (`config.yaml`)

```yaml
# Model Configuration
model:
  classifier_path: "models/modern_clean"
  second_classifier_path: ""  # Optional, scores are averaged
  look_path: "models/look_clean"  # Optional, looks at old scans
  siglip_path: "models/siglip"    # Optional, looks at every kind of scan and photo
  max_length: 512             # Token sequence length
  batch_size: 8               # Documents per training step

# Training Configuration
training:
  epochs: 5                   # Number of training epochs
  learning_rate: 2.0e-5       # AdamW optimizer learning rate
  class_weighted_loss: true   # Weighted CrossEntropy loss for class balance

# Dataset Configuration
dataset:
  path: "DATASETS"
  samples_per_category: 500   # Configurable samples per class (up to 7,500 total)
  augmentation: true          # Text augmentation enabled
```

---

## 5. Project Directory Structure

```
📁 DocuMind-AI/
│
├── 📁 app/
│   └── 📄 app.py                    # Streamlit Web Interface (700 lines)
│
├── 📁 api/
│   ├── 📄 __init__.py
│   └── 📄 api.py                    # FastAPI REST Server endpoints
│
├── 📁 pipeline/
│   ├── 📄 __init__.py               # Package initialization & exports
│   ├── 📄 parser.py                 # Document Parsing engine (PDF, EML, Image, TXT)
│   ├── 📄 classifier.py             # RoBERTa-based Document Classifier
│   ├── 📄 extractor.py              # Rule-Based Entity Extractor
│   ├── 📄 invoice.py                # Invoice Number and Total from Scanned Pages
│   ├── 📄 dates.py                  # Finds the Date of an Invoice among All Dates
│   ├── 📄 items.py                  # Items of an Invoice, if They Add Up
│   ├── 📄 highlight.py              # Marks on a Scan Where the Details Were Found
│   ├── 📄 look.py                   # The Model that Looks at the Page
│   ├── 📄 budget.py                 # Period, Items and Total of a Budget
│   ├── 📄 page.py                   # Words of a Scanned Page and Where They Are
│   ├── 📄 folder.py                 # One Line about Every Document in a Folder
│   ├── 📄 library.py                # Questions about a Whole Folder
│   ├── 📄 india.py                  # Amounts in Words, GSTIN, PAN and IFSC
│   ├── 📄 languages.py              # Recognises and Reads Hindi and Telugu Scans
│   ├── 📄 mac_reader.py             # Text Reader Built into macOS
│   └── 📄 rag.py                    # RAG Pipeline (Chunker, Embeddings, FAISS, Ollama)
│
├── 📁 train/
│   ├── 📄 __init__.py
│   └── 📄 train_classifier.py       # Fine-tuning training script for RoBERTa
│
├── 📁 models/
│   └── 📁 classifier/               # Fine-tuned model directory
│       ├── 📄 config.json           # Model configuration
│       ├── 📄 model.safetensors     # PyTorch model weights (safetensors format)
│       ├── 📄 tokenizer.json        # Fast Byte-Pair Encoding tokenizer
│       ├── 📄 tokenizer_config.json # Tokenizer settings
│       └── 📄 label_map.yaml        # ID to Category mapping (15 classes)
│
├── 📁 notebooks/
│   ├── 📄 evaluation_metrics.ipynb  # Interactive Jupyter notebook for metrics
│   └── 📄 generate_eval_artifacts.py# Automated script generating confusion matrices & reports
│
├── 📁 DATASETS/                     # Dataset root containing 15 category folders
│   ├── 📁 Email/
│   ├── 📁 Form/
│   ├── 📁 Letter/
│   ├── 📁 Memo/
│   ├── 📁 News/
│   ├── 📁 Note/
│   ├── 📁 Report/
│   ├── 📁 Resume/
│   ├── 📁 Scientific/
│   ├── 📁 advertisement/
│   ├── 📁 budget/
│   ├── 📁 invoice/
│   ├── 📁 presentation/
│   ├── 📁 questionnaire/
│   └── 📁 specification/
│
├── 📄 main.py                       # Interactive Terminal CLI Application
├── 📄 config.yaml                   # Central system configuration file
├── 📄 requirements.txt              # Complete Python dependency list
├── 📄 README.md                     # Project quick-start overview
└── 📁 docs/                         # Detailed project documentation
    ├── 📄 PROJECT_DETAILS.md        # This comprehensive documentation file
    ├── 📄 PROJECT_DESCRIPTION.txt   # Detailed text specification summary
    ├── 📄 ABSTRACT.md               # Project abstract
    ├── 📄 HOW_TO_RUN.md             # Execution instructions
    └── 📄 BASE_PAPERS.md            # Literature references
```

---

## 6. Module Specifications

### 6.1 Parser Module (`pipeline/parser.py`)

| Function | Input | Output | Description |
|----------|-------|--------|-------------|
| `parse_pdf(file_path)` | File path (str) | `(text, metadata)` | Extracts plain text and page metadata from PDF documents. |
| `parse_pdf_bytes(bytes, filename)` | Raw bytes, filename | `(text, metadata)` | Processes uploaded PDF file streams in web/API interfaces. |
| `parse_eml(file_path)` | EML file path | `(text, metadata)` | Parses email files, extracting headers, body text, and attachments info. |
| `parse_eml_bytes(bytes, filename)` | EML bytes | `(text, metadata)` | Stream processor for email uploads. |
| `parse_image(file_path)` | Image file path | `(text, metadata)` | Performs Tesseract OCR text extraction on scanned document images. Sideways and upside-down pages are turned upright. |
| `parse_document(file_path)` | File path | `(text, metadata)` | Universal handler: Auto-detects file format extension and dispatches parser. |
| `parse_uploaded_file(bytes, filename)`| File stream | `(text, metadata)` | Universal stream handler for web/API file uploads. |

### 6.2 Classifier Module (`pipeline/classifier.py`)

**Class: `DocumentClassifier`**

| Method | Return Type | Description |
|--------|-------------|-------------|
| `__init__(model_path)` | `None` | Loads model weights, tokenizer, and `label_map.yaml` onto CPU/GPU device. |
| `predict(text)` | `Tuple[str, float]` | Returns top predicted category and confidence probability score (averaged when two models are used). |
| `predict_with_scores(text)` | `Dict[str, float]` | Returns probability distribution across all 15 document categories. |
| `get_categories()` | `List[str]` | Returns list of all supported category names. |

### 6.3 Extractor Module (`pipeline/extractor.py`)

**Class: `EntityExtractor`**

| Method | Target Scope | Extracted Attributes |
|--------|--------------|----------------------|
| `extract_all(text, doc_type, file_bytes, filename)` | Complete Document | Aggregates all general and document-specific extracted entities. With the file, scanned invoices and all budgets are read a second time. |
| `_extract_dates(text)` | General Text | Extracts standard dates (`YYYY-MM-DD`, `Month DD, YYYY`). |
| `_extract_amounts(text)` | General Text | Extracts monetary figures with currency codes/symbols (`$`, `USD`, `EUR`). |
| `_extract_emails(text)` | General Text | Extracts RFC-compliant email address strings. |
| `_extract_phones(text)` | General Text | Extracts local and international phone number formats. |
| `_extract_invoice_entities(text)` | Invoices | Invoice number, total amount, due date, vendor names. |
| `_extract_budget_entities(text, file_bytes, filename)` | Budgets | Period, unit, final total, and the table of items. |
| `_extract_email_entities(text)` | Emails | From, To, Subject, Date, body summary. |
| `_extract_resume_entities(text)` | Resumes | Candidate name, contact details, technical skills, education. |
| `_extract_letter_entities(text)` | Letters | Sender name, recipient, date, salutation. |
| `_extract_memo_entities(text)` | Memos | To, From, Date, Subject line. |

### 6.4 RAG Module (`pipeline/rag.py`)

**Class: `RAGPipeline`**

| Method | Parameters | Description |
|--------|------------|-------------|
| `index_document(text, page_starts)` | `text: str, page_starts: list` | Chunks text, computes embeddings using `all-MiniLM-L6-v2`, fills the FAISS index and counts words. Remembers the page of each chunk. |
| `retrieve(query, top_k)` | `query: str, top_k: int` | Finds the top-K chunks by meaning and by exact words. |
| `generate_answer(query, context)`| `query: str, context: List[str]` | Constructs prompt with context chunks and calls local Ollama LLM (`qwen2:1.5b`). |
| `query(question)` | `question: str` | End-to-end execution: Retrieve context and generate answer. |
| `clear()` | `None` | Resets and clears indexed FAISS vector store and document cache. |

### 6.5 Training Script (`train/train_classifier.py`)

**Pipeline Workflow:**
1. Traverses `DATASETS/` directory containing 15 category folders.
2. Performs OCR parsing on scanned document images via Tesseract.
3. Uses the fixed training, validation and test images listed in `evaluation/splits.csv`.
4. Tokenizes text inputs using RoBERTa Byte-Pair Encoding (`max_length: 512`).
5. Fine-tunes model with AdamW optimizer, linear learning rate warm-up, and class-weighted loss.
6. Saves the best model to `models/classifier/`, or to the folder given with `--out`.

---

## 7. Execution Interfaces & Endpoints

### 7.1 Interactive Terminal CLI (`main.py`)

Run the terminal-based interactive CLI:
```bash
python main.py
```
**Features:**
- Interactive menu for single files, whole folders, and live Q&A.
- `python main.py --folder PATH` reads a whole folder into a CSV file.
- `python main.py --folder PATH --ask "..."` answers a question from all documents of a folder.
- System status diagnostic screen checking loaded classifier, entity extractor, and Ollama connection status.
- Colored outputs with tabulated metadata and confidence scores.

### 7.2 Streamlit Web Application (`app/app.py`)

Run the Streamlit web dashboard:
```bash
streamlit run app/app.py
```
**Dashboard Sections:**
1. **Upload & Parse**: Drag-and-drop PDF/EML upload with instant preview.
2. **Document Classification**: Displays top predicted category, confidence badge, and full category score distribution.
3. **Entity Extraction**: Formatted table of dates, amounts, email addresses, phone numbers, and domain-specific metadata.
4. **Q&A Chat**: Conversational chat interface for asking questions over loaded documents powered by local Ollama RAG.

### 7.3 FastAPI REST Server (`api/api.py`)

Run the REST API server:
```bash
uvicorn api.api:app --host 127.0.0.1 --port 8000
```
**API Endpoints:**
- `GET /health` — Check system and module health status.
- `POST /classify` — Upload document and receive classification prediction.
- `POST /extract` — Extract structured entities from document.
- `POST /rag/index` — Index document text into vector database.
- `POST /rag/query` — Submit natural language questions to indexed document.
- `POST /process` — Single-call pipeline executing classification, extraction, and indexing simultaneously.

---

## 8. System Installation & Setup

### 8.1 Prerequisites
- **Python**: 3.9, 3.10, or 3.11
- **Tesseract OCR**:
  - **macOS**: `brew install tesseract` (Path: `/opt/homebrew/bin/tesseract`)
  - **Windows**: Download installer from GitHub UB-Mannheim (Path: `C:\Program Files\Tesseract-OCR\tesseract.exe`)
  - **Linux**: `sudo apt-get install tesseract-ocr`
- **Ollama**:
  - Install Ollama from [ollama.com](https://ollama.com)
  - Pull model: `ollama pull qwen2:1.5b`

### 8.2 Virtual Environment & Dependencies

```bash
# Step 1: Create virtual environment
python -m venv venv

# Step 2: Activate virtual environment
# macOS/Linux:
source venv/bin/activate
# Windows:
.\venv\Scripts\activate

# Step 3: Install dependencies
pip install -r requirements.txt
```

---

## 9. Performance Metrics & Benchmarks

### 9.1 Classification Performance
- **Accuracy**: 96.6% ± 2.0% on 501 unseen modern pages of 12 types, and 93.7% ± 1.4% on 1,342 unseen old scans of all 15 types with corrected labels, with one text model and two picture models. With the original labels, about a tenth of which are wrong, the old scans score 87.1% (72.4% with the first model).
- **Inference Time**: 0.4–0.8 seconds per document page on modern CPU.
- **RAM Footprint**: ~2.5 GB with loaded model weights.

### 9.2 RAG Performance
- **Text Chunking**: < 50ms per document.
- **Embedding Generation**: ~150ms for typical multi-page document.
- **FAISS Vector Search**: < 10ms top-K retrieval time.
- **Ollama Answer Generation**: 2–4 seconds on standard enterprise CPU.

---

## 10. Authors & Acknowledgments

- **Project Type**: Enterprise Offline Document Intelligence System
- **Core Stack**: PyTorch, Hugging Face Transformers, Streamlit, FAISS, Ollama, Tesseract OCR
- **Dataset Acknowledgments**: RVL-CDIP & Tobacco3482 Benchmark Datasets, with the corrected labels of Larson and Leach (2026, CC BY 4.0)

*Document Version: 2.0 (Updated August 2026)*
