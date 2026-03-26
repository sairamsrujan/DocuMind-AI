# DocuMind AI: Offline Document Intelligence System
## Complete Project Documentation

---

## 1. Project Overview

### 1.1 Project Title
**"DocuMind AI: An Offline Document Intelligence System with RoBERTa Classification, Entity Extraction, and RAG-Powered Q&A"**

### 1.2 Problem Statement
Organizations handle massive volumes of documents daily—invoices, emails, memos, reports, and more. Manual document processing is:
- **Time-consuming**: Requires human review for classification and data extraction
- **Error-prone**: Manual handling leads to misclassification and data entry errors
- **Privacy-risky**: Cloud-based solutions expose sensitive data to external servers
- **Dependency-heavy**: Reliance on internet connectivity limits operational flexibility

### 1.3 Proposed Solution
An **end-to-end, fully offline document intelligence system** that:
1. **Automatically classifies** documents into 21 predefined categories
2. **Extracts key entities** (dates, amounts, emails, phone numbers, etc.)
3. **Enables natural language Q&A** about document content using RAG technology

Built for **standard enterprise hardware** (Intel i5 CPU, 8GB RAM) without GPU or cloud dependencies.

---

## 2. System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    STREAMLIT WEB INTERFACE                      │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐  │
│  │   Upload    │  │  Classify   │  │   Entity Extraction     │  │
│  │   PDF/EML   │  │   Display   │  │      Display            │  │
│  └─────────────┘  └─────────────┘  └─────────────────────────┘  │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    Q&A Chat Interface                       ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      PROCESSING PIPELINE                         │
│                                                                  │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────────────┐  │
│  │   Parser    │───▶│  Classifier │───▶│  Entity Extractor   │  │
│  │  (PDF/EML)  │    │  (RoBERTa)  │    │  (Rule-Based)       │  │
│  └─────────────┘    └─────────────┘    └─────────────────────┘  │
│         │                                                        │
│         ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────┐│
│  │                    RAG PIPELINE                              ││
│  │  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌─────────────┐  ││
│  │  │ Chunking │─▶│Embedding │─▶│  FAISS   │─▶│   Ollama    │  ││
│  │  │  (500)   │  │(MiniLM)  │  │  Index   │  │ (Qwen2:1.5b)│  ││
│  │  └──────────┘  └──────────┘  └──────────┘  └─────────────┘  ││
│  └─────────────────────────────────────────────────────────────┘│
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                       DATA LAYER                                 │
│  ┌─────────────────────────┐  ┌─────────────────────────────┐   │
│  │   Trained Model Files   │  │   RVL-CDIP + Tobacco3482    │   │
│  │   (models/classifier/)  │  │   Dataset (21 categories)   │   │
│  └─────────────────────────┘  └─────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

---

## 3. Technologies & Algorithms

### 3.1 Document Classification

| Component | Technology | Purpose |
|-----------|------------|---------|
| **Base Model** | RoBERTa (roberta-base) | Pre-trained transformer with optimized architecture |
| **Fine-tuning** | Hugging Face Transformers | Sequence classification head for 21 categories |
| **Framework** | PyTorch 2.2.0 | Deep learning inference engine |
| **OCR Engine** | Tesseract OCR | Extract text from scanned TIFF images during training |

**Why RoBERTa?**
- Superior to DistilBERT for document classification accuracy
- Optimized pre-training methodology with larger batches and more data
- Dynamic masking for robust text understanding
- Excellent transfer learning capabilities

### 3.2 Entity Extraction

| Entity Type | Pattern/Method | Example Output |
|-------------|----------------|----------------|
| **Dates** | Multiple regex patterns | `2024-01-15`, `January 15, 2024` |
| **Monetary Amounts** | Currency symbol detection | `$1,500.00`, `USD 2,000` |
| **Email Addresses** | RFC-compliant regex | `user@example.com` |
| **Phone Numbers** | International format support | `+1-555-123-4567` |
| **Invoice Numbers** | Alphanumeric pattern matching | `INV-2024-001` |
| **Names** | Context-based extraction | Sender, Recipient, Candidate |

**Document-Specific Extractors:**
- Invoice entities (totals, due dates, line items)
- Email entities (from, to, subject, body)
- Resume entities (candidate name, skills, experience)
- Letter entities (sender, recipient, date)
- Memo entities (to, from, subject, date)

### 3.3 RAG (Retrieval-Augmented Generation)

| Stage | Technology | Configuration |
|-------|------------|---------------|
| **Text Chunking** | Custom algorithm | 500 chars, 50 overlap |
| **Embeddings** | sentence-transformers/all-MiniLM-L6-v2 | 384 dimensions |
| **Vector Store** | FAISS (CPU-only) | Flat L2 index for exact search |
| **LLM** | Qwen2:1.5b via Ollama | 4-bit GGUF quantization |
| **Retrieval** | Top-K similarity search | K=3 chunks |

**RAG Workflow:**
```
Question → Embed → Search FAISS → Retrieve Top-3 Chunks → LLM → Answer
```

### 3.4 Document Parsing

| Format | Library | Features |
|--------|---------|----------|
| **PDF** | pypdf | Text extraction, metadata, page count |
| **EML** | Python email library | Headers, body, attachments |
| **Images (Training)** | pytesseract + PIL | OCR for TIFF/PNG/JPG |

---

## 4. Dataset Information

### 4.1 Training Datasets

| Dataset | Categories | Format | Source |
|---------|------------|--------|--------|
| **RVL-CDIP** | 16 categories | TIFF images | Industry standard document images |
| **Tobacco3482** | 10 categories | TIFF images | Tobacco industry litigation docs |

### 4.2 Combined 21 Categories

| # | Category | Source | Description |
|---|----------|--------|-------------|
| 1 | invoice | RVL-CDIP | Financial billing documents |
| 2 | advertisement | RVL-CDIP | Marketing/promotional materials |
| 3 | budget | RVL-CDIP | Financial planning documents |
| 4 | file_folder | RVL-CDIP | Folder covers/labels |
| 5 | handwritten | RVL-CDIP | Handwritten notes/documents |
| 6 | news_article | RVL-CDIP | News clippings/articles |
| 7 | presentation | RVL-CDIP | Slides/presentation materials |
| 8 | questionnaire | RVL-CDIP | Survey/questionnaire forms |
| 9 | scientific_publication | RVL-CDIP | Academic papers/journals |
| 10 | scientific_report | RVL-CDIP | Technical/research reports |
| 11 | specification | RVL-CDIP | Technical specifications |
| 12 | Resume | Tobacco3482 | CVs/resumes |
| 13 | Email | Tobacco3482 | Email correspondence |
| 14 | Form | Tobacco3482 | Fillable forms |
| 15 | Letter | Tobacco3482 | Business/personal letters |
| 16 | Memo | Tobacco3482 | Internal memos |
| 17 | News | Tobacco3482 | News items |
| 18 | Note | Tobacco3482 | Short notes |
| 19 | Report | Tobacco3482 | General reports |
| 20 | Scientific | Tobacco3482 | Scientific documents |
| 21 | ADVE | Tobacco3482 | Advertisements |

### 4.3 Training Configuration

```yaml
dataset:
  samples_per_category: 75    # 21 × 75 = 1,575 total samples
  train_split: 0.8            # 80% training, 20% validation

model:
  max_length: 256             # Token sequence length
  batch_size: 4               # CPU-optimized batch size
  epochs: 3                   # Training epochs
  learning_rate: 2.0e-5       # AdamW optimizer LR
```

---

## 5. Project Structure

```
📁 Offline AI Document Intelligence System using RVL-CDIP Dataset/
│
├── 📁 app/
│   └── 📄 app.py                    # Streamlit web application (371 lines)
│
├── 📁 pipeline/
│   ├── 📄 __init__.py               # Module exports
│   ├── 📄 parser.py                 # Document parsing (PDF, EML, images)
│   ├── 📄 classifier.py             # RoBERTa-based classification
│   ├── 📄 extractor.py              # Rule-based entity extraction
│   └── 📄 rag.py                    # RAG pipeline (embeddings, FAISS, LLM)
│
├── 📁 train/
│   ├── 📄 __init__.py
│   └── 📄 train_classifier.py       # Model training script
│
├── 📁 models/
│   └── 📁 classifier/               # Saved trained model files
│       ├── 📄 config.json
│       ├── 📄 model.safetensors
│       ├── 📄 tokenizer.json
│       └── 📄 label_map.yaml
│
├── 📁 DATASETS/                     # Training data (21 category folders)
│   ├── 📁 invoice/
│   ├── 📁 advertisement/
│   ├── 📁 Resume/
│   ├── 📁 Email/
│   └── ... (17 more categories)
│
├── 📁 test_samples/                 # Sample files for testing
│
├── 📄 config.yaml                   # System configuration
├── 📄 requirements.txt              # Python dependencies
├── 📄 README.md                     # Quick start guide
├── 📄 ABSTRACT.md                   # Academic abstract
└── 📄 PROJECT_DETAILS.md            # This file
```

---

## 6. Module Descriptions

### 6.1 Parser Module (`pipeline/parser.py`)

**Functions:**
| Function | Input | Output | Purpose |
|----------|-------|--------|---------|
| `parse_pdf()` | File path | (text, metadata) | Extract text from PDF files |
| `parse_pdf_bytes()` | Bytes, filename | (text, metadata) | Parse uploaded PDF |
| `parse_eml()` | File path | (text, metadata) | Parse email files |
| `parse_eml_bytes()` | Bytes, filename | (text, metadata) | Parse uploaded email |
| `parse_image()` | File path | (text, metadata) | OCR for image files |
| `parse_document()` | File path | (text, metadata) | Auto-detect and parse |
| `parse_uploaded_file()` | Bytes, filename | (text, metadata) | Streamlit upload handler |

### 6.2 Classifier Module (`pipeline/classifier.py`)

**Class: `DocumentClassifier`**

| Method | Purpose |
|--------|---------|
| `__init__()` | Load model from saved path |
| `_load_model()` | Initialize tokenizer and model |
| `predict(text)` | Return (class, confidence) tuple |
| `predict_with_scores(text)` | Return scores for all 21 classes |
| `get_categories()` | List available categories |

### 6.3 Extractor Module (`pipeline/extractor.py`)

**Class: `EntityExtractor`**

| Method | Target Document | Extracted Entities |
|--------|-----------------|-------------------|
| `extract_all()` | All | Dates, amounts, emails, phones |
| `_extract_invoice_entities()` | Invoice | Invoice #, total, due date |
| `_extract_email_entities()` | Email | From, To, Subject, Date |
| `_extract_resume_entities()` | Resume | Name, contact, skills |
| `_extract_letter_entities()` | Letter | Sender, recipient, date |
| `_extract_memo_entities()` | Memo | To, from, subject, date |

### 6.4 RAG Module (`pipeline/rag.py`)

**Class: `RAGPipeline`**

| Method | Purpose |
|--------|---------|
| `index_document(text)` | Chunk and embed document |
| `retrieve(query, top_k)` | Find similar chunks |
| `generate_answer(query, chunks)` | LLM answer generation |
| `query(question)` | Full RAG pipeline |
| `clear()` | Reset indexed document |

### 6.5 Training Script (`train/train_classifier.py`)

**Process:**
1. Load TIFF images from dataset folders
2. OCR each image using Tesseract
3. Create train/validation split
4. Fine-tune RoBERTa with sequence classification head
5. Evaluate on validation set
6. Save model, tokenizer, and label map

---

## 7. Installation & Setup

### 7.1 System Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| **OS** | Windows 10 | Windows 11 |
| **CPU** | Intel i5 (6th Gen) | Intel i5 (8th Gen+) |
| **RAM** | 8 GB | 16 GB |
| **Storage** | 10 GB free | 20 GB free |
| **Python** | 3.9 | 3.10+ |

### 7.2 Installation Steps

```bash
# Step 1: Create virtual environment
python -m venv venv

# Step 2: Activate virtual environment (Windows)
.\venv\Scripts\activate

# Step 3: Install Python dependencies
pip install -r requirements.txt

# Step 4: Install Tesseract OCR
# Download from: https://github.com/UB-Mannheim/tesseract/wiki
# Install to: C:\Program Files\Tesseract-OCR\

# Step 5: Install Ollama
# Download from: https://ollama.ai/download
# Pull required model:
ollama pull qwen2:1.5b
```

### 7.3 Dependencies

```
# Core ML/NLP
torch==2.2.0
transformers==4.44.0
sentence-transformers==3.0.0
huggingface-hub>=0.23.2
accelerate>=0.21.0
tf-keras>=2.20.0

# Vector Store
faiss-cpu>=1.7.4

# Document Parsing
pypdf>=3.17.0
Pillow==10.4.0
pytesseract>=0.3.10

# Web UI
streamlit>=1.35.0

# Utilities
pyyaml>=6.0.1
scikit-learn>=1.3.2
requests>=2.31.0
numpy==1.26.4
pandas>=2.0.3
tqdm>=4.66.1
```

---

## 8. Usage Guide

### 8.1 Training the Model (One-Time)

```bash
# Activate virtual environment
.\venv\Scripts\activate

# Run training script
python train/train_classifier.py
```

**Expected Duration:** 2-3 hours for 1,575 images
**Output:** Model saved to `models/classifier/`

### 8.2 Running the Application

```bash
# Terminal 1: Start Ollama server
ollama serve

# Terminal 2: Run Streamlit app
.\venv\Scripts\activate
streamlit run app/app.py
```

**Access:** http://localhost:8501

### 8.3 Application Features

| Tab | Function | Output |
|-----|----------|--------|
| **Upload** | Drag & drop PDF/EML files | File preview |
| **Classification** | Analyze document type | Category + confidence score |
| **Entities** | Extract structured data | Table of entities |
| **Q&A** | Ask questions about document | AI-generated answers |

---

## 9. Performance Metrics

### 9.1 Classification Performance

| Metric | Value |
|--------|-------|
| **Accuracy** | ~85-90% (validation set) |
| **Inference Time** | 0.5-1.0 sec/document |
| **Memory Usage** | ~2-3 GB (model loaded) |

### 9.2 RAG Performance

| Metric | Value |
|--------|-------|
| **Chunking Speed** | <100ms |
| **Embedding Speed** | ~200ms/document |
| **Retrieval Speed** | <50ms |
| **Answer Generation** | 2-5 seconds |

---

## 10. Future Enhancements

1. **Multi-language Support**: Add OCR and classification for non-English documents
2. **Batch Processing**: Queue-based processing for multiple documents
3. **Fine-grained Categories**: Expand to 100+ document subtypes
4. **Active Learning**: Improve model with user feedback
5. **Export Functionality**: Generate structured reports (JSON, CSV, PDF)
6. **API Endpoints**: REST API for integration with other systems
7. **Docker Deployment**: Containerized deployment for easy setup
8. **Confidence Thresholds**: Configurable confidence levels for automation

---

## 11. Troubleshooting

| Issue | Solution |
|-------|----------|
| **"Tesseract not found"** | Verify path in `config.yaml` |
| **"Could not connect to Ollama"** | Run `ollama serve` first |
| **"Classifier not loaded"** | Run training script first |
| **Low memory** | Reduce batch size in config |
| **Slow OCR** | Reduce samples_per_category |

---

## 12. References

1. **RVL-CDIP Dataset**: A. W. Harley, A. Ufkes, K. G. Derpanis, "Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval," ICDAR, 2015.
2. **RoBERTa**: Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach," 2019.
3. **FAISS**: Johnson et al., "Billion-scale similarity search with GPUs," IEEE TBBDATA, 2019.
4. **Sentence-Transformers**: Reimers & Gurevych, "Sentence-BERT," EMNLP, 2019.

---

## 13. Authors & Acknowledgments

**Project Type:** Mini Project / Academic Assignment

**Technologies Used:**
- Hugging Face Transformers
- PyTorch
- Streamlit
- Ollama
- FAISS
- Tesseract OCR

---

*Last Updated: January 2026*
