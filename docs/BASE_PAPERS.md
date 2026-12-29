# Base Papers for DocuMind AI

## What Are Base Papers?

A **base paper** (also called a **reference paper**) is a published research paper from a recognized journal or conference that provides the **theoretical and technical foundation** for your project. When your professor/ma'am asks for base papers, they want to know:

1. **Which existing research inspired your project?** — Your project should be grounded in proven, peer-reviewed techniques, not invented from scratch.
2. **What algorithms/models did you use and who created them?** — For example, you use RoBERTa for classification — they want the original RoBERTa paper.
3. **Why did you choose these techniques?** — Citing base papers shows you studied the literature and made informed choices.

### How to Explain Base Papers to Your Ma'am

> *"Ma'am, these are the published research papers that form the theoretical foundation of our project. Each paper introduced a key technique we use — RoBERTa for document classification, FAISS for vector search, Sentence-BERT for embeddings, RAG for question answering, and the RVL-CDIP dataset for training. We studied these papers, understood the algorithms, and applied them in our implementation."*

---

## Base Papers for DocuMind AI Project

Your project uses **6 core technologies**, each backed by a published research paper:

---

### Base Paper 1: RoBERTa (Document Classification Model)

| Field | Details |
|-------|---------|
| **Title** | *RoBERTa: A Robustly Optimized BERT Pretraining Approach* |
| **Authors** | Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, Veselin Stoyanov |
| **Published** | 2019, Facebook AI Research |
| **Link** | https://arxiv.org/abs/1907.11692 |

**Why this paper?**
This is the **most important base paper** for your project. Your entire document classification pipeline is built on RoBERTa. The paper shows how modifying BERT's pretraining recipe (dynamic masking, larger batches, removing Next Sentence Prediction) leads to significantly better performance. You fine-tune this model on 15 document categories.

**How it's used in your project:**
- `pipeline/classifier.py` — Loads the fine-tuned RoBERTa model
- `train/train_classifier.py` — Fine-tunes `roberta-base` with a sequence classification head
- Achieves 77.9% accuracy on 1,445 unseen images, with two fine-tuned models averaged

---

### Base Paper 2: RVL-CDIP Dataset (Training Data)

| Field | Details |
|-------|---------|
| **Title** | *Evaluation of Deep Convolutional Nets for Document Image Classification and Retrieval* |
| **Authors** | Adam W. Harley, Alex Ufkes, Konstantinos G. Derpanis |
| **Published** | 2015, International Conference on Document Analysis and Recognition (ICDAR) |
| **Link** | https://arxiv.org/abs/1502.07058 |

**Why this paper?**
This paper introduced the **RVL-CDIP dataset** — the primary dataset you use for training your classifier. It contains 400,000 grayscale document images across 15 categories. The paper also establishes benchmarks for document image classification using deep CNNs.

**How it's used in your project:**
- `DATASETS/` folder — Contains 15 categories from RVL-CDIP (invoice, advertisement, budget, etc.)
- `train/train_classifier.py` — OCRs these TIFF images and uses the text for fine-tuning

---

### Base Paper 3: RAG — Retrieval-Augmented Generation (Q&A Pipeline)

| Field | Details |
|-------|---------|
| **Title** | *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* |
| **Authors** | Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, Douwe Kiela |
| **Published** | 2020, NeurIPS (Neural Information Processing Systems) |
| **Link** | https://arxiv.org/abs/2005.11401 |

**Why this paper?**
This paper introduced the **RAG framework** — the exact architecture your Q&A feature is based on. Instead of relying solely on an LLM's internal knowledge, RAG retrieves relevant document chunks first, then feeds them as context to the LLM. This ensures accurate, document-grounded answers.

**How it's used in your project:**
- `pipeline/rag.py` — Implements the full RAG pipeline
- Chunks document → Embeds → Stores in FAISS → Retrieves top-3 → Passes to Ollama LLM
- This is why your Q&A gives answers specific to the uploaded document

---

### Base Paper 4: FAISS (Vector Similarity Search)

| Field | Details |
|-------|---------|
| **Title** | *Billion-Scale Similarity Search with GPUs* |
| **Authors** | Jeff Johnson, Matthijs Douze, Hervé Jégou |
| **Published** | 2019, IEEE Transactions on Big Data |
| **Link** | https://arxiv.org/abs/1702.08734 |

**Why this paper?**
FAISS (Facebook AI Similarity Search) is the vector database that powers the retrieval step of your RAG pipeline. This paper describes how to perform efficient nearest-neighbor search in high-dimensional vector spaces. Your project uses FAISS's Flat L2 index for exact similarity matching.

**How it's used in your project:**
- `pipeline/rag.py` — Creates a FAISS index from document chunk embeddings
- When a user asks a question, FAISS finds the 3 most relevant text chunks in <50ms
- Uses `faiss-cpu` — the CPU-only version (no GPU needed)

---

### Base Paper 5: Sentence-BERT / Sentence-Transformers (Embeddings)

| Field | Details |
|-------|---------|
| **Title** | *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* |
| **Authors** | Nils Reimers, Iryna Gurevych |
| **Published** | 2019, EMNLP (Empirical Methods in Natural Language Processing) |
| **Link** | https://arxiv.org/abs/1908.10084 |

**Why this paper?**
This paper created the **Sentence-Transformers** framework that you use to generate text embeddings. Standard BERT produces token-level embeddings, but Sentence-BERT uses siamese networks to produce high-quality **sentence-level** embeddings that can be compared using cosine similarity. Your project uses the `all-MiniLM-L6-v2` model from this framework.

**How it's used in your project:**
- `pipeline/rag.py` — Uses `sentence-transformers/all-MiniLM-L6-v2` to embed text chunks
- Generates 384-dimensional vectors for each chunk
- These embeddings are stored in FAISS for similarity search

---

### Base Paper 6: BERT (Foundation for RoBERTa)

| Field | Details |
|-------|---------|
| **Title** | *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* |
| **Authors** | Jacob Devlin, Ming-Wei Chang, Kenton Lee, Kristina Toutanova |
| **Published** | 2019, NAACL (North American Chapter of the Association for Computational Linguistics) |
| **Link** | https://arxiv.org/abs/1810.04805 |

**Why this paper?**
BERT is the **foundational model** upon which RoBERTa is built. This paper introduced the concept of bidirectional pre-training using Masked Language Modeling (MLM) and Next Sentence Prediction (NSP). Understanding BERT is essential to understanding RoBERTa, which your project uses.

**How it's used in your project:**
- RoBERTa is a direct improvement over BERT
- The tokenization strategy (WordPiece), transformer architecture, and fine-tuning approach all originate from this paper

---

## Summary Table

| # | Paper | Year | Venue | Used For |
|---|-------|------|-------|----------|
| 1 | RoBERTa | 2019 | Facebook AI | Document classification model |
| 2 | RVL-CDIP | 2015 | ICDAR | Training dataset (15 categories) |
| 3 | RAG | 2020 | NeurIPS | Question-answering architecture |
| 4 | FAISS | 2019 | IEEE TBD | Vector similarity search |
| 5 | Sentence-BERT | 2019 | EMNLP | Text embeddings for retrieval |
| 6 | BERT | 2019 | NAACL | Foundation model for RoBERTa |

---

## How to Present to Your Ma'am

When submitting, explain it like this:

> **"Our project DocuMind AI is built upon 6 key research papers:**
>
> 1. We use **RoBERTa** (Liu et al., 2019) — an optimized BERT variant — as our document classification model, fine-tuned on 15 categories.
> 2. We train on the **RVL-CDIP dataset** (Harley et al., 2015), a standard benchmark for document image classification.
> 3. Our Q&A feature uses the **RAG framework** (Lewis et al., 2020) that retrieves relevant document sections before generating answers.
> 4. We use **FAISS** (Johnson et al., 2019) for fast vector similarity search during retrieval.
> 5. Text embeddings are generated using **Sentence-BERT** (Reimers & Gurevych, 2019) for semantic search.
> 6. The entire classification architecture is built on top of **BERT** (Devlin et al., 2019), the foundational transformer model."

---

## Download Links for the Papers

All papers are freely available on arXiv:

1. **RoBERTa**: [https://arxiv.org/pdf/1907.11692](https://arxiv.org/pdf/1907.11692)
2. **RVL-CDIP**: [https://arxiv.org/pdf/1502.07058](https://arxiv.org/pdf/1502.07058)
3. **RAG**: [https://arxiv.org/pdf/2005.11401](https://arxiv.org/pdf/2005.11401)
4. **FAISS**: [https://arxiv.org/pdf/1702.08734](https://arxiv.org/pdf/1702.08734)
5. **Sentence-BERT**: [https://arxiv.org/pdf/1908.10084](https://arxiv.org/pdf/1908.10084)
6. **BERT**: [https://arxiv.org/pdf/1810.04805](https://arxiv.org/pdf/1810.04805)

> **Tip:** Download all 6 PDFs from the links above and submit them along with this document.
