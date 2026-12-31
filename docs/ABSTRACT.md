# DocuMind AI: An Offline Document Intelligence System

## Abstract

The increasing volume of organizational documents—invoices, emails, memos, reports, and more—demands efficient automated processing solutions. However, existing cloud-based approaches raise significant concerns regarding data privacy, internet dependency, and operational costs. This project presents **DocuMind AI**, an end-to-end, fully offline document intelligence system designed to operate on standard enterprise hardware without GPU or cloud requirements.

The system integrates three core capabilities:

1. **Automated Document Classification** using a fine-tuned RoBERTa (Robustly Optimized BERT Pretraining Approach) transformer model, trained on RVL-CDIP and Tobacco3482 with up to 1,000 samples for each of 15 document categories, and then on real modern pages (RVL-CDIP-N) and computer-written practice documents.

2. **Rule-Based Entity Extraction** employing regex patterns and context-aware heuristics to extract structured information including dates, monetary amounts, email addresses, phone numbers, and document-specific entities such as invoice numbers, email headers, and resume fields.

3. **Retrieval-Augmented Generation (RAG) Q&A** combining sentence-transformer embeddings (all-MiniLM-L6-v2), FAISS vector indexing, and a locally-hosted Qwen2:1.5b language model via Ollama to enable natural language question answering over document content.

The system achieves 96.6% classification accuracy on 501 unseen modern pages of 12 types and 93.7% on 1,342 unseen old scans of all 15 types with corrected labels, by combining a fine-tuned RoBERTa model, which reads the words, with two models that look at the page, SigLIP 2 and a small DINOv2 model, sub-second entity extraction, and 2-5 second question answering response times, all running on an Intel i5 CPU with 8GB RAM. The Streamlit-based web interface provides an intuitive user experience for document upload, classification visualization, entity display, and interactive Q&A.

## Keywords

Document Intelligence, RoBERTa, Document Classification, Entity Extraction, RAG, FAISS, Offline AI, Natural Language Processing, Transformer Models
