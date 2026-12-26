"""
DocuMind AI - Streamlit Web Application
Offline Document Intelligence System with Classification, Entity Extraction, and RAG Q&A.
"""

import os
import sys
import logging

import streamlit as st
import requests
import pandas as pd

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from pipeline.parser import parse_uploaded_file
from pipeline.classifier import DocumentClassifier
from pipeline.extractor import EntityExtractor
from pipeline.rag import RAGPipeline

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)
# ---------------------------------------------------------------------------
# Custom CSS - Premium Modern Design
# ---------------------------------------------------------------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=Outfit:wght@400;700&display=swap');

    :root {
        --primary-gradient: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        --glass-bg: rgba(255, 255, 255, 0.05);
        --glass-border: rgba(255, 255, 255, 0.1);
        --bg-dark: #0f172a;
        --text-light: #f8fafc;
    }

    /* Main Styles */
    .stApp {
        background: var(--bg-dark);
        color: var(--text-light);
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        font-family: 'Outfit', sans-serif;
        font-size: 3.5rem;
        font-weight: 700;
        background: var(--primary-gradient);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 2rem 0 0.5rem 0;
        letter-spacing: -0.02em;
        animation: fadeInDown 0.8s ease-out;
    }

    .sub-header {
        text-align: center;
        color: #94a3b8;
        font-size: 1.25rem;
        margin-bottom: 3rem;
        font-weight: 400;
        animation: fadeIn 1s ease-out;
    }

    /* Glassmorphism Cards & Metrics */
    [data-testid="stMetric"] {
        background: var(--glass-bg);
        border: 1px solid var(--glass-border);
        border-radius: 16px;
        padding: 1.5rem;
        backdrop-filter: blur(12px);
        transition: all 0.3s ease;
    }
    
    [data-testid="stMetric"]:hover {
        transform: translateY(-5px);
        border-color: rgba(168, 85, 247, 0.4);
        box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.3);
    }

    /* Classification Result Premium Card */
    .classification-result {
        background: var(--primary-gradient);
        color: white;
        padding: 2.5rem;
        border-radius: 24px;
        text-align: center;
        margin: 2rem 0;
        box-shadow: 0 20px 40px -10px rgba(99, 102, 241, 0.4);
        position: relative;
        overflow: hidden;
    }
    
    .classification-result h2 {
        font-family: 'Outfit', sans-serif;
        color: white;
        margin: 0;
        font-size: 2.2rem;
        font-weight: 700;
        letter-spacing: -0.01em;
    }

    .classification-result p {
        color: rgba(255,255,255,0.9);
        font-size: 1.2rem;
        margin-top: 0.5rem;
        font-weight: 500;
    }

    /* Sidebar Customization */
    section[data-testid="stSidebar"] {
        background-color: #1e293b !important;
        border-right: 1px solid var(--glass-border);
    }

    /* Entity Tags */
    .entity-tag {
        background: rgba(99, 102, 241, 0.1);
        border: 1px solid rgba(99, 102, 241, 0.2);
        color: #818cf8;
        border-radius: 8px;
        padding: 0.3rem 0.8rem;
        margin: 0.2rem;
        display: inline-block;
        font-size: 0.9rem;
        font-weight: 600;
    }

    /* Chat Messages */
    .stChatMessage {
        border-radius: 16px;
        margin-bottom: 1rem;
        border: 1px solid var(--glass-border);
    }

    /* Animations */
    @keyframes fadeInDown {
        from { opacity: 0; transform: translateY(-20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }

    /* Tab Customization */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: transparent;
    }

    .stTabs [data-baseweb="tab"] {
        height: 50px;
        background-color: var(--glass-bg);
        border-radius: 12px 12px 0 0;
        padding: 0 20px;
        color: #94a3b8;
    }

    .stTabs [aria-selected="true"] {
        background-color: rgba(99, 102, 241, 0.1);
        color: #818cf8 !important;
        border-bottom: 2px solid #818cf8 !important;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------

def init_session_state():
    """Initialize Streamlit session state variables."""
    defaults = {
        "document_text": None,
        "document_metadata": None,
        "upload_id": None,
        "classification_result": None,
        "entities": None,
        "chat_history": [],
        "rag_indexed": False,
        "classifier": None,
        "extractor": None,
        "rag_pipeline": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


# ---------------------------------------------------------------------------
# Component Loading (Cached)
# ---------------------------------------------------------------------------

@st.cache_resource
def load_classifier():
    """Load the document classifier (cached)."""
    try:
        clf = DocumentClassifier()
        return clf, clf.is_loaded
    except Exception as e:
        logger.error(f"Failed to load classifier: {e}")
        return None, False


@st.cache_resource
def load_extractor():
    """Load the entity extractor (cached)."""
    return EntityExtractor()


def load_rag_pipeline():
    """Get this visitor's own RAG pipeline.

    It holds the visitor's document, so it must stay in session_state.
    st.cache_resource would share one document between all visitors.
    """
    if st.session_state.rag_pipeline is None:
        st.session_state.rag_pipeline = RAGPipeline()
    return st.session_state.rag_pipeline


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar():
    """Render the sidebar with system info and status."""
    with st.sidebar:
        st.markdown("## 🧠 DocuMind AI")
        st.markdown("*Offline Document Intelligence*")
        st.markdown("---")

        # System Status
        st.markdown("### 📊 System Status")

        # Classifier status
        classifier, clf_loaded = load_classifier()
        if clf_loaded:
            st.markdown("✅ **Classifier**: Ready")
            categories = classifier.get_categories()
            st.markdown(f"📑 Categories: **{len(categories)}**")
        else:
            st.markdown("⚠️ **Classifier**: Not trained")
            st.caption("Run `python train/train_classifier.py` first")

        # Entity Extractor
        st.markdown("✅ **Entity Extractor**: Ready")

        # RAG Pipeline
        st.markdown("✅ **RAG Pipeline**: Ready")

        # Ollama status
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=2)
            if r.status_code == 200:
                st.markdown("✅ **Ollama**: Connected")
            else:
                st.markdown("⚠️ **Ollama**: Error")
        except Exception:
            st.markdown("❌ **Ollama**: Not running")
            st.caption("Run `ollama serve` first")

        st.markdown("---")

        # Document Info
        if st.session_state.document_text:
            st.markdown("### 📄 Current Document")
            meta = st.session_state.document_metadata
            if meta:
                st.markdown(f"**File:** {meta.get('filename', 'Unknown')}")
                st.markdown(f"**Format:** {meta.get('format', 'Unknown').upper()}")
                if "pages" in meta:
                    st.markdown(f"**Pages:** {meta['pages']}")
                text_len = len(st.session_state.document_text)
                st.markdown(f"**Characters:** {text_len:,}")

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        <div class="sidebar-info">
            <strong>DocuMind AI</strong> is an offline document intelligence system.
            <br><br>
            <strong>Features:</strong>
            <ul>
                <li>15-category classification</li>
                <li>Entity extraction</li>
                <li>RAG-powered Q&A</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Tab 1: Upload
# ---------------------------------------------------------------------------

def render_upload_tab():
    """Render the document upload tab."""
    st.markdown("## 📤 Upload Document")
    st.markdown("Upload a document to get started.")

    uploaded_file = st.file_uploader(
        "Upload a document", 
        type=["pdf", "eml", "docx", "png", "jpg", "jpeg", "tif", "tiff", "bmp"],
        help="Supported formats: PDF, EML, DOCX, Images (PNG, JPG, TIF, BMP)"
    )

    if uploaded_file is not None:
        # Only parse a NEW upload (avoid clearing results on reruns). Every upload
        # has its own id, even when the file name is the same as before.
        if uploaded_file.file_id != st.session_state.upload_id:
            # Clear the old document first, so it can't be mistaken for this one
            st.session_state.document_text = None
            st.session_state.document_metadata = None
            st.session_state.classification_result = None
            st.session_state.entities = None
            st.session_state.chat_history = []
            st.session_state.rag_indexed = False

            with st.spinner("📖 Parsing document..."):
                try:
                    text, metadata = parse_uploaded_file(uploaded_file)
                    st.session_state.document_text = text if text.strip() else None
                    st.session_state.document_metadata = metadata
                    st.session_state.upload_id = uploaded_file.file_id
                except Exception as e:
                    st.error(f"❌ Failed to parse document: {str(e)}")
                    return

        # Tell the user when nothing could be read, instead of showing nothing
        if st.session_state.document_text is None:
            st.warning(
                "⚠️ No text could be read from this file. "
                "It may be blank, or the scan may be too unclear."
            )
            return

        # Always display the current document info
        if st.session_state.document_text:
            metadata = st.session_state.document_metadata
            text = st.session_state.document_text

            st.success(f"✅ Document loaded: **{metadata.get('filename', 'Unknown')}**")

            col1, col2, col3 = st.columns(3)
            with col1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{metadata.get('format', '?').upper()}</div>
                    <div class="metric-label">Format</div>
                </div>
                """, unsafe_allow_html=True)
            with col2:
                pages = metadata.get("page_count", metadata.get("pages", "N/A"))
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{pages}</div>
                    <div class="metric-label">Pages</div>
                </div>
                """, unsafe_allow_html=True)
            with col3:
                chars = len(text)
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{chars:,}</div>
                    <div class="metric-label">Characters</div>
                </div>
                """, unsafe_allow_html=True)

            with st.expander("📝 Document Text Preview", expanded=False):
                st.text_area(
                    "Extracted Text",
                    text[:3000] + ("..." if len(text) > 3000 else ""),
                    height=300,
                    disabled=True,
                )
    else:
        if st.session_state.document_text is None:
            st.info("👆 Please upload a document to begin.")


# ---------------------------------------------------------------------------
# Tab 2: Classification
# ---------------------------------------------------------------------------

def render_classification_tab():
    """Render the document classification tab."""
    st.markdown("## 🏷️ Document Classification")

    if st.session_state.document_text is None:
        st.warning("⚠️ Please upload a document first.")
        return

    classifier, clf_loaded = load_classifier()

    if not clf_loaded:
        st.error(
            "❌ Classifier model not loaded. "
            "Please train the model first by running:\n\n"
            "```bash\npython train/train_classifier.py\n```"
        )
        return

    if st.button("🔍 Classify Document", type="primary", use_container_width=True):
        with st.spinner("🧠 Analyzing document..."):
            try:
                scores = classifier.predict_with_scores(st.session_state.document_text)
                predicted_class, confidence = next(iter(scores.items()))
                st.session_state.classification_result = {
                    "class": predicted_class,
                    "confidence": confidence,
                    "scores": scores,
                    "confirmed": not classifier.needs_review(confidence),
                    "chosen_by_user": False,
                }
                st.session_state.entities = None
            except Exception as e:
                st.error(f"❌ Classification failed: {str(e)}")
                return

    result = st.session_state.classification_result
    if not result:
        return

    # Main result
    detail = (
        "Chosen by you" if result["chosen_by_user"]
        else f"Confidence: {result['confidence']:.1%}"
    )
    st.markdown(f"""
    <div class="classification-result">
        <h2>📄 {pretty_type(result['class'])}</h2>
        <p>{detail}</p>
    </div>
    """, unsafe_allow_html=True)

    render_type_check(result)

    # Scores
    score_items = list(result["scores"].items())
    st.markdown("### 📊 Top Classification Scores")
    df = pd.DataFrame(score_items[:5], columns=["Category", "Confidence"])
    df["Confidence"] = df["Confidence"].apply(lambda x: f"{x:.2%}")
    st.dataframe(df, use_container_width=True, hide_index=True)

    chart_df = pd.DataFrame(score_items[:10], columns=["Category", "Score"])
    st.bar_chart(chart_df.set_index("Category"))


def pretty_type(name: str) -> str:
    """Turn a category name into a label for people."""
    return name.replace("_", " ").title()


def render_type_check(result: dict):
    """Let the user confirm or change the document type."""
    if result["confirmed"]:
        box = st.expander("Wrong type? Change it here")
    else:
        st.warning(
            f"🤔 I'm not sure about this one. My best guess is "
            f"**{pretty_type(result['class'])}**. Please check the type below."
        )
        box = st.container()

    with box:
        # Most likely types come first
        options = list(result["scores"])
        choice = st.selectbox(
            "Document type",
            options,
            index=options.index(result["class"]),
            format_func=pretty_type,
        )
        if st.button("✅ Confirm type"):
            st.session_state.classification_result = {
                **result, "class": choice, "confirmed": True, "chosen_by_user": True,
            }
            st.session_state.entities = None
            st.rerun()


# ---------------------------------------------------------------------------
# Tab 3: Entity Extraction
# ---------------------------------------------------------------------------

def render_entity_tab():
    """Render the entity extraction tab."""
    st.markdown("## 🔎 Entity Extraction")

    if st.session_state.document_text is None:
        st.warning("⚠️ Please upload a document first.")
        return

    extractor = load_extractor()

    # Determine document type for specific extraction
    doc_type = None
    result = st.session_state.classification_result
    if result and result["confirmed"]:
        doc_type = result["class"]
        st.info(f"📑 Document type: **{pretty_type(doc_type)}**")
    elif result:
        st.warning(
            f"🤔 I'm not sure this is a **{pretty_type(result['class'])}**. "
            "Confirm the type in the **Classification** tab to get details for that type."
        )

    if st.button("🔍 Extract Entities", type="primary", use_container_width=True):
        with st.spinner("🔎 Extracting entities..."):
            try:
                entities = extractor.extract_all(
                    st.session_state.document_text, doc_type
                )
                st.session_state.entities = entities

                # Display common entities
                st.markdown("### 📋 Common Entities")

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**📅 Dates**")
                    dates = entities.get("dates", [])
                    if dates:
                        for d in dates:
                            st.markdown(f"- `{d}`")
                    else:
                        st.caption("No dates found")

                    st.markdown("**📧 Email Addresses**")
                    emails = entities.get("email_addresses", [])
                    if emails:
                        for e in emails:
                            st.markdown(f"- `{e}`")
                    else:
                        st.caption("No emails found")

                with col2:
                    st.markdown("**💰 Monetary Amounts**")
                    amounts = entities.get("monetary_amounts", [])
                    if amounts:
                        for a in amounts:
                            st.markdown(f"- `{a}`")
                    else:
                        st.caption("No amounts found")

                    st.markdown("**📞 Phone Numbers**")
                    phones = entities.get("phone_numbers", [])
                    if phones:
                        for p in phones:
                            st.markdown(f"- `{p}`")
                    else:
                        st.caption("No phones found")

                # Display document-specific entities
                specific_keys = [
                    "invoice_entities",
                    "email_entities",
                    "resume_entities",
                    "letter_entities",
                    "memo_entities",
                ]
                for key in specific_keys:
                    if key in entities and entities[key]:
                        label = key.replace("_entities", "").title()
                        st.markdown(f"### 📑 {label}-Specific Entities")
                        df = pd.DataFrame(
                            list(entities[key].items()),
                            columns=["Entity", "Value"],
                        )
                        st.dataframe(df, use_container_width=True, hide_index=True)

            except Exception as e:
                st.error(f"❌ Entity extraction failed: {str(e)}")

    elif st.session_state.entities:
        st.info("Entities already extracted. Click the button to re-extract.")





# ---------------------------------------------------------------------------
# Tab 4: Q&A Chat
# ---------------------------------------------------------------------------

def render_qa_tab():
    """Render the Q&A chat tab powered by RAG."""
    st.markdown("## 💬 Document Q&A")

    if st.session_state.document_text is None:
        st.warning("⚠️ Please upload a document first.")
        return

    # Load RAG pipeline from cache
    rag = load_rag_pipeline()

    # Index document if not already done (or re-index if document changed)
    if not st.session_state.rag_indexed:
        with st.spinner("📚 Indexing document for Q&A... (loading embedding model on first use)"):
            try:
                num_chunks = rag.index_document(st.session_state.document_text)
                if num_chunks == 0:
                    st.error("❌ No text chunks could be created from this document.")
                    return
                st.session_state.rag_indexed = True
                st.success(f"✅ Document indexed: {num_chunks} chunks created")
            except Exception as e:
                st.error(f"❌ Failed to index document: {str(e)}")
                import traceback
                st.code(traceback.format_exc())
                return
    else:
        chunk_count = rag.get_chunk_count()
        if chunk_count > 0:
            st.caption(f"📚 Document indexed ({chunk_count} chunks)")
        else:
            # Index was lost — re-index
            st.session_state.rag_indexed = False
            st.rerun()

    # Chat history display using st.chat_message
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🤖"):
            st.markdown(msg["content"])

    # Chat input
    question = st.chat_input("Ask a question about your document...")

    if question:
        # Display user message immediately
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)

        # Add user message to history
        st.session_state.chat_history.append({"role": "user", "content": question})

        # Generate response
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤔 Thinking..."):
                try:
                    result = rag.query(question)
                    answer = result["answer"]
                except Exception as e:
                    answer = f"❌ Error: {str(e)}"
                    result = {"sources": []}

            st.markdown(answer)

            # Show sources in expander
            if result.get("sources"):
                with st.expander("📖 Source Chunks", expanded=False):
                    for i, source in enumerate(result["sources"]):
                        st.markdown(f"**Chunk {i + 1}:**")
                        st.text(source[:300] + ("..." if len(source) > 300 else ""))
                        if i < len(result["sources"]) - 1:
                            st.markdown("---")

        # Add AI response to history
        st.session_state.chat_history.append({"role": "assistant", "content": answer})

    # Clear chat button
    if st.session_state.chat_history:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.chat_history = []
            st.session_state.rag_indexed = False
            st.rerun()





# ---------------------------------------------------------------------------
# Main Application
# ---------------------------------------------------------------------------

def main():
    """Main application entry point."""
    # Header
    st.markdown('<div class="main-header">🧠 DocuMind AI</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Offline Document Intelligence System — '
        "Classification • Entity Extraction • Q&A</div>",
        unsafe_allow_html=True,
    )

    # Sidebar
    render_sidebar()

    # Main tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📤 Upload",
        "🏷️ Classification",
        "🔎 Entities",
        "💬 Q&A",
    ])

    with tab1:
        render_upload_tab()

    with tab2:
        render_classification_tab()

    with tab3:
        render_entity_tab()

    with tab4:
        render_qa_tab()


if __name__ == "__main__":
    main()

