"""
DocuMind AI — Interactive Terminal Application
Offline Document Intelligence: Classification · Entity Extraction · RAG Q&A

Run:  python main.py                                  (menu)
      python main.py --folder ~/Documents/bills       (read a whole folder)
      python main.py --folder ~/Documents/bills --ask "How much did we pay for paper?"

This CLI calls the SAME pipeline/ backend as the Streamlit web app,
so all results (accuracy, entities, Q&A answers) are identical.
"""

import argparse
import os
import sys
import logging
import traceback

# ── Ensure project root is on sys.path ────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# ── Third-party (terminal helpers) ────────────────────────────────────────
try:
    from colorama import init as colorama_init, Fore, Style
    colorama_init(autoreset=True)
except ImportError:
    # Graceful fallback — no colors
    class _NoColor:
        def __getattr__(self, _):
            return ""
    Fore = Style = _NoColor()

try:
    from tabulate import tabulate
except ImportError:
    tabulate = None  # fallback: plain print


# ── Setup logging (INFO to console) ──────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DocuMind-CLI")

# Suppress noisy third-party loggers
for _name in ("transformers", "sentence_transformers", "faiss", "urllib3"):
    logging.getLogger(_name).setLevel(logging.WARNING)


# ═══════════════════════════════════════════════════════════════════════════
# Helper utilities
# ═══════════════════════════════════════════════════════════════════════════

CYAN = Fore.CYAN
GREEN = Fore.GREEN
YELLOW = Fore.YELLOW
RED = Fore.RED
MAGENTA = Fore.MAGENTA
WHITE = Fore.WHITE
DIM = Style.DIM
BRIGHT = Style.BRIGHT
RESET = Style.RESET_ALL

LINE = "─" * 60
DOUBLE_LINE = "═" * 60


def heading(text: str):
    """Print a styled section heading."""
    print(f"\n{CYAN}{BRIGHT}{LINE}")
    print(f"  {text}")
    print(f"{LINE}{RESET}\n")


def success(text: str):
    print(f"  {GREEN}✅  {text}{RESET}")


def warning(text: str):
    print(f"  {YELLOW}⚠️   {text}{RESET}")


def error(text: str):
    print(f"  {RED}❌  {text}{RESET}")


def info(text: str):
    print(f"  {DIM}{text}{RESET}")


def prompt(text: str) -> str:
    """Prompt user for input with styled text."""
    return input(f"  {MAGENTA}▶ {text}{RESET}").strip()


def print_table(headers, rows):
    """Print a formatted table using tabulate or plain fallback."""
    if tabulate:
        print(tabulate(rows, headers=headers, tablefmt="rounded_outline"))
    else:
        # Plain fallback
        widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
                  for i, h in enumerate(headers)]
        fmt = "  ".join(f"{{:<{w}}}" for w in widths)
        print(f"  {fmt.format(*headers)}")
        print(f"  {'  '.join('-' * w for w in widths)}")
        for row in rows:
            print(f"  {fmt.format(*row)}")
    print()


# ═══════════════════════════════════════════════════════════════════════════
# Lazy-loaded pipeline components (singletons)
# ═══════════════════════════════════════════════════════════════════════════

_classifier = None
_extractor = None
_rag = None


def get_classifier():
    global _classifier
    if _classifier is None:
        from pipeline.classifier import DocumentClassifier
        _classifier = DocumentClassifier()
    return _classifier


def get_extractor():
    global _extractor
    if _extractor is None:
        from pipeline.extractor import EntityExtractor
        _extractor = EntityExtractor()
    return _extractor


def get_rag():
    global _rag
    if _rag is None:
        from pipeline.rag import RAGPipeline
        _rag = RAGPipeline()
    return _rag


def check_ollama() -> bool:
    """Return True if Ollama is reachable."""
    from pipeline.rag import ollama_is_running

    return ollama_is_running()


# ═══════════════════════════════════════════════════════════════════════════
# Banner & system status
# ═══════════════════════════════════════════════════════════════════════════

def print_banner():
    print(f"""
{CYAN}{BRIGHT}{DOUBLE_LINE}
       🧠  DocuMind AI  —  Terminal Mode
{DOUBLE_LINE}{RESET}
""")


def print_system_status() -> dict:
    """
    Print system status and return a dict of booleans:
        classifier_ok, extractor_ok, ollama_ok
    """
    print(f"  {BRIGHT}SYSTEM STATUS{RESET}")
    status = {}

    # Classifier
    try:
        clf = get_classifier()
        if clf.is_loaded:
            cats = clf.get_categories()
            success(f"Classifier: Loaded ({len(cats)} categories)")
            status["classifier_ok"] = True
        else:
            warning("Classifier: Not trained — run  python train/train_classifier.py")
            status["classifier_ok"] = False
    except Exception as e:
        error(f"Classifier: {e}")
        status["classifier_ok"] = False

    # Extractor (always ready — regex-based)
    success("Entity Extractor: Ready")
    status["extractor_ok"] = True

    # Ollama
    if check_ollama():
        success("Ollama: Connected")
        status["ollama_ok"] = True
    else:
        warning("Ollama: Not running — Q&A will be unavailable")
        info("Start with:  ollama serve")
        status["ollama_ok"] = False

    print()
    return status


def print_menu():
    print(f"""{CYAN}{LINE}{RESET}
  Choose an option:

    {BRIGHT}[1]{RESET}  📄  Parse & Analyze a Document
    {BRIGHT}[2]{RESET}  🏷️   Classify a Document
    {BRIGHT}[3]{RESET}  🔎  Extract Entities
    {BRIGHT}[4]{RESET}  💬  Ask Questions (RAG Q&A)
    {BRIGHT}[5]{RESET}  🔄  Full Pipeline  (Parse → Classify → Extract → Q&A)
    {BRIGHT}[6]{RESET}  📁  Read a Whole Folder  (one line per document, as a CSV file)
    {BRIGHT}[7]{RESET}  📚  Ask a Whole Folder    (answers from all its documents)
    {BRIGHT}[8]{RESET}  ❌  Exit
{CYAN}{LINE}{RESET}
""")


# ═══════════════════════════════════════════════════════════════════════════
# Shared state — mirrors Streamlit session_state
# ═══════════════════════════════════════════════════════════════════════════

state = {
    "document_text": None,
    "document_path": None,
    "document_metadata": None,
    "classification_result": None,
    "entities": None,
    "rag_indexed": False,
}


# ═══════════════════════════════════════════════════════════════════════════
# Option 1: Parse & Analyze a Document
# ═══════════════════════════════════════════════════════════════════════════

def ask_file_path() -> str:
    """Prompt user for a document file path and validate it."""
    while True:
        fp = prompt("Enter document path (or 'b' to go back): ")
        if fp.lower() == "b":
            return ""
        # Expand ~ and resolve relative paths
        fp = os.path.expanduser(fp)
        if not os.path.isabs(fp):
            fp = os.path.join(PROJECT_ROOT, fp)
        if os.path.isfile(fp):
            return fp
        error(f"File not found: {fp}")


def do_parse(file_path: str = "") -> bool:
    """Parse a document. Returns True if successful."""
    heading("📄 Document Parsing")

    if not file_path:
        file_path = ask_file_path()
        if not file_path:
            return False

    print(f"  Parsing: {os.path.basename(file_path)} …")

    from pipeline.parser import parse_document
    try:
        text, metadata = parse_document(file_path)
    except Exception as e:
        error(f"Parsing failed: {e}")
        traceback.print_exc()
        return False

    state["document_text"] = text
    state["document_path"] = file_path
    state["document_metadata"] = metadata
    state["classification_result"] = None
    state["entities"] = None
    state["rag_indexed"] = False

    success(f"Document loaded: {metadata.get('filename', '?')}")
    print()

    # Metadata table
    rows = [
        ["Format", metadata.get("format", "?").upper()],
        ["File Size", f"{metadata.get('file_size', 0):,} bytes"],
    ]
    if "page_count" in metadata:
        rows.append(["Pages", str(metadata["page_count"])])
    if "paragraph_count" in metadata:
        rows.append(["Paragraphs", str(metadata["paragraph_count"])])
    if "image_size" in metadata:
        rows.append(["Image Size", f"{metadata['image_size'][0]}×{metadata['image_size'][1]}"])
    rows.append(["Characters", f"{len(text):,}"])

    print_table(["Property", "Value"], rows)

    # Text preview
    preview = text[:1000].replace("\n", "\n  ")
    print(f"  {DIM}── Text Preview (first 1000 chars) ──{RESET}")
    print(f"  {preview}")
    if not text.strip():
        warning("No text could be read from this file. It may be blank or too unclear.")
    if len(text) > 1000:
        print(f"  {DIM}… ({len(text) - 1000:,} more characters){RESET}")
    print()

    return True


# ═══════════════════════════════════════════════════════════════════════════
# Option 2: Classify
# ═══════════════════════════════════════════════════════════════════════════

def do_classify(text: str = "") -> dict | None:
    """Classify the current document. Returns result dict or None."""
    heading("🏷️  Document Classification")

    if not text:
        text = state.get("document_text")
    if not text:
        warning("No document loaded. Please parse a document first (option 1).")
        return None

    clf = get_classifier()
    if not clf.is_loaded:
        error("Classifier not trained. Run:  python train/train_classifier.py")
        return None

    print("  Classifying …")

    try:
        from pipeline.parser import first_page_picture

        page, metadata, path = None, None, state.get("document_path")
        if text == state.get("document_text") and path and os.path.isfile(path):
            metadata = state.get("document_metadata")
            with open(path, "rb") as f:
                page = first_page_picture(f.read(), path)
        all_scores = clf.predict_with_scores(text, page, metadata)
        predicted_class, confidence = next(iter(all_scores.items()))
    except Exception as e:
        error(f"Classification failed: {e}")
        return None

    result = {"class": predicted_class, "confidence": confidence}
    state["classification_result"] = result

    # Main result
    label = predicted_class.replace("_", " ").title()
    print(f"\n  {GREEN}{BRIGHT}╔{'═' * 40}╗")
    print(f"  ║  📄  {label:<34}║")
    print(f"  ║  Confidence: {confidence:<26.1%}║")
    print(f"  ╚{'═' * 40}╝{RESET}\n")

    # Top-10 scores table
    score_items = list(all_scores.items())[:10]
    rows = [[cat.replace("_", " ").title(), f"{score:.2%}"] for cat, score in score_items]
    print_table(["Category", "Confidence"], rows)

    if clf.needs_review(confidence):
        result["class"] = ask_document_type(list(all_scores))

    return result


def ask_document_type(categories: list) -> str:
    """Ask the user to check the type. The first category is the best guess."""
    names = [cat.replace("_", " ").title() for cat in categories]
    warning(f"I'm not sure about this one. My best guess is {names[0]}.")
    print()
    for number, name in enumerate(names, 1):
        print(f"    [{number}] {name}")
    print()

    while True:
        answer = prompt(f"Type a number, or press Enter to keep {names[0]}: ")
        if not answer:
            return categories[0]
        if answer.isdecimal() and 1 <= int(answer) <= len(categories):
            return categories[int(answer) - 1]
        warning(f"Please enter a number from 1 to {len(categories)}.")


# ═══════════════════════════════════════════════════════════════════════════
# Option 3: Extract Entities
# ═══════════════════════════════════════════════════════════════════════════

def do_extract(text: str = "", doc_type: str = None) -> dict | None:
    """Extract entities. Returns entities dict or None."""
    heading("🔎 Entity Extraction")

    if not text:
        text = state.get("document_text")
    if not text:
        warning("No document loaded. Please parse a document first (option 1).")
        return None

    if doc_type is None and state.get("classification_result"):
        doc_type = state["classification_result"]["class"]
        info(f"Using detected doc type: {doc_type}")

    # Scanned invoices and budgets are read again from the file itself
    path = state.get("document_path") or ""
    file_bytes = None
    if text == state.get("document_text") and os.path.isfile(path):
        with open(path, "rb") as f:
            file_bytes = f.read()

    extractor = get_extractor()
    print("  Extracting entities …")

    try:
        entities = extractor.extract_all(text, doc_type, file_bytes, path)
    except Exception as e:
        error(f"Entity extraction failed: {e}")
        return None

    state["entities"] = entities

    # ── Common entities ────────────────────────────────────────────────
    common_fields = [
        ("📅 Dates", "dates"),
        ("💰 Monetary Amounts", "monetary_amounts"),
        ("📧 Email Addresses", "email_addresses"),
        ("📞 Phone Numbers", "phone_numbers"),
    ]
    if entities.get("tax_and_bank_numbers"):  # only in Indian documents
        common_fields.append(("🏦 Tax and Bank Numbers", "tax_and_bank_numbers"))

    for label, key in common_fields:
        values = entities.get(key, [])
        print(f"  {BRIGHT}{label}{RESET}")
        if values:
            for v in values:
                print(f"    • {v}")
        else:
            print(f"    {DIM}None found{RESET}")
        print()

    # ── Document-specific entities ─────────────────────────────────────
    specific_keys = [
        "invoice_entities", "email_entities", "resume_entities",
        "letter_entities", "memo_entities",
    ]
    for key in specific_keys:
        if key in entities and entities[key]:
            section_label = key.replace("_entities", "").title()
            print(f"  {BRIGHT}📑 {section_label}-Specific Entities{RESET}")
            from pipeline import invoice as invoices

            details = entities[key]
            facts = invoices.summary(details) if key == "invoice_entities" else details.items()
            rows = [[k, str(v)] for k, v in facts]
            print_table(["Entity", "Value"], rows)
            if details.get("items"):
                print(f"  {BRIGHT}📦 Items (they add up){RESET}")
                print_table(["Item", "Quantity", "Price", "Amount"], [list(item.values()) for item in details["items"]])

    budget = entities.get("budget_entities")
    if budget:
        from pipeline.budget import summary

        print(f"  {BRIGHT}📑 Budget-Specific Entities{RESET}")
        print_table(["Entity", "Value"], [list(fact) for fact in summary(budget)])
        for table in budget.get("tables", []):
            print_table(table["columns"], table["rows"])
        if "?" in str(budget):
            print(f"  {DIM}A \"?\" after an amount means it was hard to read. Please check it on the page.{RESET}\n")

    success(f"Extraction complete — {sum(len(v) if isinstance(v, list) else 1 for v in entities.values())} entity groups found.")
    print()
    return entities


# ═══════════════════════════════════════════════════════════════════════════
# Option 4: Q&A (RAG)
# ═══════════════════════════════════════════════════════════════════════════

def do_qa(text: str = ""):
    """Interactive Q&A loop over the current document."""
    heading("💬 Document Q&A (RAG)")

    if not text:
        text = state.get("document_text")
    if not text:
        warning("No document loaded. Please parse a document first (option 1).")
        return

    if not check_ollama():
        error("Ollama is not running. Start it with:  ollama serve")
        return

    rag = get_rag()

    # Index the document if needed
    if not state.get("rag_indexed"):
        print("  Indexing document (loading embedding model on first use) …")
        try:
            same = text == state.get("document_text")
            page_starts = (state.get("document_metadata") or {}).get("page_starts") if same else None
            num_chunks = rag.index_document(text, page_starts)
            if num_chunks == 0:
                error("No text chunks could be created from this document.")
                return
            state["rag_indexed"] = True
            success(f"Document indexed: {num_chunks} chunks created")
        except Exception as e:
            error(f"Indexing failed: {e}")
            traceback.print_exc()
            return
    else:
        info(f"Document already indexed ({rag.get_chunk_count()} chunks)")

    print(f"\n  {DIM}Type your questions below. Enter 'q' to return to menu.{RESET}\n")

    while True:
        question = prompt("Your question: ")
        if not question or question.lower() in ("q", "quit", "exit", "back"):
            break

        print(f"  {DIM}Thinking …{RESET}")

        try:
            result = rag.query(question)
            answer = result["answer"]
        except Exception as e:
            answer = f"Error: {e}"
            result = {"sources": []}

        # Print answer
        print(f"\n  {GREEN}{BRIGHT}🤖 Answer:{RESET}")
        # Indent each line of the answer
        for line in answer.split("\n"):
            print(f"     {line}")
        print()

        # Show sources
        sources = result.get("sources", [])
        if sources:
            print(f"  {DIM}📖 Source Chunks:{RESET}")
            pages = result.get("pages") or [""] * len(sources)
            for i, (src, page) in enumerate(zip(sources, pages), 1):
                snippet = src[:200].replace("\n", " ")
                if len(src) > 200:
                    snippet += " …"
                print(f"    [{i}] {f'Page {page}: ' if page else ''}{snippet}")
            print()


# ═══════════════════════════════════════════════════════════════════════════
# Option 5: Full Pipeline
# ═══════════════════════════════════════════════════════════════════════════

def do_full_pipeline():
    """Run the complete pipeline on a single document."""
    heading("🔄 Full Pipeline")

    # Step 1: Parse
    file_path = ask_file_path()
    if not file_path:
        return

    if not do_parse(file_path):
        return

    text = state["document_text"]

    # Step 2: Classify
    result = do_classify(text)

    # Step 3: Extract entities
    doc_type = result["class"] if result else None
    do_extract(text, doc_type)

    # Step 4: Q&A (only if Ollama is running)
    if check_ollama():
        do_qa(text)
    else:
        warning("Skipping Q&A — Ollama is not running.")
        info("Start with:  ollama serve")


# ═══════════════════════════════════════════════════════════════════════════
# Option 6: Whole folder
# ═══════════════════════════════════════════════════════════════════════════

def do_folder(folder: str = "", out: str = "") -> bool:
    """Read every document in a folder into a CSV file. Returns True if it worked."""
    heading("📁 Whole Folder")

    folder = os.path.expanduser(folder or prompt("Enter folder path (or 'b' to go back): "))
    if folder.lower() == "b":
        return False
    if not os.path.isdir(folder):
        error(f"Folder not found: {folder}")
        return False
    if not get_classifier().is_loaded:
        error("Classifier not trained. Run:  python train/train_classifier.py")
        return False
    out = os.path.expanduser(out) or os.path.join(folder, "documind_results.csv")

    from pipeline.folder import read_folder

    try:
        count = read_folder(folder, out, get_classifier(), get_extractor(),
                            lambda number, total, name: print(f"  [{number}/{total}] {name}"))
    except KeyboardInterrupt:
        print()
        warning("Stopped. Run it again to go on with the rest.")
        return False
    except (OSError, ValueError) as e:
        error(str(e))
        return False

    print()
    success(f"{count['read']} documents read. The list is in {out}")
    if count["skipped"]:
        info(f"{count['skipped']} were in the list already.")
    if count["failed"]:
        warning(f"{count['failed']} could not be read.")
    if count["check"]:
        warning(f"Please check {count['check']} of them. The column please_check says why.")
    print()
    return True


# ═══════════════════════════════════════════════════════════════════════════
# Option 7: Ask a whole folder
# ═══════════════════════════════════════════════════════════════════════════

def do_folder_qa(folder: str = "", question: str = "") -> bool:
    """Answer questions from all documents in a folder. Returns True if it worked."""
    heading("📚 Ask a Whole Folder")

    folder = os.path.expanduser(folder or prompt("Enter folder path (or 'b' to go back): "))
    if folder.lower() == "b":
        return False
    if not os.path.isdir(folder):
        error(f"Folder not found: {folder}")
        return False

    from pipeline.library import Library

    try:
        library = Library(folder)
        count = library.update(lambda number, total, name: print(f"  [{number}/{total}] {name}"))
    except KeyboardInterrupt:
        print()
        warning("Stopped. What was read so far is saved.")
        return False
    except OSError as e:
        error(f"Could not read this folder: {e}")
        return False
    success(f"{len(library.files)} documents, {count['read']} of them new or changed.")
    if count["failed"]:
        warning(f"{count['failed']} could not be read.")
    if not library.is_saved:
        warning("Nothing can be saved in this folder, so it will be read again next time.")
    if not check_ollama():
        warning("Ollama is not running, so I can only show where the answer may be. Start it with:  ollama serve")

    asked = bool(question)
    while True:
        question = question or prompt("Your question (or 'q' to go back): ")
        if not question or question.lower() in ("q", "quit", "exit", "back"):
            return True
        if check_ollama():
            print(f"  {DIM}Thinking …{RESET}")
            result = library.ask(question)
            print(f"\n  {GREEN}{BRIGHT}🤖 Answer:{RESET}")
            for line in result["answer"].split("\n"):
                print(f"     {line}")
        else:
            result = {"sources": library.search(question)}
        print(f"\n  {DIM}📖 Found in:{RESET}")
        for i, source in enumerate(result["sources"], 1):
            page = f", page {source['page']}" if source["page"] else ""
            print(f"    [{i}] {source['file']}{page}: {' '.join(source['text'].split())[:150]} …")
        print()
        if asked:
            return True
        question = ""


# ═══════════════════════════════════════════════════════════════════════════
# Main loop
# ═══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="DocuMind AI: understands documents, fully offline.")
    parser.add_argument("--folder", help="read every document in this folder, then stop")
    parser.add_argument("--out", default="", help="the CSV file to write (default: documind_results.csv in the folder)")
    parser.add_argument("--ask", default="", help="with --folder: answer this question from its documents instead")
    args = parser.parse_args()
    if args.ask and not args.folder:
        parser.error("--ask needs --folder")
    if args.folder and args.ask:
        sys.exit(0 if do_folder_qa(args.folder, args.ask) else 1)
    if args.folder:
        sys.exit(0 if do_folder(args.folder, args.out) else 1)

    print_banner()
    system_status = print_system_status()

    while True:
        print_menu()
        choice = prompt("Enter choice [1-8]: ")

        if choice == "1":
            do_parse()
        elif choice == "2":
            do_classify()
        elif choice == "3":
            do_extract()
        elif choice == "4":
            do_qa()
        elif choice == "5":
            do_full_pipeline()
        elif choice == "6":
            do_folder()
        elif choice == "7":
            do_folder_qa()
        elif choice == "8":
            print(f"\n  {CYAN}👋 Goodbye!{RESET}\n")
            break
        else:
            warning(f"Invalid choice: '{choice}'. Enter a number 1–8.")


if __name__ == "__main__":
    main()
