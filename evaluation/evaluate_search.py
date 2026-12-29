"""
Score the search behind question answering.

    python -m evaluation.evaluate_search                  # while you work
    python -m evaluation.evaluate_search --split final    # the final exam
    python -m evaluation.evaluate_search --answers        # also ask the language model (needs Ollama)
    python -m evaluation.evaluate_search --folder         # keep the documents apart, as in a folder
    python -m evaluation.evaluate_search --hindi          # 14 Hindi documents among the English ones
    python -m evaluation.evaluate_search --hindi --search-model Qwen/Qwen3-Embedding-0.6B

All 45 sample documents are joined into one long document. For each question in
questions.csv, the search should find the passage with the answer. The column
"short" lists other ways the language model may say it. A question with an empty
answer has none in the documents, so the app should say so.
"""

import argparse
import csv
import re
import shutil
import tempfile
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "tests" / "test_samples"
QUESTIONS_FILE = HERE / "questions.csv"
HINDI_FILE = Path(__file__).resolve().parent / "hindi.csv"


def flat(text: str) -> str:
    return " ".join(text.split())


def join_samples() -> tuple:
    """Return all sample documents as one text, and where each one starts and ends."""
    from pipeline.parser import parse_document

    text, places = "", {}
    for path in sorted(SAMPLES.glob("*/*.pdf")):
        start = len(text)
        text += parse_document(str(path))[0].strip() + "\n\n"
        places[f"{path.parent.name}/{path.name}"] = (start, len(text))
    return text, places


def is_right(chunk: str, row: dict, text: str, places: dict) -> bool:
    """True if a passage holds the answer and comes from the right document."""
    start, end = places[row["document"]]
    at = text.find(chunk)
    return flat(row["answer"]) in flat(chunk) and at < end and at + len(chunk) > start


def is_answer(said: str, row: dict) -> bool:
    """True if the language model gave the answer. "short" lists other ways to say it, split by " / "."""
    said = flat(said).lower().replace("**", "")
    options = [row["answer"], *filter(None, row["short"].split(" / "))]
    return any(re.search(rf"(?<![\w,.$]){re.escape(flat(option).lower())}(?:\.00)?(?!\w|[.,]\d)", said) for option in options)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--split", choices=["practice", "final"], default="practice")
    parser.add_argument("--answers", action="store_true", help="also score the answers of the language model")
    parser.add_argument("--folder", action="store_true", help="keep the documents apart, as when asking a folder")
    parser.add_argument("--hindi", action="store_true", help="ask about Hindi documents, in Hindi and in English")
    parser.add_argument("--search-model", help="use this embedding model with --folder or --hindi")
    args = parser.parse_args()

    if args.hindi:
        return score_hindi(args.search_model, args.answers)

    with open(QUESTIONS_FILE, encoding="utf-8") as f:
        rows = [row for row in csv.DictReader(f) if row["split"] == args.split]
    if args.folder:
        with tempfile.TemporaryDirectory() as place:  # the library saves its files next to the documents
            shutil.copytree(SAMPLES, place, dirs_exist_ok=True)
            score_folder(open_library(place, args.search_model), rows, args.answers)
    else:
        score_one_document(rows, args.answers)


def score_hindi(search_model: str, answers: bool):
    from docx import Document

    with open(HINDI_FILE, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as place:
        shutil.copytree(SAMPLES, place, dirs_exist_ok=True)
        for row in rows:
            if row["text"]:
                document = Document()
                document.add_paragraph(row["text"])
                document.save(str(Path(place) / f"{row['document']}.docx"))
        library = open_library(place, search_model)
        for language in ("hindi", "english"):
            print(f"\nQuestions in {language.title()}, answers in Hindi documents")
            score_folder(library, [{"question": row[f"question_{language}"], "answer": row["answer"], "short": "",
                                    "document": f"{row['document']}.docx"} for row in rows], answers)


def open_library(place: str, search_model: str = None):
    from pipeline.library import Library
    from pipeline.rag import RAGPipeline

    rag = RAGPipeline()
    rag.embedding_model_name = search_model or rag.embedding_model_name
    library = Library(place, rag)
    library.update()
    return library


def score_folder(library, rows: list, answers: bool):
    print(f"{sum(len(file['passages']) for file in library.files.values())} passages in {len(library.files)} files")

    def find(row):
        found = library.search(row["question"])
        return found, [passage["file"] == row["document"] and flat(row["answer"]) in flat(passage["text"])
                       for passage in found]

    report(rows, find, (lambda row, found: library.ask(row["question"])["answer"]) if answers else None)


def score_one_document(rows: list, answers: bool):
    from pipeline.rag import RAGPipeline

    text, places = join_samples()
    rag = RAGPipeline()
    print(f"{rag.index_document(text)} passages from {len(places)} documents")

    def find(row):
        found = [chunk for chunk, _ in rag.retrieve(row["question"])]
        return found, [bool(row["answer"]) and is_right(chunk, row, text, places) for chunk in found]

    report(rows, find, (lambda row, found: rag.generate_answer(row["question"], found)) if answers else None)


def report(rows: list, find, answer_with):
    """Ask every question and print the scores. `find` returns the passages, and which of them are right."""
    first = top = answered = refused = 0
    with_answer = [row for row in rows if row["answer"]]
    for row in tqdm(rows, desc="Asking"):
        found, right = find(row)
        if row["answer"]:
            first += right[0]
            top += any(right)
            if not right[0]:
                tqdm.write(f"{'in the top ' + str(len(found)) if any(right) else 'NOT FOUND':<13} "
                           f"{row['question']}  ({row['answer']})")
        if answer_with:
            answer = answer_with(row, found)
            if row["answer"]:
                good = is_answer(answer, row)
                answered += good
                if not good:
                    tqdm.write(f"  expected: {row['answer']}  got: {flat(answer)[:150]}")
            else:
                refused += "cannot find" in answer.lower()

    print(f"\nRight passage first: {first} of {len(with_answer)}")
    print(f"Right passage in the top {len(found)}: {top} of {len(with_answer)}")
    if answer_with:
        print(f"Right answer: {answered} of {len(with_answer)}")
        print(f"Says it cannot find an answer that isn't there: {refused} of {len(rows) - len(with_answer)}")


if __name__ == "__main__":
    main()
