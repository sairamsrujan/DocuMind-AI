"""
See how well DocuMind sorts your own documents.

    python -m evaluation.evaluate_own ~/Documents/my_test

Make one folder for each type inside it, with the documents of that type:

    my_test/invoice/electricity_march.pdf
    my_test/Letter/school.jpg

Folder names can be written in small or capital letters. Nothing leaves this
computer, and nothing is saved.
"""

import argparse
import logging
import os
from pathlib import Path

from tqdm import tqdm

from evaluation.evaluate import print_report, score


def read_types(folder: Path, known: list) -> list:
    """Return [(type, file), ...]. Stops with a clear message if a folder is not named after a type."""
    from pipeline.folder import find_documents

    names = {name.lower(): name for name in known}
    unknown = [d.name for d in folder.iterdir() if d.is_dir() and not d.name.startswith(".") and d.name.lower() not in names]
    if unknown:
        raise SystemExit(f"These folders are not a document type: {', '.join(sorted(unknown))}\n"
                         f"The types are: {', '.join(sorted(known))}")
    found = [(names[path.relative_to(folder).parts[0].lower()], path)
             for path in find_documents(folder) if len(path.relative_to(folder).parts) > 1]
    if not found:
        raise SystemExit(f"No documents found in {folder}. See: python -m evaluation.evaluate_own --help")
    return found


def left_out(folder: Path) -> list:
    """Files in the type folders that can't be read, such as .heic photos from an iPhone."""
    from pipeline.folder import find_documents

    readable = set(find_documents(folder))
    return sorted(str(path.relative_to(folder)) for path in folder.glob("*/**/*")
                  if path.is_file() and path not in readable
                  and not any(part.startswith((".", "~$")) for part in path.relative_to(folder).parts))


def main(arguments: list = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folder", help="the folder with one folder for each type")
    args = parser.parse_args(arguments)
    logging.disable(logging.WARNING)

    from pipeline.classifier import DocumentClassifier
    from pipeline.parser import first_page_picture, parse_document

    folder = Path(os.path.expanduser(args.folder))
    if not folder.is_dir():
        raise SystemExit(f"Folder not found: {folder}")
    skipped = left_out(folder)
    if skipped:
        print("These files are left out. DocuMind reads PDF, DOCX, EML, PNG, JPG, TIF and BMP. In the Finder of a Mac,\n"
              "a right click on a photo and Quick Actions > Convert Image makes a JPG:", *skipped, sep="\n  ")
    classifier = DocumentClassifier()
    if not classifier.is_loaded:
        raise SystemExit("No trained model found. Run: python train/train_classifier.py")

    rows, wrong, unread = [], [], []
    for name, path in tqdm(read_types(folder, classifier.get_categories()), desc="Reading documents"):
        try:
            text, metadata = parse_document(str(path))
        except Exception as e:  # one broken file must not stop the others
            unread.append(f"{path.relative_to(folder)}: {e}")
            continue
        found, confidence = classifier.predict(text, first_page_picture(path.read_bytes(), path.name), metadata)
        rows.append((name, found, confidence))
        if found != name:
            wrong.append(f"{path.relative_to(folder)}: {found}, {confidence:.0%}"
                         + ("" if classifier.needs_review(confidence) else "   <- sure, but wrong"))
    if rows:
        print_report(score(rows, classifier.review_threshold), rows)
        print(f"\nRight: {len(rows) - len(wrong)} of {len(rows)}")
    if wrong:
        print("\nWrong:", *wrong, sep="\n  ")
    if unread:
        print("\nCould not be read:", *unread, sep="\n  ")


if __name__ == "__main__":
    main()
