"""
DocuMind AI - Comprehensive 15-Category Accuracy Test
Tests the trained RoBERTa classifier across all 15 document categories.

Usage:
    python test_all_categories.py

This is a quick look with few images. For a proper score, run:
    python -m evaluation.evaluate --name "what you changed"

This script:
  1. Picks 10 random images per category from the validation set, which the
     model is never trained on
  2. OCRs each image with Tesseract
  3. Classifies the OCR text with the trained model
  4. Reports per-category and overall accuracy
  5. Saves detailed results to test_results.csv
"""

import os
import sys
import csv
import random
import time
from pathlib import Path
from collections import defaultdict

import yaml
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Setup paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
if not (PROJECT_ROOT / "config.yaml").exists():
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.splits import files_for

CONFIG_PATH = PROJECT_ROOT / "config.yaml"
with open(CONFIG_PATH, "r") as f:
    config = yaml.safe_load(f)

DATASET_DIR = PROJECT_ROOT / config["dataset"]["path"]
MODEL_DIR = PROJECT_ROOT / config["model"]["classifier_path"]
LABEL_MAP_PATH = MODEL_DIR / "label_map.yaml"
RESULTS_CSV = PROJECT_ROOT / "test_results.csv"

SAMPLES_PER_CATEGORY = 10
RANDOM_SEED = 42


# ---------------------------------------------------------------------------
# OCR
# ---------------------------------------------------------------------------
def ocr_image(image_path: str) -> str:
    """Extract text from an image using Tesseract OCR."""
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = config.get("tesseract", {}).get(
        "path", "/opt/homebrew/bin/tesseract"
    )
    try:
        img = Image.open(image_path)
        text = pytesseract.image_to_string(img)
        return text.strip()
    except Exception as e:
        return ""


# ---------------------------------------------------------------------------
# Main test
# ---------------------------------------------------------------------------
def main():
    print("=" * 70)
    print("  DocuMind AI — 15-Category Classification Accuracy Test")
    print("=" * 70)
    print()

    # --- Load label map ---
    if not LABEL_MAP_PATH.exists():
        print(f"❌ Label map not found: {LABEL_MAP_PATH}")
        print("   Run the training script first.")
        sys.exit(1)

    with open(LABEL_MAP_PATH, "r") as f:
        label_map = yaml.safe_load(f)

    categories = sorted(label_map.keys())
    print(f"📂 Found {len(categories)} categories in trained model:")
    for i, cat in enumerate(categories, 1):
        print(f"   {i:2d}. {cat}")
    print()

    # --- Load classifier ---
    print("🔄 Loading RoBERTa classifier...")
    from pipeline.classifier import DocumentClassifier

    classifier = DocumentClassifier()
    if not classifier.is_loaded:
        print("❌ Classifier failed to load. Ensure model is trained.")
        sys.exit(1)
    print("✅ Classifier loaded successfully.\n")

    # --- Collect test images ---
    random.seed(RANDOM_SEED)
    test_plan = {}  # category -> list of image paths

    for cat in categories:
        cat_dir = DATASET_DIR / cat
        if not cat_dir.exists():
            print(f"⚠️  Category folder missing: {cat_dir}")
            test_plan[cat] = []
            continue

        images = files_for("val", cat, DATASET_DIR)

        if len(images) > SAMPLES_PER_CATEGORY:
            images = random.sample(images, SAMPLES_PER_CATEGORY)
        elif len(images) == 0:
            print(f"⚠️  No images found in {cat_dir}")

        test_plan[cat] = sorted(images)

    total_images = sum(len(v) for v in test_plan.values())
    print(f"🖼️  Total test images: {total_images} ({SAMPLES_PER_CATEGORY}/category)\n")
    print("⏳ Starting OCR + Classification (this may take 15–30 minutes)...\n")

    # --- Run test ---
    results = []  # list of dicts
    per_category_correct = defaultdict(int)
    per_category_total = defaultdict(int)
    confusion = defaultdict(lambda: defaultdict(int))  # true -> predicted -> count

    start_time = time.time()

    for cat in tqdm(categories, desc="Categories", unit="cat"):
        images = test_plan[cat]
        for img_path in tqdm(images, desc=f"  {cat}", leave=False, unit="img"):
            # OCR
            text = ocr_image(str(img_path))
            if not text or len(text) < 10:
                results.append(
                    {
                        "true_category": cat,
                        "predicted_category": "OCR_FAILED",
                        "confidence": 0.0,
                        "correct": False,
                        "image": img_path.name,
                        "text_length": len(text) if text else 0,
                    }
                )
                per_category_total[cat] += 1
                confusion[cat]["OCR_FAILED"] += 1
                continue

            # Classify
            try:
                predicted, confidence = classifier.predict(text)
            except Exception as e:
                predicted, confidence = "ERROR", 0.0

            is_correct = predicted.lower() == cat.lower()
            results.append(
                {
                    "true_category": cat,
                    "predicted_category": predicted,
                    "confidence": round(confidence, 4),
                    "correct": is_correct,
                    "image": img_path.name,
                    "text_length": len(text),
                }
            )
            per_category_total[cat] += 1
            if is_correct:
                per_category_correct[cat] += 1
            confusion[cat][predicted] += 1

    elapsed = time.time() - start_time

    # --- Print results ---
    print("\n" + "=" * 70)
    print("  RESULTS")
    print("=" * 70 + "\n")

    # Per-category table
    print(f"{'Category':<25} {'Correct':>8} {'Total':>6} {'Accuracy':>10}")
    print("-" * 55)

    total_correct = 0
    total_tested = 0

    for cat in categories:
        correct = per_category_correct[cat]
        total = per_category_total[cat]
        acc = (correct / total * 100) if total > 0 else 0.0
        status = "✅" if acc >= 70 else "⚠️" if acc >= 50 else "❌"
        print(f"{status} {cat:<23} {correct:>8} {total:>6} {acc:>9.1f}%")
        total_correct += correct
        total_tested += total

    print("-" * 55)
    overall_acc = (total_correct / total_tested * 100) if total_tested > 0 else 0.0
    print(f"{'OVERALL':<25} {total_correct:>8} {total_tested:>6} {overall_acc:>9.1f}%")
    print()
    print(f"⏱️  Total time: {elapsed:.1f} seconds ({elapsed/60:.1f} minutes)")
    print()

    # --- Confusion summary (misclassifications only) ---
    print("=" * 70)
    print("  MISCLASSIFICATION DETAILS")
    print("=" * 70 + "\n")

    any_errors = False
    for cat in categories:
        misses = {
            pred: count
            for pred, count in confusion[cat].items()
            if pred.lower() != cat.lower() and count > 0
        }
        if misses:
            any_errors = True
            print(f"  {cat}:")
            for pred, count in sorted(misses.items(), key=lambda x: -x[1]):
                print(f"    → misclassified as '{pred}': {count}x")

    if not any_errors:
        print("  🎉 No misclassifications! Perfect accuracy.")

    print()

    # --- Save CSV ---
    with open(RESULTS_CSV, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "true_category",
                "predicted_category",
                "confidence",
                "correct",
                "image",
                "text_length",
            ],
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"📄 Detailed results saved to: {RESULTS_CSV}")
    print()

    # --- Final verdict ---
    if overall_acc >= 85:
        print("🟢 VERDICT: Model accuracy is GOOD (≥85%). Results are reliable.")
    elif overall_acc >= 70:
        print("🟡 VERDICT: Model accuracy is FAIR (70–85%). Some categories may need more training data.")
    else:
        print("🔴 VERDICT: Model accuracy is LOW (<70%). Consider retraining with more data.")


if __name__ == "__main__":
    main()
