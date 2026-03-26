"""
DocuMind AI - Model Training Script
Fine-tunes RoBERTa on document images from RVL-CDIP and Tobacco3482 datasets.

Usage:
    python train/train_classifier.py

Expected runtime: 2-3 hours on CPU for 1,575 images.
Output: Trained model saved to models/classifier/
"""

import os
import sys
import logging
import re
from pathlib import Path
from collections import Counter

import yaml
import torch
import numpy as np
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Project root
PROJECT_ROOT = Path(__file__).parent.parent

# Load config
config_path = PROJECT_ROOT / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dataset Class
# ---------------------------------------------------------------------------

class DocumentTextDataset(Dataset):
    """PyTorch dataset for tokenized document texts."""

    def __init__(self, texts, labels, tokenizer, max_length=256, augment=False):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]

        if self.augment:
            text = augment_text(text)

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }


# ---------------------------------------------------------------------------
# OCR Function
# ---------------------------------------------------------------------------

def ocr_image(image_path: str) -> str:
    """
    Extract text from an image using Tesseract OCR.

    Args:
        image_path: Path to the image file.

    Returns:
        Extracted text string.
    """
    import pytesseract

    tesseract_path = config.get("tesseract", {}).get("path", "/opt/homebrew/bin/tesseract")
    pytesseract.pytesseract.tesseract_cmd = tesseract_path

    try:
        img = Image.open(image_path)
        # Convert to RGB if necessary
        if img.mode != "RGB":
            img = img.convert("RGB")
        text = pytesseract.image_to_string(img)
        return clean_ocr_text(text.strip())
    except Exception as e:
        logger.warning(f"OCR failed for {image_path}: {e}")
        return ""


def clean_ocr_text(text: str) -> str:
    """
    Clean OCR-extracted text by removing noise and standardizing whitespace.
    """
    if not text:
        return ""
    
    # Remove control characters
    text = re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', text)
    
    # Remove repetitive characters (noise)
    text = re.sub(r'(.)\1{4,}', r'\1', text)
    
    # Replace multiple newlines/spaces
    text = re.sub(r'\n+', '\n', text)
    text = re.sub(r' +', ' ', text)
    
    # Remove common OCR artifacts (orphaned single chars)
    words = text.split()
    cleaned_words = [w for w in words if len(w) > 1 or w.lower() in ('a', 'i')]
    
    return " ".join(cleaned_words).strip()


def augment_text(text: str) -> str:
    """
    Perform simple text augmentation for training.
    """
    if not text:
        return ""
    
    import random
    sentences = text.split('.')
    if len(sentences) < 3:
        return text
    
    # Randomly shuffle sentences (excluding first and last if long)
    mid = sentences[1:-1]
    random.shuffle(mid)
    
    # Randomly drop 10% of sentences
    if len(mid) > 5:
        keep_count = int(len(mid) * 0.9)
        mid = random.sample(mid, keep_count)
        
    return ".".join([sentences[0]] + mid + [sentences[-1]]).strip()


# ---------------------------------------------------------------------------
# Data Loading
# ---------------------------------------------------------------------------

def load_dataset(dataset_path: str, samples_per_category: int = 75):
    """
    Load document images from dataset folders and OCR them.

    Args:
        dataset_path: Path to the DATASETS directory.
        samples_per_category: Maximum samples to load per category.

    Returns:
        Tuple of (texts, labels, label_map).
    """
    dataset_dir = Path(dataset_path)
    if not dataset_dir.exists():
        logger.error(f"Dataset directory not found: {dataset_dir}")
        sys.exit(1)

    # Get category folders
    categories = sorted([
        d.name for d in dataset_dir.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    ])

    if not categories:
        logger.error("No category folders found in dataset directory.")
        sys.exit(1)

    logger.info(f"Found {len(categories)} categories: {categories}")

    # Create label map
    label_map = {cat: idx for idx, cat in enumerate(categories)}

    texts = []
    labels = []

    image_extensions = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

    for category in tqdm(categories, desc="Processing categories"):
        cat_dir = dataset_dir / category
        image_files = [
            f for f in cat_dir.iterdir()
            if f.suffix.lower() in image_extensions
        ]

        # Limit samples (random subset for diversity)
        if len(image_files) > samples_per_category:
            import random
            random.seed(42)
            image_files = random.sample(image_files, samples_per_category)

        logger.info(f"  {category}: {len(image_files)} images")

        for img_path in tqdm(image_files, desc=f"  OCR: {category}", leave=False):
            text = ocr_image(str(img_path))
            if text and len(text) > 10:  # Skip nearly empty OCR results
                texts.append(text)
                labels.append(label_map[category])

    logger.info(f"Total samples loaded: {len(texts)}")
    return texts, labels, label_map


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model():
    """Main training function."""
    logger.info("=" * 60)
    logger.info("DocuMind AI - Document Classifier Training")
    logger.info("=" * 60)

    # Configuration
    model_name = "roberta-base"
    max_length = config["model"].get("max_length", 256)
    batch_size = config["model"].get("batch_size", 4)
    epochs = config["training"].get("epochs", 3)
    learning_rate = config["training"].get("learning_rate", 2e-5)
    train_split = config["training"].get("train_split", 0.8)
    samples_per_category = config["dataset"].get("samples_per_category", 75)
    dataset_path = PROJECT_ROOT / config["dataset"].get("path", "DATASETS")
    save_path = PROJECT_ROOT / config["model"].get("classifier_path", "models/classifier")

    logger.info(f"Model: {model_name}")
    logger.info(f"Max length: {max_length}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Epochs: {epochs}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info(f"Samples per category: {samples_per_category}")

    # Step 1: Load and OCR dataset
    logger.info("\n--- Step 1: Loading Dataset ---")
    texts, labels, label_map = load_dataset(str(dataset_path), samples_per_category)

    if not texts:
        logger.error("No texts extracted from dataset. Exiting.")
        sys.exit(1)

    num_labels = len(label_map)
    logger.info(f"Number of categories: {num_labels}")

    # Step 2: Train/Validation split
    logger.info("\n--- Step 2: Splitting Dataset ---")
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        texts, labels, test_size=1.0 - train_split, random_state=42, stratify=labels
    )
    logger.info(f"Training samples: {len(train_texts)}")
    logger.info(f"Validation samples: {len(val_texts)}")

    # Step 3: Load tokenizer and model
    logger.info("\n--- Step 3: Loading Model ---")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    device = torch.device("cpu")
    model.to(device)
    logger.info(f"Model loaded on: {device}")

    # Training flag checks
    use_augmentation = config["dataset"].get("augmentation", False)
    use_weighted_loss = config["training"].get("class_weighted_loss", False)

    # Step 4: Create datasets and dataloaders
    logger.info("\n--- Step 4: Creating DataLoaders ---")
    train_dataset = DocumentTextDataset(
        train_texts, train_labels, tokenizer, max_length, augment=use_augmentation
    )
    val_dataset = DocumentTextDataset(val_texts, val_labels, tokenizer, max_length)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    # Calculate class weights for imbalanced dataset
    class_weights = None
    if use_weighted_loss:
        counts = Counter(train_labels)
        weights = [1.0 / counts[i] for i in range(num_labels)]
        # Normalize weights
        sum_weights = sum(weights)
        class_weights = torch.tensor([w / sum_weights * num_labels for w in weights]).to(device)
        logger.info(f"Using class-weighted loss. Weights: {[f'{w:.2f}' for w in class_weights.tolist()]}")

    # No target content for Step 5, let's replace Step 5 content
    # Step 5: Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=0, num_training_steps=total_steps
    )

    # Set loss function
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights) if use_weighted_loss else torch.nn.CrossEntropyLoss()

    # Step 6: Training loop
    logger.info("\n--- Step 6: Training ---")
    best_val_accuracy = 0.0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}")

        for batch in progress_bar:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            loss = criterion(logits, batch_labels)
            loss.backward()
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            predictions = torch.argmax(outputs.logits, dim=-1)
            correct += (predictions == batch_labels).sum().item()
            total += batch_labels.size(0)

            progress_bar.set_postfix(
                {"loss": f"{loss.item():.4f}", "acc": f"{correct / total:.4f}"}
            )

        avg_loss = total_loss / len(train_loader)
        train_accuracy = correct / total
        logger.info(
            f"Epoch {epoch + 1} - Loss: {avg_loss:.4f}, "
            f"Train Accuracy: {train_accuracy:.4f}"
        )

        # Validation
        model.eval()
        val_predictions = []
        val_true = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                batch_labels = batch["labels"].to(device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                predictions = torch.argmax(outputs.logits, dim=-1)
                val_predictions.extend(predictions.cpu().numpy())
                val_true.extend(batch_labels.cpu().numpy())

        val_accuracy = accuracy_score(val_true, val_predictions)
        logger.info(f"Validation Accuracy: {val_accuracy:.4f}")

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            logger.info(f"New best accuracy! Saving model...")

            # Save model
            save_path.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(str(save_path))
            tokenizer.save_pretrained(str(save_path))

            # Save label map
            label_map_path = save_path / "label_map.yaml"
            with open(label_map_path, "w") as f:
                yaml.dump(label_map, f, default_flow_style=False)

            logger.info(f"Model saved to: {save_path}")

    # Step 7: Final evaluation
    logger.info("\n--- Step 7: Final Evaluation ---")
    id_to_label = {v: k for k, v in label_map.items()}
    target_names = [id_to_label[i] for i in range(num_labels)]

    report = classification_report(
        val_true, val_predictions, target_names=target_names
    )
    logger.info(f"\nClassification Report:\n{report}")
    logger.info(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    logger.info("\n✅ Training complete!")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    train_model()
