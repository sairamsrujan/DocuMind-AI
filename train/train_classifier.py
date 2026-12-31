"""
DocuMind AI - Model Training Script
Fine-tunes RoBERTa on document images from RVL-CDIP and Tobacco3482 datasets.

Usage:
    python train/train_classifier.py                          # first model
    python train/train_classifier.py --out models/candidate   # try a new one

Uses the GPU when there is one (Apple, NVIDIA), otherwise the CPU.
An existing model is never overwritten: score the new one first with
    python -m evaluation.evaluate --model models/candidate --name "what changed"
"""

import argparse
import csv
import os
import random
import sys
import logging
from pathlib import Path

# On a Mac, make the GPU give back unused memory early. Without this it can fill
# the whole memory and training becomes many times slower. Must be set before torch.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")
from collections import Counter

import yaml
import torch
from tqdm import tqdm
from sklearn.metrics import balanced_accuracy_score, classification_report
from torch.utils.data import DataLoader, Dataset, Sampler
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
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import read_files
from evaluation.labels import right_type
from evaluation.splits import files_for

# Load config
config_path = PROJECT_ROOT / "config.yaml"
with open(config_path, "r") as f:
    config = yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Dataset Class
# ---------------------------------------------------------------------------

class DocumentTextDataset(Dataset):
    """Document texts and their labels."""

    def __init__(self, texts, labels, augment=False):
        self.texts = texts
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        return (augment_text(text) if self.augment else text), self.labels[idx]


class SimilarLengthSampler(Sampler):
    """Random order, but with texts of similar length next to each other.

    A batch is as long as its longest text, so this avoids wasted work.
    """

    def __init__(self, texts, batch_size):
        self.lengths = [len(t) for t in texts]
        self.batch_size = batch_size

    def __len__(self):
        return len(self.lengths)

    def __iter__(self):
        order = random.sample(range(len(self.lengths)), len(self.lengths))
        group = self.batch_size * 50
        batches = []
        for start in range(0, len(order), group):
            part = sorted(order[start:start + group], key=lambda i: self.lengths[i])
            batches += [part[i:i + self.batch_size] for i in range(0, len(part), self.batch_size)]
        random.shuffle(batches)
        return iter([i for batch in batches for i in batch])


def make_collate(tokenizer, max_length):
    """Turn a list of (text, label) into model inputs.

    Batches are padded to one of a few lengths. Many different lengths would
    make a Mac's GPU keep memory for each one.
    """
    lengths = [n for n in (128, 256) if n < max_length] + [max_length]

    def collate(items):
        texts, labels = zip(*items)
        tokens = tokenizer(list(texts), max_length=max_length, truncation=True)
        longest = max(len(ids) for ids in tokens["input_ids"])
        batch = tokenizer.pad(
            tokens, padding="max_length", return_tensors="pt",
            max_length=next(n for n in lengths if n >= longest),
        )
        return batch["input_ids"], batch["attention_mask"], torch.tensor(labels)

    return collate


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Augmentation
# ---------------------------------------------------------------------------

def augment_text(text: str) -> str:
    """
    Perform simple text augmentation for training.
    """
    if not text:
        return ""
    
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

def load_dataset(dataset_path: str, samples_per_category: int = 75, split: str = "train"):
    """
    Load document images from dataset folders and read their text.

    The text is exactly what the app would read, so the model trains on the
    same kind of input it gets in real use. The locked test images are never returned for training. See evaluation/splits.py.

    Args:
        dataset_path: Path to the DATASETS directory.
        samples_per_category: Maximum samples to load per category.
        split: "train", "val" or "test".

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
    files = []
    file_labels = []

    for category in categories:
        image_files = files_for(split, category, dataset_dir)

        # Limit samples (random subset for diversity)
        if split == "train" and len(image_files) > samples_per_category:
            random.seed(42)
            image_files = random.sample(image_files, samples_per_category)

        logger.info(f"  {category}: {len(image_files)} images")
        # Some pages are in the wrong folder, and some have no clear type. See evaluation/labels.py.
        types = {file: right_type(file) for file in image_files}
        files += [file for file in image_files if types[file] in label_map]
        file_labels += [label_map[types[file]] for file in image_files if types[file] in label_map]

    for text, label in zip(read_files(files, older_is_fine=split == "train"), file_labels):
        # Nearly empty pages teach nothing, but they still count when scoring
        if split != "train" or len(text.strip()) > 10:
            texts.append(text)
            labels.append(label)

    logger.info(f"Total samples loaded: {len(texts)}")
    return texts, labels, label_map


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_model(out: Path = None, epochs: int = None):
    """Main training function. Saves the best model to `out`."""
    logger.info("=" * 60)
    logger.info("DocuMind AI - Document Classifier Training")
    logger.info("=" * 60)

    # Configuration
    model_name = "roberta-base"
    max_length = config["model"].get("max_length", 256)
    batch_size = config["model"].get("batch_size", 4)
    epochs = epochs or config["training"].get("epochs", 3)
    learning_rate = config["training"].get("learning_rate", 2e-5)
    samples_per_category = config["dataset"].get("samples_per_category", 75)
    dataset_path = PROJECT_ROOT / config["dataset"].get("path", "DATASETS")
    save_path = PROJECT_ROOT / (out or config["model"].get("classifier_path", "models/classifier"))
    if (save_path / "model.safetensors").exists():
        raise SystemExit(
            f"There is already a model in {save_path}, and it will not be overwritten. "
            "Choose another folder, for example: --out models/candidate"
        )

    random.seed(42)
    torch.manual_seed(42)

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

    # Step 2: Load the fixed validation set (the test set is never used here)
    logger.info("\n--- Step 2: Loading Validation Set ---")
    train_texts, train_labels = texts, labels
    val_texts, val_labels, _ = load_dataset(
        str(dataset_path), samples_per_category, split="val"
    )
    logger.info(f"Training samples: {len(train_texts)}")
    logger.info(f"Validation samples: {len(val_texts)}")

    # Step 3: Load tokenizer and model
    logger.info("\n--- Step 3: Loading Model ---")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=num_labels
    )
    device = pick_device()
    model.to(device)
    logger.info(f"Model loaded on: {device}")

    # Training flag checks
    use_augmentation = config["dataset"].get("augmentation", False)
    use_weighted_loss = config["training"].get("class_weighted_loss", False)

    # Step 4: Create datasets and dataloaders
    logger.info("\n--- Step 4: Creating DataLoaders ---")
    train_dataset = DocumentTextDataset(train_texts, train_labels, augment=use_augmentation)
    val_dataset = DocumentTextDataset(val_texts, val_labels)
    collate = make_collate(tokenizer, max_length)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, collate_fn=collate,
        sampler=SimilarLengthSampler(train_texts, batch_size),
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size * 2, collate_fn=collate)

    # Calculate class weights for imbalanced dataset
    class_weights = None
    if use_weighted_loss:
        counts = Counter(train_labels)
        weights = [1.0 / counts[i] for i in range(num_labels)]
        # Normalize weights
        sum_weights = sum(weights)
        class_weights = torch.tensor([w / sum_weights * num_labels for w in weights]).to(device)
        logger.info(f"Using class-weighted loss. Weights: {[f'{w:.2f}' for w in class_weights.tolist()]}")

    # Step 5: Optimizer and scheduler
    optimizer = AdamW(model.parameters(), lr=learning_rate)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )

    # Set loss function
    criterion = torch.nn.CrossEntropyLoss(weight=class_weights) if use_weighted_loss else torch.nn.CrossEntropyLoss()

    # Step 6: Training loop
    logger.info("\n--- Step 6: Training ---")
    best_val_accuracy = 0.0
    best_predictions = []
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", mininterval=5)

        for batch in progress_bar:
            input_ids, attention_mask, batch_labels = (x.to(device) for x in batch)

            optimizer.zero_grad()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            logits = outputs.logits
            loss = criterion(logits, batch_labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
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
                input_ids, attention_mask, batch_labels = (x.to(device) for x in batch)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                )
                predictions = torch.argmax(outputs.logits, dim=-1)
                val_predictions.extend(predictions.cpu().numpy())
                val_true.extend(batch_labels.cpu().numpy())

        # The average over document types, the same score as evaluation.evaluate
        val_accuracy = balanced_accuracy_score(val_true, val_predictions)
        logger.info(f"Validation Accuracy: {val_accuracy:.4f}")
        history.append([epoch + 1, f"{avg_loss:.4f}", f"{train_accuracy:.4f}", f"{val_accuracy:.4f}"])

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_predictions = val_predictions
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

    # Keep the real numbers for each epoch next to the model
    with open(save_path / "training_history.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "loss", "train_accuracy", "val_accuracy"])
        writer.writerows(history)

    # Step 7: Report on the best epoch, which is the one that was saved
    logger.info("\n--- Step 7: Final Evaluation ---")
    id_to_label = {v: k for k, v in label_map.items()}
    target_names = [id_to_label[i] for i in range(num_labels)]

    report = classification_report(
        val_true, best_predictions, target_names=target_names, zero_division=0
    )
    logger.info(f"\nClassification Report:\n{report}")
    logger.info(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    logger.info("\n✅ Training complete!")
    logger.info(
        f'Next: python -m evaluation.evaluate --model {save_path} --name "what you changed"'
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, help="folder for the new model")
    parser.add_argument("--epochs", type=int, help="how often to go through the images (default: config.yaml)")
    args = parser.parse_args()
    train_model(args.out, args.epochs)
