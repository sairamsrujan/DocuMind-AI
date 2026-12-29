"""
The locked test set.

splits.csv lists the images set aside for "val" and "test", plus images marked
"skip" that nobody should train on. Every other image in DATASETS is for training.

    train  teach the model
    val    compare ideas while you work, as often as you like
    test   the final exam: use it only to report a finished model's score
"""

import csv
import hashlib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "DATASETS"
SPLITS_FILE = Path(__file__).resolve().parent / "splits.csv"
IMAGE_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}

# The fingerprint of splits.csv. If the file changes, scores before and after
# the change can't be compared, so loading it fails.
LOCKED_SHA256 = "8541e9d08f42e55dd2acd1f66aa1e813263cffeb0233fc9064abb6431cc49d67"


def read_splits() -> list:
    """Return the rows of splits.csv, after checking it has not been changed."""
    data = SPLITS_FILE.read_bytes()
    if hashlib.sha256(data).hexdigest() != LOCKED_SHA256:
        raise RuntimeError(
            "evaluation/splits.csv has changed. The test set must stay the same, "
            "or old and new scores can't be compared. Restore it with git."
        )
    return list(csv.DictReader(data.decode("utf-8").splitlines()))


def files_for(split: str, category: str, dataset_dir: Path = DATASET_DIR) -> list:
    """List the images of one document type that belong to "train", "val" or "test"."""
    folder = Path(dataset_dir) / category
    rows = [row for row in read_splits() if row["category"] == category]

    if split == "train":
        set_aside = {row["file"] for row in rows}
        return sorted(
            f for f in folder.iterdir()
            if f.suffix.lower() in IMAGE_EXTENSIONS and f.name not in set_aside
        )
    if split in ("val", "test"):
        files = [folder / row["file"] for row in rows if row["split"] == split]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} {split} images are missing from {folder}, "
                f"for example {missing[0]}"
            )
        return files
    raise ValueError(f"Unknown split: {split}. Use train, val or test.")
