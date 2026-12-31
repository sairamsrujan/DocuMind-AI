"""
Make pipeline/known_pages.npz: about 1,150 known pages as numbers.

    python train/make_known_pages.py

The user's own types are learned by comparing the user's examples with these pages (see
pipeline/learning.py). They are up to 60 old scans of each type, with corrected labels,
whose text training has read already, and the modern pages marked "learn". Only numbers
are kept, not the pages. Run train/train_siglip.py first: it saves what SigLIP sees.
"""

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import CACHE_DIR, CACHE_VERSION, _md5
from pipeline.learning import KNOWN_PAGES, SEARCH_MODEL, _unit
from pipeline.rag import load_local_embedding_model
from train.train_siglip import CACHE, choose_pages

PER_TYPE = 60


def small(rows: np.ndarray) -> np.ndarray:
    """Numbers from -1 to 1 in one byte each."""
    return np.round(rows * 127).astype(np.int8)


def main():
    saved = {}
    for version in range(1, CACHE_VERSION + 1):
        path = CACHE_DIR / f"ocr-{version}.jsonl"
        if path.exists():
            with open(path, encoding="utf-8") as f:
                saved.update(json.loads(line) for line in f)
    texts, pictures = [], []
    pages = choose_pages(500)
    for part, most in (("train", PER_TYPE), ("learn", 10 ** 6)):
        seen, taken = np.load(CACHE / f"seen-{part}.npy", mmap_mode="r"), {}
        for number, (file, name) in enumerate(pages[part]):
            text = saved.get(_md5(file)) if taken.get(name, 0) < most else None
            if text is not None:
                taken[name] = taken.get(name, 0) + 1
                texts.append(text[:6000])
                pictures.append(np.array(seen[number]))
    model = load_local_embedding_model(SEARCH_MODEL).to("cpu").float()
    meanings = model.encode(texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    pictures, half = np.array(pictures, np.float32), pictures[0].shape[0] // 2
    text_average, picture_average = meanings.mean(0), pictures.mean(0)
    seen = pictures - picture_average
    np.savez_compressed(KNOWN_PAGES, text=small(_unit(meanings - text_average)),
                        picture=small(np.concatenate([_unit(seen[:, :half]), _unit(seen[:, half:])], 1)),
                        text_average=text_average.astype(np.float32), picture_average=picture_average.astype(np.float32))
    print(f"{len(texts)} pages, {KNOWN_PAGES.stat().st_size / 1e6:.1f} MB in {KNOWN_PAGES}")


if __name__ == "__main__":
    main()
