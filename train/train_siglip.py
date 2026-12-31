"""
DocuMind AI - SigLIP Training Script
Teaches our document types to SigLIP 2, a picture model by Google.

    python train/train_siglip.py --out models/siglip_new

The first run downloads the model (1.5 GB, Apache 2.0). It stays as it is. Only one
layer on top is trained, on old scans with corrected labels and on the real modern pages
marked "learn" (see evaluation/evaluate_modern.py). Then two weights are chosen on the
practice pages, which say how much SigLIP and the rest of the app count. The locked pages
are never used.

Looking at the pages takes about 25 minutes on a Mac with an M4 chip. What the model sees
is kept in evaluation/.cache, so another run takes a few minutes.
"""

import argparse
import json
import logging
import os
import random
import sys
from multiprocessing import Pool
from pathlib import Path

# On a Mac, make the GPU give back unused memory early. Must be set before torch.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

import numpy as np
import torch
import yaml
from PIL import Image
from safetensors.torch import save_file
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import SiglipVisionConfig, SiglipVisionModel

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import categories, read_files
from evaluation.evaluate_modern import pages_for
from evaluation.labels import right_type
from evaluation.splits import files_for
from pipeline.look import fit_mix
from pipeline.parser import first_page_picture
from pipeline.siglip import SIDE, SiglipModel, shrink

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_MODEL = "google/siglip2-base-patch16-512"  # Apache 2.0 licence
CACHE = PROJECT_ROOT / "evaluation" / ".cache" / "siglip"
BATCH_SIZE = 16
MODERN_COUNTS = 10  # there are few modern pages, so each counts as much as ten old scans
STRENGTH = 0.01     # how closely the layer follows the training pages


def choose_pages(per_type: int) -> dict:
    """{"train": [(file, type), ...], ...}. Old scans have their right type, see evaluation/labels.py."""
    found = {name: [] for name in categories()}
    for name in categories():
        for file in files_for("train", name):
            if right_type(file):
                found[right_type(file)].append(str(file))
    chance = random.Random(42)
    train = [(file, name) for name in found
             for file in chance.sample(sorted(found[name]), min(per_type, len(found[name])))]
    chance.shuffle(train)
    val = [(str(file), right_type(file)) for name in categories() for file in files_for("val", name) if right_type(file)]
    modern = {part: [(str(file), file.parent.name) for file in pages_for(part)] for part in ("learn", "check")}
    return {"train": train, "val": val, **modern}


def _small_page(path: str) -> np.ndarray:
    try:
        with Image.open(path) as img:
            return shrink(img)
    except OSError as e:
        logger.warning(f"Could not open {path}: {e}")
        return np.full((SIDE, SIDE), 255, np.uint8)


def look_at(files: list, name: str, model: SiglipModel) -> np.ndarray:
    """What the model sees on each page. It is saved, and used again for the same pages."""
    saved, listing = CACHE / f"seen-{name}.npy", CACHE / f"seen-{name}.json"
    if listing.exists() and json.loads(listing.read_text()) == files:
        return np.load(saved)
    CACHE.mkdir(parents=True, exist_ok=True)
    seen = []
    with Pool(max(1, (os.cpu_count() or 2) // 2)) as pool, torch.no_grad():
        for start in range(0, len(files), 30 * BATCH_SIZE):
            pages = torch.from_numpy(np.stack(pool.map(_small_page, files[start:start + 30 * BATCH_SIZE], chunksize=8)))
            seen += [model.see(batch).cpu().numpy() for batch in pages.split(BATCH_SIZE)]
            logger.info(f"Looked at {start + len(pages)} of {len(files)} pages ({name})")
    np.save(saved, np.concatenate(seen))
    listing.write_text(json.dumps(files))
    return np.concatenate(seen)


def teach(model: SiglipModel, seen: np.ndarray, types: np.ndarray, count_as: np.ndarray):
    """Train the layer on top."""
    scale = StandardScaler().fit(seen)
    layer = LogisticRegression(C=STRENGTH, max_iter=400).fit(scale.transform(seen), types, sample_weight=count_as)
    weights = layer.coef_ / scale.scale_  # so that the pages don't have to be scaled later
    model.head.weight.data = torch.from_numpy(weights).float()
    model.head.bias.data = torch.from_numpy(layer.intercept_ - weights @ scale.mean_).float()


def rest_of_the_app(files: list, names: list) -> torch.Tensor:
    """The scores of the app without SigLIP."""
    from pipeline.classifier import DocumentClassifier

    logger.info("Reading the practice pages with the rest of the app. This takes several minutes ...")
    classifier = DocumentClassifier()
    classifier.siglip = classifier.learned = None
    said = [classifier.predict_with_scores(text, first_page_picture(Path(file).read_bytes(), file))
            for file, text in zip(files, read_files([Path(file) for file in files]))]
    return torch.tensor([[scores[name] for name in names] for scores in said])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="models/siglip_new", help="folder for the new model")
    parser.add_argument("--base", default=BASE_MODEL, help="the picture model, or a folder with it")
    parser.add_argument("--per-type", type=int, default=500, help="old scans of each type to learn from")
    args = parser.parse_args()
    out = PROJECT_ROOT / args.out
    if (out / "model.safetensors").exists():
        raise SystemExit(f"There is already a model in {out}, and it will not be overwritten. Choose another folder.")

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    names = categories()
    body = SiglipVisionModel.from_pretrained(args.base, config=SiglipVisionConfig.from_pretrained(args.base))
    model = SiglipModel(body.to(device, torch.float32 if device == "cpu" else torch.float16), len(names)).eval()

    pages = choose_pages(args.per_type)
    seen = {part: look_at([file for file, _ in found], part, model) for part, found in pages.items()}
    types = {part: np.array([names.index(name) for _, name in found]) for part, found in pages.items()}
    teach(model, np.concatenate([seen["train"], seen["learn"]]), np.concatenate([types["train"], types["learn"]]),
          np.repeat([1.0, MODERN_COUNTS], [len(seen["train"]), len(seen["learn"])]))

    practice = pages["check"] + pages["val"]
    with torch.no_grad():
        looks = torch.softmax(model.head.cpu()(torch.from_numpy(np.concatenate([seen["check"], seen["val"]]))), -1)
    right = torch.from_numpy(np.concatenate([types["check"], types["val"]]))
    logger.info(f"SigLIP alone: {(looks.argmax(1) == right).float().mean():.1%} of the practice pages right")
    weights = fit_mix(rest_of_the_app([file for file, _ in practice], names), looks, right)

    out.mkdir(parents=True, exist_ok=True)
    save_file({name: value.half().cpu().contiguous() for name, value in model.state_dict().items()},
              str(out / "model.safetensors"))
    settings = {key: getattr(body.config, key) for key in ("hidden_size", "intermediate_size", "num_hidden_layers",
                "num_attention_heads", "num_channels", "image_size", "patch_size", "hidden_act", "layer_norm_eps")}
    (out / "config.json").write_text(json.dumps({
        "words_weight": weights[0], "look_weight": weights[1], "body": settings}, indent=2))
    (out / "label_map.yaml").write_text(yaml.safe_dump({name: number for number, name in enumerate(names)}))
    logger.info(f"Done. The rest of the app counts {weights[0]}, SigLIP {weights[1]}. The model is in {out}")


if __name__ == "__main__":
    main()
