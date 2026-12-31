"""
DocuMind AI - Page Look Training Script
Teaches a small picture model (DINOv2) to guess the type from how a page looks.

    python train/train_look.py --out models/look_new

Every finished round is saved. Run the same command again to go on after a stop.
The locked test images are never used. Afterwards, set `look_path` in config.yaml
and score it with:  python -m evaluation.evaluate --name "what changed"
"""

import argparse
import json
import logging
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

# On a Mac, make the GPU give back unused memory early. Must be set before torch.
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.6")

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from safetensors.torch import save_file
from transformers import Dinov2Model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.evaluate import categories, read_texts
from evaluation.labels import right_type
from evaluation.splits import DATASET_DIR, files_for
from pipeline.look import PageModel, fit_mix, prepare, shrink

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(message)s")
logger = logging.getLogger(__name__)

BASE_MODEL = "facebook/dinov2-small"  # Apache 2.0 licence
HEIGHT, WIDTH = 336, 252              # both must be multiples of 14
BATCH_SIZE = 16
FROZEN_LAYERS = 4                     # the first layers stay as they are, which is faster
CACHE = PROJECT_ROOT / "evaluation" / ".cache"


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def _small_page(path: str) -> np.ndarray:
    try:
        with Image.open(path) as img:
            return np.asarray(shrink(img))
    except OSError as e:
        logger.warning(f"Could not open {path}: {e}")
        return np.asarray(shrink(Image.new("L", (100, 100), 255)))


def load_pages(split: str, names: list, per_type: int) -> tuple:
    """Return small grey copies of the pages of a split, and the number of each type.

    The copies are saved in evaluation/.cache, about 150 KB for each page (5 GB in
    all). They can be deleted after training.
    """
    files, labels = [], []
    random.seed(42)
    for name in names:
        found = files_for(split, name)
        if split == "train" and len(found) > per_type:
            found = random.sample(found, per_type)
        # Some pages are in the wrong folder, and some have no clear type. See evaluation/labels.py.
        for file in found:
            if right_type(file):
                files.append(str(file))
                labels.append(names.index(right_type(file)))

    CACHE.mkdir(exist_ok=True)
    saved, listing = CACHE / f"pages-{split}.npy", CACHE / f"pages-{split}.json"
    if not (listing.exists() and json.loads(listing.read_text()) == files):
        listing.unlink(missing_ok=True)
        logger.info(f"Making small copies of {len(files)} pages ...")
        first = _small_page(files[0])
        pages = np.lib.format.open_memmap(saved, mode="w+", dtype=np.uint8, shape=(len(files), *first.shape))
        with Pool(max(1, (os.cpu_count() or 2) // 2)) as pool:
            for i, page in enumerate(pool.imap(_small_page, files, chunksize=32)):
                pages[i] = page
        pages.flush()
        listing.write_text(json.dumps(files))
    return np.load(saved, mmap_mode="r"), np.array(labels)


def vary(pages: torch.Tensor) -> torch.Tensor:
    """Move, zoom and tilt pages a little, and change their contrast and sharpness.

    The model then learns the document and not the scanner.
    """
    count = len(pages)
    change = torch.rand(count, 5) * 2 - 1
    tilt, wide, high = change[:, 0] * 0.05, 1 + change[:, 1] * 0.1, 1 + change[:, 2] * 0.1
    move = torch.stack([
        torch.stack([wide * torch.cos(tilt), -torch.sin(tilt), change[:, 3] * 0.08], 1),
        torch.stack([torch.sin(tilt), high * torch.cos(tilt), change[:, 4] * 0.08], 1),
    ], 1)
    grid = F.affine_grid(move, (count, 1, HEIGHT, WIDTH), align_corners=False).to(pages.device)
    # Turned to black on white and back, so that the new edges become white
    x = 1 - F.grid_sample(1 - pages[:, None].float() / 255, grid, align_corners=False)
    if random.random() < 0.4:
        x = F.avg_pool2d(F.pad(x, (1, 1, 1, 1), mode="replicate"), 3, 1)
    contrast = torch.rand(count, 1, 1, 1, device=pages.device) * 0.5 + 0.75
    return (1 - (1 - x) * contrast).clamp(0, 1)[:, 0] * 255


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def make_optimizer(model: PageModel):
    """The new top layer learns fastest, and each layer below a little slower."""
    last = model.body.config.num_hidden_layers + 1

    def depth(name: str) -> int:
        if "layer." in name:
            return int(name.split("layer.")[1].split(".")[0]) + 1
        return last if name.startswith("layernorm") else 0

    groups = {}
    for name, weights in model.body.named_parameters():
        if "mask_token" in name or depth(name) <= FROZEN_LAYERS:
            weights.requires_grad_(False)
        else:
            groups.setdefault(depth(name), []).append(weights)
    return torch.optim.AdamW(
        [{"params": model.head.parameters(), "lr": 7e-4}]
        + [{"params": weights, "lr": 1e-4 * 0.75 ** (last - level)} for level, weights in groups.items()],
        weight_decay=0.05,
    )


def look_at(model, pages, device) -> torch.Tensor:
    """The scores of every type for each page."""
    model.eval()
    found = []
    with torch.no_grad():
        for i in range(0, len(pages), 32):
            batch = torch.from_numpy(np.array(pages[i:i + 32])).to(device)
            found.append(torch.softmax(model(prepare(batch, HEIGHT, WIDTH)).float(), -1).cpu())
    return torch.cat(found)


def accuracy(scores: torch.Tensor, labels: np.ndarray) -> float:
    """The average over document types, as in evaluation.evaluate."""
    right = scores.argmax(-1).numpy() == labels
    return float(np.mean([right[labels == number].mean() for number in np.unique(labels)]))


def weigh(looks: torch.Tensor, labels: np.ndarray, names: list) -> tuple:
    """How much the words and the look should count, tried out on the practice pages."""
    from pipeline.classifier import DocumentClassifier

    logger.info("Reading the practice pages with the text models. This takes several minutes ...")
    classifier = DocumentClassifier()
    classifier.look = classifier.learned = None
    said = [classifier.predict_with_scores(text) for folder, file, text in read_texts("val")
            if right_type(DATASET_DIR / folder / file)]
    words = torch.tensor([[scores[name] for name in names] for scores in said])
    return fit_mix(words, looks, torch.from_numpy(labels))


def save(model: PageModel, out: Path, names: list):
    """Save the model the way pipeline/look.py reads it."""
    save_file({name: value.half().cpu().contiguous() for name, value in model.state_dict().items()},
              str(out / "model.safetensors"))
    body = {key: value for key, value in model.body.config.to_dict().items()
            if key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "mlp_ratio", "image_size",
                       "patch_size", "num_channels", "qkv_bias", "layerscale_value", "use_swiglu_ffn", "layer_norm_eps")}
    (out / "config.json").write_text(json.dumps({
        "height": HEIGHT, "width": WIDTH, "words_weight": 0.5, "look_weight": 0.5, "body": body}, indent=2))
    (out / "label_map.yaml").write_text(yaml.safe_dump({name: number for number, name in enumerate(names)}))


def train(out: Path, epochs: int, per_type: int, limit: int = None):
    if (out / "model.safetensors").exists() and not (out / "resume.pt").exists():
        raise SystemExit(f"There is already a model in {out}, and it will not be overwritten. Choose another folder.")
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "mps":  # stop with an error instead of filling the whole memory
        torch.mps.set_per_process_memory_fraction(0.45)
    torch.manual_seed(42)
    np.random.seed(42)

    names = categories()
    pages, labels = load_pages("train", names, per_type)
    val_pages, val_labels = load_pages("val", names, per_type)

    model = PageModel(Dinov2Model.from_pretrained(BASE_MODEL), len(names)).to(device)
    optimizer = make_optimizer(model)
    counts = np.bincount(labels, minlength=len(names))
    weights = torch.tensor((counts.max() / counts) ** 0.5, dtype=torch.float32, device=device)
    steps = min(len(pages) // BATCH_SIZE, limit or len(pages))
    first, best = 0, 0.0
    if (out / "resume.pt").exists():
        saved = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first, best = saved["round"], saved["best"]
        logger.info(f"Going on after round {first}")
    # Start slowly, and then learn less and less
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, last_epoch=first * steps - 1, lr_lambda=lambda step: min(1, (step + 1) / (steps * epochs * 0.05))
        * 0.5 * (1 + math.cos(math.pi * min(1, step / (steps * epochs)))))

    for number in range(first + 1, epochs + 1):
        model.train()
        order, total, started = np.random.permutation(len(pages)), 0.0, time.time()
        for step in range(steps):
            chosen = np.sort(order[step * BATCH_SIZE:(step + 1) * BATCH_SIZE])
            batch = vary(torch.from_numpy(np.array(pages[chosen])).to(device))
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device != "cpu"):
                guess = model(prepare(batch, HEIGHT, WIDTH))
            loss = F.cross_entropy(guess.float(), torch.from_numpy(labels[chosen]).to(device),
                                   weight=weights / weights.mean(), label_smoothing=0.05)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            total += loss.detach()
            if (step + 1) % 200 == 0:
                logger.info(f"Round {number}/{epochs}, {step + 1} of {steps} steps, loss {float(total) / (step + 1):.3f}, "
                            f"{(time.time() - started) / 60:.0f} min")
        looks = look_at(model, val_pages, device)
        score = accuracy(looks, val_labels)
        logger.info(f"Round {number}: {score:.1%} right on the practice pages")
        if score > best:
            best = score
            save(model, out, names)
            torch.save(looks, out / "looks.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "round": number, "best": best},
                   out / "resume.new")
        os.replace(out / "resume.new", out / "resume.pt")
    config = json.loads((out / "config.json").read_text())
    config["words_weight"], config["look_weight"] = weigh(torch.load(out / "looks.pt"), val_labels, names)
    (out / "config.json").write_text(json.dumps(config, indent=2))
    for name in ("resume.pt", "looks.pt"):
        (out / name).unlink()
    logger.info(f"Done. The best round was {best:.1%} right. The model is in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="models/look_new", help="folder for the new model")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--per-type", type=int, default=2500, help="pages of each type to learn from")
    parser.add_argument("--limit", type=int, help="only this many steps per round, to try the script")
    args = parser.parse_args()
    train(PROJECT_ROOT / args.out, args.epochs, args.per_type, args.limit)
