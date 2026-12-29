"""
Choose the images used for validation and testing, and write splits.csv.

This was run once. The result is locked: see splits.py. Running it again is only
for checking how the file was made, so it refuses to overwrite splits.csv.

    python -m evaluation.make_splits --out /tmp/check.csv

Rules:
  1. An image in the original training pool is never used, so the first DocuMind
     model can be scored fairly too.
  2. An image is not used if a copy of it is in the training pool, or is filed
     under another document type.
  3. Copies of a chosen image are marked "skip", so nobody trains on them.
"""

import argparse
import csv
import functools
import hashlib
import random
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter

from evaluation.splits import DATASET_DIR, IMAGE_EXTENSIONS, SPLITS_FILE

SEED = 2026
TEST_PER_TYPE = 100
VAL_PER_TYPE = 100
# "Report" has only 265 images, and 200 of them were in the original pool.
SMALL_TYPES = {"Report": (45, 20)}

WIDTH, HEIGHT = 128, 164
MARGIN = 0.08          # ignore page edges: scan borders look alike on every page
MAX_SHIFT = 12         # pixels a copy may be moved by at this size
CLOSEST = 30           # how many lookalikes to compare in detail
ALIKE = 0.75           # a rough score worth a sharper look
SAME_PAGE = 0.50       # a sharp score that means the same page, not just the same layout

DEVICE = (
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)


def original_training_pool(folder: Path) -> set:
    """The images train_classifier.py picked from before the test set existed."""
    files = [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS]
    if len(files) <= 200:
        return set(files)
    random.seed(42)
    return set(random.sample(files, 200))


def read_image(path: str):
    """Return the md5 of a file and a small, slightly blurred copy of the page."""
    md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
    try:
        page = Image.open(path).convert("L")
    except Exception:
        return md5, None
    page = crop_margins(page).resize((WIDTH, HEIGHT), Image.BOX).filter(ImageFilter.GaussianBlur(1))
    return md5, np.asarray(page, dtype=np.uint8)


def normalise(pages: np.ndarray, device) -> torch.Tensor:
    """Remove brightness and contrast differences between scans."""
    x = torch.from_numpy(np.ascontiguousarray(pages)).to(device).float()
    x = x - x.mean((1, 2), keepdim=True)
    return x / (x.flatten(1).norm(dim=1)[:, None, None] + 1e-3)


def find_lookalikes(pages: np.ndarray, wanted: list) -> dict:
    """For each wanted image, return [(similarity, other_index), ...], best first."""
    device = DEVICE
    found = {}
    for start in range(0, len(wanted), 256):
        batch = wanted[start:start + 256]
        query = normalise(pages[batch], device)

        # Step 1: a quick comparison with every image
        best = torch.full((len(batch), CLOSEST + 1), -1.0, device=device)
        index = torch.zeros((len(batch), CLOSEST + 1), dtype=torch.long, device=device)
        # Blur more, so a copy that moved a little still scores well here
        small = torch.nn.functional.avg_pool2d(query[:, None], 4).flatten(1)
        small = small / (small.norm(dim=1, keepdim=True) + 1e-6)
        for s in range(0, len(pages), 4096):
            block = normalise(pages[s:s + 4096], device)
            block = torch.nn.functional.avg_pool2d(block[:, None], 4).flatten(1)
            block = block / (block.norm(dim=1, keepdim=True) + 1e-6)
            scores = small @ block.T
            merged = torch.cat([best, scores], 1)
            where = torch.cat([index, torch.arange(s, s + len(block), device=device).expand(len(batch), -1)], 1)
            best, order = merged.topk(CLOSEST + 1, dim=1)
            index = where.gather(1, order)

        # Step 2: a careful comparison of the closest ones, trying small shifts
        index = index.cpu().numpy()
        query_f = torch.fft.rfft2(query)
        for row, image in enumerate(batch):
            others = [int(i) for i in index[row] if i != image][:CLOSEST]
            other_f = torch.fft.rfft2(normalise(pages[others], device))
            match = torch.fft.irfft2(query_f[row] * other_f.conj(), s=(HEIGHT, WIDTH))
            near = torch.cat([match[:, :MAX_SHIFT + 1], match[:, -MAX_SHIFT:]], 1)
            near = torch.cat([near[:, :, :MAX_SHIFT + 1], near[:, :, -MAX_SHIFT:]], 2)
            scores = near.flatten(1).max(1).values.cpu().tolist()
            found[image] = sorted(zip(scores, others), reverse=True)
    return found


def crop_margins(page: Image.Image) -> Image.Image:
    w, h = page.size
    return page.crop((int(w * MARGIN), int(h * MARGIN), int(w * (1 - MARGIN)), int(h * (1 - MARGIN))))


@functools.lru_cache(maxsize=512)
def sharp_page(path: str) -> torch.Tensor:
    """A larger copy of the page with shading removed, ready for comparing print."""
    page = crop_margins(Image.open(path).convert("L")).resize((512, 656), Image.BILINEAR)
    x = torch.from_numpy(np.array(page, dtype=np.float32)).to(DEVICE)
    shading = torch.nn.functional.avg_pool2d(x[None, None], 31, 1, 15, count_include_pad=False)
    x = x - shading[0, 0]
    return torch.fft.rfft2(x / (x.norm() + 1e-3))


def is_same_page(a: Path, b: Path) -> bool:
    """Compare the print itself, allowing the page to have moved a little."""
    match = torch.fft.irfft2(sharp_page(str(a)) * sharp_page(str(b)).conj(), s=(656, 512))
    s = MAX_SHIFT * 4
    corners = (match[:s, :s], match[-s:, :s], match[:s, -s:], match[-s:, -s:])
    return max(float(c.max()) for c in corners) >= SAME_PAGE


def choose(files: list, md5s: list, pages: np.ndarray) -> list:
    """Return the rows of splits.csv."""
    types = [f.parent.name for f in files]
    by_type = defaultdict(list)
    for i, name in enumerate(types):
        by_type[name].append(i)
    pool = set()
    for name in by_type:
        pool |= {str(f) for f in original_training_pool(DATASET_DIR / name)}
    same_file = defaultdict(list)
    for i, md5 in enumerate(md5s):
        same_file[md5].append(i)

    rows, taken = [], {}
    rng = random.Random(SEED)
    for name in sorted(by_type):
        n_test, n_val = SMALL_TYPES.get(name, (TEST_PER_TYPE, VAL_PER_TYPE))
        options = [
            i for i in by_type[name]
            if str(files[i]) not in pool and pages[i].any() and len(same_file[md5s[i]]) == 1
        ]
        rng.shuffle(options)
        goal, chosen, position = n_test + n_val, [], 0
        while len(chosen) < goal and position < len(options):
            batch = options[position:position + goal]
            position += goal
            lookalikes = find_lookalikes(pages, batch)
            for i in batch:
                if len(chosen) == goal or i in taken:
                    continue
                copies = [
                    j for score, j in lookalikes[i]
                    if score >= ALIKE and is_same_page(files[i], files[j])
                ]
                if any(types[j] != name or str(files[j]) in pool or j in taken for j in copies):
                    continue
                chosen.append(i)
                taken[i] = "test" if len(chosen) <= n_test else "val"
                for j in copies:
                    taken[j] = "skip"
                    rows.append(("skip", j, f"copy of {files[i].name}"))
        rows += [(taken[i], i, "") for i in chosen]
        print(f"  {name:15s} test {min(n_test, len(chosen))}, val {max(0, len(chosen) - n_test)}")

    # Pages filed under several types, such as "IMAGE NOT AVAILABLE ONLINE"
    for group in same_file.values():
        if len({types[i] for i in group}) > 1:
            rows += [("skip", i, "same file under several types") for i in group]

    return sorted(
        (split, types[i], files[i].name, md5s[i], reason) for split, i, reason in rows
    )


def load_images() -> tuple:
    files = sorted(f for f in DATASET_DIR.rglob("*") if f.suffix.lower() in IMAGE_EXTENSIONS)
    md5s = []
    pages = np.zeros((len(files), HEIGHT, WIDTH), dtype=np.uint8)
    with Pool(8) as workers:
        for i, (md5, page) in enumerate(workers.imap(read_image, map(str, files), chunksize=64)):
            md5s.append(md5)
            if page is not None:
                pages[i] = page
    return files, md5s, pages


def main():
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    args.add_argument("--out", type=Path, default=SPLITS_FILE)
    out = args.parse_args().out
    if out.exists():
        raise SystemExit(f"{out} already exists. The test set is locked, so it is not replaced.")

    files, md5s, pages = load_images()
    print(f"{len(files)} images read")
    rows = choose(files, md5s, pages)
    with open(out, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["split", "category", "file", "md5", "note"])
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
