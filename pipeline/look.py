"""
DocuMind AI - Page Look Module
Guesses the type of a document from how its page looks.

The text models only know the words. A small picture model also sees the layout:
handwriting, tables, big headlines and photos. It helps most on pages with little
or badly read text. It is a DINOv2 model, trained by train/train_look.py.
"""

import json
import os
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import Dinov2Config, Dinov2Model

# The training pages were shrunk to this size, and every page must be treated alike
_STORED = (336, 448)
# Pages higher than this are shrunk first, so a sharp scan looks like any other.
# Otherwise the model could learn the scanner instead of the document.
_SAME_SHARPNESS = 1000

_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def same_sharpness(img: Image.Image) -> Image.Image:
    """A grey copy of a page, not sharper than the training pages."""
    img = img.convert("L")
    if img.height > _SAME_SHARPNESS:
        width = max(1, round(img.width * _SAME_SHARPNESS / img.height))
        img = img.resize((width, _SAME_SHARPNESS), Image.BOX)
    return img


def shrink(img: Image.Image) -> Image.Image:
    """Make the small grey copy of a page that the model learns from."""
    return same_sharpness(img).resize(_STORED, Image.BILINEAR)


def _has_dust(grey: Image.Image) -> bool:
    """True if there is a small dark dot anywhere with a wide empty space around it.

    Old scans nearly always have some. Pages made on a computer have none.
    """
    if grey.height > _SAME_SHARPNESS:
        grey = grey.resize((max(1, round(grey.width * _SAME_SHARPNESS / grey.height)), _SAME_SHARPNESS), Image.BOX)
    dark = np.pad(np.asarray(grey) < 235, 14)
    sums = np.pad(dark.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))

    def count_within(reach: int) -> np.ndarray:
        """How many dark pixels there are around each pixel of the page."""
        side, cut = 2 * reach + 1, 14 - reach
        count = sums[side:, side:] - sums[:-side, side:] - sums[side:, :-side] + sums[:-side, :-side]
        return count[cut:cut + grey.height, cut:cut + grey.width]

    near, wide = count_within(2), count_within(14)
    return bool((dark[14:-14, 14:-14] & (near == wide) & (wide <= 12)).any())


def is_familiar(img: Image.Image) -> bool:
    """True if a page looks like the ones the model learned from: old black and white scans.

    It has never seen a photo, a coloured page, a modern grey scan, whose white is a
    little uneven, or a spotless page from a computer. In tests its opinion on those
    was mostly wrong, and sometimes very sure.
    """
    width = min(img.width, 900)
    small = img.convert("RGB").resize((width, max(1, round(img.height * width / img.width))), Image.NEAREST)
    pixels = np.asarray(small).astype(np.int16)
    grey = pixels.mean(axis=2)
    coloured = ((pixels.max(axis=2) - pixels.min(axis=2)) > 25).mean()
    light = grey[grey >= 200]
    uneven = (light < 253).mean() if light.size else 0
    return bool(not 5 < np.median(grey) < 250  # some old scans are mostly black
                and coloured < 0.01 and uneven < 0.25 and _has_dust(img.convert("L")))


class PageModel(torch.nn.Module):
    """DINOv2 with one layer on top that picks the type."""

    def __init__(self, body: Dinov2Model, types: int):
        super().__init__()
        self.body = body
        self.head = torch.nn.Linear(2 * body.config.hidden_size, types)

    def forward(self, pictures: torch.Tensor) -> torch.Tensor:
        parts = self.body(pixel_values=pictures).last_hidden_state
        return self.head(torch.cat([parts[:, 0], parts[:, 1:].mean(1)], -1))


def prepare(pages: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """Turn grey pages, from 0 to 255, into what the model expects."""
    pages = pages[:, None].float() / 255
    if pages.shape[-2:] != (height, width):
        pages = F.interpolate(pages, (height, width), mode="bilinear", antialias=False)
    return (pages.expand(-1, 3, -1, -1) - _MEAN.to(pages.device)) / _STD.to(pages.device)


def mix(words: torch.Tensor, looks: torch.Tensor, weights) -> torch.Tensor:
    """Combine what the words and the look say about each type. Both are scores from 0 to 1.

    The scores are multiplied, so both must agree for a type to come out on top. The
    weights were chosen so that "90% sure" really means right 9 times out of 10.
    """
    return torch.softmax(weights[0] * torch.log(words + 1e-6) + weights[1] * torch.log(looks + 1e-6), -1)


def fit_mix(words: torch.Tensor, looks: torch.Tensor, right: torch.Tensor) -> Tuple[float, float]:
    """Find the two weights for mix(), from pages where the right type is known."""
    weights = torch.tensor([0.5, 0.5], dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights], max_iter=60)

    def loss():
        optimizer.zero_grad()
        value = F.nll_loss(torch.log(mix(words.double(), looks.double(), weights)), right)
        value.backward()
        return value

    optimizer.step(loss)
    return tuple(round(value, 3) for value in weights.tolist())


class LookClassifier:
    """The trained picture model, ready to use."""

    def __init__(self, path: str):
        from safetensors.torch import load_file

        with open(os.path.join(path, "config.json"), encoding="utf-8") as f:
            config = json.load(f)
        with open(os.path.join(path, "label_map.yaml"), encoding="utf-8") as f:
            self.label_map = yaml.safe_load(f)
        self.names = {number: name for name, number in self.label_map.items()}
        self.weights = config["words_weight"], config["look_weight"]
        self.model = self._build(config)
        weights = load_file(os.path.join(path, "model.safetensors"))
        self.model.load_state_dict({name: value.float() for name, value in weights.items()})
        self.model.eval()

    def _build(self, config: dict) -> torch.nn.Module:
        """The model as config.json describes it, before its numbers are loaded."""
        self.size = config["height"], config["width"]
        return PageModel(Dinov2Model(Dinov2Config(**config["body"])), len(self.names))

    def _logits(self, page: Image.Image) -> torch.Tensor:
        return self.model(prepare(torch.from_numpy(np.array(shrink(page)))[None], *self.size))

    def mix(self, words: Dict[str, float], looks: Dict[str, float]) -> Dict[str, float]:
        """Combine the scores of the other models with those of this one."""
        names = list(words)
        both = mix(torch.tensor([words[n] for n in names]), torch.tensor([looks[n] for n in names]), self.weights)
        return dict(zip(names, both.tolist()))

    knows = staticmethod(is_familiar)

    def scores(self, page: Image.Image) -> Dict[str, float]:
        """How likely each type is for a page, from 0 to 1."""
        with torch.no_grad():
            found = torch.softmax(self._logits(page), -1)[0]
        return {self.names[i]: score for i, score in enumerate(found.tolist())}
