"""
DocuMind AI - SigLIP Module
Guesses the type of a document from its picture, on old scans, modern pages and photos.

SigLIP 2 is a picture model by Google (Apache 2.0). It has seen so many pictures that it
stays as it is. Only one layer on top was taught our document types, by
train/train_siglip.py. Its scores are mixed with those of the rest of the app.
"""

import json
import os
from typing import Dict

import numpy as np
import torch
from PIL import Image
from transformers import SiglipVisionConfig, SiglipVisionModel

from .look import LookClassifier, same_sharpness

SIDE = 512  # the pages are made square, as the model expects


def shrink(page: Image.Image) -> np.ndarray:
    """The small grey copy of a page that the model looks at."""
    return np.asarray(same_sharpness(page).resize((SIDE, SIDE), Image.BILINEAR))


class SiglipModel(torch.nn.Module):
    """SigLIP 2 with one layer on top that picks the type."""

    def __init__(self, body: SiglipVisionModel, types: int):
        super().__init__()
        self.body = body
        self.head = torch.nn.Linear(2 * body.config.hidden_size, types)

    def see(self, pages: torch.Tensor) -> torch.Tensor:
        """What the model sees on grey pages from 0 to 255: a list of numbers for each page."""
        numbers = next(self.body.parameters())
        pictures = (pages.to(numbers.device, numbers.dtype) / 127.5 - 1)[:, None].expand(-1, 3, -1, -1)
        seen = self.body(pixel_values=pictures)
        return torch.cat([seen.pooler_output.float(), seen.last_hidden_state.float().mean(1)], -1)

    def forward(self, pages: torch.Tensor) -> torch.Tensor:
        return self.head(self.see(pages))


class SiglipClassifier(LookClassifier):
    """The trained model, ready to use. It works for every kind of page."""

    def _build(self, config: dict) -> SiglipModel:
        return SiglipModel(SiglipVisionModel(SiglipVisionConfig(**config["body"])), len(self.names))

    def _logits(self, page: Image.Image) -> torch.Tensor:
        return self.model(torch.from_numpy(shrink(page).copy())[None])

    def knows(self, page: Image.Image) -> bool:
        return True
