"""
DocuMind AI - Document Classifier Module
RoBERTa-based document classification into 15 categories.
"""

import os
import logging
from typing import Tuple, List, Dict, Optional

import torch
import yaml
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from . import clues
from .computer import find_mode

logger = logging.getLogger(__name__)

# Load configuration
_config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
with open(_config_path, "r") as f:
    _config = yaml.safe_load(f)


def _is_english(text: str) -> bool:
    """False if most of the letters are not from A to Z, as in Hindi or Telugu."""
    letters = [letter for letter in text if letter.isalpha()]
    return sum(letter.isascii() for letter in letters) >= len(letters) / 2


class DocumentClassifier:
    """
    RoBERTa-based document classifier for 15 document categories.

    Uses fine-tuned RoBERTa to classify documents into categories such as
    invoice, email, resume, memo, etc. When config.yaml names a second model,
    both read the document and their scores are averaged. If the document is a scan or
    a photo, two more models look at the page itself: a small one that only knows old
    scans, and SigLIP, which knows all kinds of pages.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the classifier.

        Args:
            model_path: Use only the model in this folder. If None, uses the
                models named in config.yaml.
        """
        root = os.path.dirname(os.path.dirname(__file__))
        if model_path:
            self.model_paths = [model_path]
        else:
            names = [_config["model"]["classifier_path"]]
            if find_mode(_config) == "better":
                names.append(_config["model"].get("second_classifier_path"))
            self.model_paths = [os.path.join(root, name) for name in names if name]
        self.max_length = _config["model"].get("max_length", 256)
        self.review_threshold = _config["model"].get("review_threshold", 0.9)
        self.device = torch.device("cpu")

        self.models = []  # one (tokenizer, model, label names) for each model in use
        self.label_map = {}
        self.is_loaded = False

        self._load_model()

        # For Hindi, Telugu and other languages. Loaded when the first such page comes.
        self.meaning_path = None if model_path else _config["model"].get("other_languages_path")
        self._meaning = None

        # The models that look at the page. They only help the others.
        self.look = self.siglip = None
        if self.is_loaded and not model_path:
            if _config["model"].get("look_path"):
                from .look import LookClassifier

                self.look = self._load_eyes(LookClassifier, os.path.join(root, _config["model"]["look_path"]))
            if _config["model"].get("siglip_path"):
                from .siglip import SiglipClassifier

                self.siglip = self._load_eyes(SiglipClassifier, os.path.join(root, _config["model"]["siglip_path"]))

        # What the user corrected. It is shared by everything that sorts on this computer.
        self.learned = None
        folder = None if model_path else (_config.get("learning") or {}).get("folder")
        if self.is_loaded and folder:
            from .learning import Learned

            self.learned = Learned(os.path.join(root, folder), list(self.label_map))

    def _load_model(self):
        """Load every model that is present. One is enough to work."""
        found = []
        for path in self.model_paths:
            try:
                loaded = self._load_one(path)
            except Exception as e:
                logger.error(f"Failed to load classifier from {path}: {e}")
                continue
            if loaded:
                found.append(path)
                self.models.append(loaded)

        self.model_paths = found
        self.is_loaded = bool(self.models)
        if self.is_loaded:
            logger.info(
                f"Classifier loaded with {len(self.models)} model(s) and "
                f"{len(self.label_map)} categories."
            )

    def _other_language(self, text: str) -> Optional[Dict[str, float]]:
        """The scores for a text that is not English, or None if that can't be judged here."""
        if self._meaning is None and self.meaning_path:
            path = os.path.join(os.path.dirname(os.path.dirname(__file__)), self.meaning_path)
            try:
                from .meaning import MeaningClassifier

                self._meaning = MeaningClassifier(path)
            except Exception as e:  # not trained, or the embedding model isn't on this computer
                logger.info(f"Documents in other languages can't be sorted here: {e}")
                self.meaning_path = None
        if self._meaning is None:
            return None
        scores = self._meaning.scores(text)
        return {name: scores.get(name, 0.0) for name in self.label_map}

    def _load_eyes(self, kind, path: str):
        """Load a model that looks at the page. None if it isn't there or knows other types."""
        if not os.path.exists(os.path.join(path, "model.safetensors")):
            return None
        try:
            with open(os.path.join(path, "label_map.yaml"), encoding="utf-8") as f:
                known = yaml.safe_load(f)
            if set(known) != set(self.label_map):
                logger.warning(f"The model in {path} knows different document types, so it is not used.")
                return None
            loaded = kind(path)
        except Exception as e:
            logger.error(f"Failed to load the page model from {path}: {e}")
            return None
        self.model_paths = [*self.model_paths, path]
        return loaded

    def _load_one(self, path: str):
        """Load the tokenizer, model and label names from one folder."""
        label_map_path = os.path.join(path, "label_map.yaml")
        if not os.path.exists(label_map_path):
            logger.warning(f"No trained model in {path}. Run the training script first.")
            return None

        with open(label_map_path, "r") as f:
            label_map = yaml.safe_load(f)
        if self.label_map and set(label_map) != set(self.label_map):
            logger.warning(f"The model in {path} knows different document types, so it is not used.")
            return None

        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.to(self.device).float()  # published models are stored with half the digits
        model.eval()

        self.label_map = self.label_map or label_map
        return tokenizer, model, {v: k for k, v in label_map.items()}

    def predict(self, text: str, page=None, metadata: Optional[dict] = None) -> Tuple[str, float]:
        """
        Classify a document.

        Args:
            text: The document text to classify.
            page: The first page as a PIL picture, if the document is a scan.
            metadata: What the parser found out about the file, such as its pages.

        Returns:
            Tuple of (predicted_category, confidence_score).

        Raises:
            RuntimeError: If the model is not loaded.
        """
        return next(iter(self.predict_with_scores(text, page, metadata).items()))

    def _read(self, texts: List[str]) -> Dict[str, float]:
        """The average scores of the text models for some texts."""
        scores = dict.fromkeys(self.label_map, 0.0)
        for text in texts:
            for tokenizer, model, names in self.models:
                inputs = tokenizer(
                    text,
                    return_tensors="pt",
                    max_length=self.max_length,
                    truncation=True,
                    padding=True,
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    probabilities = torch.softmax(model(**inputs).logits, dim=-1)[0]
                for i, probability in enumerate(probabilities.tolist()):
                    scores[names[i]] += probability / len(self.models) / len(texts)
        return scores

    def _by_words_and_look(self, text: str, page, metadata: Optional[dict], is_english: bool, seen=None) -> Dict[str, float]:
        """The scores of the text models, together with what the page looks like."""
        is_old_scan = page is not None and self.look is not None and self.look.knows(page)
        if page is not None and self.look and (not is_english or len(text.strip()) <= 10):
            looks = self.look.scores(page)  # the words don't help
            scores = {name: looks[name] for name in self.label_map}
            is_guess = not is_english or not is_old_scan
        elif is_old_scan:
            scores = self.look.mix(self._read([text]), self.look.scores(page))
            is_guess = False
        else:
            scores = self._read(clues.parts_to_read(text, metadata))
            is_guess = not is_english
        if is_guess:
            scores = {name: score / 2 + 0.5 / len(scores) for name, score in scores.items()}
        if seen is not None:
            scores = self.siglip.mix(scores, self.siglip.judge(seen))
        return scores

    def predict_with_scores(self, text: str, page=None, metadata: Optional[dict] = None) -> Dict[str, float]:
        """
        Get classification scores for all categories, highest first.

        Args:
            text: The document text to classify.
            page: The first page as a PIL picture, if the document is a scan.
            metadata: What the parser found out about the file, such as its pages.

        Returns:
            Dictionary mapping category names to confidence scores.

        Raises:
            RuntimeError: If the model is not loaded.
        """
        if not self.is_loaded:
            raise RuntimeError(
                "Classifier model not loaded. Please run the training script first."
            )

        scores = None
        is_english = _is_english(text)  # the text models only learned from English
        if not is_english:
            scores = self._other_language(text)
        seen = self._see(page, is_english)
        if scores is None:
            scores = self._by_words_and_look(text, page, metadata, is_english, seen)

        known = clues.type_from_file(text, metadata)
        if known in scores:
            scores = {name: (1 - clues.SURE) * score + clues.SURE * (name == known) for name, score in scores.items()}

        if self.learned and is_english:  # the search model behind it only knows English
            scores = self.learned.apply(scores, text, seen)

        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def _see(self, page, is_english: bool):
        """What SigLIP sees on a page. It was not tested with other languages."""
        return self.siglip.see(page) if page is not None and self.siglip and is_english else None

    def learn(self, name: str, text: str, page=None, file: str = "") -> str:
        """
        Remember a document as an example of a type, for documents like it.

        Args:
            name: One of the known types, or a new one of the user's own.
            text, page: The same as for predict().
            file: The file name, so that the user recognises the example.

        Returns:
            The name of the type as it is saved.

        Raises:
            ValueError: If it can't be learned, with a message for the user.
        """
        if self.learned is None:
            raise ValueError("Learning is turned off in config.yaml.")
        if not _is_english(text):
            raise ValueError("Only English documents can be remembered so far.")
        return self.learned.add(name, text, self._see(page, True), file)

    def needs_review(self, confidence: float) -> bool:
        """True when the user should check the document type."""
        return confidence < self.review_threshold

    def get_categories(self) -> List[str]:
        """
        Get list of available classification categories.

        Returns:
            List of category names.
        """
        return [*self.label_map, *(self.learned.own_types if self.learned else [])]
