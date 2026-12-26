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

logger = logging.getLogger(__name__)

# Load configuration
_config_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "config.yaml")
with open(_config_path, "r") as f:
    _config = yaml.safe_load(f)


class DocumentClassifier:
    """
    RoBERTa-based document classifier for 15 document categories.

    Uses fine-tuned RoBERTa to classify documents into categories such as
    invoice, email, resume, memo, etc. When config.yaml names a second model,
    both read the document and their scores are averaged.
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
            names = [_config["model"]["classifier_path"], _config["model"].get("second_classifier_path")]
            self.model_paths = [os.path.join(root, name) for name in names if name]
        self.max_length = _config["model"].get("max_length", 256)
        self.review_threshold = _config["model"].get("review_threshold", 0.9)
        self.device = torch.device("cpu")

        self.models = []  # one (tokenizer, model, label names) for each model in use
        self.label_map = {}
        self.is_loaded = False

        self._load_model()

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

    def _load_one(self, path: str):
        """Load the tokenizer, model and label names from one folder."""
        label_map_path = os.path.join(path, "label_map.yaml")
        if not os.path.exists(label_map_path):
            logger.warning(f"No trained model in {path}. Run the training script first.")
            return None

        with open(label_map_path, "r") as f:
            label_map = yaml.safe_load(f)
        if self.models and set(label_map) != set(self.label_map):
            logger.warning(f"The model in {path} knows different document types, so it is not used.")
            return None

        tokenizer = AutoTokenizer.from_pretrained(path)
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.to(self.device)
        model.eval()

        self.label_map = self.label_map or label_map
        return tokenizer, model, {v: k for k, v in label_map.items()}

    def predict(self, text: str) -> Tuple[str, float]:
        """
        Classify a document text.

        Args:
            text: The document text to classify.

        Returns:
            Tuple of (predicted_category, confidence_score).

        Raises:
            RuntimeError: If the model is not loaded.
        """
        return next(iter(self.predict_with_scores(text).items()))

    def predict_with_scores(self, text: str) -> Dict[str, float]:
        """
        Get classification scores for all categories, highest first.

        Args:
            text: The document text to classify.

        Returns:
            Dictionary mapping category names to confidence scores.

        Raises:
            RuntimeError: If the model is not loaded.
        """
        if not self.is_loaded:
            raise RuntimeError(
                "Classifier model not loaded. Please run the training script first."
            )

        scores = dict.fromkeys(self.label_map, 0.0)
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
                scores[names[i]] += probability / len(self.models)

        return dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))

    def needs_review(self, confidence: float) -> bool:
        """True when the user should check the document type."""
        return confidence < self.review_threshold

    def get_categories(self) -> List[str]:
        """
        Get list of available classification categories.

        Returns:
            List of category names.
        """
        if self.label_map:
            return list(self.label_map.keys())
        return []
