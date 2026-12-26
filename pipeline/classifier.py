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

    Uses a fine-tuned RoBERTa model to classify documents into categories
    such as invoice, email, resume, memo, etc.
    """

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the classifier.

        Args:
            model_path: Path to the saved model directory. If None, uses config default.
        """
        self.model_path = model_path or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            _config["model"]["classifier_path"],
        )
        self.max_length = _config["model"].get("max_length", 256)
        self.review_threshold = _config["model"].get("review_threshold", 0.9)
        self.device = torch.device("cpu")

        self.model = None
        self.tokenizer = None
        self.label_map = {}
        self.id_to_label = {}
        self.is_loaded = False

        self._load_model()

    def _load_model(self):
        """Load the trained model, tokenizer, and label map."""
        try:
            # Check if model files exist
            if not os.path.exists(self.model_path):
                logger.warning(
                    f"Model directory not found: {self.model_path}. "
                    "Run the training script first."
                )
                return

            # Load label map
            label_map_path = os.path.join(self.model_path, "label_map.yaml")
            if os.path.exists(label_map_path):
                with open(label_map_path, "r") as f:
                    self.label_map = yaml.safe_load(f)
                self.id_to_label = {v: k for k, v in self.label_map.items()}
            else:
                logger.warning("label_map.yaml not found in model directory.")
                return

            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)

            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path
            )
            self.model.to(self.device)
            self.model.eval()

            self.is_loaded = True
            logger.info(
                f"Classifier loaded successfully with {len(self.label_map)} categories."
            )

        except Exception as e:
            logger.error(f"Failed to load classifier: {e}")
            self.is_loaded = False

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
        if not self.is_loaded:
            raise RuntimeError(
                "Classifier model not loaded. Please run the training script first."
            )

        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)

        # Get prediction
        predicted_id = torch.argmax(probabilities, dim=-1).item()
        confidence = probabilities[0][predicted_id].item()
        predicted_label = self.id_to_label.get(predicted_id, f"unknown_{predicted_id}")

        return predicted_label, confidence

    def predict_with_scores(self, text: str) -> Dict[str, float]:
        """
        Get classification scores for all categories.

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

        # Tokenize
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_length,
            truncation=True,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Inference
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.softmax(logits, dim=-1)

        # Build score dict
        scores = {}
        for idx in range(probabilities.shape[-1]):
            label = self.id_to_label.get(idx, f"unknown_{idx}")
            scores[label] = probabilities[0][idx].item()

        # Sort by score descending
        scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True))
        return scores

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
