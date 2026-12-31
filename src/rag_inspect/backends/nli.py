"""NLI (Natural Language Inference) backend for RAG-Inspect.

Uses a local NLI model (via transformers or a local server)
to classify claims as entailed, contradicted, or neutral
with respect to retrieved context.
"""

from __future__ import annotations

from typing import List, Optional

from rag_inspect.backends.base import BackendBase


class NLIBackend(BackendBase):
    """Backend using a local NLI model for claim classification.

    Uses the transformers library with a pre-trained NLI model
    (e.g., facebook/bart-large-mnli) to classify claims.
    Falls back to deterministic matching when no model is available.
    """

    SUPPORTED_MODELS = [
        "facebook/bart-large-mnli",
        "MoritzLaurer/deberta-v3-large-factually-grounded-nli",
        "cross-encoder/nli-deberta-v3-base",
    ]

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: str = "cpu",
    ) -> None:
        """Initialize the NLI backend.

        Args:
            model_name: HuggingFace model name to use.
            device: Device to run inference on ('cpu' or 'cuda').
        """
        self._model_name = model_name or self.SUPPORTED_MODELS[0]
        self._device = device
        self._pipeline = None
        self._loaded = False

    @property
    def name(self) -> str:
        """Return the backend name."""
        return "nli"

    @property
    def is_available(self) -> bool:
        """Check if the NLI model is loaded."""
        try:
            self._load_model()
            return self._pipeline is not None
        except Exception:
            return False

    def _load_model(self) -> None:
        """Load the NLI model pipeline."""
        if self._loaded:
            return
        try:
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                pipeline,
            )
            tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            model = AutoModelForSequenceClassification.from_pretrained(
                self._model_name
            )
            self._pipeline = pipeline(
                "text-classification",
                model=model,
                tokenizer=tokenizer,
                device=0 if self._device == "cuda" else -1,
            )
            self._loaded = True
        except ImportError:
            self._pipeline = None
        except Exception:
            self._pipeline = None

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
    ) -> str:
        """Generate a response using NLI model.

        This backend is not designed for general generation.
        Returns a placeholder response.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            A placeholder response.
        """
        return f"NLI backend does not support general generation. Prompt: {prompt[:100]}"

    def verify_claim(
        self,
        claim: str,
        context: str,
    ) -> bool:
        """Verify whether a claim is entailed by context.

        Args:
            claim: The claim to verify.
            context: The context to verify against.

        Returns:
            True if the claim is entailed by the context.
        """
        classification = self.classify_evidence(claim, context)
        return classification == "supported"

    def classify_evidence(
        self,
        claim: str,
        context: str,
    ) -> str:
        """Classify evidence for a claim against context.

        Args:
            claim: The claim to classify.
            context: The context to classify against.

        Returns:
            One of: 'supported', 'contradicted', 'insufficient'.
        """
        if not self.is_available:
            # Fallback to deterministic matching
            return self._deterministic_classify(claim, context)

        try:
            result = self._pipeline(context, claim, truncation=True)
            labels = result[0]["label"]
            score = result[0]["score"]

            if labels == "ENTAILMENT" and score > 0.5:
                return "supported"
            elif labels == "CONTRADICTION" and score > 0.5:
                return "contradicted"
            else:
                return "insufficient"
        except Exception:
            return self._deterministic_classify(claim, context)

    def extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text.

        This backend does not support claim extraction.
        Returns a list with the full text as a single claim.

        Args:
            text: The text to extract claims from.

        Returns:
            A list containing the full text as one claim.
        """
        return [text.strip()] if text and text.strip() else []

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute similarity using NLI confidence scores.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Similarity score between 0.0 and 1.0.
        """
        if not self.is_available:
            return 0.0

        try:
            result = self._pipeline(text1, text2, truncation=True)
            if result[0]["label"] == "ENTAILMENT":
                return result[0]["score"]
            elif result[0]["label"] == "CONTRADICTION":
                return 1.0 - result[0]["score"]
            else:
                return 0.5
        except Exception:
            return 0.0

    @staticmethod
    def _deterministic_classify(claim: str, context: str) -> str:
        """Fallback deterministic classification.

        Uses simple word overlap to classify.

        Args:
            claim: The claim to classify.
            context: The context to classify against.

        Returns:
            One of: 'supported', 'contradicted', 'insufficient'.
        """
        claim_words = set(claim.lower().split())
        context_words = set(context.lower().split())

        # Check for contradiction keywords
        contradiction_keywords = {
            "not", "no", "never", "incorrect", "false",
            "wrong", "error", "mistake", "fail", "failed",
        }
        if claim_words & contradiction_keywords:
            return "contradicted"

        # Check word overlap
        if claim_words and context_words:
            overlap = len(claim_words & context_words)
            total = len(claim_words | context_words)
            if total > 0 and overlap / total > 0.3:
                return "supported"

        return "insufficient"
