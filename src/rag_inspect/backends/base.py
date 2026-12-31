"""Base backend interface for RAG-Inspect.

Defines the abstract base class that all LLM backends
must implement. This enables pluggable backends
(Ollama, NLI, cloud providers) while keeping the
core SDK model-agnostic.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional


class BackendBase(ABC):
    """Abstract base class for LLM backends.

    All backends must implement these methods to be
    compatible with the RAG-Inspect diagnostic engine.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the backend name (e.g., 'ollama', 'nli')."""
        ...

    @property
    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backend is ready to use."""
        ...

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
    ) -> str:
        """Generate a text response from the model.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            The generated response text.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        ...

    @abstractmethod
    def verify_claim(
        self,
        claim: str,
        context: str,
    ) -> bool:
        """Verify whether a claim is supported by context.

        Args:
            claim: The claim to verify.
            context: The context to verify against.

        Returns:
            True if the claim is supported by the context.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        ...

    @abstractmethod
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

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        ...

    @abstractmethod
    def extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text.

        Args:
            text: The text to extract claims from.

        Returns:
            A list of claim strings.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        ...

    @abstractmethod
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Similarity score between 0.0 and 1.0.
        """
        ...
