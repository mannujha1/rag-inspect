"""Claim extraction from generated responses.

Extracts factual claims from text using sentence
splitting and pattern matching. A more sophisticated
extractor using an LLM will be added in a later phase.
"""

from __future__ import annotations

import re
from typing import List, Optional

from rag_inspect.models import Claim


class ClaimExtractor:
    """Extract factual claims from text.

    Uses sentence boundary detection to split text
    into individual claims.
    """

    def extract_claims(self, text: str) -> List[Claim]:
        """Extract factual claims from the given text.

        Args:
            text: The text to extract claims from.

        Returns:
            A list of Claim objects representing individual
            factual statements.
        """
        if not text or not text.strip():
            return []

        # Split on sentence-ending punctuation
        sentences = re.split(r'(?<=[.!?])\s+', text)
        claims = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 10:  # Skip very short fragments
                claims.append(Claim(text=sentence))
        return claims

    def extract_claims_with_provenance(
        self,
        text: str,
        source: str = "unknown",
    ) -> List[Claim]:
        """Extract claims with provenance tracking.

        Args:
            text: The text to extract claims from.
            source: The source document identifier.

        Returns:
            A list of Claim objects with provenance set.
        """
        claims = self.extract_claims(text)
        for claim in claims:
            claim.provenance = source
        return claims

    def extract_numerical_claims(self, text: str) -> List[Claim]:
        """Extract claims containing numerical values.

        Args:
            text: The text to extract claims from.

        Returns:
            A list of Claim objects containing numerical data.
        """
        claims = self.extract_claims(text)
        numerical_claims = []
        for claim in claims:
            if self._contains_numbers(claim.text):
                numerical_claims.append(claim)
        return numerical_claims

    @staticmethod
    def _contains_numbers(text: str) -> bool:
        """Check if text contains numerical values."""
        return bool(re.search(r'\d+', text))

    def extract_claims_from_context(
        self,
        documents: List[str],
    ) -> List[Claim]:
        """Extract claims from a list of context documents.

        Args:
            documents: List of context document texts.

        Returns:
            A list of Claim objects with provenance set.
        """
        all_claims = []
        for i, doc in enumerate(documents):
            claims = self.extract_claims(doc)
            for claim in claims:
                claim.provenance = f"document_{i}"
            all_claims.extend(claims)
        return all_claims
