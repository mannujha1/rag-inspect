"""Unit tests for Claim Extraction (Phase 2)."""

import pytest

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_inspect.analyzers.claims import ClaimExtractor
from rag_inspect.models import Claim


class TestClaimExtractor:
    """Tests for ClaimExtractor."""

    def setup_method(self) -> None:
        """Create a ClaimExtractor instance for each test."""
        self.extractor = ClaimExtractor()

    def test_extract_claims_from_text(self) -> None:
        """Test extracting claims from a simple text."""
        text = "RAG is a technique. It uses retrieval. The model generates text."
        claims = self.extractor.extract_claims(text)
        assert len(claims) >= 1
        assert all(isinstance(c, Claim) for c in claims)

    def test_extract_claims_empty_text(self) -> None:
        """Test extracting claims from empty text."""
        claims = self.extractor.extract_claims("")
        assert claims == []

    def test_extract_claims_none_text(self) -> None:
        """Test extracting claims from None."""
        claims = self.extractor.extract_claims(None)  # type: ignore
        assert claims == []

    def test_extract_claims_whitespace_only(self) -> None:
        """Test extracting claims from whitespace-only text."""
        claims = self.extractor.extract_claims("   ")
        assert claims == []

    def test_extract_claims_with_provenance(self) -> None:
        """Test extracting claims with provenance tracking."""
        text = "RAG stands for Retrieval-Augmented Generation."
        claims = self.extractor.extract_claims_with_provenance(
            text, source="doc1"
        )
        assert len(claims) >= 1
        assert claims[0].provenance == "doc1"

    def test_extract_numerical_claims(self) -> None:
        """Test extracting claims containing numerical values."""
        text = "The system has 5 components. It processes 100 requests per second."
        claims = self.extractor.extract_numerical_claims(text)
        assert len(claims) >= 1
        for claim in claims:
            assert self.extractor._contains_numbers(claim.text)

    def test_extract_claims_from_context(self) -> None:
        """Test extracting claims from multiple context documents."""
        documents = [
            "Document one content here.",
            "Document two content here.",
        ]
        claims = self.extractor.extract_claims_from_context(documents)
        assert len(claims) >= 1
        for claim in claims:
            assert claim.provenance is not None

    def test_contains_numbers_true(self) -> None:
        """Test _contains_numbers returns True for numeric text."""
        assert self.extractor._contains_numbers("There are 5 items") is True

    def test_contains_numbers_false(self) -> None:
        """Test _contains_numbers returns False for non-numeric text."""
        assert self.extractor._contains_numbers("No numbers here") is False

    def test_extract_claims_min_length_filter(self) -> None:
        """Test that short claims are filtered out."""
        text = "A B C D E F G."  # Very short fragments
        claims = self.extractor.extract_claims(text)
        for claim in claims:
            assert len(claim.text) > 10
