"""Unit tests for Evidence Verification (Phase 3)."""

import pytest

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_inspect.analyzers.evidence_verifier import EvidenceVerifier
from rag_inspect.models import (
    Claim,
    ClaimVerification,
    EvidenceType,
    RetrievedContext,
    RetrievedDocument,
)


class TestEvidenceVerifier:
    """Tests for EvidenceVerifier."""

    def setup_method(self) -> None:
        """Create an EvidenceVerifier instance for each test."""
        self.verifier = EvidenceVerifier()

    def test_verify_claim_supported(self) -> None:
        """Test verifying a supported claim."""
        claim = Claim(text="RAG uses retrieval.")
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="RAG uses retrieval to fetch context.",
                    score=0.9,
                ),
            ],
        )
        # Use a lower threshold to match the simple word overlap
        verifier = EvidenceVerifier(similarity_threshold=0.3)
        verification = verifier.verify_claim(claim, context)
        assert verification.verification == EvidenceType.SUPPORTED

    def test_verify_claim_insufficient(self) -> None:
        """Test verifying an unsupported claim."""
        claim = Claim(text="RAG uses quantum computing.")
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="RAG uses retrieval to fetch context.",
                    score=0.9,
                ),
            ],
        )
        verification = self.verifier.verify_claim(claim, context)
        assert verification.verification in (
            EvidenceType.INSUFFICIENT,
            EvidenceType.CONTRADICTED,
        )

    def test_verify_claim_empty_context(self) -> None:
        """Test verifying a claim with empty context."""
        claim = Claim(text="RAG uses retrieval.")
        context = RetrievedContext(documents=[])
        verification = self.verifier.verify_claim(claim, context)
        assert verification.verification == EvidenceType.INSUFFICIENT
        assert verification.confidence == 1.0

    def test_verify_claims_batch(self) -> None:
        """Test verifying multiple claims at once."""
        claims = [
            Claim(text="RAG uses retrieval."),
            Claim(text="RAG uses quantum computing."),
        ]
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="RAG uses retrieval to fetch context.",
                    score=0.9,
                ),
            ],
        )
        verifications = self.verifier.verify_claims(claims, context)
        assert len(verifications) == 2

    def test_check_numerical_consistency_supported(self) -> None:
        """Test numerical consistency check with matching numbers."""
        claim = Claim(text="The system has 5 components.")
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="The system has 5 components.",
                    score=0.9,
                ),
            ],
        )
        verification = self.verifier.check_numerical_consistency(
            claim, context
        )
        assert verification.verification == EvidenceType.SUPPORTED

    def test_check_numerical_consistency_inconsistent(self) -> None:
        """Test numerical consistency check with mismatched numbers."""
        claim = Claim(text="The system has 100 components.")
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="The system has 5 components.",
                    score=0.9,
                ),
            ],
        )
        verification = self.verifier.check_numerical_consistency(
            claim, context
        )
        assert verification.verification == EvidenceType.NUMERICALLY_INCONSISTENT

    def test_extract_numbers(self) -> None:
        """Test extracting numbers from text."""
        numbers = self.verifier._extract_numbers(
            "There are 5 items and 3.5 more."
        )
        assert 5.0 in numbers
        assert 3.5 in numbers

    def test_numbers_match_true(self) -> None:
        """Test numbers_match returns True for matching numbers."""
        assert self.verifier._numbers_match(
            [5.0, 10.0], [5.0, 20.0]
        ) is True

    def test_numbers_match_false(self) -> None:
        """Test numbers_match returns False for non-matching numbers."""
        assert self.verifier._numbers_match(
            [5.0, 10.0], [15.0, 20.0]
        ) is False

    def test_compute_similarity(self) -> None:
        """Test compute_similarity returns a value between 0 and 1."""
        similarity = self.verifier._compute_similarity(
            "RAG uses retrieval.",
            "RAG uses retrieval methods.",
        )
        assert 0.0 <= similarity <= 1.0

    def test_compute_similarity_zero(self) -> None:
        """Test compute_similarity returns 0 for empty texts."""
        similarity = self.verifier._compute_similarity("", "")
        assert similarity == 0.0

    def test_verifier_with_custom_threshold(self) -> None:
        """Test verifier with custom similarity threshold."""
        verifier = EvidenceVerifier(similarity_threshold=0.1)
        claim = Claim(text="RAG uses retrieval.")
        context = RetrievedContext(
            documents=[
                RetrievedDocument(
                    content="RAG uses retrieval.",
                    score=0.9,
                ),
            ],
        )
        verification = verifier.verify_claim(claim, context)
        assert verification.verification == EvidenceType.SUPPORTED
