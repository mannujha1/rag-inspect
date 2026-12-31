"""Unit tests for core Pydantic data models."""

import pytest
from pydantic import ValidationError

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_inspect.models import (
    Claim,
    DiagnosticReport,
    Evidence,
    EvidenceType,
    FailureCategory,
    GeneratedResponse,
    QueryInput,
    Recommendation,
    ReferenceAnswer,
    RetrievedContext,
    RetrievedDocument,
    RootCause,
)


# ── Input Data Model Tests ──────────────────────────────────────────

class TestQueryInput:
    """Tests for QueryInput model."""

    def test_valid_query(self):
        query = QueryInput(text="What is RAG?")
        assert query.text == "What is RAG?"

    def test_empty_text_raises(self):
        with pytest.raises(ValidationError):
            QueryInput(text="")

    def test_whitespace_only_allowed(self):
        """Whitespace-only text is allowed by min_length=1."""
        query = QueryInput(text="   ")
        assert query.text == "   "


class TestRetrievedDocument:
    """Tests for RetrievedDocument model."""

    def test_valid_document(self):
        doc = RetrievedDocument(
            content="RAG stands for Retrieval-Augmented Generation.",
            score=0.85,
            metadata={"source": "doc1.txt"},
        )
        assert doc.content == "RAG stands for Retrieval-Augmented Generation."
        assert doc.score == 0.85
        assert doc.metadata["source"] == "doc1.txt"

    def test_zero_score(self):
        doc = RetrievedDocument(content="test", score=0.0)
        assert doc.score == 0.0

    def test_one_score(self):
        doc = RetrievedDocument(content="test", score=1.0)
        assert doc.score == 1.0

    def test_score_below_zero_raises(self):
        with pytest.raises(ValidationError):
            RetrievedDocument(content="test", score=-0.1)

    def test_score_above_one_raises(self):
        with pytest.raises(ValidationError):
            RetrievedDocument(content="test", score=1.1)

    def test_empty_content_allowed(self):
        doc = RetrievedDocument(content="", score=0.5)
        assert doc.content == ""

    def test_default_metadata(self):
        doc = RetrievedDocument(content="test", score=0.5)
        assert doc.metadata == {}


class TestRetrievedContext:
    """Tests for RetrievedContext model."""

    def test_valid_context(self):
        context = RetrievedContext(documents=[])
        assert context.documents == []

    def test_context_with_documents(self):
        doc = RetrievedDocument(content="test", score=0.9)
        context = RetrievedContext(documents=[doc])
        assert len(context.documents) == 1


class TestGeneratedResponse:
    """Tests for GeneratedResponse model."""

    def test_valid_response(self):
        response = GeneratedResponse(text="RAG is a technique.")
        assert response.text == "RAG is a technique."

    def test_empty_response_allowed(self):
        response = GeneratedResponse(text="")
        assert response.text == ""


class TestReferenceAnswer:
    """Tests for ReferenceAnswer model."""

    def test_valid_reference(self):
        ref = ReferenceAnswer(text="This is the correct answer.")
        assert ref.text == "This is the correct answer."

    def test_empty_reference_raises(self):
        with pytest.raises(ValidationError):
            ReferenceAnswer(text="")


# ── Diagnostic Result Model Tests ───────────────────────────────────

class TestEvidenceType:
    """Tests for EvidenceType enum."""

    def test_supported_value(self):
        assert EvidenceType.SUPPORTED.value == "supported"

    def test_contradicted_value(self):
        assert EvidenceType.CONTRADICTED.value == "contradicted"

    def test_insufficient_value(self):
        assert EvidenceType.INSUFFICIENT.value == "insufficient"

    def test_numerically_inconsistent_value(self):
        assert EvidenceType.NUMERICALLY_INCONSISTENT.value == "numerically_inconsistent"


class TestEvidence:
    """Tests for Evidence model."""

    def test_valid_evidence(self):
        evidence = Evidence(
            claim="RAG uses retrieval.",
            evidence_type=EvidenceType.SUPPORTED,
            supporting_text="RAG uses retrieval to fetch context.",
            confidence=0.9,
        )
        assert evidence.claim == "RAG uses retrieval."
        assert evidence.evidence_type == EvidenceType.SUPPORTED
        assert evidence.supporting_text == "RAG uses retrieval to fetch context."
        assert evidence.confidence == 0.9

    def test_evidence_without_supporting_text(self):
        evidence = Evidence(
            claim="test",
            evidence_type=EvidenceType.INSUFFICIENT,
            confidence=0.5,
        )
        assert evidence.supporting_text is None

    def test_confidence_zero(self):
        evidence = Evidence(
            claim="test",
            evidence_type=EvidenceType.INSUFFICIENT,
            confidence=0.0,
        )
        assert evidence.confidence == 0.0

    def test_confidence_one(self):
        evidence = Evidence(
            claim="test",
            evidence_type=EvidenceType.SUPPORTED,
            confidence=1.0,
        )
        assert evidence.confidence == 1.0

    def test_confidence_below_zero_raises(self):
        with pytest.raises(ValidationError):
            Evidence(
                claim="test",
                evidence_type=EvidenceType.SUPPORTED,
                confidence=-0.1,
            )

    def test_confidence_above_one_raises(self):
        with pytest.raises(ValidationError):
            Evidence(
                claim="test",
                evidence_type=EvidenceType.SUPPORTED,
                confidence=1.1,
            )


class TestClaim:
    """Tests for Claim model."""

    def test_valid_claim(self):
        claim = Claim(text="RAG improves accuracy.")
        assert claim.text == "RAG improves accuracy."
        assert claim.provenance is None

    def test_claim_with_provenance(self):
        claim = Claim(
            text="RAG improves accuracy.",
            provenance="Section 2.1",
        )
        assert claim.provenance == "Section 2.1"


class TestFailureCategory:
    """Tests for FailureCategory enum."""

    def test_retrieval_failure(self):
        assert FailureCategory.RETRIEVAL_FAILURE.value == "retrieval_failure"

    def test_generation_failure(self):
        assert FailureCategory.GENERATION_FAILURE.value == "generation_failure"

    def test_unsupported_claim(self):
        assert FailureCategory.UNSUPPORTED_CLAIM.value == "unsupported_claim"

    def test_context_insufficiency(self):
        assert FailureCategory.CONTEXT_INSUFFICIENCY.value == "context_insufficiency"

    def test_inconclusive(self):
        assert FailureCategory.INCONCLUSIVE.value == "inconclusive"


class TestRootCause:
    """Tests for RootCause model."""

    def test_valid_root_cause(self):
        root_cause = RootCause(
            category=FailureCategory.RETRIEVAL_FAILURE,
            description="Documents not retrieved due to low threshold.",
            confidence=0.8,
        )
        assert root_cause.category == FailureCategory.RETRIEVAL_FAILURE
        assert root_cause.confidence == 0.8
        assert root_cause.evidence == []

    def test_root_cause_with_evidence(self):
        evidence = Evidence(
            claim="test",
            evidence_type=EvidenceType.INSUFFICIENT,
            confidence=0.5,
        )
        root_cause = RootCause(
            category=FailureCategory.RETRIEVAL_FAILURE,
            description="Test description.",
            evidence=[evidence],
            confidence=0.7,
        )
        assert len(root_cause.evidence) == 1
        assert root_cause.evidence[0] == evidence


class TestRecommendation:
    """Tests for Recommendation model."""

    def test_valid_recommendation(self):
        rec = Recommendation(
            action="Increase retrieval threshold.",
            priority="high",
        )
        assert rec.action == "Increase retrieval threshold."
        assert rec.priority == "high"


class TestDiagnosticReport:
    """Tests for DiagnosticReport model."""

    def test_valid_report(self):
        report = DiagnosticReport(
            query="What is RAG?",
            response="RAG is a technique.",
            failure_category=FailureCategory.INCONCLUSIVE,
        )
        assert report.query == "What is RAG?"
        assert report.response == "RAG is a technique."
        assert report.failure_category == FailureCategory.INCONCLUSIVE
        assert report.root_causes == []
        assert report.evidence == []
        assert report.recommendations == []
        assert report.limitations is None

    def test_report_with_all_fields(self):
        evidence = Evidence(
            claim="test",
            evidence_type=EvidenceType.SUPPORTED,
            confidence=0.9,
        )
        root_cause = RootCause(
            category=FailureCategory.RETRIEVAL_FAILURE,
            description="Retrieval failed.",
            evidence=[evidence],
            confidence=0.8,
        )
        recommendation = Recommendation(
            action="Improve retrieval.",
            priority="high",
        )
        report = DiagnosticReport(
            query="What is RAG?",
            response="RAG is a technique.",
            failure_category=FailureCategory.RETRIEVAL_FAILURE,
            root_causes=[root_cause],
            evidence=[evidence],
            recommendations=[recommendation],
            limitations="No LLM available.",
        )
        assert len(report.root_causes) == 1
        assert len(report.evidence) == 1
        assert len(report.recommendations) == 1
        assert report.limitations == "No LLM available."

    def test_report_empty_limitations(self):
        report = DiagnosticReport(
            query="test",
            response="test",
            failure_category=FailureCategory.INCONCLUSIVE,
        )
        assert report.limitations is None
