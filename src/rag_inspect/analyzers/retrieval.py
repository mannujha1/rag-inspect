"""Retrieval analysis for RAG-Inspect.

Analyzes retrieved documents for quality issues such
as low relevance scores, insufficient context, and
missing evidence.
"""

from __future__ import annotations

from typing import List

from rag_inspect.models import (
    Evidence,
    EvidenceType,
    RetrievedContext,
    RetrievedDocument,
)


class RetrievalAnalyzer:
    """Analyze retrieved documents for quality issues.

    Evaluates retrieval quality by examining document
    relevance scores, content coverage, and evidence
    sufficiency.
    """

    def __init__(self, low_score_threshold: float = 0.3) -> None:
        """Initialize the analyzer.

        Args:
            low_score_threshold: Score below which a document
                is considered low quality.
        """
        self.low_score_threshold = low_score_threshold

    def analyze(self, context: RetrievedContext) -> List[Evidence]:
        """Analyze retrieved context for issues.

        Args:
            context: The retrieved document context.

        Returns:
            A list of Evidence objects documenting findings.
        """
        evidence: List[Evidence] = []

        if not context.documents:
            evidence.append(Evidence(
                claim="No documents retrieved",
                evidence_type=EvidenceType.INSUFFICIENT,
                confidence=1.0,
            ))
            return evidence

        # Check for low-scoring documents
        low_score_docs = [
            doc for doc in context.documents
            if doc.score < self.low_score_threshold
        ]
        if low_score_docs:
            evidence.append(Evidence(
                claim=f"{len(low_score_docs)} document(s) have low relevance scores",
                evidence_type=EvidenceType.INSUFFICIENT,
                supporting_text=self._summarize_low_docs(low_score_docs),
                confidence=0.7,
            ))

        # Check for very few documents
        if len(context.documents) < 3:
            evidence.append(Evidence(
                claim=f"Only {len(context.documents)} document(s) retrieved",
                evidence_type=EvidenceType.INSUFFICIENT,
                confidence=0.5,
            ))

        return evidence

    def _summarize_low_docs(self, docs: List[RetrievedDocument]) -> str:
        """Create a summary of low-scoring documents.

        Args:
            docs: List of low-scoring documents.

        Returns:
            A summary string of the documents.
        """
        summaries = []
        for doc in docs[:3]:  # Limit to first 3
            summaries.append(f"Score: {doc.score:.2f}, Content: {doc.content[:100]}")
        return "; ".join(summaries)
