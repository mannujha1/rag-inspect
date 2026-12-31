"""Evidence verification for RAG-Inspect.

Verifies claims against retrieved context using
deterministic methods (text matching, numerical
consistency checks).
"""

from __future__ import annotations

import re
from typing import List, Optional

from rag_inspect.models import (
    Claim,
    ClaimVerification,
    Evidence,
    EvidenceType,
    RetrievedContext,
    RetrievedDocument,
)


class EvidenceVerifier:
    """Verify claims against retrieved context.

    Uses deterministic methods to classify claims as
    supported, contradicted, or insufficient based on
    the retrieved documents.
    """

    def __init__(
        self,
        similarity_threshold: float = 0.5,
        contradiction_keywords: Optional[List[str]] = None,
    ) -> None:
        """Initialize the evidence verifier.

        Args:
            similarity_threshold: Threshold for determining
                support vs insufficiency.
            contradiction_keywords: Keywords indicating
                contradiction.
        """
        self.similarity_threshold = similarity_threshold
        self.contradiction_keywords = (
            contradiction_keywords or [
                "not", "no", "never", "incorrect", "false",
                "wrong", "error", "mistake", "fail", "failed",
            ]
        )

    def verify_claim(
        self,
        claim: Claim,
        context: RetrievedContext,
    ) -> ClaimVerification:
        """Verify a single claim against retrieved context.

        Args:
            claim: The claim to verify.
            context: The retrieved documents to verify against.

        Returns:
            A ClaimVerification with the classification.
        """
        if not context.documents:
            return ClaimVerification(
                claim=claim,
                verification=EvidenceType.INSUFFICIENT,
                confidence=1.0,
            )

        # Check each document for support or contradiction
        best_support = self._find_best_support(claim, context.documents)
        best_contradiction = self._find_best_contradiction(
            claim, context.documents
        )

        if best_contradiction and best_contradiction.score > 0.3:
            return ClaimVerification(
                claim=claim,
                verification=EvidenceType.CONTRADICTED,
                supporting_context=best_contradiction.content,
                confidence=best_contradiction.score,
            )

        if best_support.score >= self.similarity_threshold:
            return ClaimVerification(
                claim=claim,
                verification=EvidenceType.SUPPORTED,
                supporting_context=best_support.content,
                confidence=best_support.score,
            )

        return ClaimVerification(
            claim=claim,
            verification=EvidenceType.INSUFFICIENT,
            confidence=1.0 - best_support.score,
        )

    def verify_claims(
        self,
        claims: List[Claim],
        context: RetrievedContext,
    ) -> List[ClaimVerification]:
        """Verify multiple claims against context.

        Args:
            claims: List of claims to verify.
            context: The retrieved documents.

        Returns:
            A list of ClaimVerification results.
        """
        return [
            self.verify_claim(claim, context)
            for claim in claims
        ]

    def check_numerical_consistency(
        self,
        claim: Claim,
        context: RetrievedContext,
    ) -> ClaimVerification:
        """Check if numerical values in a claim match context.

        Args:
            claim: The claim to check.
            context: The retrieved documents.

        Returns:
            A ClaimVerification with numerical consistency result.
        """
        claim_numbers = self._extract_numbers(claim.text)
        if not claim_numbers:
            return ClaimVerification(
                claim=claim,
                verification=EvidenceType.INSUFFICIENT,
                confidence=0.5,
            )

        for doc in context.documents:
            doc_numbers = self._extract_numbers(doc.content)
            if self._numbers_match(claim_numbers, doc_numbers):
                return ClaimVerification(
                    claim=claim,
                    verification=EvidenceType.SUPPORTED,
                    supporting_context=doc.content[:200],
                    confidence=0.8,
                )

        return ClaimVerification(
            claim=claim,
            verification=EvidenceType.NUMERICALLY_INCONSISTENT,
            confidence=0.7,
        )

    def _find_best_support(
        self,
        claim: Claim,
        documents: List[RetrievedDocument],
    ) -> RetrievedDocument:
        """Find the document or sentence with best support for the claim."""
        best_doc = RetrievedDocument(content="", score=0.0)
        for doc in documents:
            # Check full document as well as individual sentences/lines so
            # long documents do not dilute short-claim similarity.
            candidates = [doc.content] + [
                seg.strip()
                for seg in re.split(r'(?<=[.!?])\s+|\n+', doc.content)
                if len(seg.strip()) > 10
            ]
            for candidate in candidates:
                score = self._compute_similarity(claim.text, candidate)
                if score > best_doc.score:
                    best_doc = RetrievedDocument(
                        content=candidate,
                        score=score,
                        metadata=doc.metadata,
                    )
        return best_doc

    def _find_best_contradiction(
        self,
        claim: Claim,
        documents: List[RetrievedDocument],
    ) -> RetrievedDocument:
        """Find the document with best contradiction evidence."""
        best_doc = RetrievedDocument(content="", score=0.0)
        for doc in documents:
            score = self._compute_contradiction_score(claim.text, doc.content)
            if score > best_doc.score:
                best_doc = RetrievedDocument(
                    content=doc.content,
                    score=score,
                    metadata=doc.metadata,
                )
        return best_doc

    @staticmethod
    def _compute_similarity(text1: str, text2: str) -> float:
        """Compute word overlap similarity between two texts."""
        words1 = set(re.findall(r"[a-z0-9]+", text1.lower()))
        words2 = set(re.findall(r"[a-z0-9]+", text2.lower()))
        if not words1 or not words2:
            return 0.0
        intersection = words1 & words2
        return len(intersection) / (len(words1) + len(words2)) * 2

    def _compute_contradiction_score(
        self,
        claim: str,
        context: str,
    ) -> float:
        """Compute contradiction score between claim and context."""
        claim_lower = claim.lower()
        context_lower = context.lower()

        score = 0.0
        for keyword in self.contradiction_keywords:
            pattern = rf"\b{re.escape(keyword)}\b"
            if re.search(pattern, context_lower):
                if re.search(pattern, claim_lower):
                    score += 0.3
                else:
                    score += 0.1

        return min(score, 1.0)

    @staticmethod
    def _extract_numbers(text: str) -> List[float]:
        """Extract all numerical values from text."""
        matches = re.findall(r'\d+(?:,\d+)*(?:\.\d+)?', text)
        return [float(m.replace(",", "")) for m in matches]

    @staticmethod
    def _numbers_match(
        claim_numbers: List[float],
        context_numbers: List[float],
        tolerance: float = 0.01,
    ) -> bool:
        """Check if any numbers in claim appear in context."""
        for cn in claim_numbers:
            for dn in context_numbers:
                if abs(cn - dn) < tolerance:
                    return True
        return False
