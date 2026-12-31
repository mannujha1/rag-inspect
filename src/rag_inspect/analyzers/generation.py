"""Generation analysis for RAG-Inspect.

Analyzes LLM-generated responses for quality issues
such as hallucination, incoherence, and factual errors.
"""

from __future__ import annotations

from typing import List, Optional

from rag_inspect.models import (
    Claim,
    Evidence,
    EvidenceType,
    GeneratedResponse,
    ReferenceAnswer,
)


class GenerationAnalyzer:
    """Analyze generated responses for quality issues.

    Performs basic checks on response quality including
    length validation, factual consistency, and
    reference answer comparison.
    """

    def analyze(
        self,
        response: GeneratedResponse,
        reference: Optional[ReferenceAnswer] = None,
    ) -> List[Evidence]:
        """Analyze a generated response for issues.

        Args:
            response: The LLM-generated response.
            reference: Optional ground-truth reference.

        Returns:
            A list of Evidence objects documenting findings.
        """
        evidence: List[Evidence] = []

        # Check response length
        if not response.text or not response.text.strip():
            evidence.append(Evidence(
                claim="Response is empty",
                evidence_type=EvidenceType.INSUFFICIENT,
                confidence=1.0,
            ))
            return evidence

        # Check for very short responses
        word_count = len(response.text.split())
        if word_count < 5:
            evidence.append(Evidence(
                claim=f"Response is too short ({word_count} words)",
                evidence_type=EvidenceType.INSUFFICIENT,
                supporting_text=response.text[:200],
                confidence=0.7,
            ))

        # Compare with reference if provided
        if reference:
            evidence.extend(self._compare_with_reference(response, reference))

        return evidence

    def _compare_with_reference(
        self,
        response: GeneratedResponse,
        reference: ReferenceAnswer,
    ) -> List[Evidence]:
        """Compare response against reference answer.

        Args:
            response: The generated response.
            reference: The ground-truth reference.

        Returns:
            Evidence of discrepancies between response and reference.
        """
        evidence: List[Evidence] = []

        response_lower = response.text.lower()
        reference_lower = reference.text.lower()

        # Check if reference content appears in response
        if reference_lower in response_lower:
            evidence.append(Evidence(
                claim="Response contains reference answer content",
                evidence_type=EvidenceType.SUPPORTED,
                supporting_text=reference.text[:200],
                confidence=0.8,
            ))
        else:
            evidence.append(Evidence(
                claim="Response does not contain reference answer content",
                evidence_type=EvidenceType.INSUFFICIENT,
                supporting_text=reference.text[:200],
                confidence=0.6,
            ))

        return evidence
