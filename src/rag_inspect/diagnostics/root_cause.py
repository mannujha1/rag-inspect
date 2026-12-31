"""Root cause analysis for RAG-Inspect.

Analyzes diagnostic evidence to identify the most
likely root causes of RAG pipeline failures.

Implements a failure taxonomy with weighted evidence
scoring, confidence calculation, and actionable
recommendation generation.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

from rag_inspect.models import (
    Evidence,
    EvidenceType,
    FailureCategory,
    Recommendation,
    RootCause,
)


# ── Failure Taxonomy ────────────────────────────────────────────────

FAILURE_TAXONOMY: Dict[FailureCategory, Dict[str, object]] = {
    FailureCategory.RETRIEVAL_FAILURE: {
        "description": (
            "The retrieval stage failed to find relevant documents. "
            "This may be due to poor embedding quality, low relevance "
            "thresholds, or insufficient knowledge base coverage."
        ),
        "weight": 0.9,
        "indicators": [
            "low relevance score",
            "no documents",
            "insufficient coverage",
            "empty context",
            "poor embedding",
        ],
    },
    FailureCategory.GENERATION_FAILURE: {
        "description": (
            "The generation stage produced low-quality output. "
            "This may be due to model limitations, prompt issues, "
            "or insufficient context for the task."
        ),
        "weight": 0.8,
        "indicators": [
            "response is empty",
            "too short",
            "incoherent",
            "unsupported output",
        ],
    },
    FailureCategory.UNSUPPORTED_CLAIM: {
        "description": (
            "The response contains claims that are not supported "
            "by the retrieved context. This indicates hallucination "
            "or over-generation by the language model."
        ),
        "weight": 0.85,
        "indicators": [
            "not supported",
            "no evidence",
            "fabricated",
            "hallucinated",
        ],
    },
    FailureCategory.CONTEXT_INSUFFICIENCY: {
        "description": (
            "The retrieved context does not contain sufficient "
            "information to answer the query. The knowledge base "
            "may be incomplete or the query may be out of scope."
        ),
        "weight": 0.7,
        "indicators": [
            "insufficient",
            "not enough",
            "incomplete",
            "missing",
        ],
    },
    FailureCategory.INCONCLUSIVE: {
        "description": (
            "Insufficient evidence to determine a specific root "
            "cause. More diagnostic data is needed."
        ),
        "weight": 0.5,
        "indicators": [],
    },
}


class RootCauseAnalyzer:
    """Analyze evidence to identify root causes.

    Examines collected evidence and classifies failures
    into categories using a weighted taxonomy. Generates
    actionable recommendations for each identified cause.
    """

    def __init__(
        self,
        confidence_threshold: float = 0.5,
        min_evidence_count: int = 1,
    ) -> None:
        """Initialize the analyzer.

        Args:
            confidence_threshold: Minimum confidence to report
                a root cause.
            min_evidence_count: Minimum evidence items required
                to trigger a root cause.
        """
        self.confidence_threshold = confidence_threshold
        self.min_evidence_count = min_evidence_count

    def analyze(self, evidence: List[Evidence]) -> List[RootCause]:
        """Analyze evidence and return root causes.

        Applies the failure taxonomy to classify evidence
        into root causes with weighted confidence scores.

        Args:
            evidence: List of evidence collected during diagnosis.

        Returns:
            A list of RootCause objects representing the
            identified failure causes, sorted by confidence.
        """
        if not evidence:
            return [self._make_inconclusive("No evidence provided.")]

        # Score each failure category
        scored: List[Tuple[FailureCategory, Dict[str, object], float, List[Evidence]]] = []
        for category, taxonomy in FAILURE_TAXONOMY.items():
            if category == FailureCategory.INCONCLUSIVE:
                continue
            matching = self._match_evidence(evidence, category, taxonomy)
            if matching:
                confidence = self._calculate_confidence(matching, taxonomy)
                scored.append((category, taxonomy, confidence, matching))

        # Sort by confidence descending
        scored.sort(key=lambda x: x[2], reverse=True)

        # Filter by threshold and minimum evidence
        root_causes: List[RootCause] = []
        for category, taxonomy, confidence, matching in scored:
            if (confidence >= self.confidence_threshold
                    and len(matching) >= self.min_evidence_count):
                root_causes.append(self._make_root_cause(
                    category,
                    taxonomy,
                    matching,
                    confidence,
                ))

        # Default: inconclusive
        if not root_causes:
            root_causes.append(self._make_inconclusive(
                "Evidence does not strongly indicate any specific failure "
                "category. Consider collecting more diagnostic data."
            ))

        return root_causes

    def _match_evidence(
        self,
        evidence: List[Evidence],
        category: FailureCategory,
        taxonomy: Dict[str, object],
    ) -> List[Evidence]:
        """Match evidence items to a failure category.

        Args:
            evidence: All evidence items.
            category: The failure category being evaluated.
            taxonomy: Taxonomy entry for a failure category.

        Returns:
            Evidence items that match this category.
        """
        indicators = taxonomy.get("indicators", [])
        matched: List[Evidence] = []

        for ev in evidence:
            claim_lower = ev.claim.lower()
            if any(ind in claim_lower for ind in indicators):
                matched.append(ev)
            elif (
                category == FailureCategory.CONTEXT_INSUFFICIENCY
                and ev.evidence_type == EvidenceType.INSUFFICIENT
            ):
                matched.append(ev)
            elif (
                category == FailureCategory.UNSUPPORTED_CLAIM
                and ev.evidence_type in (
                    EvidenceType.CONTRADICTED,
                    EvidenceType.NUMERICALLY_INCONSISTENT,
                )
            ):
                matched.append(ev)

        return matched

    def _calculate_confidence(
        self,
        evidence: List[Evidence],
        taxonomy: Dict[str, object],
    ) -> float:
        """Calculate weighted confidence for a root cause.

        Combines the taxonomy weight with average evidence
        confidence, adjusted by evidence count.

        Args:
            evidence: Matching evidence items.
            taxonomy: Taxonomy entry for the category.

        Returns:
            Confidence score between 0.0 and 1.0.
        """
        weight = taxonomy.get("weight", 0.5)
        avg_evidence = (
            sum(ev.confidence for ev in evidence) / len(evidence)
            if evidence else 0.0
        )
        # Adjust by evidence count (diminishing returns)
        count_factor = min(len(evidence) / 3.0, 1.0)
        return round(weight * 0.6 + avg_evidence * 0.4 * count_factor, 2)

    def _make_root_cause(
        self,
        category: FailureCategory,
        taxonomy: Dict[str, object],
        evidence: List[Evidence],
        confidence: float,
    ) -> RootCause:
        """Create a RootCause from taxonomy and evidence.

        Args:
            category: The failure category.
            taxonomy: Taxonomy entry with description.
            evidence: Matching evidence items.
            confidence: Calculated confidence score.

        Returns:
            A RootCause object.
        """
        return RootCause(
            category=category,
            description=taxonomy["description"],
            evidence=evidence,
            confidence=confidence,
        )

    def _make_inconclusive(self, reason: str) -> RootCause:
        """Create an inconclusive root cause.

        Args:
            reason: Explanation for inconclusive result.

        Returns:
            An INCONCLUSIVE RootCause.
        """
        return RootCause(
            category=FailureCategory.INCONCLUSIVE,
            description=reason,
            confidence=0.5,
        )

    def generate_recommendations(
        self,
        root_causes: List[RootCause],
    ) -> List[Recommendation]:
        """Generate recommendations for identified root causes.

        Args:
            root_causes: List of identified root causes.

        Returns:
            A list of Recommendation objects.
        """
        recommendations: List[Recommendation] = []
        seen_actions: set = set()

        for rc in root_causes:
            for rec in self._get_recommendations_for(rc.category):
                if rec.action not in seen_actions:
                    seen_actions.add(rec.action)
                    recommendations.append(rec)

        return recommendations

    @staticmethod
    def _get_recommendations_for(
        category: FailureCategory,
    ) -> List[Recommendation]:
        """Get recommendations for a failure category.

        Args:
            category: The failure category.

        Returns:
            A list of recommendations.
        """
        RECS: Dict[FailureCategory, List[Recommendation]] = {
            FailureCategory.RETRIEVAL_FAILURE: [
                Recommendation(
                    action=(
                        "Improve embedding quality by using a larger "
                        "or domain-specific embedding model."
                    ),
                    priority="high",
                ),
                Recommendation(
                    action=(
                        "Lower the retrieval threshold to include more "
                        "potentially relevant documents."
                    ),
                    priority="medium",
                ),
                Recommendation(
                    action=(
                        "Expand the knowledge base with additional "
                        "documents covering the query topic."
                    ),
                    priority="high",
                ),
            ],
            FailureCategory.GENERATION_FAILURE: [
                Recommendation(
                    action=(
                        "Use a larger or more capable language model "
                        "for generation."
                    ),
                    priority="high",
                ),
                Recommendation(
                    action=(
                        "Improve the prompt template to provide clearer "
                        "instructions and constraints."
                    ),
                    priority="medium",
                ),
                Recommendation(
                    action=(
                        "Add a post-generation quality check to filter "
                        "low-quality outputs."
                    ),
                    priority="medium",
                ),
            ],
            FailureCategory.UNSUPPORTED_CLAIM: [
                Recommendation(
                    action=(
                        "Add grounding constraints to the generation "
                        "prompt to prevent hallucination."
                    ),
                    priority="critical",
                ),
                Recommendation(
                    action=(
                        "Implement a claim verification step before "
                        "returning the response."
                    ),
                    priority="high",
                ),
            ],
            FailureCategory.CONTEXT_INSUFFICIENCY: [
                Recommendation(
                    action=(
                        "Expand the knowledge base to cover more topics "
                        "and use cases."
                    ),
                    priority="high",
                ),
                Recommendation(
                    action=(
                        "Implement query rewriting or expansion to "
                        "improve retrieval coverage."
                    ),
                    priority="medium",
                ),
                Recommendation(
                    action=(
                        "Add a fallback mechanism for out-of-scope "
                        "queries (e.g., generic response or human handoff)."
                    ),
                    priority="medium",
                ),
            ],
            FailureCategory.INCONCLUSIVE: [
                Recommendation(
                    action=(
                        "Collect more diagnostic data including "
                        "intermediate pipeline traces."
                    ),
                    priority="low",
                ),
            ],
        }
        return RECS.get(category, [
            Recommendation(
                action="Review the diagnostic evidence manually.",
                priority="low",
            ),
        ])
