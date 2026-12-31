"""Main diagnostic engine for RAG-Inspect.

Provides the public ``Doctor`` class that orchestrates
diagnosis of RAG pipeline failures.
"""

from __future__ import annotations

from typing import Optional

from rag_inspect.analyzers.claims import ClaimExtractor
from rag_inspect.analyzers.evidence_verifier import EvidenceVerifier
from rag_inspect.analyzers.generation import GenerationAnalyzer
from rag_inspect.analyzers.retrieval import RetrievalAnalyzer
from rag_inspect.diagnostics.root_cause import RootCauseAnalyzer
from rag_inspect.models import (
    Claim,
    ClaimVerification,
    DiagnosticReport,
    Evidence,
    EvidenceType,
    FailureCategory,
    GeneratedResponse,
    QueryInput,
    ReferenceAnswer,
    RetrievedContext,
)


class Doctor:
    """Diagnostic engine for RAG pipelines.

    Orchestrates input validation, claim extraction,
    evidence verification, and root cause analysis
    to produce a ``DiagnosticReport``.
    """

    def diagnose(
        self,
        query: QueryInput,
        context: RetrievedContext,
        response: GeneratedResponse,
        reference: Optional[ReferenceAnswer] = None,
    ) -> DiagnosticReport:
        """Run a full diagnostic on a RAG pipeline execution.

        Args:
            query: The user query that triggered the pipeline.
            context: Retrieved documents from the vector store.
            response: The LLM-generated response.
            reference: Optional ground-truth reference answer.

        Returns:
            A DiagnosticReport with failure classification,
            evidence, and recommendations.
        """
        # Validate inputs
        self._validate_inputs(query, context, response)

        # Phase 2: Extract claims from response
        claim_extractor = ClaimExtractor()
        claims = claim_extractor.extract_claims(response.text)

        # Phase 3: Verify claims against context
        verifier = EvidenceVerifier()
        verifications: list[ClaimVerification] = []
        for claim in claims:
            verification = verifier.verify_claim(claim, context)
            if (
                verification.verification != EvidenceType.CONTRADICTED
                and claim_extractor._contains_numbers(claim.text)
                and context.documents
            ):
                num_check = verifier.check_numerical_consistency(
                    claim, context
                )
                if num_check.verification == EvidenceType.NUMERICALLY_INCONSISTENT:
                    verification = num_check
            verifications.append(verification)

        # Collect evidence from verifications
        evidence: list[Evidence] = []
        for verification in verifications:
            evidence.append(Evidence(
                claim=verification.claim.text,
                evidence_type=verification.verification,
                supporting_text=verification.supporting_context,
                confidence=verification.confidence,
            ))

        # Analyze retrieval quality
        retrieval_analyzer = RetrievalAnalyzer()
        retrieval_evidence = retrieval_analyzer.analyze(context)
        evidence.extend(retrieval_evidence)

        # Analyze generation quality
        generation_analyzer = GenerationAnalyzer()
        generation_evidence = generation_analyzer.analyze(
            response, reference
        )
        evidence.extend(generation_evidence)

        # Phase 3: Determine failure category
        failure_category = self._determine_failure_category(
            verifications, evidence
        )

        # Root cause analysis
        root_cause_analyzer = RootCauseAnalyzer()
        root_causes = root_cause_analyzer.analyze(evidence)

        # Generate recommendations
        recommendations = root_cause_analyzer.generate_recommendations(
            root_causes
        )

        return DiagnosticReport(
            query=query.text,
            response=response.text,
            failure_category=failure_category,
            root_causes=root_causes,
            evidence=evidence,
            recommendations=recommendations,
            limitations="Full diagnostic logic in development.",
        )

    @staticmethod
    def _validate_inputs(
        query: QueryInput,
        context: RetrievedContext,
        response: GeneratedResponse,
    ) -> None:
        """Validate that all inputs are well-formed."""
        if not query.text.strip():
            raise ValueError("Query text must not be empty or whitespace-only.")
        if not response.text:
            raise ValueError("Generated response must not be empty.")

    @staticmethod
    def _determine_failure_category(
        verifications: list[ClaimVerification],
        evidence: list[Evidence],
    ) -> FailureCategory:
        """Determine the primary failure category.

        Args:
            verifications: Claim verification results.
            evidence: All collected evidence.

        Returns:
            The most likely failure category.
        """
        contradicted = sum(
            1 for v in verifications
            if v.verification in (
                EvidenceType.CONTRADICTED,
                EvidenceType.NUMERICALLY_INCONSISTENT,
            )
        )
        unsupported = sum(
            1 for v in verifications
            if v.verification == EvidenceType.INSUFFICIENT
        )

        if contradicted > 0:
            return FailureCategory.UNSUPPORTED_CLAIM
        if verifications and unsupported > len(verifications) / 2:
            return FailureCategory.CONTEXT_INSUFFICIENCY
        return FailureCategory.INCONCLUSIVE
