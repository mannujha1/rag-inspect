"""Unit tests for Doctor, RootCauseAnalyzer, and CLI."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from rag_inspect import (
    Doctor,
    Evidence,
    EvidenceType,
    FailureCategory,
    GeneratedResponse,
    QueryInput,
    ReferenceAnswer,
    RetrievedContext,
    RetrievedDocument,
)
from rag_inspect.cli import main as cli_main
from rag_inspect.diagnostics.root_cause import RootCauseAnalyzer


def test_doctor_diagnose_supported_and_numerical_inconsistency() -> None:
    """Doctor should detect supported claims and numerical inconsistencies."""
    doctor = Doctor()
    query = QueryInput(text="What is RAG and what is its context window?")
    context = RetrievedContext(
        documents=[
            RetrievedDocument(
                content=(
                    "Retrieval-Augmented Generation (RAG) is an AI framework "
                    "that improves language model outputs by combining them "
                    "with retrieval techniques. Most language models have a "
                    "maximum context length of 4,096 or 8,192 tokens."
                ),
                score=0.9,
            ),
        ],
    )
    response = GeneratedResponse(
        text=(
            "Retrieval-Augmented Generation (RAG) is an AI framework that "
            "improves language model outputs by combining them with retrieval "
            "techniques. The typical context window for RAG is 32,768 tokens."
        ),
    )

    report = doctor.diagnose(query=query, context=context, response=response)

    evidence_types = {ev.evidence_type for ev in report.evidence}
    assert EvidenceType.SUPPORTED in evidence_types
    assert EvidenceType.NUMERICALLY_INCONSISTENT in evidence_types
    assert report.failure_category == FailureCategory.UNSUPPORTED_CLAIM
    root_categories = {rc.category for rc in report.root_causes}
    assert FailureCategory.UNSUPPORTED_CLAIM in root_categories


def test_root_cause_insufficient_does_not_trigger_generation_failure() -> None:
    """Insufficient evidence alone should not trigger generation failure."""
    analyzer = RootCauseAnalyzer()
    evidence = [
        Evidence(
            claim="Unsupported claim text",
            evidence_type=EvidenceType.INSUFFICIENT,
            confidence=0.9,
        ),
    ]
    root_causes = analyzer.analyze(evidence)
    categories = {rc.category for rc in root_causes}
    assert FailureCategory.CONTEXT_INSUFFICIENCY in categories
    assert FailureCategory.GENERATION_FAILURE not in categories
    assert FailureCategory.RETRIEVAL_FAILURE not in categories


def test_cli_diagnose_with_context_file_and_reference(tmp_path, capsys) -> None:
    """CLI diagnose command should run and output valid JSON report."""
    context_file = tmp_path / "context.json"
    context_file.write_text(
        json.dumps([
            {
                "content": "RAG combines retrieval with language models.",
                "score": 0.9,
            }
        ]),
        encoding="utf-8",
    )

    exit_code = cli_main([
        "diagnose",
        "--query",
        "What is RAG?",
        "--response",
        "RAG combines retrieval with language models.",
        "--context-file",
        str(context_file),
        "--reference",
        "RAG combines retrieval with language models.",
    ])

    assert exit_code == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["query"] == "What is RAG?"
    assert any(
        ev["claim"] == "Response contains reference answer content"
        for ev in payload["evidence"]
    )
