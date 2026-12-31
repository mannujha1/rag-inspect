"""RAG-Inspect — Diagnostic SDK for RAG pipelines.

An open-source, local-first Python SDK for diagnosing
failures in Retrieval-Augmented Generation (RAG) pipelines.
"""

try:
    from rag_inspect._version import __version__
except ImportError:
    from importlib.metadata import PackageNotFoundError, version

    try:
        __version__ = version("rag-inspect")
    except PackageNotFoundError:
        __version__ = "0.1.0"

from rag_inspect.doctor import Doctor
from rag_inspect.models import (
    Claim,
    ClaimVerification,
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

__all__ = [
    "Claim",
    "ClaimVerification",
    "Doctor",
    "DiagnosticReport",
    "Evidence",
    "EvidenceType",
    "FailureCategory",
    "GeneratedResponse",
    "QueryInput",
    "Recommendation",
    "ReferenceAnswer",
    "RetrievedContext",
    "RetrievedDocument",
    "RootCause",
]
