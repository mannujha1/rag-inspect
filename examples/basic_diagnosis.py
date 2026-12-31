"""Example: Basic RAG Diagnosis.

Demonstrates how to use RAG-Inspect to diagnose
a complex RAG pipeline execution with multiple
claims, contradictions, and evidence.

This example shows both basic usage and optional
local LLM integration using Ollama or NLI backends.
"""

from rag_inspect import (
    Doctor,
    GeneratedResponse,
    QueryInput,
    RetrievedContext,
    RetrievedDocument,
)
from rag_inspect.backends.ollama import OllamaBackend
from rag_inspect.backends.nli import NLIBackend


def load_document(path: str) -> str:
    """Load a document from a file.

    Args:
        path: File path to read.

    Returns:
        The file contents as a string.
    """
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def print_separator(char: str = "=", width: int = 72) -> None:
    """Print a separator line.

    Args:
        char: Character to repeat.
        width: Line width.
    """
    print(char * width)


def print_report(report: object) -> None:
    """Pretty-print the diagnostic report.

    Args:
        report: A DiagnosticReport object.
    """
    from rag_inspect.models import (
        DiagnosticReport,
        EvidenceType,
    )

    if not isinstance(report, DiagnosticReport):
        return

    print()
    print_separator("=")
    print("  RAG-INSPECT  |  DIAGNOSTIC REPORT")
    print_separator("=")
    print()

    # ── Query & Response ──────────────────────────────
    print("  QUERY")
    print_separator("-", 72)
    print(f"    {report.query}")
    print()

    print("  GENERATED RESPONSE")
    print_separator("-", 72)
    print(f"    {report.response}")
    print()

    # ── Failure Category ──────────────────────────────
    print("  FAILURE CLASSIFICATION")
    print_separator("-", 72)
    category = report.failure_category
    category_label = category.value.replace("_", " ").title()
    print(f"    Primary Failure : {category_label}")
    print()

    # ── Root Causes ───────────────────────────────────
    print("  ROOT CAUSES")
    print_separator("-", 72)
    if report.root_causes:
        for i, rc in enumerate(report.root_causes, start=1):
            print(f"    {i}. [{rc.category.value.replace('_', ' ').title()}]")
            print(f"       {rc.description}")
            if rc.evidence:
                for ev in rc.evidence:
                    ev_type = ev.evidence_type.value.replace("_", " ").title()
                    print(
                        f"       └─ Evidence ({ev_type}): {ev.claim}"
                    )
            print()
    else:
        print("    No root causes identified.")
        print()

    # ── Evidence Summary ──────────────────────────────
    print("  EVIDENCE SUMMARY")
    print_separator("-", 72)
    evidence_by_type: dict[EvidenceType, list] = {}
    for ev in report.evidence:
        evidence_by_type.setdefault(ev.evidence_type, []).append(ev)

    for ev_type in (
        EvidenceType.SUPPORTED,
        EvidenceType.CONTRADICTED,
        EvidenceType.INSUFFICIENT,
        EvidenceType.NUMERICALLY_INCONSISTENT,
    ):
        items = evidence_by_type.get(ev_type, [])
        label = ev_type.value.replace("_", " ").title()
        print(f"    {label} ({len(items)})")
        for ev in items:
            print(f"      • {ev.claim}")
            if ev.supporting_text:
                preview = ev.supporting_text[:120].replace("\n", " ")
                print(f"        → {preview}{'...' if len(ev.supporting_text) > 120 else ''}")
        print()

    # ── Recommendations ───────────────────────────────
    print("  RECOMMENDATIONS")
    print_separator("-", 72)
    if report.recommendations:
        for i, rec in enumerate(report.recommendations, start=1):
            print(f"    {i}. [{rec.priority.upper()}] {rec.action}")
    else:
        print("    No recommendations generated.")
    print()

    # ── Limitations ───────────────────────────────────
    if report.limitations:
        print("  LIMITATIONS")
        print_separator("-", 72)
        print(f"    {report.limitations}")
        print()

    print_separator("=")
    print()


def demo_local_llm_integration(context, response, query):
    """Demonstrate local LLM integration using Ollama backend.

    This shows how to use local backends for:
    - Claim verification (using Qwen model)
    - Evidence classification
    - Semantic similarity computation

    Note: Requires running Ollama server at localhost:11434
      and a model like qwen2.5:7b installed.

    Args:
        response: The generated response to analyze.
        context: The retrieved documents.
        query: The user's query.

    Returns:
        Analysis results from local backends.
    """
    print()
    print_separator("=")
    print("  LOCAL LLM INTEGRATION DEMONSTRATION")
    print_separator("=")
    print()

    # Try to use Ollama backend for verification and classification
    try:
        ollama_backend = OllamaBackend(model="qwen2.5:7b")

        if not ollama_backend.is_available:
            print("  ⚠ Warning: Cannot test Ollama integration without running server")
            return None

        print("  ✓ Using local Ollama backend (model: qwen2.5:7b)")
    except ImportError:
        print("  ⚠ Note: Requires 'pip install httpx' for Ollama backend")
        print("  💡 To enable local LLM integration:")
        print("      1. pip install httpx")
        print("      2. ollama serve (start Ollama server)")
        print("      3. ollama pull qwen2.5:7b or llama3")
        return None

    # Use local backend for claim verification and evidence classification
    try:
        # Verify the key claims locally
        verify_claim = ollama_backend.verify_claim(
            claim="RAG uses retrieval techniques",
            context=context.documents[0].content if context.documents else ""
        )
        print(f"  Local verification: Claims are {'supported' if verify_claim else 'not supported'}")

        # Classify evidence types
        classify_evidence = ollama_backend.classify_evidence(
            claim="RAG was introduced by Google in 2021",
            context=context.documents[0].content if context.documents else ""
        )
        print(f"  Local classification: Evidence is {classify_evidence}")

        # Compute semantic similarity between response and claims
        similarity = ollama_backend.compute_similarity(
            text1=response.text,
            text2="RAG uses retrieval techniques to fetch documents."
        )
        print(f"  Semantic similarity (response vs claim): {similarity:.2f}")

    except Exception as e:
        print(f"  ⚠ Local LLM test failed: {e}")
        print("  💡 To enable local testing:")
        print("      1. pip install httpx")
        print("      2. ollama serve (start Ollama server)")
        return None

    print_separator("=")
    print()


def demo_nli_backend(context, response, query):
    """Demonstrate NLI (Natural Language Inference) backend for claim verification.

    This shows how to use the transformers-based NLI model for fine-grained
    claim classification with entailed, contradicted, or neutral labels.

    Note: Requires transformers library and a pre-trained NLI model (e.g., bart-large-mnli).

    Args:
        response: The generated response to analyze.
        context: The retrieved documents.
        query: The user's query.

    Returns:
        Analysis results from local NLI backend.
    """
    print()
    print_separator("=")
    print("  NLI BACKEND DEMONSTRATION")
    print_separator("=")
    print()

    try:
        nli_backend = NLIBackend(model_name="facebook/bart-large-mnli")

        if not nli_backend.is_available:
            print("  ⚠ Note: Requires 'pip install transformers torch' for NLI backend")
            print("  💡 To enable NLI integration:")
            print("      pip install transformers torch")
            return None

        print("  ✓ Using local NLI backend (model: facebook/bart-large-mnli)")

        # Use NLI backend for fine-grained claim classification
        classify_evidence = nli_backend.classify_evidence(
            claim="RAG was introduced by Google in 2021",
            context=context.documents[0].content if context.documents else ""
        )
        print(f"  NLI classification: {classify_evidence}")

    except Exception as e:
        print(f"  ⚠ NLI test failed: {e}")
        return None

    print_separator("=")
    print()


def main() -> None:
    """Run a complex diagnostic example.

    This example simulates a RAG pipeline where:
    - The query asks about RAG systems and vector databases.
    - Retrieved documents contain detailed technical information.
    - The generated response contains a mix of correct claims,
      partially correct claims, and outright contradictions.

    Optional: Try local LLM integration if backends are available.
    """
    # Create a Doctor instance
    doctor = Doctor()

    # Define the query
    query = QueryInput(
        text=(
            "What is RAG and how do vector databases work in "
            "retrieval-augmented generation systems?"
        ),
    )

    # Load real documents for richer context
    import os
    _project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    _docs_dir = os.path.join(_project_root, "docs")
    doc1_text = load_document(os.path.join(_docs_dir, "doc1.txt"))
    doc2_text = load_document(os.path.join(_docs_dir, "doc2.txt"))

    # Define retrieved documents from the vector store
    context = RetrievedContext(
        documents=[
            RetrievedDocument(
                content=doc1_text,
                score=0.87,
                metadata={"source": "docs/doc1.txt", "chunk_id": "rag_overview"},
            ),
            RetrievedDocument(
                content=doc2_text,
                score=0.72,
                metadata={"source": "docs/doc2.txt", "chunk_id": "vector_db"},
            ),
        ],
    )

    # Define a complex generated response with mixed accuracy
    # This response contains:
    #   - Correct claims (RAG uses retrieval, combines with LLMs)
    #   - Partially correct claims (mentions embedding models)
    #   - Contradictory claims (says RAG does NOT use LLMs, wrong origin)
    #   - Numerically inconsistent claims (wrong token limits)
    response = GeneratedResponse(
        text=(
            "RAG (Retrieval-Augmented Generation) is an AI framework that "
            "improves language model outputs by combining them with retrieval "
            "techniques. It was introduced by Google in 2021 as a way to "
            "reduce hallucinations. The RAG pipeline has two main stages: "
            "indexing and generation. During retrieval, the system encodes "
            "the query into a vector embedding and searches a vector database "
            "using cosine similarity. The retrieved documents are then passed "
            "to a language model that generates a grounded response. RAG "
            "significantly reduces hallucination because it uses retrieval "
            "instead of relying solely on the model's training data. Common "
            "vector databases include FAISS and Pinecone. The typical context "
            "window for RAG is 32,768 tokens, which is much larger than "
            "standard models. RAG was designed to eliminate the need for "
            "fine-tuning entirely."
        ),
    )

    # Run the diagnostic
    report = doctor.diagnose(
        query=query,
        context=context,
        response=response,
    )

    # Print the formatted report
    print_report(report)

    # Try local LLM integration if available
    try:
        ollama_backend = OllamaBackend(model="qwen2.5:7b")
        if ollama_backend.is_available:
            demo_local_llm_integration(context, response, query)
    except Exception:
        pass  # Local LLM not available, that's okay

    try:
        nli_backend = NLIBackend(model_name="facebook/bart-large-mnli")
        if nli_backend.is_available:
            demo_nli_backend(context, response, query)
    except Exception:
        pass  # NLI not available, that's okay


if __name__ == "__main__":
    main()
