# RAG-Inspect

An open-source, **local-first** Python SDK for diagnosing failures in Retrieval-Augmented Generation (RAG) pipelines.

Instead of returning a single opaque score, RAG-Inspect breaks down generated responses into individual claims, verifies them against retrieved context, classifies the failure mode, and provides **evidence-based root causes and actionable recommendations**—with zero paid cloud APIs required.

---

## Features

- **Claim Extraction (`ClaimExtractor`)**: Splits generated responses into individual factual statements, tracks provenance, and identifies numerical claims.
- **Evidence Verification (`EvidenceVerifier`)**: Classifies each claim as:
  - `supported` — grounded in the retrieved context
  - `contradicted` — conflicts with retrieved evidence
  - `numerically_inconsistent` — numerical values (e.g., dates, limits, prices) do not match retrieved context
  - `insufficient` — not enough evidence in the retrieved documents
- **Retrieval & Generation Diagnostics**:
  - `RetrievalAnalyzer`: Flags missing documents, low relevance scores, and sparse retrieval coverage.
  - `GenerationAnalyzer`: Validates response completeness and compares against an optional `ReferenceAnswer`.
- **Root Cause Analysis (`RootCauseAnalyzer`)**: Maps collected evidence onto a weighted failure taxonomy (`retrieval_failure`, `generation_failure`, `unsupported_claim`, `context_insufficiency`, `inconclusive`) with confidence scores and prioritized recommendations (`critical`, `high`, `medium`, `low`).
- **Multi-Format Reporting (`ReportGenerator`)**: Exports `DiagnosticReport` objects as human-readable text, JSON, or Markdown.
- **Optional Local Backends**:
  - `OllamaBackend`: Integrates with local Ollama models (e.g., `qwen3.5:9b-mlx`, `nomic-embed-text`) for generation, embeddings, claim verification, and similarity.
  - `NLIBackend`: Uses local HuggingFace `transformers` NLI models (e.g., `facebook/bart-large-mnli`) with deterministic fallback.
- **Typed & Framework-Independent**: Built on Pydantic v2 with PEP 561 type support (`py.typed`) and no LangChain/cloud lock-in.

---

## Installation

### Core SDK (deterministic diagnostics, Pydantic only)

```bash
pip install rag-inspect
```

### With optional local backends

```bash
# Ollama backend (adds httpx)
pip install "rag-inspect[ollama]"

# Local NLI backend (adds transformers + torch)
pip install "rag-inspect[nli]"
```

### From source (development)

```bash
pip install -e ".[dev]"
```

Or using `uv`:

```bash
uv build
```

---

## Usage

### Python API

```python
from rag_inspect import (
    Doctor,
    GeneratedResponse,
    QueryInput,
    ReferenceAnswer,
    RetrievedContext,
    RetrievedDocument,
)
from rag_inspect.reporting.report import ReportGenerator

doctor = Doctor()

report = doctor.diagnose(
    query=QueryInput(text="What is the Enterprise refund window?"),
    context=RetrievedContext(
        documents=[
            RetrievedDocument(
                content="Customers may request a full refund within 30 days of purchase.",
                score=0.91,
                metadata={"source": "policy/sla.pdf"},
            )
        ]
    ),
    response=GeneratedResponse(
        text="Customers may request a full refund within 90 days of purchase."
    ),
    reference=ReferenceAnswer(
        text="Customers may request a full refund within 30 days of purchase."
    ),
)

print("Failure Category:", report.failure_category.value)
for rc in report.root_causes:
    print(f"- {rc.category.value} (confidence: {rc.confidence:.2f})")
for rec in report.recommendations:
    print(f"  [{rec.priority.upper()}] {rec.action}")

# Export as Markdown or JSON
reporter = ReportGenerator()
print(reporter.generate_markdown(report))
```

### Command Line Interface (`rag-inspect`)

Check the installed version:

```bash
rag-inspect --version
```

Create a `context.json` file with your retrieved documents:

```json
[
  {
    "content": "RAG combines language models with information retrieval.",
    "score": 0.9,
    "metadata": {"source": "docs/rag.txt"}
  }
]
```

Run a diagnostic (outputs a JSON `DiagnosticReport`):

```bash
rag-inspect diagnose \
  --query "What is RAG?" \
  --response "RAG combines language models with information retrieval." \
  --context-file context.json \
  --reference "RAG combines language models with information retrieval."
```

You can also invoke the CLI via module execution:

```bash
python -m rag_inspect.cli diagnose --query "What is RAG?" --response "RAG uses retrieval."
```

---

## Included Examples

### 1. Basic Diagnostic Report

Runs deterministic claim extraction, numerical consistency checks, root cause analysis, and formatted reporting over [docs/doc1.txt](docs/doc1.txt) and [docs/doc2.txt](docs/doc2.txt):

```bash
python examples/basic_diagnosis.py
```

### 2. Live Local LLM + Vector RAG Demo (`with` vs. `without` RAG-Inspect)

Demonstrates a complete local RAG pipeline over [examples/kb/](examples/kb/) using Ollama (`qwen3.5:9b-mlx` for generation and `nomic-embed-text` for vector retrieval, with automatic token-overlap fallback if no embedding model is pulled):

```bash
# Side-by-side comparison: WITHOUT vs. WITH RAG-Inspect (default)
python examples/client_demo.py

# Ask your own question
python examples/client_demo.py --query "What is the refund window and does Acme Cloud support HIPAA?"

# Toggle RAG-Inspect on or off
python examples/client_demo.py --rag-inspect off
python examples/client_demo.py --rag-inspect on

# Specify a custom Ollama model or embedding model
python examples/client_demo.py --model qwen3.5:9b-mlx --embed-model nomic-embed-text
```

---

## Local Backends

### Ollama Backend

```python
from rag_inspect.backends.ollama import OllamaBackend

backend = OllamaBackend(model="qwen3.5:9b-mlx")
if backend.is_available:
    answer = backend.generate("Summarize RAG in one sentence.", think=False)
    is_supported = backend.verify_claim(
        claim="RAG uses retrieval.",
        context="RAG combines retrieval with generation.",
    )
```

### NLI Backend

```python
from rag_inspect.backends.nli import NLIBackend

nli = NLIBackend(model_name="facebook/bart-large-mnli")
if nli.is_available:
    label = nli.classify_evidence(
        claim="RAG was introduced in 2020.",
        context="The RAG architecture was introduced by Meta AI in 2020.",
    )
```

---

## Project Structure

```
rag-inspect/
├── src/
│   └── rag_inspect/
│       ├── __init__.py               # Public exports and dynamic __version__
│       ├── doctor.py                 # Main Doctor diagnostic engine
│       ├── models.py                 # Pydantic v2 input & diagnostic models
│       ├── cli.py                    # `rag-inspect` CLI entry point
│       ├── py.typed                  # PEP 561 type marker
│       ├── analyzers/
│       │   ├── claims.py             # Sentence & numerical claim extraction
│       │   ├── evidence_verifier.py  # Deterministic support, contradiction & numerical checks
│       │   ├── retrieval.py          # Retrieval score & coverage analyzer
│       │   └── generation.py         # Generation length & reference analyzer
│       ├── backends/
│       │   ├── base.py               # Abstract BackendBase interface
│       │   ├── ollama.py             # Local Ollama backend (generate, embed, verify)
│       │   └── nli.py                # Local transformers NLI backend
│       ├── diagnostics/
│       │   └── root_cause.py         # Weighted failure taxonomy & recommendations
│       └── reporting/
│           └── report.py             # Text, JSON, and Markdown report generator
├── examples/
│   ├── basic_diagnosis.py            # End-to-end diagnostic demo
│   ├── client_demo.py                # Live Ollama RAG demo (with vs. without RAG-Inspect)
│   └── kb/                           # Sample enterprise KB documents
├── docs/                             # Sample RAG documents
├── benchmarks/                       # Benchmark demo inputs
├── tests/                            # Pytest unit test suite
├── pyproject.toml                    # Build, packaging & setuptools-scm config
├── README.md                         # This file
└── LICENSE                           # MIT License
```

---

## Development

```bash
# Run unit tests
pytest tests/

# Format & lint
black src/ tests/
ruff check src/ tests/

# Type check
mypy src/

# Build wheel & source distribution (auto-versioned via setuptools-scm)
uv build
```

---

## Author

**Mannu Jha** — [jhamannukumar0@gmail.com](mailto:jhamannukumar0@gmail.com)

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
