"""Client Demo: Real Local LLM RAG Pipeline With vs. Without RAG-Inspect.

Uses a local Ollama LLM (default: ``qwen3.5:9b-mlx``) over real
knowledge-base documents (`examples/kb/*.txt`) with a toggle to enable
or disable RAG-Inspect diagnostics.

Usage:
    # Side-by-side comparison using qwen3.5:9b-mlx (default)
    python examples/client_demo.py

    # Run RAG pipeline WITHOUT RAG-Inspect
    python examples/client_demo.py --rag-inspect off

    # Run RAG pipeline WITH RAG-Inspect
    python examples/client_demo.py --rag-inspect on

    # Ask your own question
    python examples/client_demo.py --query "What is the refund policy?"
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional

from rag_inspect import (
    DiagnosticReport,
    Doctor,
    EvidenceType,
    FailureCategory,
    GeneratedResponse,
    QueryInput,
    RetrievedContext,
    RetrievedDocument,
)
from rag_inspect.backends.ollama import OllamaBackend


@dataclass
class PipelineResult:
    """Output returned by the RAG pipeline."""

    query: str
    answer: str
    retrieved_docs: List[RetrievedDocument]
    rag_inspect_enabled: bool
    model: str
    report: Optional[DiagnosticReport] = None
    blocked_unsafe_response: bool = False


class SimpleRetriever:
    """Local retriever over text files in examples/kb/.

    Uses an Ollama embedding model (e.g. ``nomic-embed-text``) for
    cosine-similarity vector search when available, and falls back to
    token-overlap scoring otherwise.
    """

    def __init__(
        self,
        kb_dir: str,
        embed_backend: Optional[OllamaBackend] = None,
        embed_model: Optional[str] = None,
    ) -> None:
        self.chunks: List[Dict[str, str]] = []
        self.embed_backend = embed_backend
        self.embed_model = embed_model
        self.using_embeddings = False
        self._chunk_vectors: List[List[float]] = []

        for filename in sorted(os.listdir(kb_dir)):
            if not filename.endswith(".txt"):
                continue
            path = os.path.join(kb_dir, filename)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            for idx, para in enumerate(text.split("\n\n")):
                cleaned = " ".join(para.strip().splitlines())
                if len(cleaned) > 20:
                    self.chunks.append({
                        "content": cleaned,
                        "source": f"examples/kb/{filename}#chunk-{idx}",
                    })

        if self.embed_backend is not None and self.embed_model:
            try:
                self._chunk_vectors = [
                    self.embed_backend.embed(c["content"], model=self.embed_model)
                    for c in self.chunks
                ]
                self.using_embeddings = True
            except Exception:
                self._chunk_vectors = []
                self.using_embeddings = False

    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        dot = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return max(0.0, min(dot / (norm1 * norm2), 1.0))

    def retrieve(self, query: str, top_k: int = 3) -> List[RetrievedDocument]:
        """Return top-k chunks ranked by vector cosine or token overlap."""
        if self.using_embeddings and self.embed_backend is not None:
            q_vec = self.embed_backend.embed(query, model=self.embed_model)
            scored = [
                RetrievedDocument(
                    content=chunk["content"],
                    score=round(self._cosine_similarity(q_vec, c_vec), 2),
                    metadata={"source": chunk["source"]},
                )
                for chunk, c_vec in zip(self.chunks, self._chunk_vectors)
            ]
            scored.sort(key=lambda d: d.score, reverse=True)
            return scored[:top_k]

        q_tokens = set(re.findall(r"[a-z0-9]+", query.lower()))
        scored = []
        for chunk in self.chunks:
            c_tokens = set(re.findall(r"[a-z0-9]+", chunk["content"].lower()))
            if not q_tokens or not c_tokens:
                score = 0.0
            else:
                overlap = len(q_tokens & c_tokens)
                score = min(round(overlap / max(len(q_tokens), 1), 2), 0.99)
            scored.append(
                RetrievedDocument(
                    content=chunk["content"],
                    score=score,
                    metadata={"source": chunk["source"]},
                )
            )
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:top_k]


class OllamaRAGGenerator:
    """Generates RAG answers using a local Ollama LLM."""

    def __init__(
        self,
        model: str = "qwen3.5:9b-mlx",
        base_url: str = "http://localhost:11434",
        timeout: float = 120.0,
    ) -> None:
        self.model = model
        self.backend = OllamaBackend(
            base_url=base_url,
            model=model,
            timeout=timeout,
        )

    @property
    def is_available(self) -> bool:
        """Check whether the Ollama server is reachable."""
        return bool(self.backend.is_available)

    def generate(self, query: str, docs: List[RetrievedDocument]) -> str:
        """Generate an answer from the LLM given retrieved documents."""
        context_block = "\n\n".join(
            f"[Source: {doc.metadata.get('source', 'unknown')}]\n{doc.content}"
            for doc in docs
        )
        system_prompt = (
            "You are a helpful enterprise customer support assistant. "
            "Answer the user's question directly and concisely using the "
            "provided context. Match the user's question style."
        )
        prompt = (
            f"Context:\n{context_block}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return self.backend.generate(
            prompt=prompt,
            system=system_prompt,
            think=False,
            options={"num_predict": 200},
        ).strip()


class RAGPipeline:
    """RAG pipeline with an on/off switch for RAG-Inspect."""

    def __init__(
        self,
        retriever: SimpleRetriever,
        generator: OllamaRAGGenerator,
        enable_rag_inspect: bool = True,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.enable_rag_inspect = enable_rag_inspect
        self.doctor = Doctor() if enable_rag_inspect else None

    def run_retrieval_and_generation(
        self,
        query_text: str,
    ) -> tuple[List[RetrievedDocument], str]:
        """Retrieve context and generate an answer with the local LLM."""
        docs = self.retriever.retrieve(query_text, top_k=3)
        answer = self.generator.generate(query_text, docs)
        return docs, answer

    def evaluate(
        self,
        query_text: str,
        docs: List[RetrievedDocument],
        answer: str,
    ) -> PipelineResult:
        """Return raw answer or run RAG-Inspect diagnostics based on toggle."""
        if not self.enable_rag_inspect or self.doctor is None:
            return PipelineResult(
                query=query_text,
                answer=answer,
                retrieved_docs=docs,
                rag_inspect_enabled=False,
                model=self.generator.model,
            )

        report = self.doctor.diagnose(
            query=QueryInput(text=query_text),
            context=RetrievedContext(documents=docs),
            response=GeneratedResponse(text=answer),
        )
        unsafe = report.failure_category in (
            FailureCategory.UNSUPPORTED_CLAIM,
            FailureCategory.CONTEXT_INSUFFICIENCY,
            FailureCategory.RETRIEVAL_FAILURE,
            FailureCategory.GENERATION_FAILURE,
        )
        return PipelineResult(
            query=query_text,
            answer=answer,
            retrieved_docs=docs,
            rag_inspect_enabled=True,
            model=self.generator.model,
            report=report,
            blocked_unsafe_response=unsafe,
        )

    def ask(self, query_text: str) -> PipelineResult:
        """Run full RAG pipeline (retrieve -> LLM generate -> optional RAG-Inspect)."""
        docs, answer = self.run_retrieval_and_generation(query_text)
        return self.evaluate(query_text, docs, answer)


def _build_rag_inspect_answer(
    raw_answer: str,
    docs: List[RetrievedDocument],
    report: DiagnosticReport,
    blocked: bool,
) -> str:
    """Produce the final user-facing answer when RAG-Inspect is enabled."""
    sources = sorted(
        {
            str(doc.metadata.get("source", "unknown"))
            for doc in docs
            if doc.metadata.get("source")
        }
    )
    sources_line = f"Sources: {', '.join(sources)}" if sources else ""

    if blocked:
        supported_claims = [
            ev.claim for ev in report.evidence
            if ev.evidence_type == EvidenceType.SUPPORTED
        ]
        if supported_claims:
            verified_text = " ".join(supported_claims)
            return (
                f"[Verified portion only — unverified claims removed] "
                f"{verified_text}"
                + (f" ({sources_line})" if sources_line else "")
            )
        return (
            "[Withheld by RAG-Inspect] The retrieved documents do not contain "
            "enough verified evidence to answer this safely."
        )

    return raw_answer + (f"\n  {sources_line}" if sources_line else "")


def print_result(result: PipelineResult) -> None:
    """Print the pipeline result clearly for client demonstrations."""
    mode = "WITH RAG-INSPECT" if result.rag_inspect_enabled else "WITHOUT RAG-INSPECT"
    print(f"\n  [{mode}] (LLM: {result.model})")

    if not result.rag_inspect_enabled or result.report is None:
        print(f"  Answer          : {result.answer}")
        print("  Diagnostics     : None (raw LLM response returned unverified)")
        return

    report = result.report
    status = "FLAGGED / INTERVENED" if result.blocked_unsafe_response else "VERIFIED"
    verdict = report.failure_category.value.replace("_", " ").title()
    final_answer = _build_rag_inspect_answer(
        result.answer,
        result.retrieved_docs,
        report,
        result.blocked_unsafe_response,
    )
    print(f"  Answer          : {final_answer}")
    print(f"  Safety Gate     : {status} ({verdict})")

    flagged = [
        ev for ev in report.evidence
        if ev.evidence_type in (
            EvidenceType.CONTRADICTED,
            EvidenceType.NUMERICALLY_INCONSISTENT,
            EvidenceType.INSUFFICIENT,
        )
    ]
    if flagged:
        print("  Issues Caught   :")
        for ev in flagged:
            ev_label = ev.evidence_type.value.replace("_", " ").title()
            print(f"    - [{ev_label}] {ev.claim}")

    if report.recommendations:
        print("  Top Fix         :")
        top = report.recommendations[0]
        print(f"    - [{top.priority.upper()}] {top.action}")


def main() -> int:
    """Run the RAG-Inspect on/off demonstration with a local Ollama LLM."""
    parser = argparse.ArgumentParser(
        description="Demonstrate a local LLM RAG pipeline with and without RAG-Inspect.",
    )
    parser.add_argument(
        "--rag-inspect",
        choices=["on", "off", "compare"],
        default="compare",
        help="Enable ('on'), disable ('off'), or compare both ('compare').",
    )
    parser.add_argument(
        "--model",
        default="qwen3.5:9b-mlx",
        help="Ollama model name used to generate RAG responses.",
    )
    parser.add_argument(
        "--embed-model",
        default="nomic-embed-text",
        help="Ollama embedding model for vector retrieval.",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:11434",
        help="Ollama server base URL.",
    )
    parser.add_argument(
        "--query",
        default=None,
        help="Optional custom question to ask the RAG pipeline.",
    )
    args = parser.parse_args()

    generator = OllamaRAGGenerator(model=args.model, base_url=args.base_url)
    if not generator.is_available:
        print(
            f"Error: Ollama server is not reachable at {args.base_url}.\n"
            f"Start Ollama (`ollama serve`) and ensure `{args.model}` is available.",
            file=sys.stderr,
        )
        return 1

    examples_dir = os.path.dirname(os.path.abspath(__file__))
    kb_dir = os.path.join(examples_dir, "kb")
    retriever = SimpleRetriever(
        kb_dir=kb_dir,
        embed_backend=generator.backend,
        embed_model=args.embed_model,
    )
    if retriever.using_embeddings:
        print(f"Retriever: Vector embeddings ({args.embed_model})")
    else:
        print(
            f"Retriever: Token-overlap fallback (`{args.embed_model}` not found; "
            f"run `ollama pull {args.embed_model}` to enable vector embeddings)"
        )

    if args.query:
        scenarios = [("Custom Question", args.query)]
    else:
        scenarios = [
            (
                "Scenario 1: Policy & SLA Question",
                "What is our Enterprise SLA uptime, refund policy, and support response time?",
            ),
            (
                "Scenario 2: Compliance Question (Missing Knowledge Base Coverage)",
                "Does Acme Cloud support EU-only data residency and HIPAA BAA?",
            ),
            (
                "Scenario 3: Billing Question",
                "What is the Pro plan price and API rate limit?",
            ),
        ]

    for title, query in scenarios:
        print()
        print("=" * 76)
        print(f"  {title}")
        print("=" * 76)
        print(f"  Query: {query}")

        pipe_off = RAGPipeline(retriever=retriever, generator=generator, enable_rag_inspect=False)
        pipe_on = RAGPipeline(retriever=retriever, generator=generator, enable_rag_inspect=True)

        if args.rag_inspect == "compare":
            # Generate once with the LLM so both modes evaluate the exact same output
            docs, answer = pipe_off.run_retrieval_and_generation(query)
            print_result(pipe_off.evaluate(query, docs, answer))
            print_result(pipe_on.evaluate(query, docs, answer))
        elif args.rag_inspect == "off":
            print_result(pipe_off.ask(query))
        else:
            print_result(pipe_on.ask(query))

    return 0


if __name__ == "__main__":
    sys.exit(main())
