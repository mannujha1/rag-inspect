"""Ollama backend for RAG-Inspect.

Provides integration with local Ollama models for
LLM-based claim verification and analysis.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

try:
    import httpx
except ImportError:
    httpx = None  # type: ignore[assignment]

from rag_inspect.backends.base import BackendBase


class OllamaBackend(BackendBase):
    """Backend for interacting with local Ollama models.

    Provides methods for sending prompts to Ollama and
    receiving responses for claim verification and
    other analysis tasks.
    """

    # Default models for different tasks
    DEFAULT_MODELS: Dict[str, str] = {
        "generate": "llama3",
        "verify": "llama3",
        "classify": "llama3",
        "extract": "llama3",
        "embed": "nomic-embed-text",
        "qwen": "qwen2.5:7b",
        "qwen-embed": "nomic-embed-text",
    }

    def __init__(
        self,
        base_url: str = "http://localhost:11434",
        model: Optional[str] = None,
        timeout: float = 30.0,
        models: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize the Ollama backend.

        Args:
            base_url: Ollama API base URL.
            model: Default model name for inference.
            timeout: Request timeout in seconds.
            models: Optional dict mapping task names to model names.
        """
        self.base_url = base_url
        self.timeout = timeout
        self._models = {**self.DEFAULT_MODELS, **(models or {})}
        if model:
            for task_key in ("generate", "verify", "classify", "extract"):
                if not models or task_key not in models:
                    self._models[task_key] = model
        self._model = model or self._models.get("generate", "llama3")
        self._qwen_model = models.get("qwen", "qwen2.5:7b") if models else "qwen2.5:7b"

    @property
    def name(self) -> str:
        """Return the backend name."""
        return "ollama"

    @property
    def is_available(self):  # type: ignore
        """Check if Ollama is reachable."""
        if httpx is None:
            return False
        try:
            import httpx as _httpx
            with _httpx.Client(timeout=5.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                return True
        except Exception:
            return False

    def _get_model(self, task: str = "generate") -> str:
        """Get the model for a given task."""
        return self._models.get(task, self._model)

    def generate(
        self,
        prompt: str,
        system: Optional[str] = None,
        think: Optional[bool] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Generate a response from the Ollama model.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            The generated response text.

        Raises:
            RuntimeError: If Ollama is not available.
        """
        if not self.is_available:
            raise RuntimeError(
                "Ollama backend is not available. "
                "Ensure Ollama is running at "
                f"{self.base_url}"
            )

        if httpx is None:
            raise RuntimeError(
                "httpx is required for Ollama backend. "
                "Install it with: pip install httpx"
            )

        payload: Dict[str, Any] = {
            "model": self._get_model("generate"),
            "prompt": prompt,
            "stream": False,
        }
        if system:
            payload["system"] = system
        if think is not None:
            payload["think"] = think
        if options:
            payload["options"] = options

        try:
            import httpx as _httpx
            with _httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    f"{self.base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()
                result = response.json()
                return result.get("response", "")
        except Exception as exc:
            raise RuntimeError(
                f"Ollama request failed: {exc}"
            ) from exc

    def verify_claim(
        self,
        claim: str,
        context: str,
    ) -> bool:
        """Verify a claim against provided context.

        Args:
            claim: The claim to verify.
            context: The context to verify against.

        Returns:
            True if the claim is supported by the context.

        Raises:
            RuntimeError: If Ollama is not available.
        """
        prompt = (
            f"Context:\n{context}\n\n"
            f"Claim:\n{claim}\n\n"
            f"Does the context support the claim? "
            f"Answer with YES or NO only."
        )
        response = self.generate(prompt)
        return "YES" in response.upper()

    def classify_evidence(
        self,
        claim: str,
        context: str,
    ) -> str:
        """Classify evidence for a claim against context.

        Args:
            claim: The claim to classify.
            context: The context to classify against.

        Returns:
            One of: 'supported', 'contradicted', 'insufficient'.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        prompt = (
            f"Context:\n{context}\n\n"
            f"Claim:\n{claim}\n\n"
            f"Classify the relationship between the context "
            f"and the claim. Answer with exactly one of: "
            f"supported, contradicted, insufficient."
        )
        response = self.generate(prompt)
        response_lower = response.lower().strip()
        for keyword in ("supported", "contradicted", "insufficient"):
            if keyword in response_lower:
                return keyword
        return "insufficient"

    def extract_claims(self, text: str) -> List[str]:
        """Extract factual claims from text.

        Args:
            text: The text to extract claims from.

        Returns:
            A list of claim strings.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        prompt = (
            "Extract all factual claims from the following text. "
            "Return each claim on a new line prefixed with '- '.\n\n"
            f"Text:\n{text}"
        )
        response = self.generate(prompt)
        claims: List[str] = []
        for line in response.splitlines():
            line = line.strip()
            if line.startswith("- "):
                claims.append(line[2:].strip())
        return claims

    def embed(self, text: str, model: Optional[str] = None) -> List[float]:
        """Generate an embedding vector for text using Ollama.

        Args:
            text: Input text to embed.
            model: Optional embedding model name override.

        Returns:
            Embedding vector as a list of floats.

        Raises:
            RuntimeError: If the backend is unavailable or request fails.
        """
        if httpx is None:
            raise RuntimeError(
                "httpx is required for Ollama backend. "
                "Install it with: pip install httpx"
            )

        embed_model = model or self._get_model("embed")
        try:
            import httpx as _httpx
            with _httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={
                        "model": embed_model,
                        "input": text,
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                if "embeddings" in data and data["embeddings"]:
                    return data["embeddings"][0]
                if "embedding" in data:
                    return data["embedding"]
                raise ValueError("Unexpected /api/embed response format")
        except Exception as exc:
            raise RuntimeError(
                f"Embedding request failed: {exc}"
            ) from exc

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts.

        Uses an embedding model to compute cosine similarity.

        Args:
            text1: First text.
            text2: Second text.

        Returns:
            Similarity score between 0.0 and 1.0.

        Raises:
            RuntimeError: If the backend is unavailable.
        """
        vec1 = self.embed(text1)
        vec2 = self.embed(text2)

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = sum(a * a for a in vec1) ** 0.5
        norm2 = sum(b * b for b in vec2) ** 0.5
        if norm1 == 0 or norm2 == 0:
            return 0.0
        return dot_product / (norm1 * norm2)
