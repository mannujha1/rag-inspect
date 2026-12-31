"""Backends package for RAG-Inspect.

Provides backend integrations for LLM-based and
deterministic analysis.
"""

from rag_inspect.backends.base import BackendBase
from rag_inspect.backends.ollama import OllamaBackend
from rag_inspect.backends.nli import NLIBackend

__all__ = [
    "BackendBase",
    "NLIBackend",
    "OllamaBackend",
]
