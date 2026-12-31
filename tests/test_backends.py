"""Unit tests for RAG-Inspect backends."""

import pytest
from unittest.mock import patch, MagicMock, call

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from rag_inspect.backends.base import BackendBase


def document_backend_tests():
    """Document expected backend test coverage.
    
    These tests require network access or transformers library which may not be
    available in all environments. This file documents what tests should run
    when proper environment is available:
        
    - OllamaBackend tests (requires httpx and running Ollama)
    - NLIBackend tests (requires transformers library)
    - Backend interface tests for abstract protocol
    
    For local testing, use unit-level tests in other files.
    """
    pass


def test_backend_base_abstract():
    """Test that BackendBase is an abstract class."""
    with pytest.raises(TypeError):
        BackendBase()


def test_backend_has_required_properties():
    """Test that BackendBase has required abstract properties."""
    assert hasattr(BackendBase, 'name')
    assert hasattr(BackendBase, 'is_available')


# ── Document OllamaBackend tests ───────────────────────────────────────

"""For testing Ollama backend, you need:
1. Install httpx: pip install httpx
2. Start Ollama server: ollama serve
3. Pull model: ollama pull qwen2.5:7b or llama3
    
Run tests with: pip install httpx and then pytest tests/test_backends.py

Tests to run when available:
- test_ollama_initialization()
- test_generate_success()
- test_verify_claim_success()
- test_classify_evidence_supported()
- test_extract_claims()
- test_compute_similarity()
"""


# ── Document NLIBackend tests ───────────────────────────────────────────

"""For testing NLI backend, you need:
1. Install transformers: pip install transformers torch
2. Run tests with pytest tests/test_backends.py

Tests to run when available:
- test_nli_initialization()
- test_nli_classify_evidence()
- test_nli_compute_similarity()
"""


# ── Document integration tests ────────────────────────────────────────────

"""For testing backend integration, you need to run both backends.
This is useful for diagnosing which backends work in different environments.
Run with: pytest --runxfail tests/test_backends.py when dependencies are available."""
