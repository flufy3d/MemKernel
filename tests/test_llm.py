"""Tests for pluggable LLM backends (OpenAI-compatible, OpenCode Go circuit breaker, JSON fallback, Mock)."""
from __future__ import annotations

import pytest

from memkernel.config import LLMConfig
from memkernel.llm import (
    BillingViolationError,
    MockLLMBackend,
    OpenAICompatibleClient,
    OpenCodeGoClient,
    _extract_json_object,
    build_llm_client,
    verify_go_billing,
)


def test_extract_json_object_handles_fences_and_prose():
    assert _extract_json_object('{"ops": []}') == {"ops": []}
    assert _extract_json_object('```json\n{"ops": [{"op": "ADD"}]}\n```') == {"ops": [{"op": "ADD"}]}
    assert _extract_json_object('Here is the JSON:\n{"a": 1}\nDone.') == {"a": 1}
    assert _extract_json_object("not json at all") is None


def test_openai_compatible_url_normalization():
    c1 = OpenAICompatibleClient(base_url="http://127.0.0.1:8080/v1", model="local-model", api_key="EMPTY")
    assert c1.chat_url == "http://127.0.0.1:8080/v1/chat/completions"

    c2 = OpenAICompatibleClient(base_url="https://api.deepseek.com/v1/chat/completions", model="deepseek-chat", api_key="k")
    assert c2.chat_url == "https://api.deepseek.com/v1/chat/completions"


def test_opencode_go_billing_circuit_breaker():
    src, cost, allow = verify_go_billing({"opencode": {"billing_source": "go-plus", "cost": 0, "allowance": 0.012}})
    assert src == "go-plus" and cost == 0.0 and allow == pytest.approx(0.012)

    with pytest.raises(BillingViolationError):
        verify_go_billing({"opencode": {"billing_source": "balance", "cost": 0.002}})
    with pytest.raises(BillingViolationError):
        verify_go_billing({"prompt_tokens": 10})
    with pytest.raises(BillingViolationError):
        OpenCodeGoClient(chat_url="https://api.openai.com/v1/chat/completions")


def test_build_llm_client_factory():
    m = build_llm_client(LLMConfig(provider="mock", model="test-m"))
    assert isinstance(m, MockLLMBackend)
    obj, resp = m.chat_json([{"role": "user", "content": "hi"}], "s", {})
    assert obj is None and resp.model == "test-m"

    c = build_llm_client(LLMConfig(provider="llama_cpp", base_url="http://127.0.0.1:8080/v1", model="local-model", api_key="EMPTY"))
    assert isinstance(c, OpenAICompatibleClient)
    assert not c.enforce_go_billing
