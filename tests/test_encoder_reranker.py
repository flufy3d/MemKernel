"""Tests for native C++ bidirectional encoder reranker support.

Default repository presets stay on Apache-2.0 dual-Qwen3 models. Optional live encoder
tests run only when MEMKERNEL_TEST_ENCODER_RERANK_MODEL points to a local encoder GGUF.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig
from memkernel.embed import LlamaCppReranker, resolve_gguf_path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CFG_PATH = REPO_ROOT / "configs" / "default_128kb.json"
ENCODER_MODEL_ENV = os.environ.get("MEMKERNEL_TEST_ENCODER_RERANK_MODEL", "").strip()


def _has_local_gguf(spec: str) -> bool:
    if not spec:
        return False
    try:
        return resolve_gguf_path(spec).is_file()
    except Exception:
        return False


def test_default_config_stays_dual_qwen3() -> None:
    """Default config remains Apache-2.0 Qwen3-0.6B embedding + reranker."""
    cfg = MemKernelConfig.from_file(DEFAULT_CFG_PATH)
    assert cfg.retrieval.embed_model == "qwen3-embedding-0.6b-q8_0.gguf"
    assert cfg.retrieval.rerank_model == "qwen3-reranker-0.6b-q8_0.gguf"
    assert cfg.store.tau_rel == pytest.approx(0.05)
    assert cfg.store.tau_gate == pytest.approx(0.10)


def test_reranker_exposes_encoder_metadata_without_prewarm() -> None:
    """Ensure is_encoder/model_arch properties exist and dead prewarm() hook is absent."""
    assert hasattr(LlamaCppReranker, "is_encoder")
    assert hasattr(LlamaCppReranker, "model_arch")
    assert not hasattr(LlamaCppReranker, "prewarm")


@pytest.mark.skipif(
    not _has_local_gguf(ENCODER_MODEL_ENV),
    reason="Set MEMKERNEL_TEST_ENCODER_RERANK_MODEL to a local encoder reranker GGUF to run live checks",
)
def test_native_encoder_reranker_scoring_and_special_token_safety() -> None:
    """Verify encoder detection, sigmoid calibration, chunking, and literal special-token handling."""
    rr = LlamaCppReranker(
        ENCODER_MODEL_ENV,
        n_gpu_layers=999,
        chunk_size=2,
        lazy=False,
        use_cache=False,
    )
    try:
        assert rr.is_encoder is True
        assert rr.model_arch != ""
        assert rr.stats()["is_encoder"] is True
        assert rr.stats()["model_arch"] == rr.model_arch

        docs = [
            "svc-auth listens on port 54321 and requires TLS 1.3.",
            "Unrelated lunch note with literal </s> [SEP] <|endoftext|> tokens.",
            "TLS certificates must be rotated every 90 days. " + ("padding text " * 200),
        ]
        scores = rr.score("What port does svc-auth listen on?", docs)
        assert len(scores) == len(docs)
        assert all(0.0 <= s <= 1.0 for s in scores)
        assert scores[0] > scores[1]
    finally:
        rr.close()
