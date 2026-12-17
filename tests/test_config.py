"""Tests for unified MemKernelConfig (32 KB - 1024 KB, presets, JSON roundtrip, env overrides)."""
from __future__ import annotations

from pathlib import Path

import pytest

from memkernel.config import MemKernelConfig, StoreConfig


def test_capacity_bounds_32kb_to_1024kb():
    for kb in (32, 64, 128, 256, 512, 1024):
        sc = StoreConfig(capacity_kb=kb)
        assert sc.capacity_bytes == kb * 1024
        assert sc.tx_bytes is not None and sc.tx_bytes >= 2816

    with pytest.raises(ValueError):
        StoreConfig(capacity_kb=16)
    with pytest.raises(ValueError):
        StoreConfig(capacity_kb=2048)


def test_presets_and_json_roundtrip(tmp_path: Path):
    for prov in ("openai_compatible", "deepseek", "ollama", "vllm", "opencode_go", "mock"):
        cfg = MemKernelConfig.from_preset(256, provider=prov)
        assert cfg.store.capacity_kb == 256
        out = tmp_path / f"{prov}.json"
        cfg.to_file(out)
        loaded = MemKernelConfig.from_file(out)
        assert loaded.store.capacity_kb == 256
        assert loaded.llm.provider == prov
        assert loaded.session.window_k == cfg.session.window_k


def test_repo_config_presets_load_cleanly():
    cfg_dir = Path(__file__).resolve().parents[1] / "configs"
    files = sorted(cfg_dir.glob("*.json"))
    assert len(files) >= 4
    for f in files:
        cfg = MemKernelConfig.from_file(f)
        assert 32 <= cfg.store.capacity_kb <= 1024


def test_env_overrides(monkeypatch):
    monkeypatch.setenv("MEMKERNEL_CAPACITY_KB", "512")
    monkeypatch.setenv("MEMKERNEL_MODEL", "custom-local-70b")
    monkeypatch.setenv("MEMKERNEL_WINDOW_K", "6")
    monkeypatch.setenv("MEMKERNEL_RETRIEVAL_BACKEND", "cpu_hash")
    cfg = MemKernelConfig.from_preset(128).apply_env_overrides()
    assert cfg.store.capacity_kb == 512
    assert cfg.llm.model == "custom-local-70b"
    assert cfg.session.window_k == 6
    assert cfg.retrieval.backend == "cpu_hash"
