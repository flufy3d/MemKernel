"""Tests for MemKernelStore across configurable capacities (32 KB to multi-MB), invariants, U>T>A lock, Tx, eviction, and persistence."""
from __future__ import annotations

from pathlib import Path

import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.store import (
    ItemOwner,
    ItemSrc,
    ItemTier,
    MemKernelStore,
    SourceLockError,
    TxBudgetError,
    compute_layout,
)


def _make_store(kb: int = 32, **kwargs) -> MemKernelStore:
    return MemKernelStore(
        CharTokenizer(),
        HashEmbedder(),
        LexReranker(),
        config=StoreConfig(capacity_kb=kb, **kwargs),
    )


@pytest.mark.parametrize("kb", [32, 64, 128, 256, 512, 1024, 4096])
def test_layout_and_write_across_full_range(kb: int):
    L = compute_layout(capacity_bytes=kb * 1024)
    assert L.layout_bytes <= kb * 1024
    st = _make_store(kb=kb)
    assert st.buffer_bytes() == L.layout_bytes
    iid = st.write_item(f"Service port is {40000 + kb} on host-{kb}.internal", src="U", owner="user", tier="core", entities=[f"host-{kb}"])
    assert st.read_item_text(iid).startswith("Service port")
    st.verify_invariants()


def test_source_lock_u_gt_t_gt_a():
    st = _make_store(32)
    u_id = st.write_item("User strictly forbids legacy-xml.", src="U", owner="user", tier="core", entities=["repo"])
    t_id = st.write_item("CI log error E504 on svc-auth.", src="T", owner="tool", tier="durable", entities=["svc-auth"])

    # T and A cannot override U
    with pytest.raises(SourceLockError):
        st.supersede_items([u_id], "Allow legacy-xml.", src="T", owner="tool", tier="durable")
    with pytest.raises(SourceLockError):
        st.supersede_items([u_id], "Allow legacy-xml.", src="A", owner="assistant", tier="durable")
    # A cannot override T
    with pytest.raises(SourceLockError):
        st.supersede_items([t_id], "No errors.", src="A", owner="assistant", tier="durable")
    # U can override both U and T
    new_id = st.supersede_items([t_id], "svc-auth E504 fixed by user.", src="U", owner="user", tier="durable")
    assert "fixed" in st.read_item_text(new_id)


def test_transaction_atomic_rollback_and_budget():
    st = _make_store(32)
    st.write_item("User lives in Tokyo.", src="U", owner="user", tier="core", entities=["user"])
    h_before = st.snapshot_hash()

    with pytest.raises(RuntimeError):
        with st.transaction(staged_bytes=128):
            st.write_item("Temporary corrupted write.", src="U", owner="user", tier="event", entities=["tmp"])
            raise RuntimeError("boom")
    assert st.snapshot_hash() == h_before

    with pytest.raises(TxBudgetError):
        with st.transaction(staged_bytes=st.layout.tx_bytes + 1):
            pass


def test_tiered_eviction_protects_core_over_buffer_and_tool():
    st = _make_store(32, low_water_online=0.99, verify_every_op=False)
    core_id = st.write_item("User name is Lin and allergic to peanuts.", src="U", owner="user", tier="core", entities=["user"])
    buf_id = st.write_item("Random weather smalltalk today.", src="U", owner="user", tier="buffer", entities=["chat"])
    for i in range(130):
        st.write_item(f"Tool diagnostic line {i} code ERR_{i:04d}.", src="T", owner="tool", tier="event", entities=[f"job{i % 10}"])
    st.verify_invariants()
    assert "allergic to peanuts" in st.read_item_text(core_id)
    assert all("Random weather smalltalk" not in it["text"] for it in st.active_items())


def test_one_hop_entity_expansion_and_max_items():
    st = _make_store(64, use_reranker=False)
    st.write_item("Colleague Maya owns service atlas-gw.", src="U", owner="other", tier="durable", entities=["Maya", "atlas-gw"])
    st.write_item("Service atlas-gw listens on port 54321.", src="U", owner="user", tier="durable", entities=["atlas-gw"])
    st.write_item("Unrelated gardening note about roses.", src="U", owner="user", tier="event", entities=["garden"])

    hits = st.read("What port does Maya's service use?", max_items=2)
    assert len(hits) <= 2
    joined = " ".join(h.text for h in hits)
    assert "atlas-gw" in joined and "54321" in joined


def test_save_and_from_file_restores_exact_layout(tmp_path: Path):
    st = _make_store(256)
    st.write_item("Repo uses pytest -q and port 54321.", src="U", owner="user", tier="core", entities=["repo"])
    st.write_style_focus("Concise engineering replies.")
    snap = tmp_path / "brain_256kb.npz"
    st.save(snap)

    restored = MemKernelStore.from_file(snap, CharTokenizer(), HashEmbedder(), LexReranker())
    assert restored.layout.capacity_bytes == 256 * 1024
    assert restored.snapshot_hash() == st.snapshot_hash()
