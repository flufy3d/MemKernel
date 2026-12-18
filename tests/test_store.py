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


def test_mvcc_cold_history_archive_isolation_and_band_minus1_eviction():
    st = _make_store(64, use_reranker=False, low_water_archive=0.75)
    st.advance_day(1)
    old_id = st.write_item("svc-api listens on port 8080.", src="U", owner="user", tier="core", entities=["svc-api", "port"])
    st.advance_day(5)
    new_id = st.supersede_items([old_id], "svc-api listens on port 54321.", src="U", owner="user", tier="core", entities=["svc-api", "port"])
    st.verify_invariants()

    # Old item archived in-place as IF_HISTORY / BUFFER, excluded from profile & include_history=False reads
    assert st.is_history_item(old_id) and not st.is_history_item(new_id)
    assert st.stats_counters["archived_history"] == 1
    prof = st.build_profile_sections()
    assert all("8080" not in x for x in prof["user_core"])
    assert any("54321" in x for x in prof["user_core"])

    active_only = st.read("svc-api port", include_history=False)
    assert all(not h.is_history for h in active_only)
    assert any("54321" in h.text for h in active_only)

    with_hist = st.read("svc-api port 8080", include_history=True)
    hist_hits = [h for h in with_hist if h.is_history]
    assert len(hist_hits) == 1 and hist_hits[0].superseded_day == 5 and "8080" in hist_hits[0].text

    # Cold history is excluded from dirty_canonical_clusters
    clusters = st.dirty_canonical_clusters()
    assert all(old_id not in iids for iids in clusters.values())

    # Eviction reclaims IF_HISTORY (band -1) strictly before active BUFFER/EVENT/CORE items
    buf_id = st.write_item("Fresh active buffer note.", src="U", owner="user", tier="buffer", entities=["tmp"])
    victim = st._evict_one(allow_core=True)
    assert victim == old_id
    assert "Fresh active buffer note" in st.read_item_text(buf_id)


def test_mvcc_supersede_multi_target_skips_archiving_duplicate_new_text():
    st = _make_store(64, use_reranker=False, low_water_archive=0.75)
    st.advance_day(1)
    id_old = st.write_item("Project uses Python 3.9.", src="U", owner="user", tier="durable", entities=["project"])
    st.advance_day(4)
    id_cur = st.write_item("Project uses Python 3.12.", src="U", owner="user", tier="durable", entities=["project"])
    st.supersede_items([id_old, id_cur], "Project uses Python 3.12.", src="U", owner="user", tier="durable", entities=["project"])
    st.verify_invariants()
    hist_texts = [x["text"] for x in st.active_items(include_history=True) if x["is_history"]]
    assert len(hist_texts) == 1 and "3.9" in hist_texts[0]


def test_idf_entity_weighting_damps_mega_hub_and_sorts_dirty_clusters():
    st = _make_store(128, use_reranker=False)
    # Create a mega-hub entity "HubPerson" with 20 unrelated notes + 1 specific rare bridge entity "quantum-router"
    for i in range(20):
        st.write_item(f"HubPerson drank tea flavor #{i} on day {i}.", src="U", owner="other", tier="event", entities=["HubPerson"])
    target_id = st.write_item("HubPerson configured quantum-router with token QR991.", src="U", owner="other", tier="durable", entities=["HubPerson", "quantum-router"])
    linked_id = st.write_item("Module quantum-router uses cipher AES-256-GCM.", src="U", owner="user", tier="durable", entities=["quantum-router"])

    # Dirty clusters sorted by size descending (HubPerson cluster of 21 comes before quantum-router cluster of 2)
    clusters = list(st.dirty_canonical_clusters().values())
    assert len(clusters) >= 2 and len(clusters[0]) >= len(clusters[1])

    # Specific rare entity bridge surfaces linked_id cleanly above noisy HubPerson items
    hits = st.read("What cipher does HubPerson's quantum-router use?", max_items=4)
    hit_ids = [h.item_id for h in hits]
    assert target_id in hit_ids and linked_id in hit_ids


def test_u_gt_t_gt_a_eviction_and_fair_queued_read_lanes():
    st = _make_store(128, use_reranker=False, k_cand=12, m_dense=12)
    u_ev = st.write_item("User bought rare coin set #1 on 2023-05-01.", src="U", owner="user", tier="event", entities=["user", "rare coin"])
    a_ev = st.write_item("Assistant listed rare coin trivia #1.", src="A", owner="assistant", tier="event", entities=["assistant", "rare coin"])
    # Band 0 EVENT(A) must be evicted strictly before Band 1 EVENT(U)
    assert st._eviction_key(a_ev)[0] < st._eviction_key(u_ev)[0]
    victim = st._evict_one(allow_core=True)
    assert victim == a_ev and "rare coin set #1" in st.read_item_text(u_ev)

    # Fair-queued read lanes: even with 16 A items, U items keep >= 2/3 of k_cand and include_src_a=False filters A
    u_ids = [u_ev]
    for i in range(2, 10):
        u_ids.append(st.write_item(f"User collected rare item #{i}.", src="U", owner="user", tier="event", entities=["user", "rare"]))
    for i in range(16):
        st.write_item(f"Assistant trivia about rare items #{i}.", src="A", owner="assistant", tier="event", entities=["assistant", "rare"])

    hits_all, trace = st.read("rare items", max_items=12, token_budget=2000, return_trace=True)
    a_cands = [c for c in trace["candidates"] if c["src"] == "A"]
    assert 1 <= len(a_cands) <= max(1, st.cfg.k_cand // 3)
    assert any(h.item_id in u_ids for h in hits_all)

    hits_ut = st.read("rare items", include_src_a=False, max_items=12, token_budget=2000)
    assert all(h.src != ItemSrc.A for h in hits_ut)
