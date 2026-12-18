"""Unit & mathematical property tests for MemKernel v0.5 Ring-0 engine."""
from __future__ import annotations

import numpy as np

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.ops import check_hard_literal_provenance
from memkernel.store import MemKernelStore


class _ControlledEmbedder:
    """Deterministic unit-vector embedder mapping topic prefixes to controlled orthogonal axes."""

    def __init__(self, dim: int = 128):
        self.dim = dim

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        low = text.lower()
        if "query_multi" in low:
            # 0.78 weight on axis 0 (painting), 0.62 weight on axis 1 (violin)
            v[0] = 0.78
            v[1] = 0.62
        elif "paint" in low or "clone" in low:
            v[0] = 0.99
            v[2] = 0.10
        elif "violin" in low or "unique" in low:
            v[1] = 1.0
        elif "bridge_a" in low:
            v[3] = 1.0
        elif "bridge_b" in low:
            v[4] = 1.0
        else:
            v[5] = 1.0
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def embed_docs(self, texts, dim: int = 128):
        return np.stack([self._vec(t) for t in texts], axis=0)

    def embed_query(self, text: str, dim: int = 128):
        return self._vec(text)

    def embed_names(self, names):
        return np.stack([self._vec(n) for n in names], axis=0)


def test_logdet_prevents_homogeneous_cluster_crowding():
    """6 near-identical painting items must not crowd out an orthogonal violin item in Top-4."""
    cfg = StoreConfig(
        capacity_kb=64, k_cand=4, m_dense=4, k_one_hop_reserve=1,
        use_reranker=False, logdet_tau=0.10, logdet_gamma=6.0, logdet_beta=0.0,
        lex_weight=0.0, ent_weight=0.0,
    )
    st = MemKernelStore(CharTokenizer(), _ControlledEmbedder(), None, config=cfg)
    for i in range(6):
        st.write_item(f"Melanie loves paint studio session #{i}.", entities=["Melanie", "painting"])
    v_id = st.write_item("Melanie practices violin daily.", entities=["Melanie", "violin"])

    hits = st.read("query_multi", record_hits=False, max_items=4)
    hit_ids = [h.item_id for h in hits]
    assert v_id in hit_ids, f"Log-Det failed to include orthogonal facet v_id={v_id}: got {hit_ids}"
    assert hit_ids.index(v_id) <= 2


def test_rate_distortion_leverage_evicts_redundant_clones_before_unique():
    """Within the same trust/tier band, redundant semantic clones must have lower psi than unique directions."""
    cfg = StoreConfig(capacity_kb=64, use_reranker=False, evict_alpha=4.0, evict_beta=0.2)
    st = MemKernelStore(CharTokenizer(), _ControlledEmbedder(), None, config=cfg)
    clone_ids = [
        st.write_item(f"clone topic note #{i}", tier="event", entities=["topic_a"])
        for i in range(5)
    ]
    uniq_id = st.write_item("unique orthogonal fact", tier="event", entities=["topic_b"])

    psi_clone = st._eviction_key(clone_ids[0])[1]
    psi_uniq = st._eviction_key(uniq_id)[1]
    assert psi_clone < psi_uniq, f"Expected clone psi ({psi_clone}) < unique psi ({psi_uniq})"
    assert st.shadow_price() == 0.0  # low pressure -> shadow price is 0


def test_stage1_epistemic_gate_zero_inject_on_low_confidence():
    """When top-1 reranker score < tau_gate, Stage-1 gate returns empty kept list cleanly."""
    class _LowReranker:
        def score(self, q, docs, instruction=""):
            return [0.06 for _ in docs]

    cfg = StoreConfig(capacity_kb=64, use_reranker=True, tau_rel=0.05, tau_gate=0.15)
    st = MemKernelStore(CharTokenizer(), HashEmbedder(), _LowReranker(), config=cfg)
    st.write_item("Caroline attended a support group in May 2023.", entities=["Caroline"])
    hits = st.read("Did Caroline buy a yacht?", record_hits=False)
    assert hits == []


def test_calendar_anchor_provenance_allows_resolved_dates_and_blocks_fabrications():
    """Resolved calendar years/ISO dates anchored to source year pass; fabricated ports/codes fail."""
    src = ["[1:56 pm on 17 July, 2023] Caroline: I went to a pride festival last year and joined mentoring last weekend."]
    ok_year, miss_year = check_hard_literal_provenance(
        "Caroline attended a pride festival in 2022.", src
    )
    assert ok_year and miss_year == []

    ok_iso, miss_iso = check_hard_literal_provenance(
        "Caroline joined a mentorship program on 2023-07-15.", src
    )
    assert ok_iso and miss_iso == []

    # Fabricated technical port / error code / unanchored far-away year must STILL be rejected!
    ok_port, miss_port = check_hard_literal_provenance("svc-auth runs on port 54321.", src)
    assert (not ok_port) and "54321" in miss_port

    ok_code, miss_code = check_hard_literal_provenance("Deployment failed with ERR_4012.", src)
    assert (not ok_code) and "ERR_4012" in miss_code

    ok_far_yr, miss_far_yr = check_hard_literal_provenance("Caroline moved in 1998.", src)
    assert (not ok_far_yr) and "1998" in miss_far_yr
