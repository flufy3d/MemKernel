"""Stage 5 end-to-end parity test: C++ MemKernelSession vs pure-Python reference (`tests/ref_py/session.py`).

Verifies that given identical turns, mock extraction/sleep LLM responses, and retrieval stack,
the C++ async write-queued session and the frozen pure-Python reference produce byte-for-byte
identical `.npz` store snapshots (`snapshot_hash()`) and identical recall results.
"""
from __future__ import annotations

from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import MockLLMBackend as CppMockLLM
from memkernel.session import MemKernelSession as CppSession
from tests.ref_py.llm import MockLLMBackend as RefMockLLM
from tests.ref_py.session import MemKernelSession as RefSession


def _make_deterministic_handler():
    call_idx = [0]

    def handler(msgs, kw):
        sn = kw.get("schema_name", "")
        if sn == "memkernel_memory_ops":
            call_idx[0] += 1
            n = call_idx[0]
            if n == 1:
                return {
                    "ops": [
                        {
                            "op": "ADD", "target_ids": [], "kind": "FACT", "src": "U",
                            "owner": "user", "tier": "core",
                            "text": "svc-auth listens on port 54321 in production.",
                            "entities": ["svc-auth", "port 54321"],
                        },
                        {
                            "op": "ADD", "target_ids": [], "kind": "FACT", "src": "U",
                            "owner": "user", "tier": "durable",
                            "text": "User prefers Rust and C11 for low-latency systems.",
                            "entities": ["Rust", "C11"],
                        },
                    ]
                }
            return {
                "ops": [
                    {
                        "op": "SUPERSEDE", "target_ids": [0], "kind": "FACT", "src": "U",
                        "owner": "user", "tier": "core",
                        "text": "svc-auth migrated to port 6443 in production.",
                        "entities": ["svc-auth", "port 6443"],
                    }
                ]
            }
        if sn == "memkernel_sleep_ops":
            return {"ops": []}
        return "Acknowledged."

    return handler


def test_cpp_session_matches_ref_py_session_byte_exact():
    tok = CharTokenizer()
    emb = HashEmbedder()
    rr = LexReranker()

    sc = StoreConfig(capacity_kb=64, m_dense=16, k_cand=16, k_one_hop_reserve=4, use_reranker=True, tau_rel=0.05)
    oc = OpsConfig(evict_chunk=2, update_style_focus=False)
    scfg = SessionConfig(arm="memkernel", model="mock-m", window_k=2, max_recalled_items=8, auto_sleep_enabled=False)

    cpp_sess = CppSession(
        CppMockLLM(handler=_make_deterministic_handler()),
        tok, emb, rr,
        session_cfg=scfg, store_cfg=sc, ops_cfg=oc, session_id="parity-test",
    )
    ref_sess = RefSession(
        RefMockLLM(handler=_make_deterministic_handler()),
        tok, emb, rr,
        session_cfg=scfg, store_cfg=sc, ops_cfg=oc, session_id="parity-test",
    )
    try:
        turns = [
            (1, "svc-auth listens on port 54321 in production.", "Got it, port 54321."),
            (1, "I prefer Rust and C11 for low-latency systems.", "Noted."),
            (1, "Let's check latency targets.", "Under 60 ms."),
            (2, "Update: svc-auth migrated to port 6443 in production.", "Updated to 6443."),
            (2, "Any other services changed?", "No others."),
        ]
        for day, u, a in turns:
            cpp_sess.ingest_turn(u, assistant=a, day=day, sleep_on_day_change=False)
            ref_sess.ingest_turn(u, assistant=a, day=day, sleep_on_day_change=False)

        cpp_sess.end_session()
        ref_sess.end_session()

        assert cpp_sess.store is not None and ref_sess.store is not None
        assert cpp_sess.store.snapshot_hash() == ref_sess.store.snapshot_hash()

        for q in ("What port does svc-auth use?", "What languages does the user prefer?"):
            c_rec = cpp_sess.recall(q, record_hits=False)
            r_hits, _ = ref_sess._retrieve(q, record_hits=False)
            assert [h["item_id"] for h in c_rec["hits"]] == [h["item_id"] for h in r_hits]
            assert [h["text"] for h in c_rec["hits"]] == [h["text"] for h in r_hits]
            assert c_rec["profile_block"] == ref_sess._format_profile_block()
            assert c_rec["recalled_block"] == ref_sess._format_recalled_block(r_hits)
    finally:
        cpp_sess.close()
