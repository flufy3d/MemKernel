"""Stage 4 tests: real-time prefetch/recall cache hit & miss, pause/resume, GPU priority,
CPU affinity, streaming chat_stream(), voice configs (k=32/16/8), and WebUI config preservation.
"""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from memkernel import _native as _N
from memkernel.config import LLMConfig, MemKernelConfig, OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder
from memkernel.llm import MockLLMBackend, build_llm_client
from memkernel.session import MemKernelSession
from memkernel.store import ItemKind, ItemOwner, ItemSrc, ItemTier
from memkernel.webui import WebUIApp


class CountingReranker:
    """Thread-safe deterministic reranker with optional delay for prefetch & pause testing."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.delay_s = delay_s
        self.calls = 0
        self.lock = threading.Lock()
        self.started_ev = threading.Event()

    def score(self, query: str, docs: list[str], instruction: str = "") -> list[float]:
        with self.lock:
            self.calls += 1
        self.started_ev.set()
        if self.delay_s > 0:
            time.sleep(self.delay_s)
        q = query.lower()
        return [0.95 if ("54321" in d or any(w in d.lower() for w in q.split() if len(w) >= 4)) else 0.15 for d in docs]


def _make_rt_session(rerank_delay_s: float = 0.0, **scfg_kw):
    tok = CharTokenizer()
    emb = HashEmbedder()
    rr = CountingReranker(delay_s=rerank_delay_s)
    llm = MockLLMBackend()
    sc = StoreConfig(capacity_kb=64, m_dense=16, k_cand=16, k_one_hop_reserve=4, tau_rel=0.05)
    scfg = SessionConfig(
        arm="memkernel",
        window_k=2,
        max_recalled_items=8,
        auto_sleep_enabled=False,
        **scfg_kw,
    )
    sess = MemKernelSession(llm, tok, emb, rr, session_cfg=scfg, store_cfg=sc, ops_cfg=OpsConfig(evict_chunk=4))
    assert sess.store is not None
    iid = sess.store.write_item(
        "svc-auth listens on port 54321 in production.",
        kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE,
        entities=["svc-auth", "port 54321"],
    )
    return sess, rr, iid


def test_prefetch_hit_miss_invalidation_and_hit_counting():
    sess, rr, iid = _make_rt_session(rerank_delay_s=0.04)
    try:
        # 1. Non-blocking prefetch returns immediately
        t0 = time.perf_counter()
        sess.prefetch("What port does svc-auth use?")
        pf_submit_ms = (time.perf_counter() - t0) * 1000.0
        assert pf_submit_ms < 20.0
        sess.wait_prefetch()
        assert rr.calls == 1

        # 2. Exact match recall hits prefetch cache without calling reranker again & updates useful_hits!
        hits_before = int(sess.store.items["useful_hits"][iid])
        t1 = time.perf_counter()
        res = sess.recall("What port does svc-auth use?", record_hits=True)
        hit_ms = (time.perf_counter() - t1) * 1000.0
        assert res["cache_hit"] is True
        assert rr.calls == 1
        assert hit_ms < 15.0
        assert any("54321" in h["text"] for h in res["hits"])
        assert int(sess.store.items["useful_hits"][iid]) == hits_before + 1

        # 3. Different final text misses cache and re-runs reranker
        res_miss = sess.recall("What port does svc-auth listen on?", record_hits=False)
        assert res_miss["cache_hit"] is False
        assert rr.calls == 2

        # 4. Store mutation invalidates stale prefetch cache automatically
        sess.prefetch("svc-auth port check")
        sess.wait_prefetch()
        assert rr.calls == 3
        sess.store.write_item(
            "svc-billing runs on port 9090.",
            kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE,
            entities=["svc-billing"],
        )
        res_stale = sess.recall("svc-auth port check", record_hits=False)
        assert res_stale["cache_hit"] is False
        assert rr.calls == 4
    finally:
        sess.close()


def test_prefetch_latest_wins_coalescing():
    sess, rr, _ = _make_rt_session(rerank_delay_s=0.03)
    try:
        sess.prefetch("What")
        sess.prefetch("What port")
        sess.prefetch("What port does svc-auth use?")
        sess.wait_prefetch()
        res = sess.recall("What port does svc-auth use?", record_hits=False)
        assert res["cache_hit"] is True
        assert rr.calls <= 2  # coalesced intermediate partial
    finally:
        sess.close()


def test_pause_resume_priority_affinity_and_shutdown_while_paused():
    sess, rr, _ = _make_rt_session(rerank_delay_s=0.05)
    try:
        # Start prefetch, pause once reranker enters, verify pause waits for chunk then blocks next work
        sess.prefetch("svc-auth active pause test")
        assert rr.started_ev.wait(timeout=2.0)
        sess.pause()
        assert sess.is_paused is True

        # While paused, a new recall thread must block until resume()
        done = threading.Event()
        holder = []

        def _blocked_recall():
            holder.append(sess.recall("blocked while paused", record_hits=False))
            done.set()

        th = threading.Thread(target=_blocked_recall)
        th.start()
        time.sleep(0.05)
        assert not done.is_set()

        sess.resume()
        assert sess.is_paused is False
        assert done.wait(timeout=3.0)
        th.join()
        assert holder and holder[0]["cache_hit"] is False

        # GPU priority & CPU affinity APIs work cleanly
        sess.set_gpu_priority(-1)
        assert _N.get_gpu_priority() == -1
        sess.set_gpu_priority(0)
        assert _N.get_gpu_priority() == 0
        sess.set_cpu_affinity([0, 1], n_threads=2)

        # Closing while paused must NEVER deadlock
        sess.pause()
        assert sess.is_paused is True
    finally:
        sess.close()


def test_chat_stream_sse_and_async_ingest(tmp_path: Path):
    class _SSEHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(ln)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for tok in ("Port ", "is ", "54321."):
                ev = {
                    "id": "cmpl-rt",
                    "model": "mock-voice",
                    "choices": [{"index": 0, "delta": {"content": tok}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                self.wfile.flush()
            end_ev = {
                "id": "cmpl-rt",
                "model": "mock-voice",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 5},
            }
            self.wfile.write(f"data: {json.dumps(end_ev)}\n\ndata: [DONE]\n\n".encode("utf-8"))
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        lcfg = LLMConfig(
            provider="openai_compatible",
            base_url=f"http://127.0.0.1:{port}/v1",
            model="mock-voice",
            api_key="test-key",
            use_cache=False,
            enforce_go_billing=False,
            cache_dir=str(tmp_path / "cache"),
            audit_path=str(tmp_path / "audit.jsonl"),
        )
        llm = build_llm_client(lcfg)
        sess = MemKernelSession(
            llm, CharTokenizer(), HashEmbedder(), CountingReranker(),
            session_cfg=SessionConfig(arm="memkernel", window_k=2, auto_sleep_enabled=False),
            store_cfg=StoreConfig(capacity_kb=64, k_cand=16, m_dense=16, k_one_hop_reserve=4),
            ops_cfg=OpsConfig(evict_chunk=4),
        )
        try:
            chunks = list(sess.chat_stream("What is svc-auth port?"))
            assert chunks == ["Port ", "is ", "54321."]
            assert len(sess.recent_turns) == 1
            assert sess.recent_turns[-1].assistant == "Port is 54321."
            sess.drain()
            assert sess.pending_queue_size() == 0
        finally:
            sess.close()
    finally:
        srv.shutdown()
        srv.server_close()


def test_voice_configs_invariants_and_webui_preserves_k_cand():
    root = Path(__file__).resolve().parents[1] / "configs"
    expected = [
        ("voice_k32.json", 32, 8, 14),
        ("voice_k16.json", 16, 4, 10),
        ("voice_k8.json", 8, 2, 6),
    ]
    for fname, kc, hop, mr in expected:
        cfg = MemKernelConfig.from_file(root / fname)
        assert cfg.store.k_cand == kc
        assert cfg.store.m_dense == kc
        assert cfg.store.k_one_hop_reserve == hop
        assert cfg.session.max_recalled_items == mr
        assert cfg.session.max_recalled_items <= cfg.store.k_cand
        assert cfg.retrieval.rerank_chunk_size == 8

    with pytest.raises(ValueError):
        StoreConfig(capacity_kb=128, k_cand=8, k_one_hop_reserve=8)
    with pytest.raises(ValueError):
        MemKernelConfig(
            store=StoreConfig(capacity_kb=128, k_cand=8, m_dense=8, k_one_hop_reserve=2),
            session=SessionConfig(max_recalled_items=12),
        )

    # WebUI changing capacity_kb must preserve configured k_cand / m_dense / k_one_hop_reserve
    vcfg = MemKernelConfig.from_file(root / "voice_k32.json")
    vcfg.llm.provider = "mock"
    vcfg.retrieval.backend = "cpu_hash"
    app = WebUIApp(config=vcfg, lazy_retrieval=False)
    app.set_options(capacity_kb=64)
    assert app.config.store.capacity_kb == 64
    assert app.config.store.k_cand == 32
    assert app.config.store.m_dense == 32
    assert app.config.store.k_one_hop_reserve == 8
    app.mk_sess.close()
