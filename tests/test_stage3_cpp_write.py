"""Stage 3 tests: C++ libcurl HTTP/SSE LLM client, cache key compat, Go billing guard, audit JSONL, & async queue."""
from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from memkernel import _native as mk
from memkernel.config import OpsConfig, SessionConfig, StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.llm import BillingViolationError, OpenAICompatibleClient
from memkernel.session import MemKernelSession
from tests.ref_py.llm import OpenAICompatibleClient as RefPyLLM


def _start_local_openai_server(chunks: list[str] | None = None):
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received.append(body)
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for piece in (chunks or ["Hello ", "from ", "C++ SSE!"]):
                    ev = {"id": "cmpl-1", "model": body["model"], "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                fin = {
                    "id": "cmpl-1", "model": body["model"],
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 6},
                }
                self.wfile.write(f"data: {json.dumps(fin)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            else:
                resp = {
                    "id": "cmpl-1",
                    "model": body["model"],
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello from C++ libcurl!"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, port, received


def test_cpp_libcurl_http_cache_audit_and_sse_streaming(tmp_path: Path):
    srv, port, received = _start_local_openai_server()
    try:
        cache_dir = tmp_path / "llm_cache"
        audit_path = tmp_path / "llm_audit.jsonl"
        client = OpenAICompatibleClient(
            base_url=f"http://127.0.0.1:{port}/v1",
            model="test-model",
            api_key="DUMMY",
            cache_dir=cache_dir,
            audit_path=audit_path,
            use_cache=True,
        )

        msgs = [{"role": "user", "content": "Say hi with 中文—dash."}]
        r1 = client.chat(msgs, max_tokens=64, temperature=0.0, tag="live_test")
        assert r1.content == "Hello from C++ libcurl!"
        assert not r1.from_cache
        assert len(received) == 1

        # Verify exact cache key matches Python reference & 2nd call hits disk cache with 0 HTTP!
        payload = {"model": "test-model", "messages": msgs, "max_tokens": 64, "temperature": 0.0}
        py_key = RefPyLLM._cache_key(payload)
        assert (cache_dir / "test-model" / py_key[:2] / f"{py_key}.json").exists()

        r2 = client.chat(msgs, max_tokens=64, temperature=0.0, tag="cache_test")
        assert r2.from_cache and r2.content == r1.content
        assert len(received) == 1  # zero extra HTTP requests

        # Verify SSE streaming over libcurl
        deltas: list[str] = []
        r3 = client.chat_stream(
            [{"role": "user", "content": "Stream something"}],
            on_delta=deltas.append,
            max_tokens=64,
            temperature=0.0,
            use_cache=False,
            tag="stream_test",
        )
        assert deltas == ["Hello ", "from ", "C++ SSE!"]
        assert r3.content == "Hello from C++ SSE!"
        assert r3.prompt_tokens == 12 and r3.completion_tokens == 6

        # Verify audit JSONL has all 3 records with exact schema
        rows = [json.loads(ln) for ln in audit_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(rows) == 3
        assert [r["tag"] for r in rows] == ["live_test", "cache_test", "stream_test"]
        assert rows[0]["from_cache"] is False and rows[1]["from_cache"] is True
        for k in ("ts", "tag", "model", "session_id", "from_cache", "latency_ms", "finish_reason",
                  "prompt_tokens", "completion_tokens", "reasoning_tokens", "cached_tokens",
                  "billing_source", "cost", "allowance_usd"):
            assert k in rows[0]
    finally:
        srv.shutdown()
        srv.server_close()


def test_async_background_write_queue_does_not_block_reads():
    def slow_handler(msgs, kw):
        if kw.get("schema_name") == "memkernel_memory_ops":
            time.sleep(0.25)
            return {"ops": [{
                "op": "ADD", "target_ids": [], "src": "U", "owner": "user", "tier": "durable",
                "entities": ["svc-rt", "port"], "fact": "svc-rt listens on port 61234.", "turn_indices": [0],
            }]}
        return "ok"

    from memkernel.llm import MockLLMBackend
    llm = MockLLMBackend(handler=slow_handler)
    sess = MemKernelSession(
        llm, CharTokenizer(), HashEmbedder(), LexReranker(),
        session_cfg=SessionConfig(window_k=1, auto_sleep_enabled=False),
        store_cfg=StoreConfig(capacity_kb=64, use_reranker=True),
        ops_cfg=OpsConfig(evict_chunk=2, sleep_enabled=False, update_style_focus=False),
    )
    try:
        sess.store.write_item("Baseline svc-main runs on port 9000.", src="U", owner="user", tier="core", entities=["svc-main"])
        t0 = time.perf_counter()
        for i in range(4):
            sess.ingest_turn(f"Turn {i}: svc-rt listens on port 61234.", assistant="ok")
        enq_ms = (time.perf_counter() - t0) * 1000.0
        assert enq_ms < 50.0, f"ingest_turn blocked for {enq_ms:.1f} ms"

        # Reads while background 250 ms LLM extraction is running must complete immediately
        t_r0 = time.perf_counter()
        recs, _ = sess._retrieve("svc-main port 9000", record_hits=False)
        read_ms = (time.perf_counter() - t_r0) * 1000.0
        assert read_ms < 50.0 and any("9000" in r["text"] for r in recs)

        sess.drain()
        recs2, _ = sess._retrieve("svc-rt port 61234", record_hits=False)
        assert any("61234" in r["text"] for r in recs2)
    finally:
        sess.close()


def test_cpp_capi_billing_guard_rejects_non_go_endpoint():
    with pytest.raises(BillingViolationError):
        OpenAICompatibleClient(base_url="https://api.openai.com/v1", enforce_go_billing=True)
