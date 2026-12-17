"""Tests for Glass-Box WebUI HTTP API & live configuration updates."""
from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

from memkernel.config import MemKernelConfig
from memkernel.webui import WebUIApp, make_handler


def test_webui_endpoints_and_live_reconfig():
    cfg = MemKernelConfig.from_preset(32, provider="mock")
    app = WebUIApp(cfg, lazy_retrieval=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        html = urllib.request.urlopen(f"{base}/").read().decode("utf-8")
        assert "MemKernel" in html

        st = json.loads(urllib.request.urlopen(f"{base}/api/state").read().decode("utf-8"))
        assert st["capacity_kb"] == 32 and st["elegance"]["ok"] is True

        # Live resize capacity to 256 KB + change window_k, mode & persona_prompt
        req = urllib.request.Request(
            f"{base}/api/options",
            data=json.dumps({
                "capacity_kb": 256, "window_k": 6, "mode": "coding",
                "model": "deepseek-chat", "persona_prompt": "You are Kestrel, a strict Rust engineer.",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        st2 = json.loads(urllib.request.urlopen(req).read().decode("utf-8"))
        assert st2["capacity_kb"] == 256 and st2["window_k"] == 6 and st2["mode"] == "coding"
        assert "Kestrel" in st2["persona_prompt"]

        # Chat with side-by-side NoMem compare
        req_c = urllib.request.Request(
            f"{base}/api/chat",
            data=json.dumps({"user": "Hello world", "tool": "pytest 12/12 passed", "compare_nomem": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        res = json.loads(urllib.request.urlopen(req_c).read().decode("utf-8"))
        assert res["turn"]["nomem"] is not None
        assert res["state"]["session"]["turns"] == 1

        # Sleep + Reset
        req_s = urllib.request.Request(f"{base}/api/sleep", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
        st_s = json.loads(urllib.request.urlopen(req_s).read().decode("utf-8"))
        assert st_s["state"]["session"]["day"] == 2
    finally:
        srv.shutdown()
        srv.server_close()
        app.close()
