#!/usr/bin/env python3
"""Real-Time Voice Dialogue Example (Python bindings -> C++ libmemkernel.so).

Demonstrates the full voice loop using configs/voice_k32.json:
  1. Lower MemKernel GPU stream priority & pin background/CPU threads.
  2. Speculative prefetch() on ASR partial transcripts (non-blocking, latest-wins).
  3. End-of-speech recall() served from prefetch cache in ~0.2 ms.
  4. Cooperative pause() / resume() so host TTS/ASR can reclaim the GPU within <= 1 chunk (~8 ms).
  5. Streaming chat_stream() + non-blocking background ingest_turn().

Run (uses mock LLM + cpu_hash by default; pass --gpu to run real llama.cpp Q8_0 models):
  python3 examples/py_realtime_example.py
  python3 examples/py_realtime_example.py --gpu
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memkernel.config import MemKernelConfig
from memkernel.session import MemKernelSession
from memkernel.store import ItemKind, ItemOwner, ItemSrc, ItemTier


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=ROOT / "configs/voice_k32.json")
    ap.add_argument("--gpu", action="store_true", help="Use live llama.cpp GPU Q8_0 models instead of cpu_hash")
    args = ap.parse_args()

    cfg = MemKernelConfig.from_file(args.config)
    cfg.llm.provider = "mock"  # Replace with your OpenAI-compatible / local llama.cpp endpoint
    if not args.gpu:
        cfg.retrieval.backend = "cpu_hash"

    def demo_llm_handler(messages, kw):
        if kw.get("schema_name") == "memkernel_memory_ops":
            return {"ops": []}
        return "Your auth service runs on port 54321 in production."

    sess = MemKernelSession.from_config(cfg, lazy_retrieval=False, mock_handler=demo_llm_handler)
    try:
        # 1. Background priority on CUDA stream + pin threads to cores 0..3
        sess.set_gpu_priority(-1)
        sess.set_cpu_affinity([0, 1, 2, 3], n_threads=4)

        # Seed a user fact
        assert sess.store is not None
        sess.store.write_item(
            "svc-auth listens on port 54321 in production.",
            kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.CORE,
            entities=["svc-auth", "port 54321"],
        )

        # 2. ASR streams partial transcripts while user is still speaking
        for partial in (
            "What port",
            "What port does svc-auth",
            "What port does svc-auth use in production?",
        ):
            t0 = time.perf_counter()
            sess.prefetch(partial)
            print(f"[ASR partial] prefetch({partial!r}) returned in {(time.perf_counter()-t0)*1000:.3f} ms")
        sess.wait_prefetch()

        # 3. User finishes speaking -> final transcript matches last prefetch -> ~0.2 ms cache hit!
        t1 = time.perf_counter()
        rec = sess.recall("What port does svc-auth use in production?")
        print(
            f"[ASR final]   recall() cache_hit={rec['cache_hit']} "
            f"in {(time.perf_counter()-t1)*1000:.3f} ms ({len(rec['hits'])} hits)"
        )

        # 4. Stream reply tokens and enqueue turn asynchronously (zero extraction stall)
        print("[Assistant]   ", end="", flush=True)
        for delta in sess.chat_stream("What port does svc-auth use in production?"):
            print(delta, end="", flush=True)
        print()

        # 5. Host needs GPU for TTS synthesis -> pause MemKernel at <= 8-doc chunk boundary
        tp = time.perf_counter()
        sess.pause()
        print(f"[Host TTS]    pause() yielded GPU in {(time.perf_counter()-tp)*1000:.3f} ms (paused={sess.is_paused})")
        # ... run host TTS on GPU ...
        sess.resume()
        print(f"[Host TTS]    resume() -> paused={sess.is_paused}")

        sess.drain()
        print("py_realtime_example: OK")
    finally:
        sess.close()


if __name__ == "__main__":
    main()
