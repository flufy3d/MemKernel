#!/usr/bin/env python3
"""MemKernel Real-Time Voice & Store Latency Benchmark (Windows & Linux).

Measures with real llama.cpp Qwen3-Embedding-0.6B + Qwen3-Reranker-0.6B (chunk_size=8):
  1. recall() prefetch CACHE HIT latency (p50 / p95 / max)
  2. recall() prefetch CACHE MISS latency (p50 / p95 / max) across k_cand in [32, 16, 8]
  3. pause() effective response time during active k=32 rerank (yield at <= 8-doc chunk boundary)
  4. recall() & ingest_turn() latency under heavy write-queue backlog (active background extraction)
  5. GPU priority (-1 / 0 / +1) & CPU thread affinity sanity verification

Usage:
  python scripts/bench_realtime.py --precision q8_0 --device gpu --out runs/bench_realtime_win_q8.json
  python scripts/bench_realtime.py --precision bf16 --device gpu --out runs/bench_realtime_win_bf16.json
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memkernel import _native as _N
from memkernel import common as C
from memkernel.config import OpsConfig, RetrievalConfig, SessionConfig, StoreConfig
from memkernel.embed import build_retrieval_stack
from memkernel.llm import MockLLMBackend
from memkernel.session import MemKernelSession
from memkernel.store import ItemKind, ItemOwner, ItemSrc, ItemTier


def pct(vals: list[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((q / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def summarize(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"n": 0, "mean": 0.0, "p50": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 3),
        "p50": pct(vals, 50),
        "p95": pct(vals, 95),
        "min": round(min(vals), 3),
        "max": round(max(vals), 3),
    }


def detect_cpu_name() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        except Exception:
            pass
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def load_queries_and_snapshot(n_queries: int) -> tuple[Path | None, list[str]]:
    snap = ROOT / "runs/locomo_v05_full10_snaps/conv-26.npz"
    locomo_jsonl = ROOT / "runs/locomo_v05_full10.jsonl"
    queries: list[str] = []
    if locomo_jsonl.exists():
        with locomo_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if row.get("sample_id") == "conv-26":
                    q = str(row.get("question") or row.get("query") or "").strip()
                    if q:
                        queries.append(q)
                if len(queries) >= max(n_queries, 40):
                    break
    if not queries:
        queries = [
            f"What happened with project module #{i} and service port {5000 + i}?"
            for i in range(max(n_queries, 40))
        ]
    return (snap if snap.exists() else None), queries[:n_queries]


def populate_synthetic_store(sess: MemKernelSession, n_items: int = 120) -> None:
    assert sess.store is not None
    topics = ["auth-service", "billing-db", "voice-asr", "cuda-sched", "travel-plan", "home-lab"]
    for i in range(n_items):
        tp = topics[i % len(topics)]
        sess.store.write_item(
            f"Note #{i}: {tp} uses port {6000 + i} and batch size {(i % 4 + 1) * 8} on node-{i % 7}.",
            kind=ItemKind.FACT, src=ItemSrc.U, owner=ItemOwner.USER, tier=ItemTier.DURABLE,
            entities=[tp, f"node-{i % 7}"],
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--precision", choices=("q8_0", "bf16"), default="q8_0")
    ap.add_argument("--device", choices=("gpu", "cpu"), default="gpu")
    ap.add_argument("--k-cand", type=int, nargs="+", default=[32, 16, 8])
    ap.add_argument("--chunk-size", type=int, default=8)
    ap.add_argument("--n-queries", type=int, default=25)
    ap.add_argument("--pause-trials", type=int, default=15)
    ap.add_argument("--n-threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=ROOT / "runs/bench_realtime.json")
    args = ap.parse_args()

    embed_gguf = f"qwen3-embedding-0.6b-{args.precision}.gguf"
    rerank_gguf = f"qwen3-reranker-0.6b-{args.precision}.gguf"
    n_gpu_layers = 999 if args.device == "gpu" else 0

    vram_before = C.vram_stats()
    rcfg = RetrievalConfig(
        backend="llama_cpp",
        embed_model=embed_gguf,
        rerank_model=rerank_gguf,
        device="cuda" if args.device == "gpu" else "cpu",
        n_gpu_layers=n_gpu_layers,
        rerank_chunk_size=args.chunk_size,
        n_threads=args.n_threads,
        use_cache=False,
    )
    tok, emb, rr = build_retrieval_stack(rcfg, lazy=False)
    vram_after = C.vram_stats()

    snap_path, queries = load_queries_and_snapshot(args.n_queries)
    results_by_k: dict[str, Any] = {}

    for k_cand in args.k_cand:
        hop_res = max(1, k_cand // 4)
        max_rec = min(14, max(4, (k_cand * 3) // 4))
        sc = StoreConfig(
            capacity_kb=128,
            m_dense=k_cand,
            k_cand=k_cand,
            k_one_hop_reserve=hop_res,
            tau_rel=0.05,
            read_token_budget=640,
        )
        scfg = SessionConfig(
            arm="memkernel",
            window_k=4,
            max_recalled_items=max_rec,
            read_token_budget=640,
            auto_sleep_enabled=False,
        )
        llm = MockLLMBackend()
        sess = MemKernelSession(llm, tok, emb, rr, session_cfg=scfg, store_cfg=sc, ops_cfg=OpsConfig(evict_chunk=4))
        try:
            if snap_path is not None:
                sess.load(snap_path)
            else:
                populate_synthetic_store(sess)

            # Warmup 3 queries
            for wq in queries[:3]:
                sess.recall(wq, record_hits=False)

            # 1. Cache MISS latency
            miss_ms: list[float] = []
            miss_hits = 0
            for q in queries:
                t0 = time.perf_counter()
                r = sess.recall(q, record_hits=False)
                dt = (time.perf_counter() - t0) * 1000.0
                assert r["cache_hit"] is False
                miss_ms.append(dt)
                miss_hits += len(r["hits"])

            # 2. Prefetch + Cache HIT latency
            hit_ms: list[float] = []
            pf_submit_ms: list[float] = []
            for q in queries:
                ts0 = time.perf_counter()
                sess.prefetch(q)
                pf_submit_ms.append((time.perf_counter() - ts0) * 1000.0)
                sess.wait_prefetch()
                t0 = time.perf_counter()
                r = sess.recall(q, record_hits=False)
                dt = (time.perf_counter() - t0) * 1000.0
                assert r["cache_hit"] is True
                hit_ms.append(dt)

            # 3. pause() effective response time during active rerank
            pause_ms: list[float] = []
            resume_ms: list[float] = []
            for idx in range(args.pause_trials):
                q = queries[idx % len(queries)] + f" (pause-trial-{idx})"
                sess.prefetch(q)
                # Give prefetch worker a few ms to enter prefix/chunk-0 GPU execution
                time.sleep(0.010 if args.device == "gpu" else 0.030)
                tp0 = time.perf_counter()
                sess.pause()
                pause_ms.append((time.perf_counter() - tp0) * 1000.0)
                assert sess.is_paused is True
                tr0 = time.perf_counter()
                sess.resume()
                resume_ms.append((time.perf_counter() - tr0) * 1000.0)
                sess.wait_prefetch()

            results_by_k[f"k{k_cand}"] = {
                "k_cand": k_cand,
                "k_one_hop_reserve": hop_res,
                "max_recalled_items": max_rec,
                "rerank_chunk_size": args.chunk_size,
                "prefetch_submit_ms": summarize(pf_submit_ms),
                "recall_cache_hit_ms": summarize(hit_ms),
                "recall_cache_miss_ms": summarize(miss_ms),
                "pause_response_ms": summarize(pause_ms),
                "resume_ms": summarize(resume_ms),
                "avg_recalled_hits": round(miss_hits / max(1, len(queries)), 2),
            }
            print(
                f"[k={k_cand:2d}] miss p50={results_by_k[f'k{k_cand}']['recall_cache_miss_ms']['p50']:6.2f} ms "
                f"(p95={results_by_k[f'k{k_cand}']['recall_cache_miss_ms']['p95']:6.2f} ms) | "
                f"hit p50={results_by_k[f'k{k_cand}']['recall_cache_hit_ms']['p50']:5.3f} ms | "
                f"pause p50={results_by_k[f'k{k_cand}']['pause_response_ms']['p50']:5.2f} ms "
                f"(p95={results_by_k[f'k{k_cand}']['pause_response_ms']['p95']:5.2f} ms)"
            )
        finally:
            sess.close()

    # 4. Read latency under heavy write-queue backlog (k=32, simulated 250ms LLM extraction + real GPU write embeddings)
    k_bg = max(args.k_cand)
    sc_bg = StoreConfig(capacity_kb=128, m_dense=k_bg, k_cand=k_bg, k_one_hop_reserve=max(1, k_bg // 4), tau_rel=0.05)
    scfg_bg = SessionConfig(arm="memkernel", window_k=2, max_recalled_items=min(12, k_bg), auto_sleep_enabled=False)

    write_batches = [0]
    def _slow_extract_handler(messages, kw):
        if kw.get("schema_name") == "memkernel_memory_ops":
            time.sleep(0.25)
            write_batches[0] += 1
            n = write_batches[0]
            return {
                "ops": [{
                    "op": "ADD", "target_ids": [], "kind": "FACT", "src": "U",
                    "owner": "user", "tier": "event",
                    "text": f"Background extracted note batch #{n} mentioning port {7100 + n}.",
                    "entities": [f"batch-{n}"],
                }],
            }
        return "ok"

    llm_bg = MockLLMBackend(handler=_slow_extract_handler)
    sess_bg = MemKernelSession(llm_bg, tok, emb, rr, session_cfg=scfg_bg, store_cfg=sc_bg, ops_cfg=OpsConfig(evict_chunk=4))
    backlog_res: dict[str, Any] = {}
    try:
        if snap_path is not None:
            sess_bg.load(snap_path)
        else:
            populate_synthetic_store(sess_bg)

        # Warmup
        sess_bg.recall(queries[0], record_hits=False)

        # Enqueue 24 turns -> triggers 5+ micro-batch extractions (~1.25s+ total background work)
        enq_ms: list[float] = []
        for i in range(24):
            t0 = time.perf_counter()
            sess_bg.ingest_turn(
                f"User turn #{i}: remember port {7100 + i} for service-bg-{i % 4}.",
                assistant=f"Noted port {7100 + i}.",
            )
            enq_ms.append((time.perf_counter() - t0) * 1000.0)
        peak_q = sess_bg.pending_queue_size()

        # Issue fresh recall() calls while background write queue is actively extracting & writing!
        bg_miss_ms: list[float] = []
        active_samples = 0
        for i in range(min(15, len(queries))):
            if sess_bg.pending_queue_size() > 0:
                active_samples += 1
            t0 = time.perf_counter()
            sess_bg.recall(queries[i], record_hits=False)
            bg_miss_ms.append((time.perf_counter() - t0) * 1000.0)

        td0 = time.perf_counter()
        sess_bg.drain()
        drain_ms = (time.perf_counter() - td0) * 1000.0

        # GPU priority & CPU affinity check
        prio_low_ok = sess_bg.set_gpu_priority(-1)
        prio_low_read = _N.get_gpu_priority()
        sess_bg.set_gpu_priority(0)
        prio_norm_read = _N.get_gpu_priority()
        aff_ok = sess_bg.set_cpu_affinity([0, 1, 2, 3], n_threads=4)

        backlog_res = {
            "k_cand": k_bg,
            "queued_turns": 24,
            "simulated_extract_ms": 250,
            "peak_queue_depth": peak_q,
            "recalls_during_active_backlog": active_samples,
            "completed_extract_batches": write_batches[0],
            "ingest_turn_ms": summarize(enq_ms),
            "recall_miss_under_backlog_ms": summarize(bg_miss_ms),
            "drain_remaining_ms": round(drain_ms, 2),
            "gpu_priority_supported": prio_low_ok,
            "gpu_priority_roundtrip": {"low": prio_low_read, "normal": prio_norm_read},
            "cpu_affinity_applied": aff_ok,
        }
        print(
            f"[backlog k={k_bg}] peak_q={peak_q} ingest p50={backlog_res['ingest_turn_ms']['p50']:.3f} ms | "
            f"recall_miss_under_backlog p50={backlog_res['recall_miss_under_backlog_ms']['p50']:.2f} ms "
            f"(p95={backlog_res['recall_miss_under_backlog_ms']['p95']:.2f} ms, active_samples={active_samples}) | "
            f"gpu_prio={prio_low_ok}({prio_low_read}->{prio_norm_read}) cpu_aff={aff_ok}"
        )
    finally:
        sess_bg.close()

    report = {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "conditions": {
            "os": f"{platform.system()} {platform.release()}",
            "cpu": detect_cpu_name(),
            "cpu_count": os.cpu_count(),
            "gpu": vram_after.get("device", "none"),
            "device": args.device,
            "precision": args.precision,
            "embed_model": embed_gguf,
            "rerank_model": rerank_gguf,
            "rerank_chunk_size": args.chunk_size,
            "n_queries": len(queries),
            "pause_trials": args.pause_trials,
            "snapshot": str(snap_path.name) if snap_path else "synthetic_120",
            "other_gpu_load": "none",
            "vram_before_mb": vram_before,
            "vram_after_mb": vram_after,
            "vram_delta_mb": round(
                float(vram_after.get("used_vram_mb", 0.0)) - float(vram_before.get("used_vram_mb", 0.0)), 1
            ) if vram_after.get("cuda") else 0.0,
        },
        "by_k_cand": results_by_k,
        "write_queue_backlog": backlog_res,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved realtime benchmark report -> {args.out}")


if __name__ == "__main__":
    main()
