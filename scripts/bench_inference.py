"""Cross-platform inference benchmark for MemKernel (Windows & Linux, GPU CUDA + CPU AVX2).

Measures under clean, documented conditions (zero other GPU load):
1. GPU BF16 & Q8_0 (if CUDA available):
   - Single-query embedding p50/p95 (n=50)
   - Rerank k=8, 16, 24, 32 p50/p95 for chunk_size=8 and chunk_size=32 (n=30)
   - VRAM usage delta via ggml_backend_dev_memory (no nvidia-smi)
2. CPU AVX2 Q8_0:
   - Single-query embedding p50/p95 (n=15)
   - Rerank k=8, 16 p50/p95 (n=10)
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memkernel import _native
from memkernel import common as C
from memkernel.embed import resolve_gguf_path


def _cpu_model() -> str:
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
    except Exception:
        pass
    return platform.processor() or "unknown"


def _make_cfg(path: Path, n_gpu_layers: int, chunk_size: int = 8, max_len: int = 1024, n_ctx: int = 2048):
    cfg = _native.LlamaBackendConfig()
    cfg.model_path = str(path)
    cfg.n_gpu_layers = int(n_gpu_layers)
    cfg.chunk_size = int(chunk_size)
    cfg.max_len = int(max_len)
    cfg.n_ctx = int(n_ctx)
    cfg.n_batch = int(n_ctx)
    cfg.n_ubatch = int(n_ctx)
    cfg.flash_attn = (n_gpu_layers > 0)
    return cfg


def bench_embed(model_path: Path, queries: list[str], *, n_gpu_layers: int, n_runs: int) -> dict[str, Any]:
    m0 = _native.query_gpu_mem_info()
    emb = _native.LlamaEmbedder(_make_cfg(model_path, n_gpu_layers=n_gpu_layers, max_len=512, n_ctx=1024))
    m1 = _native.query_gpu_mem_info()
    for _ in range(3):
        emb.embed_query(queries[0], 128)
    lats = []
    for i in range(n_runs):
        t0 = time.perf_counter()
        emb.embed_query(queries[i % len(queries)], 128)
        lats.append((time.perf_counter() - t0) * 1000.0)
    out = {
        "model": model_path.name,
        "device": "gpu" if n_gpu_layers > 0 else "cpu_avx2",
        "load_ms": round(emb.load_ms, 1),
        "vram_delta_mb": round(m1.used_mb - m0.used_mb, 1) if m1.available else 0.0,
        "single_query_ms": C.summarize(lats, nd=2),
    }
    del emb
    gc.collect()
    return out


def bench_rerank(
    model_path: Path,
    queries: list[str],
    docs: list[str],
    *,
    n_gpu_layers: int,
    chunk_size: int,
    ks: tuple[int, ...],
    n_runs: int,
) -> dict[str, Any]:
    n_ctx = 2048 if chunk_size <= 8 else (3072 if chunk_size <= 32 else 4096)
    m0 = _native.query_gpu_mem_info()
    rr = _native.LlamaReranker(_make_cfg(model_path, n_gpu_layers=n_gpu_layers, chunk_size=chunk_size, max_len=1024, n_ctx=n_ctx))
    m1 = _native.query_gpu_mem_info()
    # Warmup shapes
    for bsz in ks:
        for _ in range(2):
            rr.score(queries[0], docs[:bsz], C.RERANK_DEFAULT_INSTRUCTION)
    lat_by_k = {}
    for bsz in ks:
        lats = []
        for idx in range(n_runs):
            q = queries[idx % len(queries)]
            ds = [docs[(idx * 7 + j) % len(docs)] for j in range(bsz)]
            t0 = time.perf_counter()
            rr.score(q, ds, C.RERANK_DEFAULT_INSTRUCTION)
            lats.append((time.perf_counter() - t0) * 1000.0)
        lat_by_k[str(bsz)] = C.summarize(lats, nd=2)
    out = {
        "model": model_path.name,
        "device": "gpu" if n_gpu_layers > 0 else "cpu_avx2",
        "chunk_size": chunk_size,
        "n_ctx": n_ctx,
        "load_ms": round(rr.load_ms, 1),
        "vram_delta_mb": round(m1.used_mb - m0.used_mb, 1) if m1.available else 0.0,
        "latency_ms_by_k": lat_by_k,
    }
    del rr
    gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MemKernel Inference Benchmark (GPU BF16/Q8_0 + CPU AVX2)")
    ap.add_argument("--models-dir", default=None, help="Optional explicit directory containing GGUF files")
    ap.add_argument("--out", default="runs/bench_inference.json")
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--skip-cpu", action="store_true")
    args = ap.parse_args()

    def _find_model(fname: str) -> Path | None:
        if args.models_dir:
            p = Path(args.models_dir) / fname
            return p if p.is_file() else None
        try:
            return resolve_gguf_path(fname)
        except FileNotFoundError:
            return None

    queries = [f"What city did user move to and what port does svc-api-{i} listen on?" for i in range(60)]
    docs = [f"[2023-06-{(i%28)+1:02d}] Service svc-api-{i} runs on port {8000+i} in cluster-{i%7} with auth token TK_{i:04d}." for i in range(256)]

    gpu = _native.query_gpu_mem_info()
    rep: dict[str, Any] = {
        "created_at": C.now(),
        "host": {
            "platform": platform.platform(),
            "cpu": _cpu_model(),
            "n_cpus": os.cpu_count(),
            "gpu_available": gpu.available,
            "gpu_name": gpu.device_name,
            "gpu_total_mb": round(gpu.total_mb, 1),
        },
        "results": {},
    }

    if gpu.available and not args.cpu_only:
        for prec in ("bf16", "q8_0"):
            ep = _find_model(f"qwen3-embedding-0.6b-{prec}.gguf")
            rp = _find_model(f"qwen3-reranker-0.6b-{prec}.gguf")
            if ep:
                C.log(f"[Bench] GPU {prec} embed...")
                rep["results"][f"embed_{prec}_gpu"] = bench_embed(ep, queries, n_gpu_layers=999, n_runs=50)
            if rp:
                for cs in (8, 32):
                    C.log(f"[Bench] GPU {prec} rerank chunk={cs}...")
                    rep["results"][f"rerank_{prec}_gpu_c{cs}"] = bench_rerank(
                        rp, queries, docs, n_gpu_layers=999, chunk_size=cs, ks=(8, 16, 24, 32), n_runs=30
                    )

    if not args.skip_cpu:
        ep_q8 = _find_model("qwen3-embedding-0.6b-q8_0.gguf")
        rp_q8 = _find_model("qwen3-reranker-0.6b-q8_0.gguf")
        if ep_q8:
            C.log("[Bench] CPU AVX2 q8_0 embed...")
            rep["results"]["embed_q8_cpu"] = bench_embed(ep_q8, queries, n_gpu_layers=0, n_runs=15)
        if rp_q8:
            C.log("[Bench] CPU AVX2 q8_0 rerank chunk=8 (k=8,16)...")
            rep["results"]["rerank_q8_cpu_c8"] = bench_rerank(
                rp_q8, queries, docs, n_gpu_layers=0, chunk_size=8, ks=(8, 16), n_runs=10
            )

    C.write_json(Path(args.out), rep)
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
