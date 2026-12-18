# Stage 4: Real-Time Voice Interfaces, GPU Yielding & Voice Configurations

## 1. Overview & Architecture

Stage 4 adds real-time voice-dialogue primitives across both the pure-C11 ABI ([`include/memkernel.h`](../include/memkernel.h)) and Python bindings ([`memkernel/session.py`](../memkernel/session.py)), enabling MemKernel to coexist smoothly with latency-critical host workloads (ASR, TTS, local LLM decoding) sharing a single 8 GB GPU:

- **Speculative `prefetch(partial_text)` + Cache-Aware `recall(final_text)`**:
  - Runs on a dedicated C++ prefetch thread with **latest-wins coalescing** and **store mutation invalidation** (`Store::mutation_seq()`).
  - If ASR updates partial text mid-flight, the superseded speculative rerank aborts cleanly at the next `<= 8`-doc chunk boundary so GPU cycles are never wasted.
  - When `recall(final_text)` matches `clean_text(partial_text)` (and the store has not mutated), it serves the cached `RecallPackage` in **~0.2 ms** (`cache_hit = true`) and updates `useful_hits`/`last_hit` via `Store::touch_hits()` when `record_hits=true`. If an identical `prefetch` is still in flight, `recall()` joins it instead of launching duplicate GPU work.
- **Non-Blocking `ingest_turn(...)`**:
  - Enqueues turns onto the background FIFO worker queue in **2 µs (p50)**; extraction and sleep consolidation never block `recall()` or turn replies.
- **Cooperative GPU Yielding (`pause()` / `resume()`)**:
  - Implemented via `mk::GpuPauseGate` wrapping `LlamaEmbedder` batches and every `<= 8`-doc candidate chunk (plus prefix prefill) inside `LlamaReranker::score_shared_prefix()`.
  - `pause()` stops new GPU submissions immediately and blocks until any currently executing chunk finishes and yields the GPU (**p50 = 6.0–8.8 ms** on GPU); `resume()` wakes waiters in **~0.01 ms**; session destruction shuts down the gate cleanly so shutdown can never deadlock even if paused.
- **GPU Stream Priority & CPU Thread Affinity**:
  - `set_gpu_priority(-1 | 0 | +1)` maps to CUDA `cudaStreamCreateWithPriority` (`least` / `default` / `greatest` via a 57-line local `ggml-cuda` hook on `llama.cpp` `master @ 933360d14`; graceful no-op on CPU-only builds).
  - `set_cpu_affinity(cpus, n_threads)` pins the background write worker and prefetch threads via Linux `pthread_setaffinity_np` and attaches a core-pinned `ggml_threadpool` (`strict_cpu = true`) to both `LlamaEmbedder` and `LlamaReranker`.
- **Streaming `chat()` / `chat_stream()`**:
  - `MemKernelSession.chat(..., on_delta=...)` and `MemKernelSession.chat_stream(...)` stream reply tokens via C++ `libcurl` SSE while enqueuing turns asynchronously on completion.
- **Voice Scene Configs & WebUI Fix**:
  - Added [`configs/voice_k32.json`](../configs/voice_k32.json), [`configs/voice_k16.json`](../configs/voice_k16.json), and [`configs/voice_k8.json`](../configs/voice_k8.json) with proportional `k_one_hop_reserve = k_cand // 4` and `max_recalled_items <= k_cand` (enforced by `StoreConfig` and `MemKernelConfig` validation).
  - Fixed [`memkernel/webui.py`](../memkernel/webui.py) so changing `capacity_kb` preserves configured `k_cand`, `m_dense`, and `k_one_hop_reserve` instead of overwriting them with hardcoded defaults.

---

## 2. Voice Scene Configuration Tiers

| Config | `k_cand` / `m_dense` | `k_one_hop_reserve` | `max_recalled_items` | `rerank_chunk_size` | Default Precision | Dual-Model VRAM Delta | Target Scenario |
|---|---:|---:|---:|---:|---|---:|---|
| [`configs/voice_k32.json`](../configs/voice_k32.json) | 32 / 32 | 8 (25%) | 14 | 8 | `Q8_0` | **1,714 MB** | GPU real-time voice (highest recall) |
| [`configs/voice_k16.json`](../configs/voice_k16.json) | 16 / 16 | 4 (25%) | 10 | 8 | `Q8_0` | **1,714 MB** | Balanced GPU voice (low miss latency) |
| [`configs/voice_k8.json`](../configs/voice_k8.json) | 8 / 8 | 2 (25%) | 6 | 8 | `Q8_0` | **1,714 MB** (0 MB on CPU) | Ultra-low-latency GPU or CPU-only fallback |

---

## 3. Real-Time Latency & Pause Benchmarks (Development Machine)

Benchmark script: [`scripts/bench_stage4_realtime.py`](../scripts/bench_stage4_realtime.py).  
Raw JSON reports:
- [`runs/stage4_realtime_dev_q8.json`](../runs/stage4_realtime_dev_q8.json)
- [`runs/stage4_realtime_dev_bf16.json`](../runs/stage4_realtime_dev_bf16.json)
- [`runs/stage4_realtime_dev_cpu_q8.json`](../runs/stage4_realtime_dev_cpu_q8.json)

### Test Conditions
- **Machine**: Windows 11 + WSL2 (`Linux 6.6.114.1-microsoft-standard-WSL2`), Intel Core 7 240H (8 vCPUs), NVIDIA RTX 5080 Laptop GPU (16 GB VRAM).
- **Other GPU Load**: None (single-GPU serial execution).
- **Dataset / Store**: Frozen Stage 0 128 KB LoCoMo snapshot (`conv-26.npz`) + genuine LoCoMo `conv-26` questions (`n=25` queries on GPU, `n=6` on CPU; `pause` trials `n=15` on GPU, `n=4` on CPU).
- **Models**: `Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B` (`llama.cpp`, `rerank_chunk_size=8`, `use_cache=false` for live inference).

### 3.1 `recall()` Cache Hit vs. Cache Miss & `pause()` Yield Latency

| Backend & Precision | VRAM Delta | `k_cand` | `prefetch()` Submit p50 | `recall()` Cache HIT p50 / p95 | `recall()` Cache MISS p50 / p95 | `pause()` Yield p50 / p95 | `resume()` p50 | Avg Recalled Hits |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPU Q8_0 (`CUDA0`)** | 1,714.0 MB | **32** | 0.023 ms | **0.212 / 0.273 ms** | **81.80 / 86.69 ms** | **8.78 / 9.90 ms** | 0.012 ms | 9.60 |
| **GPU Q8_0 (`CUDA0`)** | 1,714.0 MB | **16** | 0.025 ms | **0.202 / 0.245 ms** | **47.10 / 55.73 ms** | **7.14 / 8.72 ms** | 0.014 ms | 7.56 |
| **GPU Q8_0 (`CUDA0`)** | 1,714.0 MB | **8** | 0.026 ms | **0.170 / 0.210 ms** | **30.20 / 38.61 ms** | **6.52 / 8.51 ms** | 0.019 ms | 4.32 |
| **GPU BF16 (`CUDA0`)** | 2,782.0 MB | **32** | 0.022 ms | **0.213 / 0.279 ms** | **85.41 / 99.26 ms** | **7.33 / 8.37 ms** | 0.011 ms | 9.72 |
| **GPU BF16 (`CUDA0`)** | 2,782.0 MB | **16** | 0.023 ms | **0.188 / 0.221 ms** | **45.18 / 55.96 ms** | **6.49 / 7.88 ms** | 0.013 ms | 7.68 |
| **GPU BF16 (`CUDA0`)** | 2,782.0 MB | **8** | 0.022 ms | **0.164 / 0.266 ms** | **29.10 / 39.60 ms** | **6.01 / 7.41 ms** | 0.011 ms | 4.36 |
| **CPU AVX2 Q8_0 (8T)** | 0.0 MB | **16** | 0.030 ms | **0.261 / 0.337 ms** | 2,173.72 / 2,558.72 ms | 312.91 / 314.13 ms | 0.002 ms | 6.83 |
| **CPU AVX2 Q8_0 (8T)** | 0.0 MB | **8** | 0.027 ms | **0.211 / 0.244 ms** | 1,534.11 / 1,871.43 ms | 314.02 / 317.45 ms | 0.003 ms | 4.00 |

*Note*: Full `recall()` cache-miss latency includes query embedding (`~5.9 ms` GPU), C++ dual-seed + 1-hop coarse scan (`~0.37 ms`), shared-prefix chunked reranking (`chunk_size=8`), gating, and XML prompt assembly. On cache hit (when `prefetch()` finished while the user spoke), end-of-speech latency drops by **~180×–385×** (to **0.17–0.21 ms**).

### 3.2 Read Latency Under Heavy Write-Queue Backlog

Workload: Enqueue **24 turns** asynchronously (`evict_chunk=4` -> 5 active background extractions × 250 ms simulated LLM latency + real GPU/CPU write-item embeddings and commits) while concurrently issuing fresh cache-miss `recall()` queries (`active_samples = 15/15` on GPU, `6/6` on CPU).

| Backend & Precision | `k_cand` | Peak Queue Depth | `ingest_turn()` p50 / p95 | `recall()` MISS Idle p50 | `recall()` MISS Under Backlog p50 / p95 | GPU Priority Hook | CPU Affinity |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| **GPU Q8_0** | 32 | 24 | **0.002 / 0.008 ms** | 81.80 ms | **83.64 / 128.30 ms** (`+1.84 ms` p50) | **PASS (`-1 -> 0`)** | **PASS** |
| **GPU BF16** | 32 | 24 | **0.002 / 0.012 ms** | 85.41 ms | **86.00 / 117.20 ms** (`+0.59 ms` p50) | **PASS (`-1 -> 0`)** | **PASS** |
| **CPU AVX2 Q8_0** | 16 | 24 | **0.004 / 0.015 ms** | 2,173.72 ms | 3,062.56 / 3,851.12 ms (shared CPU cores) | **PASS (`-1 -> 0`)** | **PASS** |

---

## 4. Reproducing on Target Deployment Machine (`i7-5820K` AVX2 + `RTX 3080 8 GB` + WSL2)

```bash
# GPU Q8_0 voice tiers (k=32 / 16 / 8, chunk_size=8, zero other GPU load)
python3 scripts/bench_stage4_realtime.py \
  --precision q8_0 --device gpu --k-cand 32 16 8 --chunk-size 8 \
  --out runs/stage4_realtime_3080_q8.json

# CPU-only AVX2 (no VNNI) fallback tiers (k=16 / 8)
python3 scripts/bench_stage4_realtime.py \
  --precision q8_0 --device cpu --k-cand 16 8 --chunk-size 8 --n-queries 8 --pause-trials 4 \
  --out runs/stage4_realtime_5820k_cpu_q8.json
```

---

## 5. Test Suite & Audit Verification

- **Pure-C11 ABI test (`./cpp/build/test_capi`)**: Exercises `mk_session_prefetch`, `mk_session_wait_prefetch`, `mk_session_recall` (`cache_hit == true` and `false`), `mk_session_pause`/`resume`/`is_paused`, `mk_session_set_gpu_priority`, and `mk_session_set_cpu_affinity` -> **PASS**.
- **Full Python test suite (`python3 -m pytest -v`)**: **63 / 63 passed** (12.22 s), including [`tests/test_stage4_realtime.py`](../tests/test_stage4_realtime.py).
- **Architectural elegance audit (`python3 -m memkernel.cli audit`)**: **`ok: true`**, `total_re_calls = 5 / 15` (`0` in `store.py`, `ops.py`, `session.py`), `core_3file_lines = 1,281 / 2,500`, `0` violations.
