# MemKernel C11 API & Dual-Platform Embedding Guide (`libmemkernel` / `memkernel.dll`)

MemKernel provides a stable, pure-C11 ABI ([`include/memkernel.h`](../include/memkernel.h)) that builds natively on **Windows (MSVC + CUDA + WinHTTP)** and **Linux / WSL2 (GCC/Clang + CUDA + libcurl)** with **zero third-party runtime DLL dependencies** (compression uses vendored `miniz`, HTTP/HTTPS/SSE uses native WinHTTP on Windows and `dlopen("libcurl.so.4")` on Linux):

- **Zero C++ types** in the public header (verified with MSVC `/std:c11 /W4 /WX` and GCC `-std=c11 -Wall -Wextra -Werror -Wpedantic`).
- **Opaque handles** (`mk_store_t *`, `mk_session_t *`), structured status codes (`mk_status_t`), thread-local error messages (`mk_last_error()`), and full exception shielding (no C++ exceptions cross the ABI).
- **Thread-safe concurrent reads & writes**: multiple readers execute concurrently via `std::shared_mutex` (locks are released during embedding/reranking), while `mk_session_ingest_turn()` executes extraction, partial-omission residual audit, and sleep consolidation on a dedicated background FIFO thread without ever blocking reads.
- **Host-provided models & shared CUDA context**: inject custom host callbacks (`tokenize`/`detokenize`/`embed`/`rerank`), borrow host-loaded `llama_model *` pointers, or let MemKernel load GGUF models directly via `llama.cpp`.
- **Real-time voice controls**: speculative `prefetch()`, cache-aware `recall()`, cooperative `pause()`/`resume()` yielding GPU every `<= 8` rerank candidates, CUDA stream priority (`MK_GPU_PRIO_LOW`/`NORMAL`/`HIGH`), and Windows/Linux CPU thread affinity (`SetThreadAffinityMask` / `pthread_setaffinity_np`).

---

## 1. Building & Linking (Isolated Windows & Linux Build Trees)

Both platforms share the exact same source tree with completely isolated build directories:
- `llama.cpp`: `build-memkernel-win` (Windows) vs `build-memkernel` (Linux/WSL)
- `MemKernel`: `build/win` (Windows) vs `build/linux` (Linux/WSL)

MemKernel requires the [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) fork, checked out next to this repo. Upstream llama.cpp lacks the per-context stream-priority API and does not compile. v1.2.0 is built and tested against this commit:

```bash
git clone https://github.com/flufy3d/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout 1ca68f57cadff1e1a4295f242d2698ec347d2b4a
```

### Option 1: Native Windows (MSVC x64 + CUDA + Ninja)

Run from **x64 Native Tools Command Prompt for VS 2022** (or after `vcvars64.bat`) with CUDA Toolkit (`CUDA_PATH`) on `PATH`:

```bat
:: 1. Build llama.cpp shared libraries (CUDA + AVX2 no-VNNI)
cmake -S ..\llama.cpp -B ..\llama.cpp\build-memkernel-win -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON ^
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" ^
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF ^
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ..\llama.cpp\build-memkernel-win --target llama ggml ggml-base ggml-cpu ggml-cuda -j

:: 2. Build memkernel.dll, test_capi.exe, and Python extension (memkernel/_native*.pyd)
cmake -S cpp -B build\win -G Ninja ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DPython_EXECUTABLE=.venv-win\Scripts\python.exe ^
  -DLLAMA_CPP_DIR=..\llama.cpp ^
  -DLLAMA_CPP_BUILD_DIR=..\llama.cpp\build-memkernel-win
cmake --build build\win -j

:: Pure C/C++ embedders without Python or nanobind:
:: cmake -S cpp -B build\win-nopy -G Ninja -DCMAKE_BUILD_TYPE=Release ^
::   -DMK_BUILD_PYTHON=OFF ^
::   -DLLAMA_CPP_DIR=..\llama.cpp -DLLAMA_CPP_BUILD_DIR=..\llama.cpp\build-memkernel-win
:: cmake --build build\win-nopy --target memkernel test_capi -j

:: 3. Verify pure-C11 ABI test
set PATH=%CD%\build\win;%CD%\..\llama.cpp\build-memkernel-win\bin;%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%
build\win\test_capi.exe
```

Link a Windows C11 host binary:

```bat
cl /std:c11 /W4 /WX /Iinclude examples\c_embed_example.c build\win\memkernel.lib /Fe:build\win\c_embed_example.exe
```

### Option 2: Linux / WSL2 (GCC/Clang + CUDA + Ninja)

```bash
# 1. Build llama.cpp (with AVX2 no-VNNI for broad CPU compatibility + CUDA SM 86/120)
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF
cmake --build ../llama.cpp/build-memkernel --target llama ggml ggml-base ggml-cpu ggml-cuda -j

# 2. Build libmemkernel.so, test_capi, and Python bindings (memkernel/_native*.so)
cmake -S cpp -B build/linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_CPP_BUILD_DIR=../llama.cpp/build-memkernel
cmake --build build/linux -j

# Pure C/C++ embedders can pass -DMK_BUILD_PYTHON=OFF to skip Python/nanobind entirely.
# Default is ON; when OFF, only memkernel (shared library) and test_capi are built.

# 3. Verify pure-C11 ABI test
./build/linux/test_capi
```

Link a Linux C11 host binary:

```bash
gcc -std=c11 -Wall -Wextra -Werror \
    -Iinclude examples/c_embed_example.c \
    -Lbuild/linux \
    -Wl,-rpath,'$ORIGIN/../build/linux:../llama.cpp/build-memkernel/bin' \
    -lmemkernel -lm -o build/linux/c_embed_example
```

---

## 2. Model Provider Modes (`mk_model_provider_t`)

Initialize with `mk_model_provider_t prov = mk_model_provider_default();` and choose one of three paths:

| Mode | Fields to Set | Ownership & GPU Coexistence |
|---|---|---|
| **Option A — Host Callbacks** | `user_data`, `tokenize`, `detokenize`, `embed`, `rerank` | Host executes inference on its own engine, CUDA stream, and scheduler; MemKernel loads zero models. See [`examples/host_model_example.c`](../examples/host_model_example.c). |
| **Option B — Borrowed `llama_model *`** | `borrowed_embed_llama_model`, `borrowed_rerank_llama_model`, `n_gpu_layers`, `rerank_chunk_size` | Shares host-loaded GGUF weights and CUDA context without duplicating VRAM. MemKernel never frees borrowed `llama_model *`. |
| **Option C — Built-in GGUF Paths** | `embed_gguf_path`, `rerank_gguf_path`, `n_gpu_layers` (`999` GPU / `0` CPU AVX2), `rerank_chunk_size` (default `8`), `n_threads`, `flash_attn` | MemKernel loads and owns both `llama.cpp` models internally (shared-prefix KV copy + 2-row yes/no head). See [`examples/c_embed_example.c`](../examples/c_embed_example.c). |

### Callback Buffer Contracts
- `tokenize(ud, text, out_ids, max_ids, out_n_ids)`: always writes the full token count to `*out_n_ids`; writes into `out_ids` when `out_ids != NULL && max_ids >= *out_n_ids`. Return `0` on success.
- `detokenize(ud, ids, n_ids, out_buf, buf_cap, out_len)`: always writes UTF-8 byte length (excluding NUL) to `*out_len`; writes NUL-terminated UTF-8 when `out_buf != NULL && buf_cap > *out_len`.
- `embed(ud, texts, n_texts, is_query, dim, out_vecs)`: writes row-major `float32[n_texts * dim]` (truncated to `dim` and L2-normalized).
- `rerank(ud, query, docs, n_docs, instruction, out_scores)`: writes `P(yes) ∈ [0, 1]` into `out_scores[0..n_docs-1]`.

---

## 3. Core API Reference

### Error Handling
- Status codes (`mk_status_t`): `MK_OK (0)`, `MK_ERR_INVALID_ARG (-1)`, `MK_ERR_INVARIANT (-2)`, `MK_ERR_SOURCE_LOCK (-3)`, `MK_ERR_WRITE_REJECTED (-4)`, `MK_ERR_TX_BUDGET (-5)`, `MK_ERR_IO (-6)`, `MK_ERR_BACKEND (-7)`, `MK_ERR_INTERNAL (-8)`, `MK_ERR_BILLING (-9)`, `MK_ERR_LLM (-10)`.
- `const char * mk_last_error(void);` — thread-local human-readable description of the last error.

### Fixed-Byte Store (`mk_store_t`)
- `mk_store_config_t mk_store_config_default(uint64_t capacity_bytes);`
- `mk_status_t mk_compute_layout(const mk_store_config_t * cfg, mk_layout_t * out_layout);`
- `mk_status_t mk_store_create(const mk_store_config_t * cfg, const mk_model_provider_t * provider, mk_store_t ** out_store);`
- `mk_status_t mk_store_from_file(const char * npz_path, const mk_model_provider_t * provider, const mk_store_config_t * overrides, mk_store_t ** out_store);`
- `void mk_store_destroy(mk_store_t * store);`
- Persistence (100% compatible with Python NumPy `.npz`, zero external `zlib` dependency): `mk_store_save()`, `mk_store_load()`.
- Writes & Trust Lock (`U > T > A`): `mk_store_write_item()`, `mk_store_supersede_items()`, `mk_store_delete_item()`, `mk_store_write_style_focus()`, `mk_store_advance_day()`.
- Read Path: `mk_store_read(store, query, opts, profile_max_user, profile_max_ai, &res)` -> free with `mk_read_result_free(&res)`.
- Inspection: `mk_store_get_layout()`, `mk_store_verify_invariants()`, `mk_store_pressure()`, `mk_store_snapshot_hash()`, `mk_store_usage_json()` (free string with `mk_string_free()`).

### Async Real-Time Session (`mk_session_t`)
- `mk_status_t mk_session_create(store_cfg, provider, llm_cfg, ops_cfg, session_cfg, &out_session);`
- `void mk_session_destroy(mk_session_t * session);` (safe to call even while paused; shuts down gates and joins threads cleanly).
- **Real-Time Voice Loop**:
  1. `mk_session_prefetch(sess, partial_text, max_items, token_budget)` — non-blocking speculative recall on ASR partial text (latest-wins coalescing; aborts stale rerank at next `<= 8`-doc chunk boundary).
  2. `mk_session_wait_prefetch(sess)` — optional synchronization point.
  3. `mk_session_recall(sess, final_text, record_hits, max_items, token_budget, &res)` — returns immediately (`~0.2 ms`, `res.cache_hit == true`) when `final_text` matches the cached prefetch and the store has not mutated; otherwise runs fresh recall (`res.cache_hit == false`). Free with `mk_read_result_free(&res)`.
  4. `mk_session_ingest_turn(sess, user, assistant, tool, day, sleep_on_day_change)` — pushes turn to the background FIFO write worker and returns immediately (`~2 µs`).
  5. `mk_session_pause(sess)` / `mk_session_resume(sess)` / `mk_session_is_paused(sess)` — `pause()` stops new GPU submissions and returns once the current `<= 8`-doc chunk yields the GPU (`~6–9 ms` on GPU).
  6. `mk_session_set_gpu_priority(sess, MK_GPU_PRIO_LOW | MK_GPU_PRIO_NORMAL | MK_GPU_PRIO_HIGH)` — sets CUDA stream priority via llama.cpp's per-context `llama_set_stream_priority` / `llama_get_stream_priority_range` API (cached per-priority CUDA streams, switched with an event without flushing CUDA graphs; no-op on CPU-only builds).
  7. `mk_session_set_cpu_affinity(sess, cpus, n_cpus, n_threads)` — pins worker, prefetch, and `llama.cpp` `ggml_threadpool` threads to the given CPU core mask (`SetThreadAffinityMask` on Windows, `pthread_setaffinity_np` on Linux).
- **Lifecycle & Persistence**: `mk_session_drain()`, `mk_session_pending_queue()`, `mk_session_advance_day()`, `mk_session_end_day()`, `mk_session_end_session()`, `mk_session_save()`, `mk_session_load()`, `mk_session_snapshot_hash()`.
- **Read-Only Inspection**: `double mk_session_pressure(const mk_session_t * session)` (returns `0.0` and sets `mk_last_error` when `session == NULL`; otherwise `session->store().pressure()`), and `mk_status_t mk_session_verify_invariants(const mk_session_t * session)` (validates Store invariants under the Store lock, returning `MK_OK` or `MK_ERR_INVARIANT`).
- **Non-Day-Advancing Flush**: `mk_status_t mk_session_flush(mk_session_t * session, bool include_window)` enqueues a FIFO worker job that flushes pending writes and (when `include_window == true`) moves the recent turn window into the flush batch, **without** incrementing `cur_day` or triggering sleep consolidation, and blocks until the job completes. `mk_session_end_session()` retains its existing sleep/day-advance behavior.
- **Live Recent Turns**: `mk_status_t mk_session_get_recent_turns(const mk_session_t * session, mk_recent_turn_t ** out_turns, size_t * out_n_turns)` returns, oldest first, the turns in the sliding window plus evicted turns that are not yet committed to the Store. `user`, `assistant`, and `tool` are never `NULL`. Turns awaiting a commit are never dropped. Turns whose commit failed stay visible until a later commit succeeds, up to `max(window_k + 2 * evict_chunk, 16)` live turns in total. With no live turns, it returns `MK_OK` with `*out_turns == NULL`. Free with `mk_recent_turns_free(turns, n_turns)`.
- **On-Demand Sleep**: `mk_status_t mk_session_sleep_now(mk_session_t * session, bool advance_day_after, bool flush_window)` commits pending writes, runs sleep consolidation, and blocks until it completes. `flush_window == true` also commits the recent turn window; `advance_day_after == true` increments the day afterwards.
- **Background Write-Error Observability**: `uint64_t mk_session_write_error_count(const mk_session_t * session)` counts exceptions caught by the background worker and conversation batches whose extraction reply was not valid JSON (those are not stored); `mk_status_t mk_session_last_write_error(const mk_session_t * session, char ** out_msg)` returns the last error message as a UTF-8 string (free with `mk_string_free()`; empty string `""` when no error has occurred). `mk_session_save()` waits for the worker queue to become idle and saves a consistent store snapshot even if an earlier background write failed (it does not abort on a historical worker error), while `Session::drain()` / `mk_session_drain()` still return and clear that error.
- **Reasoning-Capable Write-Path Models**: For models that support reasoning effort (e.g., OpenCode Go `deepseek-v4.1-flash`), set `mk_llm_config_t.reasoning_effort = "none"` so background extraction, tool, and sleep/style calls remain fast and produce clean JSON/plain-text outputs. Use `mk_session_config_t.reply_reasoning_effort` only when opting into reasoning for user-facing replies.
- **Chinese Spoken-Numeral Provenance**: Hard-literal provenance checking accepts pure ASCII digit strings (`>= 3` digits, e.g. `54321`, `8080`, `2026`) when the source speaks them in Chinese, including digit-by-digit readings (`五四三二一`, `八零八零`, `二〇二六`, with `零`/`〇`/`洞` for `0` and `一`/`幺` for `1`) and standard integer readings (`一万...`, `两千零二十六`, `八千零八十`, etc.), while still rejecting fabricated digits such as `99999` and fragments of a longer standard reading (`2000` from `两千零二十六`).

---

## 4. Voice Scene Configuration Guide

Three pre-tuned real-time voice configs live under [`configs/`](../configs/):

| File | `k_cand` | `m_dense` | `k_one_hop_reserve` | `max_recalled_items` | `rerank_chunk_size` | Notes |
|---|---:|---:|---:|---:|---:|---|
| [`configs/voice_k32.json`](../configs/voice_k32.json) | 32 | 32 | 8 | 14 | 8 | Recommended GPU tier (`Q8_0`, ~1.7 GB VRAM) |
| [`configs/voice_k16.json`](../configs/voice_k16.json) | 16 | 16 | 4 | 10 | 8 | Balanced GPU tier |
| [`configs/voice_k8.json`](../configs/voice_k8.json) | 8 | 8 | 2 | 6 | 8 | Ultra-low-latency GPU or CPU AVX2 fallback |

**Critical invariant**: Always keep `k_one_hop_reserve < k_cand` (e.g. `k_cand / 4`) and `max_recalled_items <= k_cand`.

---

## 5. Runnable Examples & Benchmarks

- C11 standalone embed + voice prefetch/recall/pause: [`examples/c_embed_example.c`](../examples/c_embed_example.c)
- C11 host-provided models (callbacks + borrowed `llama_model *` pattern): [`examples/host_model_example.c`](../examples/host_model_example.c)
- Python real-time voice loop (`prefetch` → `recall` → `chat_stream` → `pause`/`resume`): [`examples/py_realtime_example.py`](../examples/py_realtime_example.py)
- Inference micro-benchmark (GPU BF16/Q8_0 + CPU AVX2): [`scripts/bench_inference.py`](../scripts/bench_inference.py)
- End-to-end real-time recall & pause benchmark: [`scripts/bench_realtime.py`](../scripts/bench_realtime.py)
