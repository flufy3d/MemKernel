# Stage 3: C++ Core Library — Write Path, LLM Client & Async Background Queue

## 1. Overview & Architecture

Stage 3 migrates MemKernel's entire online write path, sleep consolidation, hard-literal provenance check, OpenAI-compatible HTTP/SSE LLM client, OpenCode Go billing circuit breaker, and `.memkernel_cache/llm/` disk cache into `libmemkernel.so`, and moves all extraction and sleep work onto a dedicated background FIFO worker thread so **writes never block reads (`recall`) or user turns (`chat` / `ingest_turn`)**.

`memkernel/llm.py`, `memkernel/ops.py`, and `memkernel/session.py` are now thin Python shells over `memkernel._native`; the frozen pure-Python reference implementations are preserved untouched in [`tests/ref_py/`](../tests/ref_py/) through Stage 5.

### Key Components
- **C++ OpenAI-Compatible LLM Client ([`cpp/src/mk_llm.{hpp,cpp}`](../cpp/src/mk_llm.hpp))**:
  - Uses `dlopen("libcurl.so.4")` for HTTPS POST, exponential backoff with `Retry-After` support, and SSE streaming (`chat_stream()`).
  - **OpenCode Go Billing Circuit Breaker (`MK_ERR_BILLING`)**: Enforces `billing_source ∈ {"go", "go-plus"}` and `cost == 0.0` before accepting any response; appends identical JSONL records to `.memkernel_cache/llm_audit.jsonl`.
  - **Python-Compatible SHA-256 Disk Cache**: Produces identical canonical JSON payloads (`nlohmann::json::dump()` matches `json.dumps(..., ensure_ascii=False, sort_keys=True, separators=(",", ":"))`) so existing `.memkernel_cache/llm/` entries hit directly without re-spending quota.
- **C++ Write Operations & Provenance Guard ([`cpp/src/mk_ops.{hpp,cpp}`](../cpp/src/mk_ops.hpp))**:
  - Byte-exact port of `EXTRACT_SYS`, `TOOL_EXTRACT_SYS`, `SLEEP_SYS`, `STYLE_SYS`, JSON schemas (`MICRO_BATCH_SCHEMA`, `TOOL_SCHEMA`, `SLEEP_SCHEMA`), `check_hard_literal_provenance`, `ToolChannelIngestor`, `MicroBatchUpdater`, and `NightlyConsolidator`.
  - Store locks are **never held during LLM HTTP/embedding calls**: `Store::write_item` pre-computes document embeddings outside `WriteGuard` and acquires `unique_lock` only for microseconds during in-memory commit.
- **Non-Blocking Background FIFO Worker (`mk::Session`, [`cpp/src/mk_session.{hpp,cpp}`](../cpp/src/mk_session.hpp))**:
  - `ingest_turn_async()` pushes a turn job onto a FIFO queue and returns immediately (`< 0.01 ms`).
  - A single dedicated background worker thread drains micro-batch extraction (`evict_chunk`) and auto/manual sleep consolidation strictly in FIFO order, preserving 100% deterministic store evolution.
  - `recall()` executes directly on the caller's thread via `Store::read()` (`shared_lock`), completely unblocked by ongoing extractions or sleep calls.
  - `chat()` recalls, gets the reply, and enqueues the turn asynchronously without waiting for extraction (~3.4 s stall eliminated).
- **Pure-C11 Session ABI ([`include/memkernel.h`](../include/memkernel.h), [`cpp/src/mk_capi.cpp`](../cpp/src/mk_capi.cpp))**:
  - Added `mk_session_create`, `mk_session_destroy`, `mk_session_recall`, `mk_session_ingest_turn`, `mk_session_drain`, `mk_session_pending_queue`, `mk_session_advance_day`, `mk_session_end_day`, `mk_session_end_session`, `mk_session_save`, `mk_session_load`, `mk_session_snapshot_hash`, and error codes `MK_ERR_BILLING` / `MK_ERR_LLM`.

---

## 2. Deterministic LoCoMo 10-Dialogue Replay Verification vs. Stage 0 (`v0.4b`)

Verification script: [`scripts/verify_stage3_replay.py`](../scripts/verify_stage3_replay.py); raw report: [`runs/stage3_replay.json`](../runs/stage3_replay.json).

### Test Conditions
- **Machine**: Windows 11 + WSL2 (`Linux 6.6.114.1-microsoft-standard-WSL2`), Intel Core 7 240H (8 vCPUs), 0 live GPU load, 0 live HTTP calls (`base_url="http://127.0.0.1:1/never"`).
- **Inputs**: All 10 LoCoMo dialogues (`2,991` total turns, `804` extraction/sleep LLM calls) replayed asynchronously through `mk::Session::ingest_turn_async()` + `drain()` against `.memkernel_cache/llm/` (+ 1 frozen `conv-47` `finish_reason="length"` stub recorded in Stage 0) and Stage 0 cached embed/rerank vectors.
- **Note on int8 quantization parity**: Updated `mk_llama.cpp:quantize_int8` from `src[i] * (127.0f / scale)` to `(src[i] / scale) * 127.0f` under `std::nearbyintf` to match NumPy `np.rint(v / scale * 127.0)` rounding order bit-for-bit on `.5` tie boundaries.

### 2.1 Prompt, Schema & Cache-Key Parity
- `EXTRACT_SYS`, `TOOL_EXTRACT_SYS`, `SLEEP_SYS`, `STYLE_SYS`: **100% byte-identical** to Python `tests/ref_py/ops.py`.
- `MICRO_BATCH_SCHEMA`, `TOOL_SCHEMA`, `SLEEP_SCHEMA`: **100% identical** JSON structure.
- `LLMClient::cache_key` SHA-256 across standard, Unicode/CJK, and strict JSON-schema requests: **100% identical** to Python `LLMClient._cache_key`.

### 2.2 Per-Dialogue Byte-for-Byte Snapshot Parity

| Dialogue | Turns | LLM Calls | Direct Disk Cache Hits | Length Stubs | Unstable-qsort Tie Bridges* | Stable-Ref Key Matches | Live HTTP Calls | Final Snapshot Byte-Exact vs Stage 0 | Replay Time |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| `conv-26` | 214 | 62 | 62 | 0 | 0 | 62 / 62 | 0 | **PASS** | 3.00 s |
| `conv-30` | 188 | 51 | 50 | 0 | 1 | 51 / 51 | 0 | **PASS** | 3.82 s |
| `conv-41` | 340 | 88 | 88 | 0 | 0 | 88 / 88 | 0 | **PASS** | 3.12 s |
| `conv-42` | 323 | 81 | 81 | 0 | 0 | 81 / 81 | 0 | **PASS** | 4.52 s |
| `conv-43` | 349 | 90 | 87 | 0 | 3 | 90 / 90 | 0 | **PASS** | 9.99 s |
| `conv-44` | 343 | 87 | 87 | 0 | 0 | 87 / 87 | 0 | **PASS** | 1.39 s |
| `conv-47` | 355 | 99 | 97 | 1 | 1 | 99 / 99 | 0 | **PASS** | 6.91 s |
| `conv-48` | 347 | 100 | 100 | 0 | 0 | 100 / 100 | 0 | **PASS** | 1.76 s |
| `conv-49` | 260 | 70 | 70 | 0 | 0 | 70 / 70 | 0 | **PASS** | 1.09 s |
| `conv-50` | 292 | 76 | 76 | 0 | 0 | 76 / 76 | 0 | **PASS** | 1.17 s |
| **Total** | **2,991** | **804** | **798 (99.38%)** | **1** | **5** | **804 / 804 (100.00%)** | **0** | **10 / 10 (100.00%)** | **36.83 s** |

\* *Exact cause of the 5 `qsort` tie bridges (same root cause verified in Stage 2)*: During extraction context retrieval on `conv-30` (1 call), `conv-43` (3 calls), and `conv-47` (1 call), two distinct items held bit-identical quantized `idx_vecs` rows (`ulp_diff = []`). NumPy's default unstable `np.argsort` swapped their order inside the prompt context, whereas C++ `std::stable_sort` preserves deterministic ascending index order. Against Python `tests/ref_py/store.py` with `kind="stable"`, C++ matched **804 / 804 (100.00%)** cache keys directly, and all **10 / 10** final `.npz` snapshots match Stage 0's SHA-256 `snapshot_hash()` **byte-for-byte**.

---

## 3. Non-Blocking Async Queue Latency

### Test Conditions
- **Machine**: Windows 11 + WSL2 (Intel Core 7 240H), simulated slow LLM extraction (`350 ms` per flush × 2 flushes = `~700 ms` active background extraction), `cpu_hash` in-memory retrieval, 0 GPU load.
- **Workload**: Enqueue 6 turns asynchronously (`evict_chunk=4`), then immediately issue 100 concurrent `recall()` calls while the background worker is mid-extraction, then call `drain()`.

| Metric | Samples | Mean | p50 | p95 | Min | Max |
|---|---:|---:|---:|---:|---:|---:|
| `ingest_turn_async()` enqueue latency | 6 | 0.002 ms | **0.001 ms** | **0.006 ms** | 0.001 ms | 0.007 ms |
| `recall()` during active 350 ms LLM extraction | 100 | 0.070 ms | **0.051 ms** | **0.176 ms** | 0.042 ms | 0.837 ms |
| `drain()` total background wait | 2 flushes | — | 697.7 ms | — | — | — |

The ~3.4 s synchronous write stall in `chat()` / `ingest_turn()` is completely eliminated: turning ingestion returns in **1 µs (p50)** and concurrent `recall()` executes in **51 µs (p50)** with zero contention on background LLM extraction.

---

## 4. Test Suite & Audit Summary

- **Pure-C11 ABI test (`./cpp/build/test_capi`)**: Compiled with `-std=c11 -Wall -Wextra -Werror -Wpedantic`; verifies store CRUD, `U > T > A` source lock, `.npz` round-trip, concurrent reads/writes, and `mk_session_{create,ingest_turn,recall,drain,pending_queue,snapshot_hash,destroy}` -> **PASS**.
- **C++ HTTP / SSE / Billing / Disk-Cache tests ([`tests/test_stage3_cpp_write.py`](../tests/test_stage3_cpp_write.py))**: Verified against a local `HTTPServer` mock OpenAI endpoint (`libcurl.so.4` POST, exact SHA-256 disk cache compatibility with Python, SSE delta streaming, JSONL audit log schema, strict OpenCode Go billing rejection on non-Go / paid responses, and non-blocking async queue) -> **PASS**.
- **Full Python test suite (`python3 -m pytest -v`)**: **58 / 58 passed** (12.69 s).
- **Architectural elegance audit (`python3 -m memkernel.cli audit`)**: **`ok: true`**, `total_re_calls = 5 / 15` (`0` in `store.py`, `ops.py`, `session.py`), `core_3file_lines = 1,139 / 2,500`, `0` violations.
