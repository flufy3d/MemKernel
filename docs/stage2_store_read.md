# Stage 2: C++ Core Library — Fixed-Byte Store, Read Path, Pure-C ABI & Thin Python Bindings

## 1. Overview & Architecture

Stage 2 migrates MemKernel's 5-zone fixed-byte storage engine, binary `.npz` persistence, and full dual-seed + 1-hop + recognition-gate read path + prompt assembly into `libmemkernel.so`, exposes a stable pure-C11 ABI (`include/memkernel.h`), and turns `memkernel/store.py` into a thin Python shell over `memkernel._native` (`nanobind`). The pure-Python reference implementation has been moved unchanged to [`tests/ref_py/store.py`](../tests/ref_py/store.py) for parity testing through Stage 5.

### Key Components
- **Pure-C11 Stable ABI ([`include/memkernel.h`](../include/memkernel.h), [`cpp/src/mk_capi.cpp`](../cpp/src/mk_capi.cpp))**:
  - Strictly C11 (verified with `gcc -std=c11 -Wall -Wextra -Werror -Wpedantic` via [`cpp/tests/test_capi.c`](../cpp/tests/test_capi.c)); zero C++ types in the public header.
  - Opaque handles (`mk_store_t *`), structured status codes (`mk_status_t`), thread-local error messages (`mk_last_error()`), and full `try/catch` boundary shielding so C++ exceptions never cross the ABI.
  - **Host-provided models (`mk_model_provider_t`)**: Supports three modes seamlessly:
    1. **Host callbacks** (`tokenize`, `detokenize`, `embed`, `rerank`) using the host's own model engine, CUDA context, and GPU scheduler;
    2. **Borrowed `llama_model *` pointers** (`borrowed_embed_llama_model`, `borrowed_rerank_llama_model`) sharing weights and CUDA context with a `llama.cpp` host;
    3. **Built-in `llama.cpp` GGUF paths** (`embed_gguf_path`, `rerank_gguf_path`) managed by `libmemkernel`.
- **Fixed-Byte 5-Zone Store & Read Path ([`cpp/src/mk_store.{hpp,cpp}`](../cpp/src/mk_store.hpp))**:
  - Byte-exact `#pragma pack(1)` records (`ItemRec = 28 B`, `EntRec = 14 B`, `EdgeRec = 4 B`, `IndexMetaRec = 8 B`) matching NumPy structured dtypes bit-for-bit.
  - All 8 physical invariants, atomic `begin_tx`/`commit_tx`/`rollback_tx` transactions, MVCC cold-history archival (`IF_HISTORY`), tiered eviction (`band -1..4`), and `U > T > A` hardware source lock.
  - **Thread-safe concurrent reads & writes (`std::shared_mutex`)**: Multiple readers execute concurrently under `shared_lock`; embedding and reranking inference run **outside** the store lock so heavy GPU/host callbacks never stall concurrent reads or writes; writes acquire `unique_lock` only for fast in-memory state mutations.
- **Native `.npz` Reader/Writer ([`cpp/src/mk_npz.{hpp,cpp}`](../cpp/src/mk_npz.hpp))**:
  - Pure C++ ZIP (STORED & DEFLATE via `zlib`) + NumPy `.npy` v1.0/v2.0 parser/serializer—zero Python runtime dependency for snapshot persistence.
- **Unicode & Structural Text Primitives ([`cpp/src/mk_text.{hpp,cpp}`](../cpp/src/mk_text.hpp))**:
  - `clean_text`, `norm_key`, `neutralize_xml`, `extract_hard_literals`, `truncate_bytes_utf8`, `sha256_hex` built on `llama.cpp`'s Unicode tables and vendored SHA-256 (zero `std::regex` overhead).
- **Thin Python Bindings ([`cpp/bindings/py_memkernel.cpp`](../cpp/bindings/py_memkernel.cpp), [`memkernel/store.py`](../memkernel/store.py))**:
  - GC-aware `PyStore` (`tp_traverse`/`tp_clear`) breaks Python↔C++ callback reference cycles with zero `nanobind` leaks.
  - Direct C++ `LlamaEmbedder *` / `LlamaReranker *` fast path when using uncached preloaded `llama.cpp` models; transparent GIL-releasing callback path for cached, `cpu_hash`, `openai_api`, or custom Python doubles.

---

## 2. Bit-for-Bit Parity Verification vs. Stage 0 Golden (`v0.4b`)

Verification script: [`scripts/verify_stage2_parity.py`](../scripts/verify_stage2_parity.py); raw report: [`runs/stage2_parity.json`](../runs/stage2_parity.json).

### 2.1 Text Primitives Parity
- Tested all **5,955 strings** (1,974 LoCoMo queries + 1,844 memory docs + 2,132 entity names + Unicode/fullwidth/CJK/XML/hard-literal edge cases) × 5 functions (`clean_text`, `norm_key`, `neutralize_xml`, `extract_hard_literals`, `truncate_bytes_utf8(16)`):
- **29,775 / 29,775 (100.000%) exact match**, `0` mismatches.

### 2.2 Bidirectional `.npz` Snapshot Compatibility (All 10 LoCoMo Dialogues)
- Loaded all 10 Stage 0 Python-generated snapshots (`conv-26.npz` … `conv-50.npz`) directly into C++ `mk::Store`, verified all 8 invariants, compared `snapshot_hash()` and all 7 raw binary buffers (`pages`, `idx_vecs`, `idx_meta`, `items`, `ents`, `name_arena`, `edges`) byte-for-byte, then saved from C++ back to `.npz` and reloaded into Python `tests/ref_py/store.py`:
- **10 / 10 (100.00%) exact SHA-256 & raw-buffer byte-for-byte match in both directions**.

### 2.3 Full 1,986-QA Read-Path & Prompt Assembly Parity
Loaded each dialogue's Stage 0 `.npz` snapshot into C++ `mk::Store`, fed exact Stage 0 `query_emb_128` and `rerank_raw` scores via host callbacks, and compared every output field:

| Comparison Target | `selected_iids` | `kept_iids` | `used_tokens` | `profile_block` | `recalled_block` | `injected_messages` |
|---|---:|---:|---:|---:|---:|---:|
| **vs. Python RefStore (`kind="stable"` dense sort)** | **1,986 / 1,986 (100.00%)** | **1,986 / 1,986 (100.00%)** | **1,986 / 1,986 (100.00%)** | **1,986 / 1,986 (100.00%)** | **1,986 / 1,986 (100.00%)** | **1,986 / 1,986 (100.00%)** |
| **vs. Frozen Stage 0 traces (NumPy unstable `quicksort`)** | 1,978 / 1,986 (99.60%) | 1,981 / 1,986 (99.75%) | 1,984 / 1,986 (99.90%) | **1,986 / 1,986 (100.00%)** | 1,984 / 1,986 (99.90%) | 1,984 / 1,986 (99.90%) |

- **Root cause of the 8 frozen-trace differences**: Diagnostic verification confirmed **`ulp_diff = []` (zero floating-point deviation)** across all 8 QAs (`conv-26` QA 85/135/149, `conv-30` QA 40, `conv-43` QA 5/42/171, `conv-50` QA 111). Every single case involves two distinct items holding **bit-identical quantized `idx_vecs` rows** (`idx_vecs[a] == idx_vecs[b]`) landing on the exact cutoff index `[5, 6]` (`top_dense[:6]`) or `[31, 32]` (`cap_ut=32`), where NumPy's default unstable `np.argsort` (`quicksort`) inverted index order while C++ `std::stable_sort` preserves deterministic ascending index order. Against deterministic stable sort, parity is **1,986 / 1,986 (100.00%)** with `0` unexpected diffs.

---

## 3. In-Memory Read-Path Latency & Test Suite Results

### Test Conditions
- **Machine**: Windows 11 + WSL2 (`Linux 6.6.114.1-microsoft-standard-WSL2`), Intel Core 7 240H (8 vCPUs), 128 KB store snapshots (`~145–250` active items, `~200–350` entities, `~420–650` edges), pure in-memory coarse scan + sparse literal/entity IDF + 1-hop expansion + gating + prompt assembly (excluding GPU embed/rerank via replay callbacks, zero GPU load).

| Engine | Measured QAs | p50 (ms) | p95 (ms) | Speedup (p50) |
|---|---:|---:|---:|---:|
| Pure Python RefStore (`tests/ref_py/store.py`) | 196 (`conv-26`) | 1.874 ms | 3.131 ms | 1.00× |
| **C++ Core `mk::Store` (`libmemkernel.so`)** | **1,986 (all 10 dialogues)** | **0.365 ms** | **0.986 ms** | **5.13×** |

### Test & Audit Summary
- **Pure-C11 ABI test (`./cpp/build/test_capi`)**: Compiled with `-std=c11 -Wall -Wextra -Werror -Wpedantic`; verifies layout, host callbacks, `MK_ERR_SOURCE_LOCK` (`U > T > A`), `.npz` save/load hash identity, and 2 concurrent reader threads + writer thread -> **PASS**.
- **Full Python test suite (`python3 -m pytest -v`)**: **55 / 55 passed** (12.81 s), including all 16 store tests running on `libmemkernel` + Stage 2 C++ vs Python ref parity + multithreaded read/write concurrency tests.
- **Architectural elegance audit (`python3 -m memkernel.cli audit`)**: **`ok: true`**, `total_re_calls = 5 / 15` (`0` in `store.py`, `ops.py`, `session.py`), `core_3file_lines = 1,588 / 2,500`, `0` violations.
