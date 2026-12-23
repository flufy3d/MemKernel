# Changelog

## v1.2.1 — 2026-12-23

Prebuilt Linux ARM64 packages, and Q8_0 models by default. Existing function signatures and struct layouts are unchanged.

### Added
- **Linux ARM64 (aarch64), CPU**: prebuilt Python 3.12 wheel and C11 SDK, built and tested on GitHub Actions. They need an ARMv8.2 CPU with dot-product and FP16 instructions. CUDA on ARM is not supported yet.
- README section 1D: building from source on Linux ARM64 (thanks @vampcheah, #7).
- README: download links for the two Q8_0 models.
- The DeepSeek Harness plugin installs from npm: `dsh plugin --profile web add dsh-memkernel`.

### Changed
- **Q8_0 models are the default** in every preset except the benchmark one: half the download, and ready-made files exist. BF16 files have to be converted by hand; the published results were measured with them.
- If only the Q8_0 or only the BF16 version of a model is installed, it is used and a warning is shown. In v1.2.0 the default configs and `memkernel serve` failed for anyone who only had the Q8_0 files. Existing stores work with either version.
- On Apple silicon, single-query embedding reuses the fixed instruction prefix; the contributor measured 19.1 ms before and 10.8 ms after on an M4. The default thread count is now the number of performance cores (thanks @taxueseek, #5).

## v1.2.0 — 2026-12-23

DeepSeek Harness support, the first macOS packages, and automated builds. Existing v1.1.0 function signatures and struct layouts are unchanged.

### Added
- **DeepSeek Harness**: `memkernel serve`, a local memory service with one store per project, and a dsh plugin in `integrations/dsh` that recalls and writes memory automatically. Tested with dsh 0.3.0-rc.4. See [docs/dsh.md](docs/dsh.md).
- **macOS arm64 (Metal)**: prebuilt Python 3.12 wheel and C11 SDK for macOS 14+ on Apple silicon. This build has not been tried on a physical Mac yet.
- **Automated builds**: GitHub Actions builds, tests and packages Windows x64 CPU, Linux x86_64 CPU and macOS arm64 Metal. CUDA packages are still built and tested by hand. See [docs/releasing.md](docs/releasing.md).
- **Python**: `MemKernelSession.flush()`, `write_error_count`, `last_write_error` and `turns_since_sleep`.

### Changed
- Extraction replies that are not valid JSON now count as background write errors. Before, that batch was lost silently.
- The default model name is `deepseek-flash`; DeepSeek retired `deepseek-chat` on 2026-07-24.
- Building the Python package from source needs `setuptools>=77`.

### Fixed
- The `deepseek` preset and `configs/default_128kb.json` use a current model and `json_object` replies with thinking off. DeepSeek's API does not support the strict JSON schema they sent before.
- On Windows, stores in folders with non-ASCII names were saved under a garbled path. Files saved that way stay there and must be moved by hand.
- `MK_VERSION_MINOR` in `memkernel.h` was 0 in v1.1.0, although `MK_VERSION_STRING` was right.

## v1.1.0 — 2026-12-23

Backward-compatible C API additions for embedders, more resilient background writes, and Chinese spoken-numeral support. Existing v1.0.0 function signatures and struct layouts are unchanged.

### Added
- **C API**:
  - `mk_session_get_recent_turns()` / `mk_recent_turns_free()`: snapshot of live turns, including turns evicted from the window that are not yet committed to the Store.
  - `mk_session_flush()`: commit pending writes without advancing the day or triggering sleep.
  - `mk_session_sleep_now()`: run sleep consolidation on demand.
  - `mk_session_pressure()` and `mk_session_verify_invariants()`: read-only inspection.
  - `mk_session_write_error_count()` and `mk_session_last_write_error()`: background write-error observability.
- **Build**: `-DMK_BUILD_PYTHON=OFF` builds only the C library and `test_capi`, without Python or nanobind.
- **Chinese spoken numerals**: the hard-literal provenance guard accepts digits that the source speaks in Chinese (`八零八零` → `8080`, `两千零二十六` → `2026`). A number that is only a fragment of a longer spoken one (`2000` from `两千零二十六`) is still rejected.

### Changed
- **llama.cpp requirement (source builds)**: CUDA stream priority now uses the per-context `llama_set_stream_priority` API, which exists only in the [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) fork. Source builds against upstream llama.cpp no longer compile. This release is built from fork commit `1ca68f57c`. Prebuilt packages are unaffected.
- Native `build_messages()` includes evicted turns until they are committed to the Store, so a prompt can carry more than `window_k` recent turns.
- The sleep-time style update may use up to 256 output tokens (was 96).

### Fixed
- `mk_session_save()` no longer fails because of an earlier background write error.
- `mk_session_load()` clears window and pending-write state left over from the previous store.
- `llama_detokenize` overflow is reported as an error.

## v1.0.0 — 2026-12-20

First production-stable release of **MemKernel**, a configurable fixed-byte semantic paging memory kernel with Unified Ring-0 Math, hardware-enforced trust isolation (`U > T > A`), pure-C11 ABI, and native Windows + Linux CUDA/CPU inference.

### Highlights
- **Unified Ring-0 Mathematical Engine**:
  - Forward incremental Log-Det coarse retrieval with query-conditioned entity diffusion and lock-free BM25 (`< 0.2 ms` pure C++).
  - Two-stage post-rerank selection: Stage-1 Epistemic Zero-Inject Gate (`max r_i < tau_gate`) + Stage-2 Normalized Facility Location & 1-step Max Bridge under strict read token budgets.
  - Exact Leave-One-Out Log-Det leverage dual ($\psi_i = \Delta_i / b_i$) and shadow price $\lambda_B$ for rate-distortion eviction inside the 5-zone fixed-byte layout verified by 8 physical invariants and atomic Tx snapshot/rollback.
  - Calendar-anchor hard-literal provenance guard ($\pm 5$ years) and zero-foreground-latency background residual audit.
- **Opt-In Read/Write-Separated Reasoning (`session.reply_reasoning_effort`)**:
  - Off by default (`None`) for 100% byte-for-byte zero-regression parity; when enabled (e.g. `low` with `reply_max_tokens=3072`), applies only to final reply/probe calls while background write/extract/sleep stay fast at `llm.reasoning_effort="none"`.
- **Native Windows + Linux First-Class Core & Pure-C11 ABI (`include/memkernel.h`)**:
  - Zero PyTorch, zero external databases, zero third-party runtime DLLs on Windows (native WinHTTP; `dlopen("libcurl.so.4")` on Linux; vendored `miniz` for `.npz`).
  - Real-time voice & host-coexistence controls: non-blocking speculative `prefetch()`, `~0.2 ms` cache-hit `recall()`, `~2 µs` async `ingest_turn()`, cooperative `pause()`/`resume()` yielding GPU at `<= 8`-doc rerank chunk boundaries, CUDA stream priority, and CPU thread affinity.
  - Self-contained prebuilt Python 3.12 wheels (CPU AVX2) and C11 SDK bundles (CPU AVX2 & CUDA 13.0) for Windows x64 and Linux x86_64.
- **Verified Benchmarks (Strict 128 KB, `deepseek-v4.1-flash`)**:
  - **LoCoMo Full-10 (1,986 QAs)**: `77.09%` default / **`78.15%`** with `reply=low` (0 extra writes, Cat 1–4 `73.96%`, Cat 5 Adversarial `92.60%`, `-95.0%` prompt tokens vs Full-Context).
  - **LongMemEval-S**: `pilot100` **`73.00%`** (tying 108K Full-Context at `-98.6%` prompt tokens); Full-500 **`67.80%`** (`single-session-user` `92.86%`, `abstention` `86.67%`, `knowledge-update` `80.77%`, `temporal-reasoning` `69.92%`) in strictly `131,023 B`.
  - **SWE-Bench-CL (`pytest-dev/pytest`, All 19 Official Tasks, 4-Arm Controlled Worker)**: **`63.16%` (12/19)** — beating `LRU-RAG` (`+10.53 pp`) and unbounded `Full-Context` (`+5.27 pp`), matching `NoMem` while cutting common-solved worker prompt tokens by **`-36.5%` vs `NoMem`** and **`-49.2%` vs `Full-Context`** at lower total cost and wall time.
  - **Native Windows CUDA (RTX 5080, Q8_0)**: `35.8 ms` p50 (`k=8`) / `55.0 ms` p50 (`k=16`) / `0.19 ms` prefetch hit, `1.71 GB` dual-model VRAM.
