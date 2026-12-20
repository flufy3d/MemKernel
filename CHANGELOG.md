# Changelog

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
