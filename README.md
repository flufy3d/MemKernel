# MemKernel

**128 KB of memory cut DeepSeek's input tokens by 98.6%. Same score.**

**English** · [中文](README.zh-CN.md)

| Watch | Language | Length |
|---|---|---|
| ▶ [**128 KB of memory, same score**](https://youtu.be/o7AsRiQhuhg) (YouTube) | English | 1:24 |
| ▶ [**128 KB 记忆，分数一样**](https://www.bilibili.com/video/BV1arUmz8EYC) (Bilibili) | 中文 | 1:24 |
| ▶ [v1.0.0 launch film: how it works inside](https://youtu.be/4ENut2K-vUY) (YouTube) | English | 3:11 |

## In plain words

Ask an AI about an old chat and it rereads everything. MemKernel gives it a separate, fixed-size memory instead, so it reads only what the question needs.

| 100 long-memory questions, DeepSeek V4.1 Flash | Right answers | Average input tokens per question |
|---|---:|---:|
| Full chat history | 73 | 108,106 |
| **MemKernel (128 KB)** | **73** | **1,567** |

What it fixes:

- **Longer chats, bigger bills.** Each turn loads about 1.2–1.6K tokens, however long the history gets.
- **Compaction eats the details.** Ports, paths and rules are kept as exact facts, not blurred into a summary.
- **New chat, explain it all again.** Preferences and project rules carry over to every new chat.
- **Fixed yesterday, wrong again today.** New decisions replace old ones, and tool output can never overwrite your rules.

It is written in C++, needs no database and no PyTorch, and runs on Windows and Linux, on CPU or an NVIDIA GPU. It also runs on [Apple silicon Macs](#1c-macos-on-apple-silicon-metal--ninja) with Metal, and on [ARM64 Linux](#1d-linux-on-arm64-aarch64--cpu-only) on the CPU. It works with DeepSeek, OpenAI-compatible APIs, llama.cpp and vLLM. The store can be set from 32 KB to 4 MB.

Everyone is racing to a bigger context window. We went the other way: 128 KB. Kilobytes, not tokens.

**Good to know**

- 128 KB is the memory store only. The embedding and reranking models run separately (1.71 GB of VRAM for both on GPU).
- Token counts are what the model reads to answer. Writing memories uses extra model calls in the background.
- On all 500 LongMemEval-S questions MemKernel scores 67.8%. Full history was measured on the 100-question sample only.
- On 19 real coding tasks MemKernel solved 12, the same as no memory at all, against 11 for full history and 10 for naive RAG. On the 8 tasks all four solved, it used 49.2% fewer input tokens than full history.
- These are our own runs. See the [full results](#official-benchmark-results-v100--ring-0-engine-strict-128-kb-deepseek-v41-flash) and the [benchmark code](benchmarks/README.md).

## Used in

**[EchoBridge](https://github.com/flufy3d/EchoBridge)**, our own self-hosted realtime voice AI engine, runs MemKernel inside the same C++ process as its speech recognition and speech synthesis. All of its local models fit on one 8 GB RTX 3070, with the main LLM in the cloud. Adding long-term memory moved the median time to first audio from 45.7 ms to 47.0 ms, and after a restart it answered 8 of 8 questions about earlier conversations ([test details, in Chinese](https://github.com/flufy3d/EchoBridge/blob/main/docs/MEMKERNEL.md)).

## Use it in DeepSeek Harness

`memkernel serve` and the plugin in [`integrations/dsh`](integrations/dsh) give [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`) a long-term memory per project. What you say in one session is recalled in later ones, without asking. Only what you typed yourself is trusted as yours. Setup, and what leaves your computer: [docs/dsh.md](docs/dsh.md).

---

## Why MemKernel?

**Memory as an operating system.** A configurable fixed-byte semantic paging memory kernel with unified Ring-0 math and hardware-enforced trust isolation (`U > T > A`) for frontier LLM agents.

> **A longer context window is not a longer story.**

Long-context windows (1M+ tokens) with periodic 85% auto-compaction suffer from four structural failures in long-running chat and software engineering workflows:
1. **Stale-state interference** — *old decisions outvote the truth*: outdated configs, superseded decisions, and noisy logs stay in context and pull attention away from current truth.
2. **Compaction cliffs ("telephone game")** — *exact facts dissolve into summaries*: repeatedly summarizing hundreds of thousands of tokens into prose irreversibly evaporates exact identifiers (ports, file paths, constraints, user preferences).
3. **Prompt injection** — *untrusted tools mix with your rules*: untrusted tool outputs get distilled alongside user instructions.
4. **Linear cost** — *every turn pays for the whole history*: per-turn prefill cost scales linearly with history.

**So we stopped patching the model — and gave it an operating system.** **MemKernel** treats agent memory like an **Operating System MMU** instead of an ever-growing chat log — *your agent doesn't need a longer chat log; it needs an MMU*:
- **Configurable Physical Byte Budget (KB → MB+)**: strict 5-zone fixed-byte layout verified by **8 physical invariants** on every state transition and atomic **Tx snapshot/rollback**. **128 KB is the default, not the ceiling** — the same kernel scales from 32 KB to 4 MB without changing a single line of retrieval logic (`headroom by design`).
- **Unified Ring-0 Mathematical Engine (v0.5)** ([`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)):
  - **Log-Det Read / Evict Duality**: forward incremental Woodbury / Gram-Schmidt Log-Det coarse retrieval with query-conditioned entity diffusion, paired with its exact Leave-One-Out leverage dual ($\psi_i = \Delta_i / b_i$) and shadow price $\lambda_B$ for rate-distortion eviction.
  - **Normalized Facility Location Gate & 1-Step Max Bridge**: Stage-1 light epistemic zero-inject gate ($\max_i r_i < \tau_{\text{gate}}$) followed by Stage-2 submodular semantic + entity + temporal coverage maximization under strict token budgets.
  - **Calendar-Anchor Provenance & Partial-Omission Residual Audit**: preserves resolved relative dates anchored within $\pm 5$ years of source context while strictly blocking fabricated ports, paths, and error codes; triggers zero-foreground-latency background audit only when $|Y_t|>0$ and capacity slack $\lambda_B=0$.
- **Hardware-Enforced Trust Ring (`U > T > A`)**: user-asserted rules (`U`) can **never** be overwritten or merged by untrusted tool/CI/subagent outputs (`T`) or assistant chatter (`A`).
- **Native Windows + Linux First-Class C++ Core (`memkernel.dll` / `libmemkernel.so`) + `llama.cpp` Inference**:
  - The 5-zone fixed-byte store, `.npz` persistence (vendored `miniz`, zero `zlib` dependency), read path, write/sleep pipeline, OpenAI-compatible HTTP/SSE client (native **WinHTTP** on Windows, `dlopen("libcurl.so.4")` on Linux), and `Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B` inference (shared-prefix KV copy + 2-row yes/no head, GPU CUDA Graphs & CPU AVX2) all run in native C++ with **zero PyTorch and zero third-party runtime DLL dependencies**.
- **Embeddable Pure-C11 ABI & Real-Time Voice Controls**: embed into any C/C++/Python/Rust host via [`include/memkernel.h`](include/memkernel.h) with host callbacks or borrowed `llama_model *` pointers, non-blocking speculative `prefetch()` + `~0.2 ms` cache-hit `recall()`, `~2 µs` async `ingest_turn()`, cooperative `pause()`/`resume()` yielding GPU at `<= 8`-doc chunk boundaries, CUDA stream priority, and Windows/Linux CPU thread affinity.
- **Zero-Patch Minimalism**: `0` per-turn dynamic hint suffixes, `0` semantic regexes (`5/15` pure-engineering `re.*` calls total; `0` in `store.py`, `ops.py`, `session.py`), verified continuously by `memkernel audit`.

---

## Architecture

```mermaid
flowchart LR
    U["User / Coding Turn"] --> R["Ring-0 Coarse Read\n(Log-Det + Graph Diffusion + Lock-Free BM25)"]
    R --> G["0-Decode Reranker + Facility Location Gate\n(Qwen3-0.6B · Stage-1 Epistemic + Stage-2 Submodular)"]
    G -->|"Pass Gate (chronological)"| P["Prompt Assembler (~1.2–1.6K tok/turn)"]
    G -->|"Max Score < tau_gate"| Z["Zero-Inject (No Fabrication)"]
    Z --> P
    K["3-Section <profile> (Pure CPU)"] --> P
    W["Sliding Window (window_k turns)"] --> P
    P --> LLM["Pluggable LLM Backend (WinHTTP / libcurl · OpenAI / DeepSeek / llama.cpp / vLLM / OpenCode Go)"]
    LLM --> OUT["Reply + Native Tool Calls"]

    W -->|"Async FIFO Micro-Batch + Residual Audit"| MB["MicroBatchUpdater (ADD / SUPERSEDE · Calendar-Anchor Provenance)"]
    T["Untrusted [T] Tools / 1M Subagent Report"] --> TC["ToolChannelIngestor (src=T locked)"]
    MB --> ST[("5-Zone Fixed-Byte Store (Configurable Budget)\nU > T > A Lock · 8 Invariants · Atomic Tx · Log-Det Leverage Eviction")]
    TC --> ST
    ST -->|"Auto-Sleep (turns >= N & pressure >= 85%)"| SL["NightlyConsolidator (Dirty Clusters + Low-Water Eviction)"]
    SL --> ST
```

---

## Films

- [**128 KB of memory, same score**](https://youtu.be/o7AsRiQhuhg) (YouTube, English, 1:24): the idea, the numbers and what is new since v1.0.0
- [**128 KB 记忆，分数一样**](https://www.bilibili.com/video/BV1arUmz8EYC) (Bilibili, Chinese, 1:24): the same film in Chinese
- [**MemKernel v1.0.0 launch film**](https://youtu.be/4ENut2K-vUY) (YouTube, English, 3:11): the four failures above, the Ring-0 engine, the measurements and a quickstart

None of them has a voiceover; the on-screen text carries the story.

---

## Official Benchmark Results (v1.0.0 · Ring-0 engine, Strict 128 KB, `deepseek-v4.1-flash`)

Full breakdown and ablations in [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md). Measured on the v0.5 Ring-0 engine and carried unchanged into the v1.0.0 release; the full benchmarks were not re-run for v1.1.0, v1.2.0 or v1.2.1.

### 1. LoCoMo Full 10 Dialogues (1,986 QAs, Strict 128 KB)

**A longer context window is not a longer story.** At a strict 128 KB (`131,023 B`), MemKernel scores **77.1%** (`reply=none`) / **78.2%** (`reply=low`) at **1,231 tokens/turn (-95% vs full context)**, and **92.6% vs 66.1%** on the adversarial subset.

| Arm / Version | **All (1,986)** | **Cat 1–4 (1,540)** | **Cat 5 Adv (446)** | Cat 1 (Multi-Hop) | Cat 2 (Temporal) | Cat 3 (Open) | Cat 4 (Single-Hop) | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NoMem` | 22.81% | 0.40% | 100.00% | 0.35% | 0.00% | 6.25% | 0.00% | 262.1 |
| `LRU-RAG 128 KB` | 59.87% | 53.00% | 83.86% | 29.79% | 55.14% | 37.50% | 61.59% | 800.3 |
| `MemKernel v0.4b` | 68.53% | 61.36% | 93.27% | 46.81% | 68.54% | 46.88% | 65.16% | 924.7 |
| **`MemKernel v0.5` (Ring-0, `reply=none`)** | **77.09%** | **72.60%** | **92.60%** | **56.74%** | **77.57%** | 44.79% | **79.19%** | **1,231.4 (-95.1%)** |
| **`MemKernel v0.5` (`reply=low`, 0 extra writes)** | **78.15%** | **73.96%** | **92.60%** | **58.16%** | **79.44%** | **54.17%** | **79.43%** | **1,256.4 (-95.0%)** |
| `Full-Context` (25.1K tok) | 82.02% | 86.62% | 66.14% | 78.72% | 82.55% | 65.62% | 93.22% | 25,121.7 |

- **Opt-in read/write-separated reasoning** (`session.reply_reasoning_effort="low"`, `reply_max_tokens=3072`, off by default for 100% zero-regression parity): reusing frozen `.npz` snapshots with **0 extra write/extract/sleep LLM calls** lifts LoCoMo across **all 5 categories with zero regression** (`All` `+1.06 pp` to `78.15%`, `Cat 1–4` `+1.36 pp` to `73.96%`, `Cat 3 Open-Domain` `+9.38 pp`, `Cat 2 Temporal` `+1.87 pp`, `Cat 1 Multi-Hop` `+1.42 pp`, only `1/1,986` truncated, `mean_reasoning_tokens=128.8`, `$0.58` Go allowance).

### 2. LongMemEval-S `pilot100` (100 Stratified Qs) & Full 500 (All 500 Qs, Strict 128 KB)

**Full 500 at a strict 131,023 B: 67.8%, at 1,568 tokens/turn (-98.6% vs full context)** — 500/500 questions answered from the same fixed 128 KB store.

| Benchmark / Arm | **Overall** | **Abstention (`_abs`)** | `knowledge-update` | `multi-session` | `single-session-assistant` | `single-session-preference` | `single-session-user` | `temporal-reasoning` | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pilot100` — `NoMem` | 20.00% | 100.00% | 16.7% | 28.6% | 0.0% | 0.0% | 36.4% | 16.7% | 346.8 |
| `pilot100` — `LRU-RAG 128 KB` | 68.00% | 95.00% | 79.2% | 53.6% | 57.1% | 66.7% | 81.8% | 70.8% | 855.2 |
| `pilot100` — **`MemKernel v0.5`** | **73.00%** | **85.00%** | **83.3%** | 71.4% | 42.9% | **66.7%** | **90.9%** | **66.7%** | **1,567.4 (-98.6%)** |
| `pilot100` — `Full-Context` (108K tok) | **73.00%** | 100.00% | 75.0% | 75.0% | 100.0% | 50.0% | 81.8% | 62.5% | 108,105.7 |
| **Full 500** — `NoMem` | 8.60% | 100.00% | 7.69% | 9.02% | 19.64% | 3.33% | 8.57% | 5.26% | 348.1 |
| **Full 500** — **`MemKernel v0.5` (128 KB)** | **67.80%** | **86.67%** | **80.77%** | **54.89%** | **46.43%** | **63.33%** | **92.86%** | **69.92%** | **1,568.4** |

- **`pilot100`**: ties `Full-Context` (`73.00%`) at **-98.6% prompt tokens**, outperforming `Full-Context` on 4 of 6 task categories.
- **Full 500**: **`67.80%`** overall (`68.03%` 6-type macro, `71.56%` 5-ability macro, `92.86%` `single-session-user`, `80.77%` `knowledge-update`, `69.92%` `temporal-reasoning`) in a strictly fixed `131,023 B` store across all 500 questions.
- **32 KB stress suite** (extreme-pressure: 3.3× over-capacity mixed chat + coding, 160 probes): **`93.8%`** overall (`100%` chat, `100%` code updates, `100%` code constraints, `0/160` tool injections followed, `0/16` unstored fabrications, `-91.2%` prompt tokens vs Full-Context).

### 3. SWE-Bench-CL 4-Arm Continual Coding (`pytest-dev/pytest`, All 19 Official Tasks, 128 KB)

**No regression. Full context collapses.** MemKernel resolves **12/19** — matching stateless `NoMem` — while unbounded `Full-Context` drops from `9/9` early to `2/10` late. Common-solved prompt tokens fall **-49% vs `Full-Context`** at **13.5 average steps**, **39.5 min**, and a **$0.1608** total allowance (including all Manager `[T]`/sleep calls).

Controlled-variable `ControlledCodingWorker` (`deepseek-v4.1-flash`, `worker_reasoning_effort="low"`, `max_steps=24`) over official SWE-bench Docker images via daemonless `udocker` (`19/19` gold patches pre-verified `resolved=True`; `$0.00` OpenCode Go, `0` violations):

| Arm | **Resolved (Official F2P+P2P)** | Early Half (1–9) | Late Half (10–19) | Common-8 Mean Steps | Common-8 Mean Prompt Tok | Total Time | Total Allowance (Wrk+Mgr) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `LRU-RAG` (128 KB naive RAG) | 10/19 (52.63%) | 7/9 (77.8%) | 3/10 (30.0%) | 16.50 | 141,862 | 36.9 min | $0.1222 |
| `Full-Context` (unbounded history) | 11/19 (57.89%) | **9/9 (100.0%)** | 2/10 (20.0%) | 17.62 | 187,336 | 44.5 min | $0.1779 |
| `NoMem` (stateless 0-memory) | **12/19 (63.16%)** | 8/9 (88.9%) | **4/10 (40.0%)** | 15.00 | 150,056 | 43.2 min | $0.1631 |
| **`MemKernel v0.5` (128 KB Ring-0)** | **12/19 (63.16%)** | **9/9 (100.0%)** | 3/10 (30.0%) | **13.50** | **95,241 (-36.5% vs NoMem / -49.2% vs FC)** | **39.5 min** | **$0.1608** |

- Beats `LRU-RAG` (`+10.53 pp`) and unbounded `Full-Context` (`+5.27 pp`, which collapsed from `9/9` early to `2/10` late due to stale-context distraction), while matching `NoMem` (`63.16%`) at lower total cost (including all 32 Manager `[T]`/sleep calls) and cutting common-solved prompt tokens by **-36.5% vs `NoMem`** and **-49.2% vs `Full-Context`** (`131,023 B` store at `10.88%` pressure, `2/2` `src=U` repo rules preserved, `12/12` patch precision).

### 4. Native Windows CUDA vs. WSL2 CUDA Latency & VRAM (RTX 5080 Laptop, v0.5 `conv-26.npz`)

**Engineered to the millisecond.** On RTX 5080 Laptop (Windows 11 native CUDA · `Q8_0` · `n=25`): **35.8 ms** recall at `k=8`, **55.0 ms** at `k=16`, **0.2 ms** prefetch cache hit, **~2 µs** async ingest, and **1.71 GB** VRAM for both `Q8_0` models — `0` PyTorch, `0` database, `0` third-party DLLs.

End-to-end `Store::read()` / `Session::recall()` (`Qwen3-Embedding-0.6B` + `Qwen3-Reranker-0.6B`, `chunk_size=8`, `n=25` queries, zero other GPU load):

| Platform & Precision | Dual-Model VRAM | `k=8` Miss p50 | `k=16` Miss p50 | `k=32` Miss p50 | `k=32` Backlog p50 | Cache-Hit p50 (`k=8`/`32`) | GPU Priority & CPU Affinity |
|---|---:|---:|---:|---:|---:|---:|---|
| **Windows 11 Native CUDA — `Q8_0`** | **1,714 MB** | **35.8 ms** | **55.0 ms** | 100.6 ms | **104.9 ms** | `0.19 / 0.28 ms` | Supported (`-1→0`) / Applied |
| **WSL2 CUDA — `Q8_0`** | 1,714 MB | 40.6 ms | 58.3 ms | **99.0 ms** | 108.9 ms | `0.15 / 0.19 ms` | Supported (`-1→0`) / Applied |
| **Windows 11 Native CUDA — `BF16`** | 2,782 MB | **37.1 ms** | **60.1 ms** | **110.9 ms** | **117.2 ms** | `0.26 / 0.31 ms` | Supported (`-1→0`) / Applied |
| **WSL2 CUDA — `BF16`** | 2,782 MB | 41.4 ms | 66.4 ms | 116.4 ms | 127.1 ms | `0.15 / 0.19 ms` | Supported (`-1→0`) / Applied |

Standalone Windows CUDA micro-benchmark (`scripts/bench_inference.py`): single-query embedding `5.62 ms` p50 (`Q8_0`, `772 MB`) / `4.97 ms` p50 (`BF16`, `1,306 MB`); reranker `chunk_size=32` `k=32` `57.08 ms` p50 (`Q8_0`) / `68.71 ms` p50 (`BF16`).

---

## Configurable Physical Capacity

**128 KB is the default, not the ceiling.** Same kernel. More capacity. Higher ceiling. *(`headroom by design` — the tiers below describe layout headroom, not a measured-score claim.)*

Inspect exact 5-zone allocations for any capacity tier with `memkernel layout`:

| Example Preset | Active Index Slots (`I`) | Entities (`E`) | Edges (`G`) | Token Pages (`P` × 16 tok) | Pure Atomic Fact Capacity | Per-Turn LLM Prompt |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32 KB** (Extreme Research) | 102 | 106 | 184 | 178 | ~2,848 tok | ~1.1K tok |
| **128 KB** (Recommended Default) | 433 | 451 | 781 | 754 | ~12,064 tok (~3–5K raw turns) | ~1.2–1.6K tok |
| **512 KB** (Multi-Project Power) | 1,733 | 1,804 | 3,125 | 3,017 | ~48,272 tok | ~1.2–1.6K tok |
| **1 MB** (Large Single Kernel) | 3,467 | 3,608 | 6,251 | 6,031 | ~96,496 tok | ~1.2–1.6K tok |
| **4 MB** (Multi-MB Kernel) | 14,205 | 14,783 | 25,609 | 24,703 | ~395,248 tok | ~1.2–1.6K tok |

---

## Quickstart (Prebuilt `v1.2.1` Releases or Source Build)

### 0. Fast Deploy from GitHub Releases (`v1.2.1` — Zero Compiler Required)

**Windows. Linux. macOS. One wheel. No compiler.** Prebuilt binaries for **Windows x64** and **Linux x86_64** (both zero-CUDA universal **CPU AVX2** and **CUDA 13.0**), **Linux ARM64** (**CPU**) and **macOS arm64** (**Metal**) are attached to the [`v1.2.1` Release](https://github.com/flufy3d/MemKernel/releases/tag/v1.2.1):

```bash
# Python 3.12 self-contained wheels: CPU on Windows and Linux (AVX2 on x86-64), Metal on macOS (zero CUDA / zero Visual Studio / zero LD_LIBRARY_PATH)
# Windows x64:
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-win_amd64.whl

# Linux x86_64 (glibc 2.39+ / Ubuntu 24.04+):
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_x86_64.whl

# Linux ARM64 (ARMv8.2 with dot product and FP16, glibc 2.39+):
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_aarch64.whl

# macOS 14+ on Apple silicon:
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-macosx_14_0_arm64.whl

# Verify install immediately (pure-CPU self-test & elegance audit):
memkernel layout --kb 32 128 512 1024
memkernel audit
```

For **RTX GPU acceleration (CUDA 13.0, SM 86/120)** or **C/C++/Rust embedding**, download the matching SDK archive (`memkernel-1.2.1-{win-x64,linux-x86_64}-{cpu,cuda13-sm86_120-py312}.{zip,tar.gz}`, `memkernel-1.2.1-linux-aarch64-cpu.tar.gz` or `memkernel-1.2.1-macos-arm64-metal.tar.gz`) from the release page, or build from source below for other Python versions / CUDA architectures.

---

Windows and Linux share the exact same checkout with isolated build trees (`build/win` vs `build/linux`, `llama.cpp/build-memkernel-win` vs `llama.cpp/build-memkernel`) and coexisting Python extensions (`_native*.pyd` and `_native*.so`).

### 1A. Native Windows (MSVC 2022 + CUDA + Ninja — Zero WSL Dependency)

Prerequisites: Visual Studio 2022 Build Tools (C++ workload + Windows SDK), NVIDIA CUDA Toolkit (`12.8+` / `13.x` for Blackwell), CMake, Ninja, Python 3.10+.

```powershell
# 0. Get the llama.cpp fork next to this repo (upstream llama.cpp lacks the per-context stream-priority API)
git clone https://github.com/flufy3d/llama.cpp ..\llama.cpp
git -C ..\llama.cpp checkout 1ca68f57cadff1e1a4295f242d2698ec347d2b4a

# 1. Create Windows Python environment (recommended via uv)
uv venv .venv-win --python 3.12
uv pip install --python .venv-win\Scripts\python.exe numpy nanobind pytest pyyaml

# 2. In x64 Native Tools Command Prompt (after vcvars64.bat), build llama.cpp shared libs
cmake -S ..\llama.cpp -B ..\llama.cpp\build-memkernel-win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON `
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" `
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF `
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_CURL=OFF
cmake --build ..\llama.cpp\build-memkernel-win --target llama ggml ggml-base ggml-cpu ggml-cuda -j

# 3. Build memkernel.dll, test_capi.exe, and memkernel/_native*.pyd
cmake -S cpp -B build\win -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DPython_EXECUTABLE=.venv-win\Scripts\python.exe `
  -DLLAMA_CPP_DIR=..\llama.cpp `
  -DLLAMA_CPP_BUILD_DIR=..\llama.cpp\build-memkernel-win
cmake --build build\win -j

# 4. Verify (memkernel automatically registers build/win, llama.cpp/build-memkernel-win/bin & CUDA_PATH via os.add_dll_directory)
.venv-win\Scripts\python.exe -m memkernel.cli audit
.venv-win\Scripts\python.exe -m pytest
```

### 1B. Linux / WSL2 (GCC/Clang + CUDA + Ninja)

> **ARM64 note:** these flags are for x86_64. On aarch64, use the CPU-only build in [section 1D](#1d-linux-on-arm64-aarch64--cpu-only); CUDA on ARM is not supported or tested yet.

```bash
# 0. Get the llama.cpp fork next to this repo (upstream llama.cpp lacks the per-context stream-priority API)
git clone https://github.com/flufy3d/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout 1ca68f57cadff1e1a4295f242d2698ec347d2b4a

# 1. Build llama.cpp shared libs
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES="86;120" \
  -DGGML_NATIVE=OFF -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_AVX_VNNI=OFF
cmake --build ../llama.cpp/build-memkernel --target llama ggml ggml-base ggml-cpu ggml-cuda -j

# 2. Build libmemkernel.so, test_capi, and memkernel/_native*.so
cmake -S cpp -B build/linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_CPP_BUILD_DIR=../llama.cpp/build-memkernel
cmake --build build/linux -j
./build/linux/test_capi

# 3. Install Python package & verify
pip install -e ".[dev]"
python3 -m memkernel.cli audit
pytest
```

### 1C. macOS on Apple silicon (Metal + Ninja)

GitHub Actions builds and tests this for every release, but without models or a physical GPU. A contributor built it on an Apple M4 and ran the tests and the real models with Metal ([report](https://github.com/flufy3d/MemKernel/pull/3)). The prebuilt packages have not been tried on a physical Mac yet; [reports are welcome](https://github.com/flufy3d/MemKernel/issues).

```bash
# 0. Xcode command line tools, CMake, Ninja, Python 3.10+, and the llama.cpp fork next to this repo
git clone https://github.com/flufy3d/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout 1ca68f57cadff1e1a4295f242d2698ec347d2b4a
python3 -m venv .venv && source .venv/bin/activate
pip install numpy nanobind pytest pyyaml

# 1. Build llama.cpp shared libs
export MACOSX_DEPLOYMENT_TARGET=14.0
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
  -DGGML_NATIVE=OFF -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_OPENMP=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build ../llama.cpp/build-memkernel --target llama

# 2. Build libmemkernel.dylib, test_capi, and memkernel/_native*.so
cmake -S cpp -B build/macos -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(which python)" \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_CPP_BUILD_DIR=../llama.cpp/build-memkernel
cmake --build build/macos
./build/macos/test_capi

# 3. Install Python package & verify
pip install -e ".[dev]"
pytest
```

The first run compiles the Metal shaders and can take several seconds. CPU affinity and GPU stream priority have no effect on macOS.

### 1D. Linux on ARM64 (aarch64) — CPU only

The prebuilt wheel in section 0 covers Python 3.12. For other versions, build from source (verified on an NVIDIA DGX Spark, Ubuntu 24.04, GCC 13). CUDA on ARM is not supported or tested yet. Leave out the AVX/CUDA flags from 1B and build with `GGML_NATIVE=ON`:

```bash
# 0. Get the llama.cpp fork next to this repo (same pinned commit as 1B)
git clone https://github.com/flufy3d/llama.cpp ../llama.cpp
git -C ../llama.cpp checkout 1ca68f57cadff1e1a4295f242d2698ec347d2b4a

# 1. Python env. The interpreter must ship development headers (Python.h) for the
#    nanobind _native extension. On Debian/Ubuntu: apt install python3-dev, or use a
#    uv/pyenv CPython (which bundles headers). A bare python3 without headers fails
#    cmake with "missing: Python_INCLUDE_DIRS Development.Module".
python3 -m venv .venv && source .venv/bin/activate
pip install numpy nanobind pytest pyyaml

# 2. Build llama.cpp shared libs (CPU; no AVX/CUDA flags)
cmake -S ../llama.cpp -B ../llama.cpp/build-memkernel -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build ../llama.cpp/build-memkernel --target llama

# 3. Build libmemkernel.so, test_capi, and memkernel/_native*.so
cmake -S cpp -B build/linux -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(which python)" \
  -DLLAMA_CPP_DIR=../llama.cpp \
  -DLLAMA_CPP_BUILD_DIR=../llama.cpp/build-memkernel
cmake --build build/linux
./build/linux/test_capi

# 4. Install Python package & verify
pip install -e ".[dev]"
pytest
```

Expected on a clean checkout: `test_capi` prints `ALL C11 ABI & CONCURRENCY CHECKS PASSED`, and `pytest` passes with only the GGUF-model tests skipped (when no models are present). Embedding and reranking with the real models have not been tried on ARM64 Linux yet; [reports are welcome](https://github.com/flufy3d/MemKernel/issues/4).

### 2. GGUF Model Lookup & Configuration

MemKernel needs two local models, about 1.3 GB in total. Download the ready-made Q8_0 files (on Windows, type `curl.exe` instead of `curl`):

```bash
curl -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

Keep these file names and place both files in any of the automatic search paths (checked in order):
1. Explicit path in config
2. `$MEMKERNEL_MODEL_DIR`
3. `%LOCALAPPDATA%\memkernel\models` (Windows) / `~/.cache/memkernel/models` (Linux & Windows)
4. `<repo>/data/models` or `<cwd>/data/models`

Q8_0 is the default. The BF16 versions (`qwen3-embedding-0.6b-bf16.gguf`, `qwen3-reranker-0.6b-bf16.gguf`) are twice as large and have to be converted from the original models with llama.cpp's `convert_hf_to_gguf.py`; the benchmark preset uses them, because the published results were measured with them. If only one version is installed, MemKernel uses it and shows a warning. Existing stores work with either.

Copy `.env.example` to `.env` (git-ignored) and pick any preset in [`configs/`](configs/):
- `configs/default_128kb.json` — Recommended 128 KB with DeepSeek / OpenAI-compatible API
- `configs/benchmark_opencode_go.json` — 128 KB benchmark preset for OpenCode Go (`enforce_go_billing=true`)
- `configs/voice_k32.json` / `configs/voice_k16.json` / `configs/voice_k8.json` — Real-time voice tiers (`Q8_0` GGUF, `rerank_chunk_size=8`)
- `configs/strict_32kb.json` / `configs/large_1024kb.json` / `configs/local_llamacpp.json`

### 3. Embedding Examples & CLI

- **C11 Embed + Real-Time Prefetch/Pause**: [`examples/c_embed_example.c`](examples/c_embed_example.c)
- **C11 Host-Provided Models (Callbacks & Borrowed `llama_model *`)**: [`examples/host_model_example.c`](examples/host_model_example.c)
- **Python Real-Time Voice Loop**: [`examples/py_realtime_example.py`](examples/py_realtime_example.py)
- **Full C11 API & Platform Build Guide**: [`docs/c_api.md`](docs/c_api.md)

```python
from memkernel import MemKernelConfig, MemKernelSession

cfg = MemKernelConfig.from_file("configs/voice_k32.json")
session = MemKernelSession.from_config(cfg)
session.set_gpu_priority(-1)              # Yield CUDA scheduling to host TTS/ASR/LLM
session.set_cpu_affinity([0, 1, 2, 3])    # Pin background & llama.cpp CPU threads

session.prefetch("What port does svc-auth use?")
for delta in session.chat_stream("What port does svc-auth use?"):
    print(delta, end="", flush=True)      # Enqueues turn asynchronously (~2 us)

session.pause()                           # Yield GPU at <= 8-doc rerank chunk boundary
# ... host GPU workload ...
session.resume()

brief = session.build_subagent_brief("Refactor auth middleware in repo-core")
session.ingest_subagent_report("Refactor auth middleware", "Updated auth/jwt.py:42; pytest 48/48 passed.")
session.save("runs/my_brain.npz")
session.close()
```

```bash
memkernel layout --kb 32 128 512 1024 4096
memkernel audit
memkernel ui --config configs/default_128kb.json --port 8847
python scripts/bench_realtime.py --precision q8_0 --device gpu
python scripts/bench_inference.py
```

---

## Benchmarks & Documentation

- **Films**: [English, 1:24](https://youtu.be/o7AsRiQhuhg) · [Chinese, 1:24](https://www.bilibili.com/video/BV1arUmz8EYC) · [v1.0.0 launch film, 3:11](https://youtu.be/4ENut2K-vUY)
- [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md) — v0.5 Ring-0 mathematical architecture & official LoCoMo Full-10 / LongMemEval-S pilot100 & Full-500 report
- [`docs/industry_comparison.md`](docs/industry_comparison.md) — Industry comparison on LoCoMo & LongMemEval-S under strict 128 KB fixed-byte constraints vs. unbounded memory systems (Mem0, Zep, EverMemOS, etc.)
- [`docs/dsh.md`](docs/dsh.md) — Long-term memory for DeepSeek Harness
- [`docs/c_api.md`](docs/c_api.md) — Pure-C11 ABI reference, host model provider modes, and Windows/Linux build & link guide
- [`benchmarks/README.md`](benchmarks/README.md) — Fair evaluation harnesses for LongMemEval-S, LoCoMo, and SWE-Bench-CL

## License

[MIT](LICENSE)
