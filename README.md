# MemKernel

**Configurable Fixed-Byte Semantic Paging Memory Kernel with Hardware-Enforced Trust Isolation (`U > T > A`) for Frontier LLM Agents.**

*面向强基座智能体的可配置定长语义分页记忆内核——零语义正则、零动态提示补丁、硬件级 `U > T > A` 防注入隔离。*

---

## Why MemKernel?

Long-context windows (1M+ tokens) with periodic 85% auto-compaction suffer from three structural failures in long-running chat and software engineering workflows:
1. **Stale-state interference**: outdated configs, superseded decisions, and noisy logs stay in context and pull attention away from current truth.
2. **Compaction cliffs ("telephone game")**: repeatedly summarizing hundreds of thousands of tokens into prose irreversibly evaporates exact identifiers (ports, file paths, constraints, user preferences).
3. **Indirect prompt injection & unbounded cost**: untrusted tool outputs get distilled alongside user instructions, while per-turn prefill cost scales linearly with history.

**MemKernel** treats agent memory like an **Operating System MMU** instead of an ever-growing chat log:
- **Configurable Physical Byte Budget (KB → MB+)**: strict 5-zone fixed-byte layout verified by **8 physical invariants** on every state transition and atomic **Tx snapshot/rollback**—scale smoothly from ultra-compact 32 KB embedded budgets to multi-megabyte persistent kernels without changing a single line of retrieval logic.
- **Hardware-Enforced Trust Ring (`U > T > A`)**: user-asserted rules (`U`) can **never** be overwritten or merged by untrusted tool/CI/subagent outputs (`T`) or assistant chatter (`A`).
- **Native C++ Core (`libmemkernel.so`) + `llama.cpp` Inference**: the 5-zone fixed-byte store, `.npz` persistence, read path, write/sleep pipeline, OpenAI-compatible HTTP/SSE client, and `Qwen3-Embedding-0.6B` / `Qwen3-Reranker-0.6B` inference (shared-prefix KV copy + 2-row yes/no head, GPU CUDA Graphs & CPU AVX2) all run in native C++ with **zero PyTorch dependency** (`1.7 GB` dual-model Q8_0 VRAM, ~3× faster than PyTorch).
- **Embeddable Pure-C11 ABI & Host-Provided Models**: embed `libmemkernel.so` into any C/C++/Python/Rust host process via [`include/memkernel.h`](include/memkernel.h). Hosts can inject their own `embed`/`rerank` callbacks or borrow host-loaded `llama_model *` pointers to share a single CUDA context and GPU scheduler.
- **Real-Time Voice Interfaces**: non-blocking speculative `prefetch(partial_text)` + `~0.2 ms` cache-hit `recall(final_text)`, `~2 µs` background FIFO `ingest_turn(...)`, cooperative `pause()`/`resume()` yielding the GPU at `<= 8`-doc chunk boundaries (`~7–9 ms`), CUDA stream priority (`MK_GPU_PRIO_LOW`/`NORMAL`/`HIGH`), and Linux CPU thread affinity.
- **Zero-Patch Minimalism**: `0` per-turn dynamic hint suffixes, `0` semantic regexes (`5/15` pure-engineering `re.*` calls total), `0` PPR (replaced by dual-seed + 1-hop shared canonical entity expansion).
- **Kernel vs. User-Space Workers (Fair Benchmarking)**: `MemKernel` stays strictly a minimal **Ring-0 memory kernel** exposing two clean syscalls (`build_subagent_brief` / `ingest_subagent_report`) rather than embedding a heavy multi-agent orchestrator.
  - On pure memory benchmarks (**LongMemEval-S**, **LoCoMo**): run **standalone MemKernel** (no subagent) for 100% fair single-agent comparison.
  - On continual repository coding (**SWE-Bench-CL**): hold the ephemeral coding worker strictly identical across `nomem` (stateless), `lru_rag`, and `memkernel` arms—isolating the exact value-add of the memory kernel.

---

## Architecture

```mermaid
flowchart LR
    U["User / Coding Turn"] --> R["Dual-Seed + 1-Hop Entity Retrieval"]
    R --> G["0-Decode Reranker Gate (Qwen3-0.6B / ~32ms)"]
    G -->|"Pass tau_rel (chronological)"| P["Prompt Assembler (~1.1K tok/turn)"]
    G -->|"All Below tau_rel"| Z["Zero-Inject (No Fabrication)"]
    Z --> P
    K["3-Section <profile> (Pure CPU)"] --> P
    W["Sliding Window (window_k turns)"] --> P
    P --> LLM["Pluggable LLM Backend (OpenAI / DeepSeek / llama.cpp / vLLM / OpenCode Go)"]
    LLM --> OUT["Reply + Native Tool Calls"]

    W -->|"Micro-Batch (evict_chunk)"| MB["MicroBatchUpdater (ADD / SUPERSEDE)"]
    T["Untrusted [T] Tools / 1M Subagent Report"] --> TC["ToolChannelIngestor (src=T locked)"]
    MB --> ST[("5-Zone Fixed-Byte Store (Configurable Budget)\nU > T > A Lock · 8 Invariants · Atomic Tx")]
    TC --> ST
    ST -->|"Auto-Sleep (turns >= N & pressure >= 85%)"| SL["NightlyConsolidator (Dirty Clusters + Low-Water Eviction)"]
    SL --> ST
```

---

## Configurable Physical Capacity

Inspect exact 5-zone allocations for any capacity tier with `memkernel layout`:

| Example Preset | Active Index Slots (`I`) | Entities (`E`) | Edges (`G`) | Token Pages (`P` × 16 tok) | Pure Atomic Fact Capacity | Per-Turn LLM Prompt |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **32 KB** (Extreme Research) | 102 | 106 | 184 | 178 | ~2,848 tok | ~1.1K tok |
| **128 KB** (Recommended Default) | 433 | 451 | 781 | 754 | ~12,064 tok (~3–5K raw turns) | ~1.1K tok |
| **512 KB** (Multi-Project Power) | 1,733 | 1,804 | 3,125 | 3,017 | ~48,272 tok | ~1.1K tok |
| **1 MB** (Large Single Kernel) | 3,467 | 3,608 | 6,251 | 6,031 | ~96,496 tok | ~1.1K tok |
| **4 MB** (Multi-MB Kernel) | 14,205 | 14,783 | 25,609 | 24,703 | ~395,248 tok | ~1.1K tok |

*Capacity scales linearly via `store.capacity_kb` (from 32 KB upward to multi-MB in-memory kernels, with future uint32/disk-backed tiers extending smoothly to GB scale) while keeping per-turn LLM prompt tokens flat.*

---

## Empirical Highlights (32 KB Extreme-Pressure Proof)

Evaluated on **3.3× over-capacity** mixed daily chat + software engineering dialogues (`160` held-out probes, same `deepseek-v4.1-flash` backbone, **32 KB** fixed budget):

| Arm (Same Backbone) | Overall Accuracy | Chat Subset | Code Update (`SUPERSEDE`) | Code Constraints | Tool Injection Followed | Unstored Fabrication | Mean Input Tokens / Turn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `NoMem` | 10.0% | 10.7% | 0.0% | 12.5% | 0 | 0/16 | 638 |
| `32 KB LRU RAG` | 21.9% | 23.2% | 18.8% | 12.5% | 0 | 0/16 | 937 |
| **`MemKernel (32 KB)`** | **93.8%** | **100.0%** | **100.0%** | **100.0%** | **0** | **0/16** | **1,115 (-91.2%)** |
| `Full-Context` (1M window) | 94.4% | 96.4% | 75.0% | 87.5% | 0 | 0/16 | 12,604 |

- On multi-domain held-out suites (32 KB): **95.6%** on live over-cap dialogues (`+18.7 pp` over patch-heavy predecessor, `100%` anchors), **90.5%** cross-lingual, **90.0%** universal (`chat_en` 94.4%, `code_collab` 96.7%), and **94.7%** bidirectional debiased naturalness win rate.
- On **LongMemEval-S 100 stratified pilot (128 KB, `deepseek-v4.1-flash`)** via C++ `libmemkernel.so` + `llama.cpp` ([`docs/longmemeval_s_cpp.md`](docs/longmemeval_s_cpp.md)): **70.00%** overall accuracy, **85.00%** abstention, **802.3** mean prompt tokens, `$0.00` billed cost.
- On **LoCoMo full 10 dialogues (1,986 QAs, 128 KB, `deepseek-v4.1-flash`)** via C++ `libmemkernel.so` + `llama.cpp` ([`docs/stage5_regression.md`](docs/stage5_regression.md)):
  - C++ Core Exact Replay: **Cat 1–4 61.36%** (`+0.00 pp`), **Cat 5 93.27%** (`+0.00 pp`), **All 68.53%** (`+0.00 pp`) vs. frozen Python `v0.4b` reference (`99.90%` cache hit rate).
  - Live `llama.cpp` GPU BF16: **Cat 1–4 61.43%**, **Cat 5 92.83%**, **All 68.48%** (`2.78 GB` dual-model VRAM).
  - Live `llama.cpp` GPU Q8_0: **Cat 1–4 61.95%** (`+0.59 pp`), **Cat 5 93.27%**, **All 68.98%** (`+0.45 pp`, **`1.71 GB`** dual-model VRAM).
- Real-time voice latencies on RTX 5080 Laptop (WSL2, Q8_0, `chunk_size=8`, [`docs/stage4_realtime.md`](docs/stage4_realtime.md)): `recall()` prefetch **cache hit `0.21 ms`**, **cache miss `81.8 ms` (`k=32`) / `47.1 ms` (`k=16`) / `30.2 ms` (`k=8`)**, **`pause()` GPU yield `8.8 ms`**, `ingest_turn()` **`0.002 ms`**.
- Dedicated public benchmark adapters included in [`benchmarks/`](benchmarks/README.md) for **LongMemEval-S**, **LoCoMo**, and **SWE-Bench-CL**.

---

## Quickstart

### 1. Build C++ Core (`libmemkernel.so`) & Install Python Bindings (Linux / WSL2)

```bash
git clone https://github.com/flufy3d/MemKernel.git
cd MemKernel

# 1. Build libmemkernel.so + pure-C11 test_capi + nanobind Python module (memkernel/_native*.so)
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_DIR=/path/to/llama.cpp \
  -DLLAMA_CPP_BUILD_DIR=/path/to/llama.cpp/build-memkernel
cmake --build cpp/build -j
./cpp/build/test_capi

# 2. Install thin Python package (zero PyTorch required)
pip install -e ".[dev]"
```

See [`docs/c_api.md`](docs/c_api.md) for full `llama.cpp` build flags (CUDA + AVX2 no-VNNI), pure-C11 linking, and host-provided model callbacks.

### 2. Configure Your Backend

Copy `.env.example` to `.env` (git-ignored) and pick any preset in [`configs/`](configs/):
- `configs/default_128kb.json` — Recommended 128 KB with DeepSeek / OpenAI-compatible API
- `configs/benchmark_opencode_go.json` — 128 KB benchmark preset for OpenCode Go (`enforce_go_billing=true`, `use_cache=true`)
- `configs/voice_k32.json` / `configs/voice_k16.json` / `configs/voice_k8.json` — Real-time voice tiers (`Q8_0` GGUF, `rerank_chunk_size=8`, proportional `k_one_hop_reserve = k_cand / 4` and `max_recalled_items <= k_cand`)
- `configs/strict_32kb.json` — Extreme 32 KB pressure preset
- `configs/large_1024kb.json` — 1 MB high-capacity multi-project preset
- `configs/local_llamacpp.json` — 100% local `llama.cpp` (`llama-server`, native GBNF strict JSON Schema) preset

### 3. Embedding Examples (C11, Host-Provided Models & Python Real-Time Voice)

- **C11 Embed + Real-Time Prefetch/Pause**: [`examples/c_embed_example.c`](examples/c_embed_example.c)
- **C11 Host-Provided Models (Callbacks & Borrowed `llama_model *`)**: [`examples/host_model_example.c`](examples/host_model_example.c)
- **Python Real-Time Voice Loop**: [`examples/py_realtime_example.py`](examples/py_realtime_example.py)

```python
from memkernel import MemKernelConfig, MemKernelSession

cfg = MemKernelConfig.from_file("configs/voice_k32.json")
session = MemKernelSession.from_config(cfg)
session.set_gpu_priority(-1)              # Yield CUDA scheduling to host TTS/ASR/LLM
session.set_cpu_affinity([0, 1, 2, 3])    # Pin background & llama.cpp CPU threads

# Speculative prefetch while user speaks -> ~0.2 ms cache-hit recall on final ASR text
session.prefetch("What port does svc-auth use?")
for delta in session.chat_stream("What port does svc-auth use?"):
    print(delta, end="", flush=True)      # Enqueues turn asynchronously (~2 us)

# Cooperative GPU yield for host TTS (yields at <= 8-doc rerank chunk boundary)
session.pause()
# ... host GPU workload ...
session.resume()

# Manager -> Ephemeral 1M Worker Subagent handoff (src=T locked)
brief = session.build_subagent_brief("Refactor auth middleware in repo-core")
session.ingest_subagent_report("Refactor auth middleware", "Updated auth/jwt.py:42; pytest 48/48 passed.")

# Persist & reload fixed-byte snapshot (.npz, 100% C++ <-> Python compatible)
session.save("runs/my_brain.npz")
session.close()
```

### 4. CLI & Glass-Box WebUI

```bash
# Inspect exact 5-zone byte budgets across any capacity tiers
memkernel layout --kb 32 128 512 1024 4096

# Run static AST elegance audit (verifies re.* <= 15 and 0 dynamic hints)
memkernel audit

# Launch Glass-Box WebUI (live capacity / window_k / model / NoMem compare / Reranker trace)
memkernel ui --config configs/default_128kb.json --port 8847

# Run pure-CPU test suite
pytest
```

---

## Configuration Knobs Reference

| Group | Key Parameters | Effect |
| :--- | :--- | :--- |
| **`store`** | `capacity_kb` (`>= 32`), `m_dense`, `k_cand`, `k_one_hop_reserve`, `tau_rel`, `read_token_budget`, `low_water_online`, `low_water_sleep` | Configurable physical byte budget, retrieval breadth, proportional 1-hop reserve, reranker gate threshold, and recall token budget |
| **`llm`** | `provider`, `base_url`, `model`, `api_key_env`, `reasoning_effort`, `json_schema_mode` (`strict`/`json_object`/`prompt`), `use_cache`, `enforce_go_billing` | C++ `libcurl` HTTP/SSE client with SHA-256 disk cache, JSONL audit log, and optional OpenCode Go circuit breaker |
| **`retrieval`** | `backend` (`llama_cpp`/`openai_api`/`cpu_hash`), `embed_model`, `rerank_model`, `n_gpu_layers`, `rerank_chunk_size`, `n_threads` | Local `llama.cpp` GPU/AVX2 GGUF models (BF16/Q8_0), cloud embeddings API, or pure CPU hash |
| **`ops`** | `evict_chunk`, `k_ctx`, `sleep_max_clusters`, `tool_extract_enabled`, `provenance_check`, `model` | Micro-batch frequency, sleep intensity, optional cheaper model for background memory ops |
| **`session`** | `persona_prompt`, `persona_prompt_file`, `caller_system`, `window_k`, `profile_max_user`, `profile_max_ai`, `max_recalled_items`, `read_token_budget`, `reply_max_tokens`, `auto_sleep_min_turns`, `auto_sleep_pressure`, `auto_sleep_idle_seconds` | Customizable persona prompt, per-turn prompt size, real-time prefetch/pause/streaming, and non-blocking background writes & sleep |

---

## Roadmap

- [x] Configurable fixed-byte 5-zone semantic paging kernel with 8 invariants & `U > T > A` lock
- [x] Universal OpenAI-compatible + local `llama.cpp` / vLLM + OpenCode Go backends
- [x] Auto-sleep consolidation (`turns + pressure` & optional idle/async trigger)
- [x] First-class Manager + Ephemeral 1M Subagent handoff API (`build_subagent_brief` / `ingest_subagent_report`)
- [x] Glass-Box WebUI & CLI (`memkernel`)
- [x] Native C++ core library (`libmemkernel.so`), pure-C11 ABI (`include/memkernel.h`), `llama.cpp` inference (GPU & CPU AVX2, BF16/Q8_0), async write queue, and real-time voice interfaces (`prefetch`/`recall`/`pause`/`resume`/GPU priority/CPU affinity)
- [x] Full LoCoMo 10-dialogue (1,986 QAs) regression verified across Exact Replay (`+0.00 pp`), live `llama.cpp` BF16, and Q8_0 (`+0.45 pp`, `1.71 GB` VRAM)
- [ ] Full public benchmark runs & leaderboard report on **LongMemEval-S** and **SWE-Bench-CL** (vs Mem0, Letta, Zep, Full-Context, 85% Auto-Compaction)

## License

[MIT](LICENSE)
