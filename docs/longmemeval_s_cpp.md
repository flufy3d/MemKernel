# LongMemEval-S 100 Regression (C++ Engine + `llama.cpp` GPU)

## 1. Test Conditions

- **Machine**: Windows 11 + WSL2, NVIDIA RTX 5080 Laptop GPU (16 GB VRAM), single-GPU serial execution.
- **Dataset**: LongMemEval-S (`data/longmemeval_s_cleaned.json`), 5-ability uniform stratified sample (`--stratified-n 100 --seed 42`): 20 each of single-session, multi-session, temporal-reasoning, knowledge-update, and abstention.
- **Engine**: Native C++ `libmemkernel.so` + thin Python bindings (`memkernel.{store,ops,llm,session}`), `llama.cpp` GPU BF16 retrieval (`qwen3-embedding-0.6b-bf16.gguf` / `qwen3-reranker-0.6b-bf16.gguf`).
- **Config**: [`configs/benchmark_opencode_go.json`](../configs/benchmark_opencode_go.json) (`128 KB`, `m_dense=32`, `k_cand=24`, `k_one_hop_reserve=6`, `tau_rel=0.05`, `read_token_budget=640`, `max_recalled_items=14`), backbone `deepseek-v4.1-flash`, official LongMemEval LLM-as-a-Judge, OpenCode Go `QuotaGuard` (`rolling < 80%`).
- **Raw outputs** (git-ignored): `runs/longmemeval_pilot100_memkernel_128kb_cpp.json`, `.jsonl`, `.log`.
- **Elapsed**: ~74 min (`16:35:52` -> `17:49:52`).

## 2. Overall Metrics

| Metric | C++ Engine (`v0.4b+`) | PyTorch `v0.4b` pilot (`v03`) |
|---|---:|---:|
| Questions | 100 | 100 |
| Overall accuracy | **70.00%** | 72.00% |
| Non-abstention accuracy | 66.25% | 70.00% |
| Abstention accuracy | **85.00%** | 80.00% |
| Macro accuracy by ability | 70.00% | 72.00% |
| Mean prompt tokens | 802.3 | 775.9 |
| Mean completion tokens | 78.7 | — |
| Mean recalled items | 2.21 | — |
| Probe latency (mean / p95) | 2.50 s / 5.14 s | 2.40 s / 5.99 s |
| Ingest time (mean / p50 / p95) | 228.5 s / 226.8 s / 306.4 s | 273.5 s / 285.8 s / 396.2 s |
| Storage pressure (mean) | 0.608 | 0.738 |
| Evictions | 0 | 0 |

## 3. Per-Ability & Per-Type Accuracy

| Ability | Accuracy |
|---|---:|
| Abstention | 85.00% |
| Knowledge-update | 85.00% |
| Multi-session | 75.00% |
| Single-session | 60.00% |
| Temporal-reasoning | 45.00% |

| Question type | Accuracy | Count |
|---|---:|---:|
| Knowledge-update | 83.33% | 24 |
| Multi-session | 78.57% | 28 |
| Single-session-preference | 83.33% | 6 |
| Single-session-user | 81.82% | 11 |
| Single-session-assistant | 14.29% | 7 |
| Temporal-reasoning | 54.17% | 24 |

## 4. Cost, Cache & Resource Usage

| Metric | Value |
|---|---:|
| LLM live calls / cache hits | 5,924 / 153 |
| Prompt tokens (live) | 24,150,076 |
| Completion tokens (live) | 1,308,772 |
| Cached tokens (live) | 5,495,796 |
| Live cost (USD) | **$0.000000** |
| Billing violations | 0 |
| Embed `llama.cpp` forward calls | 79,625 (cache hits 9,301, 867.0 s) |
| Rerank `llama.cpp` calls / pairs | 100 / 2,400 |
| Dual-model VRAM | 4,125.4 MB |
| Quota after run (rolling / weekly / monthly) | 10% / 36% / 49% |

## 5. Notes

- The C++ engine cuts mean ingest time by ~16% (`273.5 s -> 228.5 s`) and storage pressure (`0.738 -> 0.608`) versus the PyTorch `v0.4b` pilot, at `$0.00` billed cost.
- Regression versus the prior 100-question pilot is concentrated in `single-session-assistant` (28.6% vs. 57.1% previously) and `temporal-reasoning` (45.0% vs. 60.0%); abstention improved to 85.0%.
- Per-question `ingest_delta` fields in the JSONL remain zero because the native C++ LLM path bypasses the Python `CountingLLMProxy`; global `llm_stats` and the billing audit log are unaffected and remain authoritative.
