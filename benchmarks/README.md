# MemKernel Benchmark Suite & Fairness Protocol

This directory provides clean, standardized evaluation harnesses for proving MemKernel's value-add across **same-backbone comparisons**.

## Strict Fairness Protocol (Anti-Leak & Apples-to-Apples)

1. **Pure Long-Term Memory Benchmarks (`LongMemEval-S`, `LoCoMo`) — Standalone Kernel ONLY**
   - **Never** attach a full-context subagent on conversational memory benchmarks.
   - Standalone `MemKernel` (fixed byte budget, ~1.1K input tokens/turn) competes directly against same-backbone `nomem`, `lru_rag`, `full_context`, and external memory systems (`Mem0`, `Letta`, `Zep`).
   - Session boundaries advance calendar days via `advance_day(consolidate=False)` so mid-stream consolidation is governed by `auto_sleep` plus a single `end_session()` sweep—cutting verification API cost by 60–75% without sacrificing deduplication.

2. **Continual Repository Coding (`SWE-Bench-CL`) — Controlled-Variable Worker Protocol**
   - All arms (`nomem` Stateless Worker, `lru_rag` + Worker, `memkernel` + Worker) run the **exact same ephemeral coding worker** (identical model, tools, step limit, context limit).
   - Only the cross-issue memory kernel varies, via MemKernel's two Ring-0 ↔ Ring-3 syscalls:
     - `build_subagent_brief(task)` (read-only constraint & recalled-pitfall checkout)
     - `ingest_subagent_report(task, report)` (isolated `src=T` writeback protected by `U > T > A`)
   - Every gain in `% Resolved`, `Forward Transfer`, and tool/token savings is strictly attributable to the memory kernel.

## Quick Usage

```bash
# 1. LongMemEval-S (standalone MemKernel vs baselines)
python benchmarks/longmemeval.py \
  --data data/longmemeval_s.json \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --limit 50 \
  --out runs/longmemeval_128kb.json

# 2. LoCoMo (standalone MemKernel vs baselines)
python benchmarks/locomo.py \
  --data data/locomo10.json \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --out runs/locomo_128kb.json

# 3. SWE-Bench-CL (controlled-variable worker across arms: nomem | lru_rag | memkernel)
python benchmarks/swebench_cl.py \
  --data data/swebench_cl_repo.jsonl \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --out runs/swebench_cl_memkernel.json

python benchmarks/swebench_cl.py \
  --data data/swebench_cl_repo.jsonl \
  --config configs/benchmark_opencode_go.json \
  --arm nomem \
  --out runs/swebench_cl_stateless.json
```
