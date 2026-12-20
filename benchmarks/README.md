# MemKernel Benchmark Suite & Fairness Protocol

This directory provides clean, standardized evaluation harnesses for proving MemKernel's value-add across **same-backbone comparisons**.

## Strict Fairness Protocol (Anti-Leak & Apples-to-Apples)

1. **Pure Long-Term Memory Benchmarks (`LongMemEval-S`, `LoCoMo`) — Standalone Kernel ONLY**
   - **Never** attach a full-context subagent on conversational memory benchmarks.
   - Standalone `MemKernel` (fixed byte budget, ~1.1K input tokens/turn) competes directly against same-backbone `nomem`, `lru_rag`, `full_context`, and external memory systems (`Mem0`, `Letta`, `Zep`).
   - Session boundaries advance calendar days via `advance_day(consolidate=False)` so mid-stream consolidation is governed by `auto_sleep` plus a single `end_session()` sweep—cutting verification API cost by 60–75% without sacrificing deduplication.

2. **Continual Repository Coding (`SWE-Bench-CL`) — Controlled-Variable Worker Protocol**
   - All 4 arms (`nomem` Stateless Worker, `lru_rag` + Worker, `full_context` + Worker, `memkernel` + Worker) run the **exact same ephemeral coding worker** (identical model, tools, step limit, context limit, and official SWE-bench test grading via Docker or daemonless `udocker`).
   - Only the cross-issue memory kernel varies, via MemKernel's two Ring-0 ↔ Ring-3 syscalls:
     - `build_subagent_brief(task)` (read-only constraint & recalled-pitfall checkout)
     - `ingest_subagent_report(task, report)` (isolated `src=T` writeback protected by `U > T > A`)
   - Every gain in `% Resolved`, `Forward Transfer`, and tool/token savings is strictly attributable to the memory kernel.

## Quick Usage

```bash
# 1. LongMemEval-S (standalone MemKernel vs baselines; optional read/write-separated reply reasoning)
python benchmarks/longmemeval.py \
  --data data/longmemeval_s.json \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --limit 50 \
  --out runs/longmemeval_128kb.json

# 2. LoCoMo (standalone MemKernel; reuse .npz snapshots for 0-write A/B with --reply-reasoning-effort)
python benchmarks/locomo.py \
  --data data/locomo10.json \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --snapshot-dir runs/locomo_v05_full10_snaps \
  --reply-reasoning-effort low \
  --reply-max-tokens 3072 \
  --out runs/locomo_128kb_reply_low.json

# 3. SWE-Bench-CL (4-arm controlled worker: nomem | lru_rag | full_context | memkernel; docker or udocker)
python benchmarks/swebench_cl.py \
  --curriculum data/SWE-Bench-CL-Curriculum.json \
  --repos pytest-dev/pytest \
  --config configs/benchmark_opencode_go.json \
  --arm memkernel \
  --worker udocker \
  --max-steps 24 \
  --worker-reasoning-effort low \
  --worker-max-tokens 2048 \
  --out runs/swebench_cl_pytest19_memkernel.json
```
