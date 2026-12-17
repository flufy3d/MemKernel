# MemKernel Benchmark Suite

This directory provides clean, standardized evaluation harnesses for proving MemKernel's value-add across **same-backbone 4-arm comparisons** (`memkernel` vs `nomem` vs `lru_rag` vs `full_context`):

## Included Adapters

1. **[LongMemEval-S](longmemeval.py)** (`ICLR 2025`, `xiaowu0162/longmemeval-cleaned`)
   - Tests 5 core long-term memory capabilities across ~115K-token multi-session histories: information extraction, multi-session reasoning, temporal reasoning, **knowledge updates**, and **abstention**.
   - Preserves session dates automatically and evaluates per-category accuracy + prompt token compression.

2. **[LoCoMo](locomo.py)** (`Snap Research`)
   - Multi-session long conversational memory benchmark (up to ~35 sessions / 300+ turns per dialogue) for direct apples-to-apples comparison against Mem0, Letta, Zep, and A-Mem.

3. **[SWE-Bench-CL](swebench_cl.py)** (Continual Learning on sequential repository issues)
   - Evaluates the **Manager (MemKernel) + Ephemeral 1M-Context Worker** architecture on chronologically ordered GitHub issues per repository.
   - Measures sequential `% Resolved`, **Forward Transfer**, **Forgetting**, and prompt token efficiency.

## Quick Usage

```bash
# 1. LongMemEval-S (download longmemeval_s.json first)
python benchmarks/longmemeval.py \
  --data data/longmemeval_s.json \
  --config configs/default_128kb.json \
  --arm memkernel \
  --limit 50 \
  --out runs/longmemeval_128kb.json

# 2. LoCoMo (download locomo10.json first)
python benchmarks/locomo.py \
  --data data/locomo10.json \
  --config configs/default_128kb.json \
  --arm memkernel \
  --out runs/locomo_128kb.json

# 3. SWE-Bench-CL (Manager + Ephemeral 1M Worker sequential issue stream)
python benchmarks/swebench_cl.py \
  --data data/swebench_cl_repo.jsonl \
  --config configs/default_128kb.json \
  --out runs/swebench_cl_128kb.json
```
