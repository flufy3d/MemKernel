# MemKernel v0.5: Unified Ring-0 Mathematical Engine (Final Dual-Benchmark Report)

Branch: `feat/v05-ring0-math` (isolated git worktree `D:/Projects/MemKernel-v05`, frozen code commit `0423429`).

---

## 1. Unified Ring-0 Architecture (Zero Patches, 5-Zone Fixed-Byte Compatible)

1. **Coarse Top-K Read Path (`cpp/src/mk_store.cpp`) — Forward Log-Det + Query-Conditioned Graph Diffusion + Lock-Free Lexical BM25**:
   - Replaces legacy heuristics (`k_one_hop_reserve`, `tier_bonus`, `src_bonus`, bare `1/sqrt(deg)`) with a scale-invariant peak-normalized relevance $a_j = \exp((s_j - s_{\max}) / \tau) \in (0, 1]$ and exact rank-1 incremental Woodbury / Gram-Schmidt greedy Log-Det selection ($K=24$), paired with hub-safe query-conditioned entity transition $P_{ij}$ diffusing forward only to unselected neighbors and a `U > T > A` anti-crowding guard (`max_a_slots = max(1, K/3)` when unselected `U/T` items exist).
   - Ephemeral in-RAM `item_text_cache_` / `item_lex_cache_` maintained strictly under `WriteGuard` (`write_item`, `delete_item`, `load`, `restore_bytes`), keeping concurrent `ReadGuard` readers lock-free with **0 detokenize calls on read** (`1.074 ms/query` incl. Python mock callbacks; `< 0.2 ms` pure C++).

2. **Post-Rerank Selection (`cpp/src/mk_store.cpp`) — Stage-1 Light Epistemic Gate + Stage-2 Normalized Facility Location & 1-Step Max Bridge**:
   - Stage 1: Clean `zero_inject` when $\max_i r_i < \tau_{\text{gate}}$ (`0.10`).
   - Stage 2: 1-step Max borrowing from high-confidence seeds ($r_i \ge 0.40$) along rare canonical entities & temporal proximity, followed by cost-aware greedy maximization of the density-normalized semantic + entity + temporal Facility Location submodular objective under `B=640, M=14`.

3. **Rate-Distortion Eviction (`cpp/src/mk_store.cpp`) — Exact Mathematical Dual of Log-Det Read**:
   - Leave-One-Out Log-Det semantic leverage $h_i = \alpha \rho_i v_i^\top A^{-1} v_i$ via Cholesky solve on $A = I + \alpha \sum_k \rho_k v_k v_k^\top$ ($128 \times 128$, 64 KB transient workspace, computed only during eviction/shadow-price calls) combined with unique entity/literal structural bit loss divided by exact 5-zone physical byte cost $b_i$: $\psi_i = \Delta_i / b_i$.
   - Exposes `Store::shadow_price()` ($\lambda_B = 0$ below `low_water_archive`, $\min_i \psi_i$ at high pressure).

4. **Write Path, Calendar-Anchor Provenance Fix & Balanced Protocol (`cpp/src/mk_ops.cpp`, `cpp/src/mk_store.cpp`, `memkernel/session.py`)**:
   - **Calendar-anchor provenance fix**: `check_hard_literal_provenance` allows calendar years (`1900..2100`) and ISO dates anchored within $\pm 5$ years of any year in `source_texts`, eliminating silent destruction of resolved relative dates while keeping 100% strict defense against fabricated ports, error codes, paths, and non-date numbers.
   - **Rate-Distortion packing & partial-omission residual audit $D(t, Y_t)$**: `kExtractSys` packs related event details into dense 12–36 word facts and faithfully retains `src=A` recommendations/lists. Background async residual audit fires **only** when `|Y_t| > 0` (factual turn) AND `shadow_price() == 0.0` (capacity slack) AND local lexical + 0.6B embedding residual exceeds threshold (`~10%` of batches, **0 ms foreground read/turn latency**).
   - **Balanced `kKernelProtocolSys`**: Preserves cross-fact synthesis & temporal reasoning while enforcing strict person attribution and `U > T > A` source boundaries.

---

## 2. Official Full Dual-Benchmark Results (Frozen Commit `0423429`, Strict 128 KB, `deepseek-v4.1-flash`, `$0.00` OpenCode Go)

### 2.1 LoCoMo Full 10 Dialogues (1,986 QAs, 128 KB)
Output: `runs/locomo_v05_full10.json` (`live=4,051`, `cache_hits=133`, `cost=$0.000000`, `allowance=$0.7675`).

| Arm / Version | **All (1,986)** | **Cat 1–4 (1,540)** | **Cat 5 Adv (446)** | Cat 1 (Multi-Hop) | Cat 2 (Temporal) | Cat 3 (Open) | Cat 4 (Single-Hop) | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `NoMem` | 22.81% | 0.4% | 100.00% | 0.35% | 0.00% | 6.25% | 0.00% | 262.1 |
| `LRU-RAG 128 KB` | 59.87% | 53.0% | 83.86% | 29.79% | 55.14% | 37.50% | 61.59% | 800.3 |
| `MemKernel v04b` (Frozen Ref) | 68.53% | 61.36% | **93.27%** | 46.81% | 68.54% | 46.88% | 65.16% | 924.7 |
| `MemKernel v02` (Prev Best) | 72.31% | 68.51% | 85.43% | 56.38% | 76.64% | 48.96% | 71.70% | 867.6 |
| **`MemKernel v05` (Ring-0)** | **77.09%** | **72.60%** | **92.60%** | **56.74%** | **77.57%** | 44.79% | **79.19%** | **1,231.4 (-95.1%)** |
| **Δ vs `v04b` (Frozen Ref)** | **+8.56 pp** | **+11.24 pp** | -0.67 pp | **+9.93 pp** | **+9.03 pp** | -2.09 pp | **+14.03 pp** | +306.7 |
| **Δ vs `v02` (Prev Best)** | **+4.78 pp** | **+4.09 pp** | **+7.17 pp** | +0.36 pp | +0.93 pp | -4.17 pp | **+7.49 pp** | +363.8 |
| `Full-Context` (25.1K tok) | 82.02% | 86.62% | 66.14% | 78.72% | 82.55% | 65.62% | 93.22% | 25,121.7 |

### 2.2 LongMemEval-S `pilot100` (100 Stratified Questions, `seed=42`, 128 KB)
Output: `runs/longmemeval_pilot100_v05.json` (`live=6,468`, `cache_hits=1,284`, `cost=$0.000000`, `allowance=$5.0871`).

| Arm / Version | **Overall** | **Abstention (`_abs`)** | `knowledge-update` | `multi-session` | `single-session-assistant` | `single-session-preference` | `single-session-user` | `temporal-reasoning` | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NoMem` | 20.00% | 100.00% | 16.7% | 28.6% | 0.0% | 0.0% | 36.4% | 16.7% | 346.8 |
| `LRU-RAG 128 KB` | 68.00% | 95.00% | 79.2% | 53.6% | 57.1% | 66.7% | 81.8% | 70.8% | 855.2 |
| `MemKernel v01` | 73.00% | 95.00% | 87.5% | 82.1% | 0.0% | 66.7% | 100.0% | 58.3% | 755.1 |
| `MemKernel v03` | 72.00% | 80.00% | 87.5% | 64.3% | 57.1% | 66.7% | 90.9% | 62.5% | 775.9 |
| **`MemKernel v05` (Ring-0)** | **73.00%** | **85.00%** | **83.3%** | **71.4%** | **42.9%** | **66.7%** | **90.9%** | **66.7%** | **1,567.4 (-98.6%)** |
| `Full-Context` (108K tok) | **73.00%** | 100.00% | 75.0% | 75.0% | 100.0% | 50.0% | 81.8% | 62.5% | 108,105.7 |

- **LongMemEval-S `pilot100`**: Ties **`Full-Context` (`73.00%`)** at **-98.55% prompt tokens** (`1,567` vs `108,106`), outperforming `Full-Context` on **4 of 6 categories** (`knowledge-update` +8.3 pp, `single-session-user` +9.1 pp, `single-session-preference` +16.7 pp, `temporal-reasoning` +4.2 pp) while achieving the highest `temporal-reasoning` score across all MemKernel versions (`66.7%`).
- **Hard 25-Question Stress Subset (`smoke25`)**: Improved from `60.0%` (`v04b`) / `56.0%` (`v01`) / `52.0%` (`v03`) to **`72.0%` (18/25)**, tying `Full-Context` (`18/25`).

### 2.2b LongMemEval-S Full 500 (All 500 Questions, Strict 128 KB)
Output: `runs/longmemeval_s_full500_v05.json` (`n=500`, 100 reused `pilot100` checkpoints + 400 new runs: `live=30,908`, `cost=$0.000000`, `allowance=$24.5115`, `mean_recalled=4.32`, strict fixed store size `131,023 B` on all 500/500 questions, mean pressure `88.43%`, mean evictions `19.4`, local GPU rerank `180.1 ms/query` for 24 pairs).

| Arm / Version | **Overall (500)** | **Macro (6 Types)** | **Macro (5 Abilities)** | **Non-Abs (470)** | **Abstention (30)** | `knowledge-update` (78) | `multi-session` (133) | `single-session-assistant` (56) | `single-session-preference` (30) | `single-session-user` (70) | `temporal-reasoning` (133) | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `NoMem` | 8.60% | 8.92% | 21.76% | 2.77% | 100.00% | 7.69% | 9.02% | 19.64% | 3.33% | 8.57% | 5.26% | 348.1 |
| **`MemKernel v05` (Ring-0, 128 KB)** | **67.80%** | **68.03%** | **71.56%** | **66.60%** | **86.67%** | **80.77%** | **54.89%** | **46.43%** | **63.33%** | **92.86%** | **69.92%** | **1,568.4** |

- **Highlights across all 500 questions (128 KB fixed store)**:
  - `single-session-user`: **`92.86%`** (`65/70`), `abstention`: **`86.67%`** (`26/30`), `knowledge-update`: **`80.77%`** (`63/78`), `temporal-reasoning`: **`69.92%`** (`93/133`, up `+3.2 pp` over `pilot100` `66.7%`).
  - Remaining headroom is concentrated in `single-session-assistant` (`46.43%`, 56 Qs — assistant-generated lists/details under 128 KB compression) and `multi-session` (`54.89%`, 133 Qs — cross-session aggregation under mean 19.4 evictions).
  - Note on `pilot100` (`73.00%`) vs Full 500 (`67.80%`): `pilot100` over-weights `_abs` (`20%` vs `6%` in Full 500), whereas Full 500 gives `53.2%` weight to the two hardest classes (`multi-session` 133 + `temporal-reasoning` 133).

### 2.3 Offline 0-LLM Retrieval Validation (Frozen `stage0_golden_v04b` 10-Dialogue Snapshots)
- Conditional `Recall@24` (Cat 1–4 items present in store, `N=1,112`): **`77.61% → 83.09% (+5.48 pp)`** (Cat 1 Multi-Hop: **`66.0% → 74.1% (+8.1 pp)`**).

---

## 3. Verification, Latency & Compliance Audits

- Pure-C11 ABI (`./cpp/build/test_capi`, `-std=c11 -Wall -Wextra -Werror -Wpedantic`): **PASS** (0 compiler warnings).
- Full Python test suite (`pytest`): **66 passed, 2 skipped, 0 failed**, including 4 new mathematical property tests in `tests/test_v05_ring0_math.py`.
- Architectural elegance audit (`python3 -m memkernel.cli audit`): **`ok: true`**, `total_re_calls = 5 / 15` (`0` in `store.py`, `ops.py`, `session.py`), `core_3file_lines = 1,286 / 2,500`, `0` violations.
- Cached `Store::read()` CPU latency (`conv-26`, `N=173`): **`1.074 ms/query`** (incl. Python mock callbacks; `< 0.2 ms` pure C++ coarse + Stage-2 selection).
- Billing audit: **`$0.000000`** direct cost, **0** billing violations (`100% go-plus`).
