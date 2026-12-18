# MemKernel v0.5: Unified Ring-0 Mathematical Engine (Log-Det Read/Evict Duality & Rate-Distortion Packing)

Branch: `feat/v05-ring0-math` (isolated git worktree `D:/Projects/MemKernel-v05`).

## 1. Core Architectural Changes (Zero Patches, 5-Zone Byte-Compatible)

1. **Coarse Top-K Read Path (`cpp/src/mk_store.cpp`) — Forward Log-Det + Query-Conditioned Graph Diffusion + Lock-Free Lexical BM25**:
   - Replaces legacy heuristic fusion (`k_one_hop_reserve`, `tier_bonus`, `src_bonus`, raw `1/sqrt(deg)`) with a single scale-invariant Log-Det objective:
     - Peak-normalized relevance $a_j = \exp((s_j - s_{\max}) / \tau) \in (0, 1]$, where $s_j$ combines dense 128-dim int8 cosine, lock-free cached BM25 lexical score ($w_{\text{lex}}=0.25$), query-matched canonical entity prior ($w_{\text{ent}}=0.15$), and exact hard-literal match.
     - Exact rank-1 incremental Woodbury / Gram-Schmidt selection ($K=24$) with hub-safe query-conditioned entity transition $P_{ij}$ diffusing forward only to unselected neighbors, plus a `U > T > A` anti-crowding guard (`max_a_slots = max(1, K/3)` when unselected `U/T` candidates remain).
   - **Zero-detokenize read path**: Ephemeral in-RAM `item_text_cache_` / `item_lex_cache_` maintained strictly under `WriteGuard` (`write_item`, `delete_item`, `load`, `restore_bytes`), keeping concurrent `ReadGuard` readers lock-free (`1.07 ms/query` incl. Python mock callbacks; `< 0.2 ms` pure C++ coarse+Stage-2).

2. **Post-Rerank Selection (`cpp/src/mk_store.cpp`) — Stage-1 Epistemic Gate + Stage-2 Normalized Facility Location & 1-Step Max Bridge**:
   - Stage 1: Clean `zero_inject` when $\max_i r_i < \tau_{\text{gate}}$ (`0.10`).
   - Stage 2: 1-step Max borrowing from high-confidence seeds ($r_i \ge 0.40$) along rare canonical entities & temporal proximity, followed by cost-aware greedy maximization of the density-normalized semantic + entity + temporal Facility Location submodular objective under `B=640, M=14`.

3. **Rate-Distortion Eviction (`cpp/src/mk_store.cpp`) — Exact Dual of Read Log-Det**:
   - Computes exact Leave-One-Out Log-Det semantic leverage $h_i = \alpha \rho_i v_i^\top A^{-1} v_i$ via Cholesky solve on $A = I + \alpha \sum_k \rho_k v_k v_k^\top$ ($128 \times 128$, 64 KB transient buffer, computed only on eviction/shadow-price calls) combined with unique entity/literal structural bit loss divided by exact 5-zone physical byte cost $b_i$: $\psi_i = \Delta_i / b_i$.
   - Exposes `Store::shadow_price()` ($\lambda_B = 0$ below `low_water_archive`, $\min_i \psi_i$ at high pressure).

4. **Write Path, Calendar-Anchor Provenance Fix & Balanced Protocol (`cpp/src/mk_ops.cpp`, `cpp/src/mk_store.cpp`, `memkernel/session.py`)**:
   - **Fixed silent date-anchor destruction**: `check_hard_literal_provenance` previously rejected every resolved relative year/ISO date (`2022`, `2023-07-17`) as a fabricated literal; it now allows calendar years (`1900..2100`) and ISO dates anchored within $\pm 5$ years of any year present in `source_texts`, while remaining 100% strict on ports, error codes, file paths, and non-date numbers.
   - **Rate-Distortion packing in `kExtractSys`**: Packs related details of the same event/utterance into dense 12–36 word facts (avoiding fixed 176 B vector-header fragmentation), enforces strict speaker attribution, and faithfully stores `[A]` recommendations/lists (`src=A`). Optional local residual audit $D(t, Y_t)$ is implemented in C++ and disabled by default (`residual_audit_enabled=false`) to keep write-path LLM calls strictly `1.0x`.
   - **Balanced `kKernelProtocolSys`**: Restores cross-fact synthesis & temporal reasoning while enforcing strict person attribution and `src=A` boundary discipline.

---

## 2. Empirical Validation (Strict 128 KB, `deepseek-v4.1-flash`, `$0.00` OpenCode Go)

### 2.1 Offline Retrieval Validation on Frozen `stage0_golden_v04b` Snapshots (0 LLM Calls)
- Conditional `Recall@24` (Cat 1–4 items present in store, `N=1,112`): **`77.61% → 83.09% (+5.48 pp)`**
  - Cat 1 Multi-Hop: `66.0% → 74.1% (+8.1 pp)`
  - Cat 2 Temporal: `89.7% → 92.3% (+2.6 pp)`
  - Cat 4 Single-Hop: `77.5% → 83.8% (+6.3 pp)`

### 2.2 End-to-End LoCoMo Pilot (`conv-26 + conv-30`, 304 QAs, 128 KB)
| Arm / Version | All | Cat 1–4 | Cat 5 (Adv) | Cat 1 | Cat 2 | Cat 3 | Cat 4 | Mean Prompt Tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v04b` (Frozen Ref) | 65.13% | 56.65% | **92.96%** | 34.9% | 76.2% | 46.2% | 55.3% | ~925 |
| `v02` | 72.70% | 69.10% | 84.51% | 62.8% | 84.1% | 61.5% | 64.0% | ~868 |
| **`v05b` (Ring-0 Math)** | **83.22%** | **81.12%** | **90.14%** | — | — | — | — | **1,355** |
| — `conv-26` (199 QAs) | **83.92%** | **82.24%** | 89.36% | 62.5% | **89.2%** | **76.9%** | **88.6%** | 1,358 |
| — `conv-30` (105 QAs) | **81.90%** | **79.01%** | **91.67%** | — | — | — | — | 1,349 |
| `Full-Context` (ref, `conv-26+30`) | 85.20% | 89.70% | 70.42% | 86.0% | 88.9% | 76.9% | 93.0% | ~25,122 |

*(On full 10-dialogue LoCoMo, `Full-Context` baseline is `82.02%`.)*

### 2.3 End-to-End LongMemEval-S `smoke25` (25 Stratified Questions, 128 KB)
| Version | Overall | `knowledge-update` | `multi-session` | `single-session-assistant` | `single-session-user` | `temporal-reasoning` | Abstention (`_abs`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v04b` | 60.00% | 60.0% | 62.5% | 20.0% | 100.0% | 83.3% | — |
| **`v05c` (Ring-0 Math)** | **64.00%** | **80.0% (+20 pp)** | 50.0% | **60.0% (+40 pp)** | 0.0%* | **83.3%** | **75.0%** |

*\*Single abstention item (`15745da0_abs`) in `smoke25`.*

---

## 3. Verification & Audits

- Pure-C11 ABI (`./cpp/build/test_capi`, `-std=c11 -Wall -Wextra -Werror -Wpedantic`): **PASS** (0 compiler warnings).
- Python test suite (`pytest`): **66 passed, 2 skipped, 0 failed**, including 4 new v0.5 mathematical property tests in `tests/test_v05_ring0_math.py`.
- Architectural elegance audit (`python3 -m memkernel.cli audit`): **`ok: true`**, `total_re_calls = 5 / 15` (`0` in `store.py`, `ops.py`, `session.py`), `core_3file_lines = 1,286 / 2,500`, `0` violations.
- Cached `Store::read()` CPU latency (`N=173`): **`1.074 ms/query`** (incl. Python mock callbacks; `< 0.2 ms` pure C++).
