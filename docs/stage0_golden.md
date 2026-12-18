# 阶段 0：Python 参考实现（v0.4b）金标准冻结报告

## 1. 冻结版本与测试条件

- **参考分支 / Commit**：`main @ 780aab8`（`MemKernel v0.4b`，含 MVCC 冷历史 `IF_HISTORY`、IDF 实体权重、相对时间锚定与端到端 `U > T > A` 隔离）
- **开发分支**：`feat/cpp-core`
- **配置文件**：`configs/benchmark_opencode_go.json`
  - `store`: `capacity_kb=128`（`layout_bytes=131,023 B <= 131,072 B`，`P=754, I=433, M=451, E=451, G=781, tx_bytes=4096`），`m_dense=32`，`k_cand=24`，`k_one_hop_reserve=6`，`tau_rel=0.05`，`read_token_budget=640`，`low_water_archive=0.75`，`archive_superseded=true`
  - `ops`: `evict_chunk=4`，`k_ctx=28`，`extract_max_tokens=2048`，`sleep_max_clusters=12`，`sleep_max_tokens=768`
  - `session`: `window_k=4`，`profile_max_user=12`，`profile_max_ai=6`，`max_recalled_items=14`，`read_token_budget=640`，`reply_max_tokens=512`，`reply_temperature=0.0`
  - `llm`: OpenCode Go Plus `deepseek-v4.1-flash`（`reasoning_effort="none"`，`json_schema_mode="strict"`，`enforce_go_billing=true`，`use_cache=true`）
  - `retrieval`: PyTorch `local_qwen`（`Qwen/Qwen3-Embedding-0.6B` bf16 + `Qwen/Qwen3-Reranker-0.6B` bf16 `_RerankGraphs` CUDA Graph）
- **测试机器（开发机）**：Windows 11 + WSL2 Ubuntu 24.04（Linux 6.6.114），CPU `Intel Core 7 240H`（WSL 8 vCPU，AVX2 + AVX-VNNI），RAM 15 GiB，GPU `RTX 5080 Laptop`（16 GB VRAM），CUDA 13.0，`torch 2.13.0+cu130`，`transformers 4.57.6`，测试期间无其他 GPU 负载。

---

## 2. LoCoMo 全量 10 段对话（1,986 题）参考基线成绩（v0.4b）

结果文件：`runs/locomo_memkernel_128kb_v04b.json`

| 指标 | v0.4b（本阶段冻结金标准） | 备注 |
| :--- | :---: | :--- |
| **Cat 1–4 准确率（1,540 题）** | **61.36%** | Official LLM-as-a-Judge (`deepseek-v4.1-flash`, `T=0`) |
| — Cat 1 Multi-Hop (282) | 46.81% | |
| — Cat 2 Temporal (321) | 68.54% | |
| — Cat 3 Open-Domain (96) | 46.88% | |
| — Cat 4 Single-Hop (841) | 65.16% | |
| **Cat 5 Adversarial 拒答率（446 题）** | **93.27%** | 端到端 `U > T > A` 隔离与认识论边界生效 |
| **全部 5 类总准确率（1,986 题）** | **68.53%** | |
| Cat 1–4 Token F1 / BLEU-1 | 0.1731 / 0.1012 | 官方词面口径 |
| 平均每题 `prompt_tokens` | **924.7** | 对比 Full-Context 25,121.7（-96.3%） |
| 平均每题召回条数 | 9.95 | |

**计费与合规审计**（`.memkernel_cache/llm_audit.jsonl`）：
- 累计记录 `44,071` 条，**100% `go-plus`**，`total_cost_usd = $0.00`，`billing_violations = 0`；
- 本轮 LoCoMo `v0.4b` 实耗 Go Plus allowance `$0.6616`（rolling `28% -> 30%`，weekly `31% -> 32%`，monthly `47%` 不变）。

---

## 3. 10 段对话快照冻结与纯缓存重放校验

录制脚本：`scripts/record_stage0_golden.py`  
产物目录：`runs/stage0_golden_v04b/`

| Dialogue | QAs | Ingest 缓存命中 | Items | Pages | Ents | Edges | Pressure | Archived History | Snapshot SHA-256 (前 16 位) | 重放一致 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `conv-26` | 199 | 62 | 145/451 | 289/754 | 201/451 | 423/781 | 0.5416 | 0 | `7b7695d12b7743ad` | YES |
| `conv-30` | 105 | 51 | 112/451 | 256/754 | 137/451 | 331/781 | 0.4238 | 0 | `e0152ca6e342ad71` | YES |
| `conv-41` | 193 | 88 | 205/451 | 487/754 | 305/451 | 608/781 | 0.7785 | 0 | `84197989f54a28e5` | YES |
| `conv-42` | 260 | 81 | 157/451 | 300/754 | 211/451 | 461/781 | 0.5903 | 0 | `34085f9a997472b6` | YES |
| `conv-43` | 242 | 90 | 225/451 | 451/754 | 315/451 | 661/781 | 0.8464 | 0 | `903b2bbd3cb1585e` | YES |
| `conv-44` | 158 | 87 | 205/451 | 392/754 | 216/451 | 608/781 | 0.7785 | 0 | `054006e820174038` | YES |
| `conv-47` | 190 | 98 (+1*) | 235/451 | 544/754 | 344/451 | 700/781 | 0.8963 | 1 | `2d4f9312b72d26bd` | YES |
| `conv-48` | 239 | 100 | 234/451 | 515/754 | 298/451 | 691/781 | 0.8848 | 0 | `265fb21644b5a57c` | YES |
| `conv-49` | 196 | 70 | 173/451 | 387/754 | 237/451 | 499/781 | 0.6389 | 0 | `8cc319eab9685c5f` | YES |
| `conv-50` | 204 | 76 | 160/451 | 311/754 | 227/451 | 471/781 | 0.6031 | 0 | `7a01dc69ab745a0d` | YES |

### 缓存命中率与未命中清单（全部 4,776 次 LLM 调用）

| 调用类别 | 缓存命中 | 未命中数 | 说明 |
| :--- | :---: | :---: | :--- |
| 写入链路（`micro_batch` + `sleep_cluster` + `sleep_style`） | **803 / 804** (99.88%) | **1** | 见下表 #1 |
| 问答 Probe（`locomo_memkernel`） | **1,986 / 1,986** (100.00%) | **0** | 全部命中 |
| 官方 Judge（`judge_locomo_cat*`） | **1,985 / 1,986** (99.95%) | **1** | 见下表 #2 |

**未命中明细（均为原响应触发 `finish_reason="length"` 被 `memkernel/llm.py:381` 故意跳过落盘导致）**：
1. **写入链路 `sleep_cluster`**（`conv-47`，Entity cluster `John`，`max_tokens=768`）：
   - `cache_key`: `c251a760febaea145987fae1ea3a75b90a1f52557e2893032f47bb20f9f008cf`
   - 原因：原始运行（`2026-12-18 13:21:34`）返回 `finish_reason="length"`（768 token 截断），`llm.py` 未写缓存，`ops.py:520` 按空响应跳过；重放时以同等 `finish_reason="length"` 处理后，`conv-47` 快照与参考快照 **SHA-256 逐字节一致**。
2. **评测 Judge `judge_locomo_cat2`**（`conv-48::76`，`max_tokens=128`）：
   - `cache_key`: `5fccd5d00335787cfb600a30a6556b6970283557f42b8c84b2b33a6e01d9932a`
   - 原因：原始运行（`2026-12-18 13:29:51`）返回 `finish_reason="length"`（128 token 截断，前段含 `{"correct": false, ...`），`LoCoMoJudge` 回退解析为 `False`。

---

## 4. 冻结的参考数据文件清单

- `runs/stage0_golden_v04b/snapshots/conv-*.npz`：10 份完整 5 区定长快照（含 `pages`, `idx_vecs`, `idx_meta`, `items`, `ents`, `name_arena`, `edges`, `meta_json`）。
- `runs/stage0_golden_v04b/recall_traces.jsonl`（47.7 MB，1,986 行）：每题记录 `query_clean`、`query_emb_128`、粗召回候选有序列表 `selected_iids`、逐候选 `dense/sparse/hop/coarse` 分数、未舍入原始 PyTorch bf16 重排分 `rerank_raw`、门控结果 `kept_iids`、`used_tokens`、`<profile>`、`<recalled_memory>` 与完整 `injected_messages`。
- `runs/stage0_golden_v04b/embed_corpus.npz`（31.0 MB）+ `embed_corpus.json`（961 KB）：
  - 覆盖全部 **1,974** 条去重查询、**1,844** 条去重记忆文本、**2,132** 条去重实体名；
  - 同时保存磁盘缓存值（fp16→fp32）与新鲜未缓存 PyTorch bf16 前向输出（fp32 1024-dim），以及全部 1,844 条记忆文本的 HF `QwenTokenizer` 逐条 token ID 序列。
- `runs/stage0_golden_v04b/manifest.json`：完整配置、哈希、审计与耗时元数据。

---

## 5. PyTorch 参考实现基线性能（开发机 RTX 5080 Laptop, bf16, 无其他 GPU 负载）

- **单条查询向量化**（`Qwen3-Embedding-0.6B`, bf16, uncached, `n=50`）：
  - `p50 = 20.58 ms`，`p95 = 22.22 ms`，`mean = 20.79 ms`（min `18.94 ms`）
- **重排耗时（30 题 × 4 档位，uncached）**：
  - 含冷启动捕获新 CUDA Graph（`n_graphs_captured=15`）：
    - `k = 8`：`p50 = 36.03 ms`，`p95 = 160.03 ms`，`min = 30.31 ms`
    - `k = 16`：`p50 = 70.88 ms`，`p95 = 271.42 ms`，`min = 50.65 ms`
    - `k = 24`：`p50 = 145.55 ms`，`p95 = 387.71 ms`，`min = 77.92 ms`
    - `k = 32`：`p50 = 169.68 ms`，`p95 = 215.97 ms`，`min = 107.90 ms`（`_RerankGraphs.B_BUCKETS` 上限 24，32 条被拆为 24+8 两趟）
  - **稳态预热后（0 次新 Graph 捕获，公平对比基线）**：
    - `k = 8`：`p50 = 32.80 ms`，`p95 = 51.79 ms`，`mean = 37.58 ms`
    - `k = 16`：`p50 = 62.72 ms`，`p95 = 125.23 ms`，`mean = 77.85 ms`
    - `k = 24`：`p50 = 131.89 ms`，`p95 = 192.90 ms`，`mean = 124.66 ms`
    - `k = 32`：`p50 = 158.91 ms`，`p95 = 208.35 ms`，`mean = 148.12 ms`
- **显存占用（`memkernel.common.vram_stats()`）**：
  - 双模型常驻 + 预热 CUDA Graph：`torch_alloc_mb = 2,795.4 MB`，`torch_reserved_mb = 3,794.0 MB`，`torch_peak_reserved_mb = 4,398.0 MB`。
