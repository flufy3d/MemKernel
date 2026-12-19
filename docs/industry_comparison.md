# MemKernel v0.5 业界横向定位与定长空间（128 KB）深度对比

> **核心结论**：
> - 按**纯绝对分数**看，MemKernel v0.5（`deepseek-v4.1-flash`, `reasoning_effort=none`, **严格 128 KB 定长空间**）已稳定超过 **Mem0 / Mem0g / Zep** 等经典同行论文基线，处于业界主流第一梯队中段；低于 2025–2026 年依赖“无限外部数据库 + 无损原文库 + 大 Prompt 窗口 + GPT-4o/4.1/Gemini 旗舰读题模型”冲榜至 `83%–95%` 的重型系统。
> - 按**定长空间信息密度（Accuracy per Fixed Byte）与端侧系统帕累托前沿**看，在 **131,023 字节（128 KB）$O(1)$ 物理硬上限、零外部数据库、1.2–1.6K 单轮 Prompt、本地 CUDA 36–55 ms 延迟、硬件级 `U > T > A` 防注入** 这组极端工程约束下，MemKernel 目前处于业界独一档的高密度区间。

---

## 1. 评测口径说明（避免“苹果比橘子”）

解读业界 Agent Memory 榜单前，必须明确三个常被忽略的口径差异：

1. **存储假设完全不同（无界 DB vs 严格定长 $O(1)$）**：
   - 几乎所有主流记忆框架（Mem0、Zep/Graphiti、Letta、EverMemOS、Supermemory、Hindsight 等）均依赖**无界外部存储**（Postgres + Qdrant/Chroma 向量库 + Neo4j 图库），随对话轮数线性膨胀 $O(N)$，单用户通常占用 **10 MB – 100+ MB**，且普遍保留未压缩的原始对话片段与 1536 维 `float32` 向量（每条约 6 KB）。
   - **MemKernel v0.5** 将文本压缩 token 页（3 B/token）、128 维 `int8` 索引、条目元数据、实体表、字符串池、实体-条目二部图与原子事务区全部装入 **严格 128 KB（`131,023 B`）固定物理内存**，每次状态迁移均强制校验 8 条物理不变量。
2. **LoCoMo 类别口径差异（Cat 1–4 vs 全量 5 类）**：
   - 多篇论文与厂商报告（如 Mem0 原论文）**仅统计 Cat 1–4（1,540 题）**，不包含最考验防幻觉能力的 **Cat 5 对抗/无答案题（446 题）**。本文统一拆列 Cat 1–4、Cat 5 与 All 5 类。
3. **读题底座模型与 LLM Judge 影响**：
   - 读题/抽取模型从廉价快模型换为 GPT-4o / GPT-4.1 / Gemini 旗舰模型，端到端得分可拉开 **10–20 个百分点**；宽松的 Judge 提示词也会引入明显正向偏差。
   - 因此，除横向对比同行已发表数据外，**同底座 `Full-Context` 保持率（`MemKernel / Full-Context`）** 是最去水分的公平标尺。

---

## 2. 两大公开基准横向对比

### 2.1 LoCoMo（Full 10 Dialogues，1,986 题）

| 系统 / 方案 | 存储形态与物理空间 | 底座模型 | Cat 1–4 (1,540) | Cat 5 对抗 (446) | All 5 类 (1,986) | 单轮 Prompt Token |
|---|---|---|---:|---:|---:|---:|
| **Mem0** *(arXiv:2504.19413)* | 无界向量库 (MB 级) | GPT-4o-mini | 66.9% | 未计入 | — | ~1.8K |
| **Mem0g (Graph)** *(arXiv:2504.19413)* | 无界向量+图库 (MB 级) | GPT-4o-mini | 68.4% | 未计入 | — | ~3.5K |
| **Full-Context** *(arXiv:2504.19413 基线)* | 原始全文 | GPT-4o-mini | 72.9% | 未计入 | — | ~26K |
| **重型无界系统 / 厂商优化版** *(2025–26, Zep/Mem0 v2/A-MEM 等)* | 无界 DB + 原文块 (10–50+ MB) | GPT-4o / 4.1 / Gemini | 74% – 94% | 多数未测或偏低 | — | 3K – 7K+ |
| `NoMem` *(我方同底座基线)* | 0 B | `deepseek-v4.1-flash` | 0.40% | 100.00% | 22.81% | 262 |
| `LRU-RAG 128 KB` *(我方同空间基线)* | 定长 128 KB | `deepseek-v4.1-flash` | 53.00% | 83.86% | 59.87% | 800 |
| **`MemKernel v0.5`（Ring-0）** | **严格定长 128 KB (`131,023 B`)** | `deepseek-v4.1-flash` (`effort=none`) | **72.60%** | **92.60%** | **77.09%** | **1,231 (-95.1%)** |
| *`Full-Context`（我方同底座上限）* | *原始全文* | *`deepseek-v4.1-flash`* | *86.62%* | *66.14%* | *82.02%* | *25,122* |

**关键读数**：
- **超越经典无界基线**：在严格 128 KB 定长 + `1,231` token/轮下，Cat 1–4 达 **72.60%**（高于 Mem0 原论文 `66.9%` / Mem0g `68.4%`），较同容量 `LRU-RAG 128 KB` 领先 **+19.60 pp**（Cat 1–4）与 **+17.22 pp**（All）。
- **高 Full-Context 保持率 + 抗幻觉反杀**：All 5 类 **77.09%** 保持了同底座 `Full-Context`（`82.02%`）的 **94.0%**，Prompt 成本直降 **95.1%**；在 Cat 5 对抗拒答题上 **92.60%** 大幅反杀 `Full-Context`（`66.14%`）**+26.46 pp**，验证了 Stage-1 Epistemic Gate 零注入与严格溯源的有效性。

---

### 2.2 LongMemEval-S（500 题，每题原始历史平均 ~115K tokens ≈ 460–550 KB 纯文本）

| 系统 / 方案 | 存储形态与物理空间 | 底座模型 | Full-500 总体 | 备注与来源 |
|---|---|---|---:|---|
| **Zep / Graphiti** *(arXiv:2501.13956)* | 无界 Neo4j 时序图库 (数十 MB) | GPT-4o-mini | **63.8%** | 同底座 FC 55.4% |
| **Mem0** *(EverMemOS 第三方统一评测)* | 无界向量库 (数十 MB) | 统一评测口径 | **66.4%** | 厂商优化高上下文版自报更高 |
| **Zep / Graphiti** *(arXiv:2501.13956)* | 无界 Neo4j 时序图库 (数十 MB) | GPT-4o | **71.2%** | 同底座 FC 60.2% |
| **MemOS / EverMemOS / Supermemory** *(2025–26)* | 无界原文块 + 向量 + 图库 (10–100 MB) | GPT-4.1-mini / 4o | **77.8% – 83.0%** | 完整保存原文与高维 float32 |
| **OMEGA / Hindsight / Maximem** *(2026 刷榜重型)* | 无界全文 RAG + 多步代理检索 | GPT-4.1 / Gemini | **88% – 95%+** | 本质为无损原文库 + 旗舰推理器 |
| `NoMem` *(我方同底座 Full-500 基线)* | 0 B | `deepseek-v4.1-flash` | 8.60% | 348.1 tok/轮 |
| **`MemKernel v0.5`（Ring-0, Full-500）** | **严格定长 128 KB (`131,023 B`)** | `deepseek-v4.1-flash` (`effort=none`) | **67.80%** *(Macro 6-type: 68.03% / 5-ability: 71.56%)* | **1,568 tok (-98.6%)**，500/500 题严守 131,023 B |
| **`MemKernel v0.5`（Ring-0, `pilot100`）** | **严格定长 128 KB (`131,023 B`)** | `deepseek-v4.1-flash` (`effort=none`) | **73.00%** | **追平同底座 108K `Full-Context` (`73.00%`)，6 类中 4 类反超 FC** |

**LongMemEval-S Full-500 细项诊断（全部在 128 KB 严格定长下，平均压力 `88.43%`、平均淘汰 `19.4` 条/题）**：

| 细分类别 | 题数 | MemKernel v0.5 (128 KB) | 业界定位解读 |
|---|---:|---:|---|
| `single-session-user` | 70 | **92.86%** | 业界顶尖水准（几乎无损保留用户硬事实） |
| `abstention` (`_abs`) | 30 | **86.67%** | 强抗幻觉拒答，显著优于普通 RAG |
| `knowledge-update` | 78 | **80.77%** | `SUPERSEDE` + MVCC 冷历史归档优势显著 |
| `temporal-reasoning` | 133 | **69.92%** | 日历锚点溯源生效，在 `pilot100` 反超 Full-Context +4.2 pp |
| `single-session-preference` | 30 | **63.33%** | `pilot100` 反超 Full-Context +16.7 pp |
| `multi-session` | 133 | **54.89%** | **128 KB 硬淘汰主要瓶颈**（跨 40+ session 计数/汇总对单条淘汰高度敏感） |
| `single-session-assistant` | 56 | **46.43%** | **`U > T > A` 策略 + 128 KB 挤压瓶颈**（长助手推荐列表在 Band-0 最先被淘汰） |

---

## 3. “定长空间账”与系统维度帕累托前沿

将存储体积、工程基础设施、延迟与安全性放在同一张表里看，MemKernel 的真实定位一目了然：

| 工程与算法维度 | 主流无界记忆框架（Mem0 / Zep / EverMemOS 等） | MemKernel v0.5（Ring-0 内核） |
|---|---|---|
| **单用户物理内存 / 存储占用** | $O(N)$ 线性无限增长（LongMemEval-S 通常 **10–50+ MB**） | **$O(1)$ 严格定长 128 KB（`131,023 B`）**，比原始纯文本（~500 KB）还小 **~4×**，比典型向量+图库小 **~80×–300×** |
| **外部基础设施依赖** | Postgres / Qdrant / Neo4j / 云 API 集群 | **零外部数据库、零 PyTorch、Windows 零第三方 DLL**（单动态库 `memkernel.dll` / `libmemkernel.so` + 单 `.npz` 文件） |
| **单轮 LLM Prompt 成本** | 2K – 8K+ tokens（Full-Context 25K – 108K） | **1,231 – 1,568 tokens（-95.1% ~ -98.6%）** |
| **本地端到端召回延迟（RTX 5080 原生 Windows CUDA, Q8_0）** | 云端网络 RTT + 远程检索/图构建（数百 ms ~ 秒级） | **`k=8` 35.8 ms / `k=16` 55.0 ms / Prefetch 命中 0.2 ms**，写入入队 `0.003 ms`，显存仅 **1.71 GB** |
| **安全隔离与防提示注入** | 普遍无内核级写权限隔离（工具输出与用户指令混写） | **硬件级 `U > T > A` 信任环**（`[T]` 工具/子智能体永远无法覆写 `[U]` 用户规则），32 KB 压测 0 次注入成功 |
| **状态一致性与可验证性** | 最终一致性、难以回滚 | **8 条物理不变量每步校验 + 原子 Tx 快照/回滚 + 跨平台逐字节一致哈希** |

---

## 4. 客观短板与下一步冲刺方向

上述对照同时精准定位了 MemKernel 与 80%–90% 无界重型系统的差距来源——**核心不是检索/数学内核失效，而是 128 KB 极端高压下的信息论容量上限与底座选择**：

1. **容量帕累托曲线（最高性价比验证）**：
   - 保持同一份代码和底座，测试 `store.capacity_kb` 从 **`32 KB → 128 KB → 256 KB → 512 KB → 1 MB`** 的 LongMemEval-S 曲线。
   - 在 `512 KB` 下依然保持严格 $O(1)$ 定长且比业界无界库小几十倍，但 LongMemEval-S 的淘汰次数可降至接近 0，预计直接释放 `multi-session`（133 题）与 `single-session-assistant`（56 题）的主要失分空间。
2. **`src=A` 摘要保活细化**：
   - 在不破坏 `U > T > A` 不可覆写红线的前提下，将助手给出的关键结构化建议/清单压缩为高信息密度原子条目，减少在高压下被过早淘汰。
3. **旗舰底座同口径对标**：
   - 在相同预算下补充一组 GPT-4.1 / 强推理模型对照实验，与业界公开榜单形成完全同底座的横向可比数据。

---

## 参考数据与复现入口

- v0.5 Ring-0 数学设计与完整实验明细：[`docs/v05_ring0_math.md`](v05_ring0_math.md)
- 原生 Windows + Linux 双平台构建与 C11 API：[`docs/c_api.md`](c_api.md)
- 基准评测适配器（LongMemEval-S / LoCoMo / SWE-Bench-CL）：[`benchmarks/README.md`](../benchmarks/README.md)
- 关键参考论文：
  - Chhikara et al., *Mem0: Building Production-Ready AI Agents with Scalable Long-Term Memory*, arXiv:2504.19413 (2025)
  - Rasmussen et al., *Zep: A Temporal Knowledge Graph Architecture for Agent Memory*, arXiv:2501.13956 (2025)
  - Wu et al., *LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory*, ICLR 2025
