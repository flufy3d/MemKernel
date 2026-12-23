# MemKernel

**128 KB 记忆，让 DeepSeek 少读 98.6% 的输入 Token，分数一样。**

[English](README.md) · **中文**

| 观看 | 语言 | 时长 |
|---|---|---|
| ▶ [**128 KB 记忆，分数一样**](https://www.bilibili.com/video/BV1arUmz8EYC)（B 站） | 中文 | 1:24 |
| ▶ [**128 KB of memory, same score**](https://youtu.be/o7AsRiQhuhg)（YouTube） | 英文 | 1:24 |
| ▶ [v1.0.0 发布影片：内部原理](https://youtu.be/4ENut2K-vUY)（YouTube） | 英文 | 3:11 |

## 一分钟看懂

问 AI 一个旧问题，它会把聊天记录从头读一遍。MemKernel 给它单独配一个固定大小的记忆库，只调出这一问用得上的内容。

| 100 道长期记忆题，DeepSeek V4.1 Flash | 答对 | 平均每题输入 Token |
|---|---:|---:|
| 完整聊天记录 | 73 | 108,106 |
| **MemKernel（128 KB）** | **73** | **1,567** |

它解决的问题：

- **聊得越久，账单越长。** 历史再长，每轮也只带约 1.2–1.6K Token。
- **上下文一压缩，细节全没了。** 端口、路径、规则按原样记下，不会揉成一段摘要。
- **换个窗口，又得从头交代。** 个人偏好和项目规则跨对话保留。
- **昨天刚纠正，今天又犯。** 新决定会盖掉旧决定，工具输出改不了你定的规则。

C++ 编写，不用数据库，不用 PyTorch。Windows 和 Linux 都能跑，纯 CPU 或 NVIDIA 显卡都行；Apple 芯片的 Mac 也有安装包，不过 Metal 版还需要真机测试。支持 DeepSeek、OpenAI 兼容接口、llama.cpp 和 vLLM，记忆库可以从 32 KB 配到 4 MB。

大家都在卷更大的上下文，我们反着来：128 KB。是 KB，不是 Token。

**说明**

- 128 KB 只算记忆库，向量和重排模型另外运行（用显卡时两个模型共占 1.71 GB 显存）。
- Token 指回答时的输入，后台写入记忆另有模型调用。
- LongMemEval-S 完整 500 题，MemKernel 是 67.8%；完整聊天记录只在抽样 100 题上测过。
- 19 个真实编程任务，MemKernel 解决 12 个，和无记忆持平；完整记录 11 个，普通 RAG 10 个。四组都解决的 8 个任务里，输入 Token 比完整记录少 49.2%。
- 以上都是项目自测，见[跑分](#跑分)和[测试代码](benchmarks/README.md)。

## 谁在用

**[EchoBridge](https://github.com/flufy3d/EchoBridge)** 是我们自己的自托管实时语音 AI 引擎，MemKernel 和语音识别、语音合成跑在同一个 C++ 进程里。本地模型一张 8 GB 的 RTX 3070 就能装下，主力 LLM 走云端。加上长期记忆后，首音延迟中位数从 45.7 毫秒变成 47.0 毫秒；重启后再问之前聊过的事，8 题全对（[测试细节](https://github.com/flufy3d/EchoBridge/blob/main/docs/MEMKERNEL.md)）。

## 接入 DeepSeek Harness

用 `memkernel serve` 加上 [`integrations/dsh`](integrations/dsh) 里的插件，[DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness)（`dsh`）就有了按项目分开的长期记忆：这次说过的话，下次新开会话会自动想起来。只有你亲手输入的内容才算你说的。安装步骤和哪些内容会发到外面，见 [`docs/dsh.md`](docs/dsh.md)（英文）。

---

## 工作原理

MemKernel 把记忆当成操作系统来管：记忆库是一块固定大小的空间，需要时调入，放不下时淘汰价值最低的内容。

- **固定大小**：记忆库分成 5 个区，总字节数写死。每次改动都检查 8 条不变量，出错就整体回滚。默认 128 KB，可配 32 KB 到 4 MB。
- **按需调用**：先粗筛，再用 0.6B 的重排模型挑出相关内容。没有够相关的就什么都不带，不硬凑。
- **信任分级**：用户说的话高于工具输出，工具输出高于 AI 自己的话（`U > T > A`）。工具输出改不了用户定的规则。
- **核对原文**：端口、路径、错误码必须在原话里出现过才会存，编出来的会被拦下。
- **后台写入**：整理和写入记忆都在后台进行，不耽误当前回答。

数学细节见 [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)（英文）。

---

## 跑分

以下均为项目自测，模型 `deepseek-v4.1-flash`，记忆库固定 128 KB（131,023 字节）。"普通 RAG" 对应英文文档里的 `LRU-RAG 128 KB`。

### LongMemEval-S：长期记忆问答

| 方案 | 抽样 100 题 | 平均输入 Token | 完整 500 题 | 平均输入 Token |
|---|---:|---:|---:|---:|
| 无记忆 | 20.0% | 347 | 8.6% | 348 |
| 普通 RAG | 68.0% | 855 | 未测 | |
| 完整聊天记录 | 73.0% | 108,106 | 未测 | |
| **MemKernel** | **73.0%** | **1,567** | **67.8%** | **1,568** |

### LoCoMo：10 段长对话，1,986 题

| 方案 | 总分 | 对抗题 | 平均输入 Token |
|---|---:|---:|---:|
| 无记忆 | 22.8% | 100.0% | 262 |
| 普通 RAG | 59.9% | 83.9% | 800 |
| 完整聊天记录 | **82.0%** | 66.1% | 25,122 |
| **MemKernel** | 77.1% | 92.6% | **1,231** |
| **MemKernel**（回答时开启低强度思考） | 78.2% | 92.6% | **1,256** |

这一项总分低于完整聊天记录，输入 Token 少约 95%。对抗题问的是对话里没提过的事，正确做法是回答不知道，所以无记忆反而拿满分。

### SWE-Bench-CL：连续编程，19 个 pytest 任务

| 方案 | 解决数 | 平均输入 Token（四组都解决的 8 个任务） | 总耗时 |
|---|---:|---:|---:|
| 完整聊天记录 | 11 | 187,336 | 44.5 分钟 |
| 无记忆 | **12** | 150,056 | 43.2 分钟 |
| 普通 RAG | 10 | 141,862 | **36.9 分钟** |
| **MemKernel** | **12** | **95,241** | 39.5 分钟 |

### 速度

RTX 5080 笔记本，Windows 11，`Q8_0` 模型：调出 8 条记忆 35.8 毫秒，16 条 55.0 毫秒，命中预取约 0.2 毫秒，两个模型共占 1.71 GB 显存。

分项数据和测试方法见[英文 README](README.md#official-benchmark-results-v100--ring-0-engine-strict-128-kb-deepseek-v41-flash)，与其他记忆系统的对比见 [`docs/industry_comparison.md`](docs/industry_comparison.md)（英文）。

---

## 快速开始

### 1. 安装

预编译包适用于 Python 3.12，不用装编译器。Windows 和 Linux 版用纯 CPU（x86-64 需要 AVX2），macOS 版用 Metal：

```bash
# Windows x64
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-win_amd64.whl

# Linux x86_64（glibc 2.39+，即 Ubuntu 24.04+）
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_x86_64.whl

# Linux ARM64（ARMv8.2，要有 dot product 和 FP16 指令；glibc 2.39+）
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-linux_aarch64.whl

# macOS 14+，Apple 芯片
pip install https://github.com/flufy3d/MemKernel/releases/download/v1.2.1/memkernel-1.2.1-cp312-cp312-macosx_14_0_arm64.whl

# 验证安装
memkernel layout --kb 32 128 512 1024
memkernel audit
```

要用 NVIDIA 显卡加速，或嵌入 C/C++/Rust 程序，到 [Release 页面](https://github.com/flufy3d/MemKernel/releases/tag/v1.2.1)下载对应的 SDK 包。从源码编译需要 [`flufy3d/llama.cpp`](https://github.com/flufy3d/llama.cpp) 分支，步骤见[英文 README](README.md#1a-native-windows-msvc-2022--cuda--ninja--zero-wsl-dependency)，Mac 看 [1C 节](README.md#1c-macos-on-apple-silicon-metal--ninja)。

### 2. 放好模型

需要两个本地模型，一共约 1.3 GB。直接下载转换好的 Q8 版（Windows 上把 `curl` 换成 `curl.exe`）：

```bash
curl -L -o qwen3-embedding-0.6b-q8_0.gguf https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF/resolve/main/Qwen3-Embedding-0.6B-Q8_0.gguf
curl -L -o qwen3-reranker-0.6b-q8_0.gguf https://huggingface.co/ggml-org/Qwen3-Reranker-0.6B-Q8_0-GGUF/resolve/main/qwen3-reranker-0.6b-q8_0.gguf
```

文件名不要改，放进下面任一位置：

- 环境变量 `MEMKERNEL_MODEL_DIR` 指向的目录
- Windows：`%LOCALAPPDATA%\memkernel\models`
- Linux：`~/.cache/memkernel/models`
- 仓库里的 `data/models`

默认就用 Q8。BF16 版大一倍，要自己用 llama.cpp 的 `convert_hf_to_gguf.py` 从原版模型转换；只有跑分配置还用它，因为公布的分数是用 BF16 测的。两种只装了一种时，会自动用已有的那种并给出提示。以前存下的记忆库两种都能用。

### 3. 选配置

把 `.env.example` 复制成 `.env`，再从 [`configs/`](configs/) 里选一个：

| 配置 | 用途 |
|---|---|
| `default_128kb.json` | 推荐，128 KB，接 DeepSeek 或 OpenAI 兼容接口 |
| `local_llamacpp.json` | 本地 llama.cpp |
| `voice_k8.json` / `voice_k16.json` / `voice_k32.json` | 实时语音 |
| `strict_32kb.json` / `large_1024kb.json` | 更小或更大的记忆库 |

### 4. 用起来

```python
from memkernel import MemKernelConfig, MemKernelSession

cfg = MemKernelConfig.from_file("configs/default_128kb.json")
session = MemKernelSession.from_config(cfg)

for delta in session.chat_stream("svc-auth 是哪个端口？"):
    print(delta, end="", flush=True)

session.save("runs/my_brain.npz")   # 整个记忆库就是一个文件
session.close()
```

也可以打开网页界面：

```bash
memkernel ui --config configs/default_128kb.json --port 8847
```

---

## 更多文档（英文）

- [`README.md`](README.md)：完整说明
- [`docs/dsh.md`](docs/dsh.md)：接入 DeepSeek Harness
- [`docs/c_api.md`](docs/c_api.md)：C11 接口和编译指南
- [`docs/v05_ring0_math.md`](docs/v05_ring0_math.md)：数学原理和完整跑分
- [`docs/industry_comparison.md`](docs/industry_comparison.md)：与其他记忆系统对比
- [`benchmarks/README.md`](benchmarks/README.md)：怎么复现跑分

## 许可证

[MIT](LICENSE)
