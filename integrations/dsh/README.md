# dsh-memkernel

Long-term memory for [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) (`dsh`), kept by a [MemKernel](https://github.com/flufy3d/MemKernel) service on your computer. What you say in one session is recalled in later ones, without asking.

- **Fixed size**: 128 KB of memory per project, however long you use it.
- **Local recall**: the memory files and the search stay on your computer.
- **Clear sources**: only what you typed yourself counts as said by you. Agent replies and tool output are kept as less trusted.

**中文**：给 DeepSeek Harness 加上按项目分开的长期记忆。这次说过的话，下次新开会话会自动想起来。每个项目固定占 128 KB，记忆文件和检索都在本机，只有你亲手输入的内容才算你说的。提取事实时会把对话发给你选的模型，也可以用本地模型。

## Install

The plugin needs the MemKernel service, which is a separate Python program with two local models (about 1.3 GB).

1. Install MemKernel and its models: [instructions](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md#1-start-the-service). Use the links there; the `memkernel` package on PyPI is a different project.
2. Start the service and keep it running:

   ```bash
   export DEEPSEEK_API_KEY=...
   memkernel serve --provider deepseek
   ```

3. Install the plugin, then restart dsh:

   ```bash
   dsh plugin --profile web add dsh-memkernel
   ```

   Use `--profile headless` for `dsh headless`.

What leaves your computer, local providers, and troubleshooting: [docs/dsh.md](https://github.com/flufy3d/MemKernel/blob/main/docs/dsh.md).

Tested on Windows 11 with dsh 0.3.0-rc.4, 0.3.0-rc.5 and 0.4.0-alpha.1. dsh is a developer preview, so the plugin accepts 0.3.x and 0.4.x only.

## What it does

- **Recall**: each message you send adds up to eight matching memories to that step, once per message, in a `<memkernel-memory>` block marked as reference data.
- **Profile**: lasting facts and rules you stated become a system-prompt section.
- **Writing**: when a turn ends, your words, the reply and shortened tool output go to the service as separate trust levels (U, A, T). Recalled memory is not stored again.
- **`memory_recall`**: a tool the model can use to look up something else.
- **Failure**: if the service is down or slow, dsh continues without memory and prints one warning per outage.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `port` | `8849` | Port of `memkernel serve` on this computer |
| `dataDir` | the service's default | Folder with the service's token file |
| `timeoutMs` | `8000` | Longest wait for the service. A full recall with the Q8_0 models took about 4 seconds on a laptop CPU; a GPU is much faster |
| `maxRecalledItems` | `8` | Most memories added to one message (1 to 20) |
| `maxToolChars` | `4000` | Most characters of tool output remembered per turn; `0` for none |
| `trustClientPrompts` | `false` | Treat prompts from SDK and ACP clients as typed by the user |

## Whose words count as yours

dsh gives user-role messages a `source`, but several plugins write `{ kind: 'user' }` for text no person typed. The rules in [`src/trust.ts`](https://github.com/flufy3d/MemKernel/blob/main/integrations/dsh/src/trust.ts) are therefore strict:

- In a subagent session, nothing is yours: the parent model wrote the prompts.
- In the web UI, only messages with an `rpcId` are yours, which the browser's prompt call adds.
- In `dsh headless` and other local front ends, plain `user` messages are yours, unless an agent's shell tool started that dsh.
- Messages from another signed-in person are not yours.

All other user-role messages are skipped, not stored with less trust.

One gap remains: in `dsh headless`, a plugin that sends plain `user` messages cannot be told apart from you.

## Development

Node 24.22.3 or newer.

```bash
npm install --include=dev
npm run typecheck
npm test
```

The end-to-end check runs real dsh and the real service against a fake LLM, in a temporary folder and without API keys. It also needs pnpm and a Python with MemKernel installed:

```bash
npm install --prefix /tmp/dsh-app @deepseek-ai/dsh@latest
npm run e2e -- --dsh /tmp/dsh-app --python python
```

Set `MEMKERNEL_MODEL_DIR` if the GGUF models are not found, or `MEMKERNEL_RETRIEVAL_BACKEND=cpu_hash` to run without them. `--keep` keeps the folder with all captured LLM requests.
