# dsh-memkernel

Long-term memory for [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness), kept by a [MemKernel](https://github.com/flufy3d/MemKernel) service on your computer. Setup, privacy and troubleshooting are in [docs/dsh.md](../../docs/dsh.md).

Tested with dsh 0.3.0-rc.4. The plugin declares `engines.dsh` `>=0.3.0-rc.4 <0.4.0-0`.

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
| `timeoutMs` | `2000` | Longest wait for the service |
| `maxRecalledItems` | `8` | Most memories added to one message (1 to 20) |
| `maxToolChars` | `4000` | Most characters of tool output remembered per turn; `0` for none |
| `trustClientPrompts` | `false` | Treat prompts from SDK and ACP clients as typed by the user |

## Whose words count as yours

dsh gives user-role messages a `source`, but several plugins write `{ kind: 'user' }` for text no person typed. The rules in [`src/trust.ts`](src/trust.ts) are therefore strict:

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
npm install --prefix /tmp/dsh-app @deepseek-ai/dsh@0.3.0-rc.4
npm run e2e -- --dsh /tmp/dsh-app --python python
```

Set `MEMKERNEL_MODEL_DIR` if the GGUF models are not found, or `MEMKERNEL_RETRIEVAL_BACKEND=cpu_hash` to run without them. `--keep` keeps the folder with all captured LLM requests.
