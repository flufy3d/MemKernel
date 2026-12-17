"""SWE-Bench-CL Continual Learning Harness: Manager (MemKernel) + Ephemeral 1M Worker.

Demonstrates MemKernel's Manager + Worker architecture on chronologically ordered repository issues:
  1. Manager (MemKernelSession) retrieves repo constraints, known pitfalls, and prior fixes
     via `build_subagent_brief(issue)` (~32 ms local rerank).
  2. An ephemeral full-context Worker subagent solves the single issue with full repo access and is
     discarded immediately after (never hits 85% compaction cliffs).
  3. The Worker's concise verified summary (root cause, modified files, test command, pitfalls) is
     ingested back into the Manager strictly through the isolated `src=T` channel (`ingest_subagent_report`),
     so untrusted code/logs can NEVER override user-set architectural rules (`U > T > A`).
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from memkernel import common as C
from memkernel.config import MemKernelConfig, StoreConfig
from memkernel.embed import build_retrieval_stack
from memkernel.llm import build_llm_client
from memkernel.session import MemKernelSession, SubagentBrief


@dataclass
class WorkerOutcome:
    resolved: bool
    summary: str
    worker_prompt_tokens: int = 0
    worker_completion_tokens: int = 0
    patch: str = ""


def default_llm_worker(llm, model: Optional[str] = None) -> Callable[[dict[str, Any], SubagentBrief], WorkerOutcome]:
    """Reference single-shot worker callback (replace with your Docker/OpenHands/SWE-agent executor)."""

    def _run(issue: dict[str, Any], brief: SubagentBrief) -> WorkerOutcome:
        msgs = [
            {
                "role": "system",
                "content": (
                    "You are an ephemeral full-context software engineering worker.\n"
                    "Follow the Manager's verified repository constraints strictly. "
                    "Return a concise technical summary: root cause, files to change, and test command.\n\n"
                    + brief.system_constraints
                ).strip(),
            },
            {"role": "user", "content": brief.as_prompt()},
        ]
        resp = llm.chat(msgs, model=model, max_tokens=768, temperature=0.0, tag="swebench_worker")
        gold_hint = str(issue.get("expected_keyword") or "")
        resolved = bool(gold_hint) and (gold_hint.lower() in resp.content.lower())
        return WorkerOutcome(
            resolved=resolved,
            summary=resp.content,
            worker_prompt_tokens=resp.prompt_tokens,
            worker_completion_tokens=resp.completion_tokens,
        )

    return _run


def run_swebench_cl_stream(
    issues: list[dict[str, Any]],
    cfg: MemKernelConfig,
    *,
    arm: str = "memkernel",
    worker_fn: Optional[Callable[[dict[str, Any], SubagentBrief], WorkerOutcome]] = None,
    repo_rules: Optional[list[str]] = None,
    sleep_every: int = 8,
    brief_token_budget: int = 640,
    lazy_retrieval: bool = False,
) -> dict[str, Any]:
    """Run a chronologically ordered sequence of issues under a controlled-variable worker protocol.

    All arms (`memkernel`, `lru_rag`, `nomem` stateless) share the EXACT SAME `worker_fn`;
    only the cross-issue persistent memory layer changes.
    """
    scfg = MemKernelConfig.from_dict(cfg.to_dict())
    scfg.session.arm = arm
    if not scfg.session.model:
        scfg.session.model = scfg.llm.model

    llm = build_llm_client(scfg.llm)
    tok, emb, rr = build_retrieval_stack(scfg.retrieval, lazy=lazy_retrieval)
    worker = worker_fn or default_llm_worker(llm, model=scfg.llm.model)

    sess = MemKernelSession(
        llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"swebench-cl-{arm}",
    )

    # Seed user-level architectural rules fairly across arms (caller_system for stateless, src=U core for memkernel)
    if repo_rules:
        if sess.store is not None:
            for rule in repo_rules:
                sess.store.write_item(rule, src="U", owner="user", tier="core", entities=["repo", "user"])
        else:
            rule_block = "Repository rules:\n" + "\n".join(f"- {r}" for r in repo_rules)
            sess.cfg.caller_system = (sess.cfg.caller_system + "\n\n" + rule_block).strip()

    rows = []
    for idx, issue in enumerate(issues, start=1):
        iid = str(issue.get("instance_id") or f"issue-{idx}")
        repo = str(issue.get("repo") or "repo")
        statement = str(issue.get("problem_statement") or "")
        task_desc = f"[{repo} / {iid}] {statement}"

        brief = sess.build_subagent_brief(
            task_desc,
            include_profile=True,
            max_recalled=cfg.session.max_recalled_items,
            token_budget=brief_token_budget,
        )
        outcome = worker(issue, brief)

        # Ingest worker findings strictly via isolated [T] channel (never overrides src=U repo rules)
        ing = sess.ingest_subagent_report(
            task=f"{repo} {iid}",
            report=f"Issue {iid} ({'RESOLVED' if outcome.resolved else 'UNRESOLVED'}): {outcome.summary}",
            day=idx,
        )
        if sleep_every > 0 and (idx % sleep_every == 0):
            sess.sleep_now(advance_day=False, flush_window=False)

        rows.append({
            "step": idx,
            "instance_id": iid,
            "repo": repo,
            "resolved": bool(outcome.resolved),
            "recalled_for_brief": len(brief.recalled_items),
            "ingested_facts": len(ing.get("fact_ids") or []),
            "worker_prompt_tokens": outcome.worker_prompt_tokens,
            "worker_completion_tokens": outcome.worker_completion_tokens,
        })

    n = max(1, len(rows))
    half = max(1, len(rows) // 2)
    early_acc = sum(1 for r in rows[:half] if r["resolved"]) / half
    late_acc = sum(1 for r in rows[half:] if r["resolved"]) / max(1, len(rows) - half) if len(rows) > 1 else early_acc
    return {
        "benchmark": "SWE-Bench-CL",
        "arm": arm,
        "capacity_kb": scfg.store.capacity_kb,
        "model": scfg.llm.model,
        "n_issues": len(rows),
        "resolved_rate": round(sum(1 for r in rows if r["resolved"]) / n, 4),
        "early_half_rate": round(early_acc, 4),
        "late_half_rate": round(late_acc, 4),
        "forward_transfer_delta": round(late_acc - early_acc, 4),
        "mean_worker_prompt_tokens": round(sum(r["worker_prompt_tokens"] for r in rows) / n, 1),
        "manager_state": sess.inspect_state().get("usage"),
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SWE-Bench-CL Manager+Worker harness with MemKernel")
    ap.add_argument("--data", required=True, help="Path to chronological SWE-Bench-CL JSONL stream")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", choices=("memkernel", "lru_rag", "nomem"), default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=128)
    ap.add_argument("--sleep-every", type=int, default=8)
    ap.add_argument("--out", default="runs/swebench_cl.json")
    args = ap.parse_args()

    issues = C.read_jsonl(Path(args.data))
    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(args.capacity_kb)
    cfg.apply_env_overrides()
    if args.capacity_kb:
        cfg.store = StoreConfig(capacity_kb=args.capacity_kb)

    rep = run_swebench_cl_stream(issues, cfg, arm=args.arm, sleep_every=args.sleep_every)
    C.write_json(args.out, rep)
    C.log(
        f"SWE-Bench-CL ({args.arm}, {cfg.store.capacity_kb}KB): resolved={rep['resolved_rate']:.4f}, "
        f"forward_transfer={rep['forward_transfer_delta']:+.4f} -> {args.out}"
    )


if __name__ == "__main__":
    main()
