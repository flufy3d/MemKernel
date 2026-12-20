"""SWE-Bench-CL Continual Learning Harness: Manager (MemKernel) + Controlled-Variable Coding Worker.

Controlled-Variable Protocol:
- All arms (`nomem`, `lru_rag`, `memkernel`) run the EXACT SAME ephemeral Coding Worker
  (identical model, tools, `max_steps`, output/context limits, and Docker unit-test grading).
- Only the cross-issue persistent memory layer changes via MemKernel's two Ring-0 <-> Ring-3 syscalls:
    1. `build_subagent_brief(task)` — read-only constraints & recalled pitfalls checkout
    2. `ingest_subagent_report(task, report)` — isolated `src=T` writeback protected by `U > T > A`
- Supports official `SWE-Bench-CL-Curriculum.json` chronological repository streams, per-issue JSONL
  checkpointing, `.npz` Manager state snapshots, and OpenCode Go QuotaGuard.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import (
    CheckpointStore,
    QuotaGuard,
    flush_retrieval,
    override_capacity_kb,
    summarize_audit_log,
)
from benchmarks.swebench_worker import (
    ControlledCodingWorker,
    DockerContainerExecutor,
    UdockerContainerExecutor,
    WorkerOutcome,
)
from memkernel import common as C
from memkernel.config import MemKernelConfig
from memkernel.embed import build_retrieval_stack
from memkernel.llm import build_llm_client
from memkernel.session import MemKernelSession, SubagentBrief


def load_swebench_cl_curriculum(
    path: Path | str,
    *,
    repos: Optional[list[str]] = None,
    max_per_repo: Optional[int] = None,
    total_limit: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Flatten official SWE-Bench-CL-Curriculum.json into chronologically ordered issue dicts."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    wanted = {r.lower() for r in repos} if repos else None
    issues: list[dict[str, Any]] = []
    for seq in raw.get("sequences") or []:
        repo = str(seq.get("repo") or "")
        if wanted is not None and repo.lower() not in wanted:
            continue
        tasks = list(seq.get("tasks") or [])
        if max_per_repo is not None:
            tasks = tasks[: int(max_per_repo)]
        for t in tasks:
            meta = t.get("metadata") or {}
            task = t.get("task") or {}
            ev = t.get("evaluation") or {}
            cl = t.get("continual_learning") or {}
            issues.append({
                "instance_id": str(meta.get("instance_id") or ""),
                "repo": str(meta.get("repo") or repo),
                "base_commit": str(meta.get("base_commit") or ""),
                "created_at": str(meta.get("created_at") or ""),
                "difficulty": str(meta.get("difficulty") or ""),
                # Strictly exclude hints_text to preserve standard SWE-bench fairness
                "problem_statement": str(task.get("problem_statement") or ""),
                "test_patch": str(ev.get("test_patch") or ""),
                "FAIL_TO_PASS": list(ev.get("FAIL_TO_PASS") or []),
                "PASS_TO_PASS": list(ev.get("PASS_TO_PASS") or []),
                "sequence_position": int(cl.get("sequence_position") or 0),
                "dependencies": list(cl.get("dependencies") or []),
                "gold_modified_files": list(cl.get("modified_files") or []),
            })
    if total_limit is not None:
        issues = issues[: int(total_limit)]
    return issues


def default_llm_worker(llm, model: Optional[str] = None) -> Callable[[dict[str, Any], SubagentBrief], WorkerOutcome]:
    """Reference single-shot worker callback (for offline smoke tests; use Docker worker for real grading)."""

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
            n_steps=1,
        )

    return _run


def summarize_swebench_rows(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    capacity_kb: int,
    model: str,
    manager_state: Optional[dict[str, Any]] = None,
    llm_stats: Optional[dict[str, Any]] = None,
    worker_llm_stats: Optional[dict[str, Any]] = None,
    quota_history: Optional[list[dict[str, Any]]] = None,
    repo_rules_seeded: int = 0,
    repo_rules_preserved: Optional[int] = None,
) -> dict[str, Any]:
    n = max(1, len(rows))
    half = max(1, len(rows) // 2)
    early_rows = rows[:half]
    late_rows = rows[half:] if len(rows) > 1 else rows
    early_acc = sum(1 for r in early_rows if r["resolved"]) / max(1, len(early_rows))
    late_acc = sum(1 for r in late_rows if r["resolved"]) / max(1, len(late_rows))

    dep_rows = [r for r in rows if r.get("has_dependencies")]
    non_dep_rows = [r for r in rows if not r.get("has_dependencies")]

    by_repo: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_repo.setdefault(str(r.get("repo") or "repo"), []).append(r)

    counters = (manager_state or {}).get("counters") or {}
    return {
        "benchmark": "SWE-Bench-CL",
        "arm": arm,
        "capacity_kb": capacity_kb,
        "model": model,
        "n_issues": len(rows),
        "resolved_rate": round(sum(1 for r in rows if r["resolved"]) / n, 4),
        "early_half_rate": round(early_acc, 4),
        "late_half_rate": round(late_acc, 4),
        "forward_transfer_delta": round(late_acc - early_acc, 4),
        "dep_tasks_resolved_rate": round(sum(1 for r in dep_rows if r["resolved"]) / len(dep_rows), 4) if dep_rows else 0.0,
        "dep_tasks_count": len(dep_rows),
        "non_dep_tasks_resolved_rate": round(sum(1 for r in non_dep_rows if r["resolved"]) / len(non_dep_rows), 4) if non_dep_rows else 0.0,
        "by_repo": {
            rp: {
                "n": len(rs),
                "resolved_rate": round(sum(1 for x in rs if x["resolved"]) / len(rs), 4),
                "mean_steps": round(sum(int(x.get("n_steps", 0)) for x in rs) / len(rs), 2),
                "mean_worker_prompt_tokens": round(sum(int(x.get("worker_prompt_tokens", 0)) for x in rs) / len(rs), 1),
            }
            for rp, rs in sorted(by_repo.items())
        },
        "mean_steps": round(sum(int(r.get("n_steps", 0)) for r in rows) / n, 2),
        "early_mean_steps": round(sum(int(r.get("n_steps", 0)) for r in early_rows) / max(1, len(early_rows)), 2),
        "late_mean_steps": round(sum(int(r.get("n_steps", 0)) for r in late_rows) / max(1, len(late_rows)), 2),
        "mean_worker_prompt_tokens": round(sum(int(r.get("worker_prompt_tokens", 0)) for r in rows) / n, 1),
        "mean_worker_completion_tokens": round(sum(int(r.get("worker_completion_tokens", 0)) for r in rows) / n, 1),
        "total_worker_prompt_tokens": sum(int(r.get("worker_prompt_tokens", 0)) for r in rows),
        "total_worker_completion_tokens": sum(int(r.get("worker_completion_tokens", 0)) for r in rows),
        "manager_lock_blocks": int(counters.get("lock_blocks", 0) or 0),
        "manager_evictions": int(counters.get("evictions", 0) or 0),
        "total_fabricated_rejected": sum(int(r.get("fabricated_rejected", 0) or 0) for r in rows),
        "repo_rules_seeded": int(repo_rules_seeded),
        "repo_rules_preserved": repo_rules_preserved,
        "wall_time_s": C.summarize([float(r.get("wall_time_s", 0.0)) for r in rows], nd=2),
        "manager_state": manager_state,
        "llm_stats": llm_stats or {},
        "worker_llm_stats": worker_llm_stats or {},
        "quota_history": quota_history or [],
        "results": rows,
    }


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
    checkpoint_path: Optional[Path | str] = None,
    snapshot_path: Optional[Path | str] = None,
    patch_dir: Optional[Path | str] = None,
    enable_quota_guard: bool = False,
    rolling_pause_pct: float = 80.0,
    quota_check_every: int = 3,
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
    checkpoint = CheckpointStore(checkpoint_path, lambda r: str(r.get("instance_id"))) if checkpoint_path else None
    snap_p = Path(snapshot_path) if snapshot_path else None
    p_dir = Path(patch_dir) if patch_dir else None
    qguard = QuotaGuard(llm, rolling_pause_pct=rolling_pause_pct, enabled=enable_quota_guard)

    sess = MemKernelSession(
        llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"swebench-cl-{arm}",
    )

    # Restore exact continual-learning Manager snapshot if resuming mid-stream
    restored = False
    if snap_p is not None and snap_p.exists() and arm == "memkernel":
        sess.load(snap_p)
        restored = True
        C.log(f"[SWE-Bench-CL/{arm}] Restored Manager snapshot from {snap_p}")

    # Seed user-level architectural rules fairly across arms (caller_system for stateless/lru, src=U core for memkernel)
    if repo_rules and not restored:
        if sess.store is not None:
            for rule in repo_rules:
                sess.store.write_item(rule, src="U", owner="user", tier="core", entities=["repo", "user"])
        else:
            rule_block = "Repository rules:\n" + "\n".join(f"- {r}" for r in repo_rules)
            sess.cfg.caller_system = (sess.cfg.caller_system + "\n\n" + rule_block).strip()

    rows: list[dict[str, Any]] = []
    n_new = 0
    try:
        if enable_quota_guard:
            qguard.check_and_wait(f"swebench/{arm} preflight", on_pause=lambda: flush_retrieval(emb, rr))
        for idx, issue in enumerate(issues, start=1):
            iid = str(issue.get("instance_id") or f"issue-{idx}")
            repo = str(issue.get("repo") or "repo")

            if checkpoint is not None and checkpoint.has(iid):
                prev_row = checkpoint.get(iid)
                assert prev_row is not None
                # For non-.npz stateful arms (lru_rag, full_context), deterministically replay prior summary on resume
                prev_sum = str(prev_row.get("summary") or "").strip()
                if arm in ("lru_rag", "full_context") and prev_sum and prev_sum != "No summary produced.":
                    sess.ingest_subagent_report(
                        task=f"{repo} {iid}",
                        report=f"Issue {iid} ({'RESOLVED' if prev_row['resolved'] else 'UNRESOLVED'}): {prev_sum}",
                        day=idx,
                    )
                rows.append(prev_row)
                continue

            statement = str(issue.get("problem_statement") or "")
            task_desc = f"[{repo} / {iid}] {statement}"

            brief = sess.build_subagent_brief(
                task_desc,
                include_profile=True,
                max_recalled=scfg.session.max_recalled_items,
                token_budget=brief_token_budget,
            )
            outcome = worker(issue, brief)

            # Ingest worker findings strictly via isolated [T] channel (never overrides src=U repo rules).
            # Skip empty fallback stubs identically across all arms to avoid polluting continual memory.
            clean_summary = (outcome.summary or "").strip()
            if clean_summary and clean_summary != "No summary produced.":
                ing = sess.ingest_subagent_report(
                    task=f"{repo} {iid}",
                    report=f"Issue {iid} ({'RESOLVED' if outcome.resolved else 'UNRESOLVED'}): {clean_summary}",
                    day=idx,
                )
            else:
                ing = {"fact_ids": [], "chunk_ids": [], "fabricated_rejected": 0}
            if sleep_every > 0 and (idx % sleep_every == 0):
                sess.sleep_now(advance_day=False, flush_window=False)

            if p_dir is not None and outcome.patch:
                p_dir.mkdir(parents=True, exist_ok=True)
                (p_dir / f"{iid}.patch").write_text(outcome.patch, encoding="utf-8")

            row = {
                "step": idx,
                "instance_id": iid,
                "repo": repo,
                "difficulty": str(issue.get("difficulty") or ""),
                "has_dependencies": bool(issue.get("dependencies")),
                "resolved": bool(outcome.resolved),
                "patch_applied": bool(outcome.patch_applied),
                "f2p_passed": outcome.f2p_passed,
                "f2p_total": outcome.f2p_total,
                "p2p_passed": outcome.p2p_passed,
                "p2p_total": outcome.p2p_total,
                "n_steps": outcome.n_steps,
                "tool_calls_count": outcome.tool_calls_count,
                "wall_time_s": outcome.wall_time_s,
                "recalled_for_brief": len(brief.recalled_items),
                "ingested_facts": len(ing.get("fact_ids") or []),
                "fabricated_rejected": int(ing.get("fabricated_rejected", 0) or 0),
                "worker_prompt_tokens": outcome.worker_prompt_tokens,
                "worker_completion_tokens": outcome.worker_completion_tokens,
                "eval_log": outcome.eval_log[:500],
                "summary": outcome.summary[:1200],
            }
            if checkpoint is not None:
                checkpoint.append(row)
            if snap_p is not None and arm == "memkernel":
                sess.save(snap_p)
            rows.append(row)
            n_new += 1

            C.log(
                f"[SWE-Bench-CL/{arm}] {idx}/{len(issues)} {iid}: resolved={row['resolved']} "
                f"steps={row['n_steps']} recalled={row['recalled_for_brief']} "
                f"w_ptok={row['worker_prompt_tokens']} time={row['wall_time_s']}s"
            )
            if enable_quota_guard and quota_check_every > 0 and (n_new % quota_check_every == 0):
                flush_retrieval(emb, rr)
                qguard.check_and_wait(
                    f"swebench/{arm} {idx}/{len(issues)}",
                    on_pause=lambda: flush_retrieval(emb, rr),
                )
        if enable_quota_guard and n_new > 0:
            qguard.check_and_wait(f"swebench/{arm} done", on_pause=lambda: flush_retrieval(emb, rr))
    finally:
        flush_retrieval(emb, rr)

    rules_preserved: Optional[int] = None
    if repo_rules:
        if sess.store is not None:
            active_u = [it["text"] for it in sess.store.active_items(include_history=False) if it.get("src") == "U"]
            rules_preserved = sum(1 for r in repo_rules if any(r in txt for txt in active_u))
        else:
            rules_preserved = sum(1 for r in repo_rules if r in (sess.cfg.caller_system or ""))

    worker_llm_stats: Optional[dict[str, Any]] = None
    w_llm = getattr(worker, "llm", None)
    if w_llm is not None and w_llm is not llm and hasattr(w_llm, "stats"):
        worker_llm_stats = w_llm.stats()

    return summarize_swebench_rows(
        rows,
        arm=arm,
        capacity_kb=scfg.store.capacity_kb,
        model=scfg.llm.model,
        manager_state=sess.inspect_state().get("usage"),
        llm_stats=llm.stats(),
        worker_llm_stats=worker_llm_stats,
        quota_history=qguard.history,
        repo_rules_seeded=len(repo_rules or []),
        repo_rules_preserved=rules_preserved,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run SWE-Bench-CL Manager+Worker harness with MemKernel")
    ap.add_argument("--data", default=None, help="Path to chronological SWE-Bench-CL JSONL stream")
    ap.add_argument("--curriculum", default=None, help="Path to official SWE-Bench-CL-Curriculum.json")
    ap.add_argument("--repos", nargs="+", default=None, help="Filter repos when using --curriculum")
    ap.add_argument("--max-per-repo", type=int, default=None)
    ap.add_argument("--total-limit", type=int, default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", choices=("memkernel", "lru_rag", "full_context", "nomem"), default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=None)
    ap.add_argument("--worker", choices=("docker", "udocker", "single_shot"), default="docker")
    ap.add_argument("--udocker-execmode", default=None, help="Optional udocker execmode (e.g. P1, P2)")
    ap.add_argument("--no-reuse-containers", action="store_true", help="Recreate udocker container per issue/eval instead of resetting in-place")
    ap.add_argument("--repo-rule", action="append", default=[], help="Repeatable verified src=U repo rule seeded fairly across arms")
    ap.add_argument("--max-steps", type=int, default=20)
    ap.add_argument("--worker-reasoning-effort", default=None, help="Optional reasoning_effort override for ControlledCodingWorker steps (identical across all arms)")
    ap.add_argument("--worker-max-tokens", type=int, default=1024, help="max_tokens per ControlledCodingWorker step")
    ap.add_argument("--sleep-every", type=int, default=8)
    ap.add_argument("--brief-token-budget", type=int, default=640)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--rolling-pause-pct", type=float, default=80.0)
    ap.add_argument("--quota-check-every", type=int, default=3)
    ap.add_argument("--no-quota-guard", action="store_true")
    ap.add_argument("--out", default="runs/swebench_cl.json")
    args = ap.parse_args()

    if args.curriculum:
        issues = load_swebench_cl_curriculum(
            args.curriculum,
            repos=args.repos,
            max_per_repo=args.max_per_repo,
            total_limit=args.total_limit,
        )
    elif args.data:
        issues = C.read_jsonl(Path(args.data))
    else:
        raise SystemExit("Either --curriculum or --data is required.")

    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(args.capacity_kb or 128)
    cfg.apply_env_overrides()
    override_capacity_kb(cfg, args.capacity_kb)

    out_p = Path(args.out)
    ckpt_p = Path(args.checkpoint) if args.checkpoint else out_p.with_suffix(".jsonl")
    snap_p = out_p.with_suffix(".npz")
    patch_d = out_p.parent / f"{out_p.stem}_patches"

    worker_fn = None
    if args.worker in ("docker", "udocker"):
        llm_worker = build_llm_client(cfg.llm)
        if args.worker == "docker":
            executor = DockerContainerExecutor()
        else:
            executor = UdockerContainerExecutor(
                execmode=args.udocker_execmode,
                reuse_containers=(not args.no_reuse_containers),
            )
        worker_fn = ControlledCodingWorker(
            llm_worker,
            executor,
            model=cfg.llm.model,
            max_steps=args.max_steps,
            max_tokens_per_step=args.worker_max_tokens,
            reasoning_effort=args.worker_reasoning_effort,
        )

    rep = run_swebench_cl_stream(
        issues,
        cfg,
        arm=args.arm,
        worker_fn=worker_fn,
        repo_rules=list(args.repo_rule or []) or None,
        sleep_every=args.sleep_every,
        brief_token_budget=args.brief_token_budget,
        lazy_retrieval=(args.arm in ("nomem", "full_context")),
        checkpoint_path=ckpt_p,
        snapshot_path=snap_p if args.arm == "memkernel" else None,
        patch_dir=patch_d,
        enable_quota_guard=(not args.no_quota_guard) and bool(cfg.llm.usage_url),
        rolling_pause_pct=args.rolling_pause_pct,
        quota_check_every=args.quota_check_every,
    )
    if cfg.llm.audit_path:
        rep["billing_audit"] = summarize_audit_log(cfg.llm.audit_path)
    C.write_json(out_p, rep)
    C.log(
        f"SWE-Bench-CL ({args.arm}, {cfg.store.capacity_kb}KB, n={rep['n_issues']}): "
        f"resolved={rep['resolved_rate']:.4f}, forward_transfer={rep['forward_transfer_delta']:+.4f}, "
        f"mean_steps={rep['mean_steps']} -> {out_p}"
    )


if __name__ == "__main__":
    main()
