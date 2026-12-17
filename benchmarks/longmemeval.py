"""LongMemEval-S benchmark adapter for MemKernel (same-backbone 4-arm evaluation).

Expected input format (standard `longmemeval_s.json` / `longmemeval-cleaned`):
  List of dicts with keys:
    - question_id: str
    - question_type: str (e.g. single-session-user, knowledge-update, temporal-reasoning, multi-session, abstention)
    - question: str
    - question_date: str (optional)
    - answer: str
    - haystack_dates: list[str]
    - haystack_sessions: list[list[{"role": "user"|"assistant", "content": str}]]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable, Optional

from memkernel import common as C
from memkernel.config import MemKernelConfig, StoreConfig
from memkernel.embed import build_retrieval_stack
from memkernel.llm import build_llm_client
from memkernel.session import ARMS, MemKernelSession


def _session_pairs(session_msgs: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Group OpenAI-style role/content turns into (user, assistant) pairs."""
    pairs: list[tuple[str, str]] = []
    cur_u = ""
    for m in session_msgs:
        role = str(m.get("role", "")).lower()
        txt = str(m.get("content", "")).strip()
        if role == "user":
            if cur_u:
                pairs.append((cur_u, ""))
            cur_u = txt
        elif role == "assistant":
            pairs.append((cur_u, txt))
            cur_u = ""
    if cur_u:
        pairs.append((cur_u, ""))
    return pairs


def evaluate_longmemeval_item(
    item: dict[str, Any],
    cfg: MemKernelConfig,
    llm,
    tok,
    emb,
    rr,
    *,
    arm: str = "memkernel",
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
) -> dict[str, Any]:
    """Run one LongMemEval question from scratch in an isolated session."""
    scfg = MemKernelConfig.from_dict(cfg.to_dict())
    scfg.session.arm = arm
    if not scfg.session.model:
        scfg.session.model = scfg.llm.model

    sess = MemKernelSession(
        llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"lme-{item.get('question_id', 'item')}",
    )

    sessions = item.get("haystack_sessions") or []
    dates = item.get("haystack_dates") or []
    for day_idx, s_msgs in enumerate(sessions, start=1):
        d_str = str(dates[day_idx - 1]) if day_idx - 1 < len(dates) else f"session-{day_idx}"
        pairs = _session_pairs(s_msgs)
        for p_idx, (u, a) in enumerate(pairs):
            u_tagged = f"[{d_str}] {u}" if (p_idx == 0 and d_str and u) else u
            sess.ingest_turn(u_tagged, assistant=a, day=day_idx, sleep_on_day_change=False)
        if day_idx < len(sessions):
            # Defer LLM sleep consolidation to auto_sleep (high pressure) + single end_session() sweep
            sess.advance_day(day_idx + 1, consolidate=False)
    sess.end_session()

    q_date = str(item.get("question_date") or "").strip()
    q_text = str(item.get("question") or "")
    prompt_q = f"[Current date: {q_date}] {q_text}" if q_date else q_text
    res = sess.answer_probe(prompt_q, tag=f"lme_{arm}")

    gold = str(item.get("answer") or "")
    if judge_fn is not None:
        correct = bool(judge_fn(q_text, gold, res.reply))
    else:
        correct = bool(gold) and (C.norm_key(gold) in C.norm_key(res.reply))

    return {
        "question_id": item.get("question_id"),
        "question_type": item.get("question_type", "unknown"),
        "arm": arm,
        "correct": correct,
        "prediction": res.reply,
        "gold": gold,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "latency_ms": round(res.latency_ms, 1),
        "n_recalled": len(res.recalled),
        "usage": sess.inspect_state().get("usage"),
    }


def run_longmemeval(
    items: list[dict[str, Any]],
    cfg: MemKernelConfig,
    *,
    arm: str = "memkernel",
    limit: Optional[int] = None,
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
    lazy_retrieval: bool = False,
) -> dict[str, Any]:
    llm = build_llm_client(cfg.llm)
    tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=lazy_retrieval)
    subset = items[:limit] if limit else items
    rows = [
        evaluate_longmemeval_item(it, cfg, llm, tok, emb, rr, arm=arm, judge_fn=judge_fn)
        for it in subset
    ]
    by_type: dict[str, list[bool]] = {}
    for r in rows:
        by_type.setdefault(str(r["question_type"]), []).append(bool(r["correct"]))
    return {
        "benchmark": "LongMemEval",
        "arm": arm,
        "capacity_kb": cfg.store.capacity_kb,
        "model": cfg.llm.model,
        "n_questions": len(rows),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
        "by_type": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())},
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / max(1, len(rows)), 1),
        "llm_stats": llm.stats(),
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LongMemEval-S with MemKernel")
    ap.add_argument("--data", required=True, help="Path to longmemeval_s.json or .jsonl")
    ap.add_argument("--config", default=None, help="Path to MemKernel JSON/YAML config")
    ap.add_argument("--arm", choices=ARMS, default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="runs/longmemeval.json")
    args = ap.parse_args()

    p = Path(args.data)
    items = C.read_jsonl(p) if p.suffix == ".jsonl" else json.loads(p.read_text(encoding="utf-8"))
    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(args.capacity_kb)
    cfg.apply_env_overrides()
    if args.capacity_kb:
        cfg.store = StoreConfig(capacity_kb=args.capacity_kb)

    rep = run_longmemeval(items, cfg, arm=args.arm, limit=args.limit)
    C.write_json(args.out, rep)
    C.log(f"LongMemEval ({args.arm}, {cfg.store.capacity_kb}KB): acc={rep['accuracy']:.4f}, mean_ptok={rep['mean_prompt_tokens']} -> {args.out}")


if __name__ == "__main__":
    main()
