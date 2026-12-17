"""LoCoMo (Long-Context Conversational Memory) benchmark adapter for MemKernel.

Expected input format (standard `locomo10.json`):
  List of dialogue dicts containing:
    - sample_id: str
    - conversation: dict with `session_1`, `session_1_date_time`, `session_2`, ...
      where each session is a list of `{"speaker": str, "text": str}` turns
    - qa: list of `{"question": str, "answer": str|int, "category": int}`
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


def _iter_locomo_sessions(conv: dict[str, Any]) -> list[tuple[int, str, list[dict[str, Any]]]]:
    out = []
    idx = 1
    while f"session_{idx}" in conv:
        dt = str(conv.get(f"session_{idx}_date_time") or f"session-{idx}")
        turns = list(conv.get(f"session_{idx}") or [])
        out.append((idx, dt, turns))
        idx += 1
    return out


def evaluate_locomo_dialogue(
    sample: dict[str, Any],
    cfg: MemKernelConfig,
    llm,
    tok,
    emb,
    rr,
    *,
    arm: str = "memkernel",
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
) -> list[dict[str, Any]]:
    scfg = MemKernelConfig.from_dict(cfg.to_dict())
    scfg.session.arm = arm
    if not scfg.session.model:
        scfg.session.model = scfg.llm.model

    sess = MemKernelSession(
        llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"locomo-{sample.get('sample_id', 's0')}",
    )
    conv = sample.get("conversation") or {}
    sessions = _iter_locomo_sessions(conv)
    for day_idx, dt, turns in sessions:
        for i in range(0, len(turns), 2):
            t0 = turns[i]
            t1 = turns[i + 1] if i + 1 < len(turns) else None
            u = f"{t0.get('speaker', 'SpeakerA')}: {t0.get('text', '')}"
            if i == 0 and dt:
                u = f"[{dt}] {u}"
            a = f"{t1.get('speaker', 'SpeakerB')}: {t1.get('text', '')}" if t1 else ""
            sess.ingest_turn(u, assistant=a, day=day_idx, sleep_on_day_change=False)
        if day_idx < len(sessions):
            sess.advance_day(day_idx + 1, consolidate=False)
    sess.end_session()

    rows = []
    for qi, qa in enumerate(sample.get("qa") or []):
        q = str(qa.get("question") or "")
        gold = str(qa.get("answer") or "")
        res = sess.answer_probe(q, tag=f"locomo_{arm}")
        correct = bool(judge_fn(q, gold, res.reply)) if judge_fn else (bool(gold) and C.norm_key(gold) in C.norm_key(res.reply))
        rows.append({
            "sample_id": sample.get("sample_id"),
            "qa_idx": qi,
            "category": qa.get("category"),
            "arm": arm,
            "correct": correct,
            "prediction": res.reply,
            "gold": gold,
            "prompt_tokens": res.prompt_tokens,
            "latency_ms": round(res.latency_ms, 1),
            "n_recalled": len(res.recalled),
        })
    return rows


def run_locomo(
    samples: list[dict[str, Any]],
    cfg: MemKernelConfig,
    *,
    arm: str = "memkernel",
    limit: Optional[int] = None,
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
    lazy_retrieval: bool = False,
) -> dict[str, Any]:
    llm = build_llm_client(cfg.llm)
    tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=lazy_retrieval)
    subset = samples[:limit] if limit else samples
    rows: list[dict[str, Any]] = []
    for s in subset:
        rows.extend(evaluate_locomo_dialogue(s, cfg, llm, tok, emb, rr, arm=arm, judge_fn=judge_fn))
    by_cat: dict[str, list[bool]] = {}
    for r in rows:
        by_cat.setdefault(str(r.get("category")), []).append(bool(r["correct"]))
    return {
        "benchmark": "LoCoMo",
        "arm": arm,
        "capacity_kb": cfg.store.capacity_kb,
        "model": cfg.llm.model,
        "n_questions": len(rows),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / max(1, len(rows)), 4),
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())},
        "mean_prompt_tokens": round(sum(r["prompt_tokens"] for r in rows) / max(1, len(rows)), 1),
        "llm_stats": llm.stats(),
        "results": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LoCoMo with MemKernel")
    ap.add_argument("--data", required=True, help="Path to locomo10.json")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", choices=ARMS, default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=128)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default="runs/locomo.json")
    args = ap.parse_args()

    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))
    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(args.capacity_kb)
    cfg.apply_env_overrides()
    if args.capacity_kb:
        cfg.store = StoreConfig(capacity_kb=args.capacity_kb)

    rep = run_locomo(samples, cfg, arm=args.arm, limit=args.limit)
    C.write_json(args.out, rep)
    C.log(f"LoCoMo ({args.arm}, {cfg.store.capacity_kb}KB): acc={rep['accuracy']:.4f}, mean_ptok={rep['mean_prompt_tokens']} -> {args.out}")


if __name__ == "__main__":
    main()
