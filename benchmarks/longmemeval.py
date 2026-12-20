"""LongMemEval-S benchmark adapter for MemKernel (standalone single-agent 4-arm evaluation).

Fairness & Evaluation Protocol:
- Standalone MemKernel ONLY (zero subagents).
- Identical date-tagged haystack stream across all 4 arms (`nomem`, `lru_rag`, `full_context`, `memkernel`).
- Official xiaowu0162/LongMemEval `evaluate_qa.py` LLM-as-a-Judge templates for all 6 question types
  and `_abs` abstention items.
- Reproducible 5-ability uniform stratified pilot sampler (`--stratified-n 100 --seed 42`) covering
  single-session (user/assistant/preference), multi-session, temporal-reasoning, knowledge-update,
  and abstention (`_abs`) evenly, with seamless checkpoint reuse into the full 500-question run.
- Per-question JSONL checkpointing + OpenCode Go QuotaGuard (auto-pause at rolling >= 80%).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import random
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import (
    CheckpointStore,
    CountingLLMProxy,
    QuotaGuard,
    flush_retrieval,
    override_capacity_kb,
    serialize_retrieval_stack,
    summarize_audit_log,
)
from benchmarks.judges import LongMemEvalJudge
from memkernel import common as C
from memkernel.config import MemKernelConfig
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


def ability_bucket(item: dict[str, Any]) -> str:
    """Map a LongMemEval-S item to one of the 5 canonical LongMemEval abilities."""
    qid = str(item.get("question_id") or "")
    if "_abs" in qid:
        return "abstention"
    qt = str(item.get("question_type") or "unknown")
    if qt.startswith("single-session-"):
        return "single-session"
    return qt


def select_stratified_longmemeval(
    items: list[dict[str, Any]],
    n: int = 100,
    *,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select an exact reproducible 5-ability balanced stratified subset (e.g. 5 x 20 = 100)."""
    if n >= len(items):
        return list(items)
    rng = random.Random(int(seed))

    # Group non-abstention by question_type and abstention by underlying question_type
    non_abs_by_qt: dict[str, list[dict[str, Any]]] = {}
    abs_by_qt: dict[str, list[dict[str, Any]]] = {}
    for it in sorted(items, key=lambda x: str(x.get("question_id") or "")):
        qt = str(it.get("question_type") or "unknown")
        if "_abs" in str(it.get("question_id") or ""):
            abs_by_qt.setdefault(qt, []).append(it)
        else:
            non_abs_by_qt.setdefault(qt, []).append(it)

    per_bucket = n // 5
    rem = n - per_bucket * 5
    targets = {
        "single-session": per_bucket + (1 if rem > 0 else 0),
        "multi-session": per_bucket + (1 if rem > 1 else 0),
        "temporal-reasoning": per_bucket + (1 if rem > 2 else 0),
        "knowledge-update": per_bucket + (1 if rem > 3 else 0),
        "abstention": per_bucket,
    }

    def _sample_subgroups(groups: dict[str, list[dict[str, Any]]], k: int, proportional: bool) -> list[dict[str, Any]]:
        keys = sorted(groups.keys())
        if not keys or k <= 0:
            return []
        avail_total = sum(len(groups[gk]) for gk in keys)
        k = min(k, avail_total)
        quotas: dict[str, int] = {}
        if proportional:
            raw = {gk: k * len(groups[gk]) / avail_total for gk in keys}
            quotas = {gk: min(len(groups[gk]), int(raw[gk])) for gk in keys}
            left = k - sum(quotas.values())
            for gk in sorted(keys, key=lambda g: -(raw[g] - quotas[g])):
                if left <= 0:
                    break
                if quotas[gk] < len(groups[gk]):
                    quotas[gk] += 1
                    left -= 1
        else:
            base = k // len(keys)
            quotas = {gk: min(len(groups[gk]), base) for gk in keys}
            left = k - sum(quotas.values())
            for gk in sorted(keys, key=lambda g: -len(groups[g])):
                if left <= 0:
                    break
                if quotas[gk] < len(groups[gk]):
                    quotas[gk] += 1
                    left -= 1
        picked: list[dict[str, Any]] = []
        for gk in keys:
            pool = list(groups[gk])
            rng.shuffle(pool)
            picked.extend(pool[: quotas[gk]])
        return picked

    selected: list[dict[str, Any]] = []
    # 1. single-session balanced evenly across user / assistant / preference
    ss_groups = {k: v for k, v in non_abs_by_qt.items() if k.startswith("single-session-")}
    selected.extend(_sample_subgroups(ss_groups, targets["single-session"], proportional=False))

    # 2-4. multi-session, temporal-reasoning, knowledge-update
    for bk in ("multi-session", "temporal-reasoning", "knowledge-update"):
        pool = list(non_abs_by_qt.get(bk, []))
        rng.shuffle(pool)
        selected.extend(pool[: targets[bk]])

    # 5. abstention balanced proportionally across underlying question_types
    selected.extend(_sample_subgroups(abs_by_qt, targets["abstention"], proportional=True))

    # Backfill deterministically if any bucket had fewer items than target
    seen_ids = {str(x.get("question_id")) for x in selected}
    if len(selected) < n:
        leftover = [x for x in sorted(items, key=lambda it: str(it.get("question_id") or "")) if str(x.get("question_id")) not in seen_ids]
        rng.shuffle(leftover)
        selected.extend(leftover[: n - len(selected)])

    # Interleave across buckets so partial progress shows balanced telemetry immediately
    rng.shuffle(selected)
    return selected[:n]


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
    judge: Optional[LongMemEvalJudge] = None,
) -> dict[str, Any]:
    """Run one LongMemEval question from scratch in an isolated standalone session."""
    scfg = MemKernelConfig.from_dict(cfg.to_dict())
    scfg.session.arm = arm
    if not scfg.session.model:
        scfg.session.model = scfg.llm.model

    qid = str(item.get("question_id") or "item")
    qtype = str(item.get("question_type") or "unknown")
    is_abs = "_abs" in qid

    ing_llm = CountingLLMProxy(llm)
    sess = MemKernelSession(
        ing_llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"lme-{arm}-{qid}",
    )

    t0 = time.perf_counter()
    sessions = item.get("haystack_sessions") or []
    dates = item.get("haystack_dates") or []
    for day_idx, s_msgs in enumerate(sessions, start=1):
        d_str = str(dates[day_idx - 1]) if day_idx - 1 < len(dates) else f"session-{day_idx}"
        pairs = _session_pairs(s_msgs)
        for u, a in pairs:
            u_tagged = f"[{d_str}] {u}" if (d_str and u) else u
            sess.ingest_turn(u_tagged, assistant=a, day=day_idx, sleep_on_day_change=False)
        if day_idx < len(sessions):
            # Defer LLM sleep consolidation to auto_sleep (high pressure) + single end_session() sweep
            sess.advance_day(day_idx + 1, consolidate=False)
    sess.end_session()
    ingest_time_s = round(time.perf_counter() - t0, 2)
    ingest_delta = ing_llm.snapshot_delta()

    q_date = str(item.get("question_date") or "").strip()
    q_text = str(item.get("question") or "")
    prompt_q = f"[Current date: {q_date}] {q_text}" if q_date else q_text
    res = sess.answer_probe(prompt_q, tag=f"lme_{arm}")

    gold = str(item.get("answer") or "")
    judge_raw = ""
    judge_ptok = 0
    judge_ctok = 0
    if judge_fn is not None:
        correct = bool(judge_fn(q_text, gold, res.reply))
        judge_raw = "custom_fn"
    elif judge is not None:
        verdict = judge.grade(
            question_id=qid,
            question_type=qtype,
            question=q_text,
            gold=gold,
            prediction=res.reply,
        )
        correct = verdict.correct
        judge_raw = verdict.raw
        judge_ptok = verdict.prompt_tokens
        judge_ctok = verdict.completion_tokens
    else:
        correct = bool(gold) and (C.norm_key(gold) in C.norm_key(res.reply))
        judge_raw = "substring"

    return {
        "question_id": qid,
        "question_type": qtype,
        "is_abstention": is_abs,
        "ability_bucket": ability_bucket(item),
        "arm": arm,
        "correct": bool(correct),
        "question": q_text,
        "question_date": q_date,
        "prediction": res.reply,
        "gold": gold,
        "judge_raw": judge_raw,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "reasoning_tokens": int(getattr(res, "reasoning_tokens", 0) or 0),
        "cached_tokens": res.cached_tokens,
        "finish_reason": str(getattr(res, "finish_reason", "stop") or "stop"),
        "judge_prompt_tokens": judge_ptok,
        "judge_completion_tokens": judge_ctok,
        "latency_ms": round(res.latency_ms, 1),
        "ingest_time_s": ingest_time_s,
        "ingest_delta": ingest_delta,
        "from_cache": res.from_cache,
        "billing_source": res.billing_source,
        "cost": res.cost,
        "n_recalled": len(res.recalled),
        "usage": sess.inspect_state().get("usage"),
    }


def summarize_longmemeval_rows(
    rows: list[dict[str, Any]],
    *,
    arm: str,
    capacity_kb: int,
    model: str,
    reply_reasoning_effort: Optional[str] = None,
    reply_max_tokens: Optional[int] = None,
    llm_stats: Optional[dict[str, Any]] = None,
    retrieval_stats: Optional[dict[str, Any]] = None,
    quota_history: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    by_type: dict[str, list[bool]] = {}
    by_ability: dict[str, list[bool]] = {}
    abs_rows: list[bool] = []
    non_abs_rows: list[bool] = []
    pressures: list[float] = []
    evictions: list[int] = []
    used_bytes_list: list[int] = []

    for r in rows:
        ok = bool(r["correct"])
        qt = str(r.get("question_type", "unknown"))
        by_type.setdefault(qt, []).append(ok)
        ab = str(r.get("ability_bucket") or ("abstention" if r.get("is_abstention") else qt))
        by_ability.setdefault(ab, []).append(ok)
        if r.get("is_abstention"):
            abs_rows.append(ok)
        else:
            non_abs_rows.append(ok)
        u = r.get("usage")
        if isinstance(u, dict):
            if "pressure" in u:
                pressures.append(float(u["pressure"]))
            if isinstance(u.get("counters"), dict):
                evictions.append(int(u["counters"].get("evictions", 0)))
            if "layout_bytes" in u:
                used_bytes_list.append(int(u["layout_bytes"]))
            elif "used_bytes" in u:
                used_bytes_list.append(int(u["used_bytes"]))

    n = max(1, len(rows))
    ing_ptoks = [int((r.get("ingest_delta") or {}).get("prompt_tokens", 0)) for r in rows]
    ing_calls = [int((r.get("ingest_delta") or {}).get("live_calls", 0)) for r in rows]
    ing_times = [float(r.get("ingest_time_s", 0.0)) for r in rows]

    by_type_acc = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_type.items())}
    by_ability_acc = {k: round(sum(v) / len(v), 4) for k, v in sorted(by_ability.items())}
    return {
        "benchmark": "LongMemEval",
        "arm": arm,
        "capacity_kb": capacity_kb,
        "model": model,
        "reply_reasoning_effort": reply_reasoning_effort,
        "reply_max_tokens": reply_max_tokens,
        "n_questions": len(rows),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / n, 4),
        "macro_accuracy_by_type": round(sum(by_type_acc.values()) / max(1, len(by_type_acc)), 4),
        "macro_accuracy_by_ability": round(sum(by_ability_acc.values()) / max(1, len(by_ability_acc)), 4),
        "non_abstention_accuracy": round(sum(non_abs_rows) / max(1, len(non_abs_rows)), 4) if non_abs_rows else 0.0,
        "abstention_accuracy": round(sum(abs_rows) / max(1, len(abs_rows)), 4) if abs_rows else 0.0,
        "by_type": by_type_acc,
        "by_type_counts": {k: len(v) for k, v in sorted(by_type.items())},
        "by_ability": by_ability_acc,
        "by_ability_counts": {k: len(v) for k, v in sorted(by_ability.items())},
        "mean_prompt_tokens": round(sum(int(r.get("prompt_tokens", 0)) for r in rows) / n, 1),
        "mean_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in rows) / n, 1),
        "mean_reasoning_tokens": round(sum(int(r.get("reasoning_tokens", 0)) for r in rows) / n, 1),
        "mean_cached_tokens": round(sum(int(r.get("cached_tokens", 0)) for r in rows) / n, 1),
        "n_truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "mean_ingest_prompt_tokens": round(sum(ing_ptoks) / n, 1),
        "mean_ingest_live_calls": round(sum(ing_calls) / n, 2),
        "ingest_time_s": C.summarize(ing_times, nd=2),
        "probe_latency_ms": C.summarize([float(r.get("latency_ms", 0.0)) for r in rows], nd=1),
        "mean_recalled": round(sum(int(r.get("n_recalled", 0)) for r in rows) / n, 2),
        "storage_summary": {
            "pressure": C.summarize(pressures, nd=4) if pressures else {},
            "evictions": C.summarize(evictions, nd=1) if evictions else {},
            "bytes": C.summarize(used_bytes_list, nd=0) if used_bytes_list else {},
        },
        "llm_stats": llm_stats or {},
        "retrieval_stats": retrieval_stats or {},
        "quota_history": quota_history or [],
        "results": rows,
    }


def run_longmemeval(
    items: list[dict[str, Any]],
    cfg: MemKernelConfig,
    *,
    arm: str = "memkernel",
    limit: Optional[int] = None,
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
    use_official_judge: bool = False,
    lazy_retrieval: bool = False,
    checkpoint_path: Optional[Path | str] = None,
    enable_quota_guard: bool = False,
    rolling_pause_pct: float = 80.0,
    quota_check_every: int = 10,
    http_workers: int = 1,
) -> dict[str, Any]:
    llm = build_llm_client(cfg.llm)
    tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=lazy_retrieval)
    tok, emb, rr = serialize_retrieval_stack(tok, emb, rr)
    judge = LongMemEvalJudge(llm, model=cfg.llm.model) if (use_official_judge and judge_fn is None) else None
    checkpoint = CheckpointStore(checkpoint_path, lambda r: str(r.get("question_id"))) if checkpoint_path else None
    qguard = QuotaGuard(llm, rolling_pause_pct=rolling_pause_pct, enabled=enable_quota_guard)

    subset = items[:limit] if limit else items
    rows_by_qid: dict[str, dict[str, Any]] = {}
    pending: list[dict[str, Any]] = []
    for idx, it in enumerate(subset, start=1):
        qid = str(it.get("question_id") or f"q{idx}")
        if checkpoint is not None and checkpoint.has(qid):
            rows_by_qid[qid] = checkpoint.get(qid)  # type: ignore[assignment]
        else:
            pending.append(it)

    workers = max(1, int(http_workers))
    batch_sz = max(1, int(quota_check_every)) if quota_check_every > 0 else max(1, len(pending))
    n_new = 0
    try:
        if enable_quota_guard:
            qguard.check_and_wait(f"lme/{arm} preflight", on_pause=lambda: flush_retrieval(emb, rr))

        for start in range(0, len(pending), batch_sz):
            batch = pending[start:start + batch_sz]

            def _run_one(it_: dict[str, Any]) -> dict[str, Any]:
                return evaluate_longmemeval_item(
                    it_, cfg, llm, tok, emb, rr,
                    arm=arm, judge_fn=judge_fn, judge=judge,
                )

            if workers <= 1 or len(batch) == 1:
                batch_rows = [_run_one(it_) for it_ in batch]
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    batch_rows = list(pool.map(_run_one, batch))

            for row in batch_rows:
                if checkpoint is not None:
                    checkpoint.append(row)
                rows_by_qid[str(row["question_id"])] = row
                n_new += 1

            done_n = len(rows_by_qid)
            cur_acc = sum(1 for r in rows_by_qid.values() if r["correct"]) / max(1, done_n)
            last = batch_rows[-1]
            C.log(
                f"[LongMemEval/{arm}] {done_n}/{len(subset)} (new={n_new}) "
                f"running_acc={cur_acc:.4f} last={last['question_id']}({last['ability_bucket']}) "
                f"ok={last['correct']} ptok={last['prompt_tokens']} ing={last['ingest_time_s']}s"
            )
            flush_retrieval(emb, rr)
            if enable_quota_guard:
                qguard.check_and_wait(
                    f"lme/{arm} {done_n}/{len(subset)}",
                    on_pause=lambda: flush_retrieval(emb, rr),
                )
    finally:
        flush_retrieval(emb, rr)

    rows = [rows_by_qid[str(it.get("question_id") or f"q{i}")] for i, it in enumerate(subset, start=1) if str(it.get("question_id") or f"q{i}") in rows_by_qid]
    ret_stats = {
        "embed": emb.stats() if hasattr(emb, "stats") else {},
        "rerank": rr.stats() if (rr is not None and hasattr(rr, "stats")) else {},
        "vram": C.vram_stats(),
    }
    return summarize_longmemeval_rows(
        rows,
        arm=arm,
        capacity_kb=cfg.store.capacity_kb,
        model=cfg.llm.model,
        reply_reasoning_effort=cfg.session.reply_reasoning_effort,
        reply_max_tokens=cfg.session.reply_max_tokens,
        llm_stats=llm.stats(),
        retrieval_stats=ret_stats,
        quota_history=qguard.history,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run LongMemEval-S with MemKernel")
    ap.add_argument("--data", required=True, help="Path to longmemeval_s_cleaned.json or .jsonl")
    ap.add_argument("--config", default=None, help="Path to MemKernel JSON/YAML config")
    ap.add_argument("--arm", choices=ARMS, default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=None, help="Optional capacity override (preserves other store fields)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stratified-n", type=int, default=None, help="Uniformly stratified subset size across 5 abilities")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--judge", choices=("official", "substring"), default="official")
    ap.add_argument("--checkpoint", default=None, help="Per-question JSONL checkpoint path (defaults to <out>.jsonl)")
    ap.add_argument("--rolling-pause-pct", type=float, default=80.0)
    ap.add_argument("--quota-check-every", type=int, default=None)
    ap.add_argument("--http-workers", type=int, default=None, help="Concurrent HTTP workers (GPU stays strictly serial via shared lock)")
    ap.add_argument(
        "--reply-reasoning-effort",
        default=None,
        help="Optional reasoning_effort override for final reply/probe calls ONLY (e.g. low, medium); leaves write/judge untouched.",
    )
    ap.add_argument(
        "--reply-max-tokens",
        type=int,
        default=None,
        help="Optional reply_max_tokens override (recommended >= 2048 when --reply-reasoning-effort is enabled).",
    )
    ap.add_argument("--no-quota-guard", action="store_true")
    ap.add_argument("--out", default="runs/longmemeval.json")
    args = ap.parse_args()

    p = Path(args.data)
    items = C.read_jsonl(p) if p.suffix == ".jsonl" else json.loads(p.read_text(encoding="utf-8"))
    if args.stratified_n:
        items = select_stratified_longmemeval(items, n=args.stratified_n, seed=args.seed)

    cfg = MemKernelConfig.from_file(args.config) if args.config else MemKernelConfig.from_preset(args.capacity_kb or 128)
    cfg.apply_env_overrides()
    override_capacity_kb(cfg, args.capacity_kb)
    if args.reply_reasoning_effort is not None:
        cfg.session.reply_reasoning_effort = args.reply_reasoning_effort
    if args.reply_max_tokens is not None:
        cfg.session.reply_max_tokens = int(args.reply_max_tokens)
    if (
        cfg.session.reply_reasoning_effort
        and cfg.session.reply_reasoning_effort.lower() != "none"
        and cfg.session.reply_max_tokens < 1024
    ):
        C.log(
            f"[WARN] reply_reasoning_effort={cfg.session.reply_reasoning_effort!r} with "
            f"reply_max_tokens={cfg.session.reply_max_tokens} may truncate via finish_reason='length'; "
            f"consider passing --reply-max-tokens 2048."
        )
    if args.arm == "full_context":
        cfg.llm.timeout_s = max(float(cfg.llm.timeout_s), 180.0)

    out_p = Path(args.out)
    ckpt_p = Path(args.checkpoint) if args.checkpoint else out_p.with_suffix(".jsonl")
    q_every = args.quota_check_every
    if q_every is None:
        q_every = 4 if args.arm == "full_context" else (12 if args.arm == "memkernel" else 40)
    h_workers = args.http_workers
    if h_workers is None:
        h_workers = 4 if args.arm == "full_context" else (6 if args.arm == "memkernel" else 8)

    rep = run_longmemeval(
        items,
        cfg,
        arm=args.arm,
        limit=args.limit,
        use_official_judge=(args.judge == "official"),
        lazy_retrieval=(args.arm in ("nomem", "full_context")),
        checkpoint_path=ckpt_p,
        enable_quota_guard=(not args.no_quota_guard) and bool(cfg.llm.usage_url),
        rolling_pause_pct=args.rolling_pause_pct,
        quota_check_every=q_every,
        http_workers=h_workers,
    )
    if cfg.llm.audit_path:
        rep["billing_audit"] = summarize_audit_log(cfg.llm.audit_path)
    C.write_json(out_p, rep)
    C.log(
        f"LongMemEval ({args.arm}, {cfg.store.capacity_kb}KB, n={rep['n_questions']}): "
        f"acc={rep['accuracy']:.4f}, abs={rep['abstention_accuracy']:.4f}, "
        f"mean_ptok={rep['mean_prompt_tokens']} -> {out_p}"
    )


if __name__ == "__main__":
    main()
