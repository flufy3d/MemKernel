"""LoCoMo (Long-Context Conversational Memory) benchmark adapter for MemKernel.

Fairness & Evaluation Protocol:
- Standalone MemKernel ONLY (zero subagents).
- Identical input stream across all 4 arms (`nomem`, `lru_rag`, `full_context`, `memkernel`),
  including turn `blip_caption` image descriptions and session calendar date tags.
- Strict semantic-equivalence LLM-as-a-Judge for Categories 1-4 (multi-hop, temporal,
  open-domain, single-hop) + dedicated Adversarial Abstention Judge for Category 5,
  alongside official Token F1 and BLEU-1.
- Per-QA JSONL checkpointing + per-dialogue `.npz` snapshots (for `memkernel`) + OpenCode Go
  QuotaGuard (auto-pause at rolling >= 80%).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import (
    CheckpointStore,
    QuotaGuard,
    flush_retrieval,
    llm_counter_delta,
    llm_counter_snapshot,
    override_capacity_kb,
    serialize_retrieval_stack,
    summarize_audit_log,
)
from benchmarks.judges import (
    LOCOMO_CATEGORY_NAMES,
    LoCoMoJudge,
    locomo_bleu1,
    locomo_token_f1,
)
from memkernel import common as C
from memkernel.config import MemKernelConfig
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


def _format_locomo_turn(t: dict[str, Any]) -> str:
    speaker = str(t.get("speaker") or "Speaker").strip()
    txt = str(t.get("text") or "").strip()
    cap = str(t.get("blip_caption") or "").strip()
    if cap:
        txt = f"{txt} [Shared image: {cap}]" if txt else f"[Shared image: {cap}]"
    return f"{speaker}: {txt}"


def _locomo_qa_key(row: dict[str, Any]) -> str:
    return f"{row.get('sample_id')}::{row.get('qa_idx')}"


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
    judge: Optional[LoCoMoJudge] = None,
    checkpoint: Optional[CheckpointStore] = None,
    snapshot_dir: Optional[Path] = None,
    quota_guard: Optional[QuotaGuard] = None,
    quota_check_every: int = 50,
    http_workers: int = 1,
) -> list[dict[str, Any]]:
    sample_id = str(sample.get("sample_id") or "s0")
    qas = list(sample.get("qa") or [])

    # Fast-path resume: if every QA for this dialogue is already checkpointed, skip completely
    if checkpoint is not None and qas:
        if all(checkpoint.has(f"{sample_id}::{qi}") for qi in range(len(qas))):
            C.log(f"[LoCoMo/{arm}] Skipping fully checkpointed dialogue {sample_id} ({len(qas)} QAs)")
            return [checkpoint.get(f"{sample_id}::{qi}") for qi in range(len(qas))]  # type: ignore[misc]

    scfg = MemKernelConfig.from_dict(cfg.to_dict())
    scfg.session.arm = arm
    if not scfg.session.model:
        scfg.session.model = scfg.llm.model

    sess = MemKernelSession(
        llm, tok, emb, rr,
        session_cfg=scfg.session,
        store_cfg=scfg.store,
        ops_cfg=scfg.ops,
        session_id=f"locomo-{arm}-{sample_id}",
    )

    snap_path = (snapshot_dir / f"{sample_id}.npz") if (snapshot_dir and arm == "memkernel") else None
    meta_path = (snapshot_dir / f"{sample_id}.meta.json") if (snapshot_dir and arm == "memkernel") else None

    ingest_delta: dict[str, Any] = {
        "live_calls": 0, "cache_hits": 0, "prompt_tokens": 0,
        "completion_tokens": 0, "cached_tokens": 0, "allowance_usd": 0.0, "cost_usd": 0.0,
    }
    ingest_time_s = 0.0

    if snap_path is not None and snap_path.exists():
        sess.load(snap_path)
        if meta_path is not None and meta_path.exists():
            m = C.read_json(meta_path, default={}) or {}
            ingest_delta = m.get("ingest_delta", ingest_delta)
            ingest_time_s = float(m.get("ingest_time_s", 0.0))
        C.log(f"[LoCoMo/{arm}] Restored snapshot {snap_path.name} for {sample_id}")
    else:
        t0 = time.perf_counter()
        before_ing = llm_counter_snapshot(llm)
        conv = sample.get("conversation") or {}
        sessions = _iter_locomo_sessions(conv)
        for day_idx, dt, turns in sessions:
            # Pair consecutive utterances into unified human-dialogue transcript lines (neither speaker is AI)
            for i in range(0, len(turns), 2):
                line0 = _format_locomo_turn(turns[i])
                line1 = _format_locomo_turn(turns[i + 1]) if i + 1 < len(turns) else ""
                body = f"{line0}\n{line1}" if line1 else line0
                u = f"[{dt}] {body}" if dt else body
                sess.ingest_turn(u, assistant="", day=day_idx, sleep_on_day_change=False)
            if day_idx < len(sessions):
                sess.advance_day(day_idx + 1, consolidate=False)
        sess.end_session()
        ingest_time_s = round(time.perf_counter() - t0, 2)
        ingest_delta = llm_counter_delta(before_ing, llm_counter_snapshot(llm))

        if snap_path is not None:
            sess.save(snap_path)
            if meta_path is not None:
                C.write_json(meta_path, {
                    "sample_id": sample_id,
                    "arm": arm,
                    "ingest_time_s": ingest_time_s,
                    "ingest_delta": ingest_delta,
                    "usage": sess.inspect_state().get("usage"),
                })
        flush_retrieval(emb, rr)
        if quota_guard is not None:
            quota_guard.check_and_wait(
                f"locomo/{arm}/{sample_id} post-ingest",
                on_pause=lambda: flush_retrieval(emb, rr),
            )

    store_usage = sess.inspect_state().get("usage")
    rows_by_qi: dict[int, dict[str, Any]] = {}
    pending_qas: list[tuple[int, dict[str, Any]]] = []
    for qi, qa in enumerate(qas):
        ckey = f"{sample_id}::{qi}"
        if checkpoint is not None and checkpoint.has(ckey):
            rows_by_qi[qi] = checkpoint.get(ckey)  # type: ignore[assignment]
        else:
            pending_qas.append((qi, qa))

    def _grade_and_build(qi: int, qa: dict[str, Any], recs: list[dict[str, Any]], resp) -> dict[str, Any]:
        q = str(qa.get("question") or "")
        cat = int(qa.get("category") or 0)
        gold = str(qa.get("answer") or "")
        adv_ans = str(qa.get("adversarial_answer") or "")
        reply = resp.content if hasattr(resp, "content") else resp.reply

        judge_raw = ""
        judge_reason = ""
        judge_ptok = 0
        judge_ctok = 0
        if judge_fn is not None:
            correct = bool(judge_fn(q, gold if cat != 5 else adv_ans, reply))
            judge_raw = "custom_fn"
        elif judge is not None:
            verdict = judge.grade(
                category=cat,
                question=q,
                gold=gold,
                prediction=reply,
                adversarial_answer=adv_ans,
            )
            correct = verdict.correct
            judge_raw = verdict.raw
            judge_reason = verdict.reason
            judge_ptok = verdict.prompt_tokens
            judge_ctok = verdict.completion_tokens
        else:
            if cat == 5:
                correct = locomo_token_f1(reply, gold, cat) >= 1.0
            else:
                correct = bool(gold) and C.norm_key(gold) in C.norm_key(reply)
            judge_raw = "substring"

        return {
            "sample_id": sample_id,
            "qa_idx": qi,
            "category": cat,
            "category_name": LOCOMO_CATEGORY_NAMES.get(cat, str(cat)),
            "arm": arm,
            "correct": bool(correct),
            "token_f1": round(locomo_token_f1(reply, gold, cat), 4),
            "bleu1": round(locomo_bleu1(reply, gold, cat), 4),
            "question": q,
            "prediction": reply,
            "gold": gold,
            "adversarial_answer": adv_ans,
            "judge_raw": judge_raw,
            "judge_reason": judge_reason,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "reasoning_tokens": int(getattr(resp, "reasoning_tokens", 0) or 0),
            "cached_tokens": resp.cached_tokens,
            "finish_reason": str(getattr(resp, "finish_reason", "stop") or "stop"),
            "judge_prompt_tokens": judge_ptok,
            "judge_completion_tokens": judge_ctok,
            "latency_ms": round(resp.latency_ms, 1),
            "from_cache": resp.from_cache,
            "billing_source": resp.billing_source,
            "cost": resp.cost,
            "n_recalled": len(recs),
            "dialogue_ingest_time_s": ingest_time_s,
            "dialogue_ingest_delta": ingest_delta,
            "store_usage": store_usage,
        }

    n_new = 0
    batch_sz = max(1, int(quota_check_every)) if quota_check_every > 0 else max(1, len(pending_qas))
    workers = max(1, int(http_workers))

    for start in range(0, len(pending_qas), batch_sz):
        batch = pending_qas[start:start + batch_sz]
        if workers <= 1:
            batch_rows = []
            for qi, qa in batch:
                q = str(qa.get("question") or "")
                res = sess.answer_probe(q, tag=f"locomo_{arm}")
                batch_rows.append(_grade_and_build(qi, qa, res.recalled, res))
        else:
            # Phase A: strictly serial local GPU retrieval & prompt assembly (0 mutation)
            prepared = []
            for qi, qa in batch:
                q = str(qa.get("question") or "")
                recs, _ = sess._retrieve(q, record_hits=False)
                msgs = sess._build_messages(q, recalled_hits=recs, include_window=False)
                prepared.append((qi, qa, recs, msgs))

            # Phase B: concurrent read-only HTTP probe + judge calls (0 GPU / 0 store mutation)
            def _http_task(item):
                qi_, qa_, recs_, msgs_ = item
                extra_kw: dict[str, Any] = {}
                if sess.cfg.reply_reasoning_effort is not None:
                    extra_kw["reasoning_effort"] = sess.cfg.reply_reasoning_effort
                resp_ = llm.chat(
                    msgs_,
                    model=sess.cfg.model,
                    max_tokens=int(sess.cfg.reply_max_tokens),
                    temperature=float(sess.cfg.reply_temperature),
                    session_id=sess.session_id,
                    tag=f"locomo_{arm}",
                    **extra_kw,
                )
                return _grade_and_build(qi_, qa_, recs_, resp_)

            with ThreadPoolExecutor(max_workers=workers) as pool:
                batch_rows = list(pool.map(_http_task, prepared))

        for row in batch_rows:
            if checkpoint is not None:
                checkpoint.append(row)
            rows_by_qi[int(row["qa_idx"])] = row
            n_new += 1

        flush_retrieval(emb, rr)
        if quota_guard is not None:
            done_n = min(len(qas), len(rows_by_qi))
            quota_guard.check_and_wait(
                f"locomo/{arm}/{sample_id} qa {done_n}/{len(qas)}",
                on_pause=lambda: flush_retrieval(emb, rr),
            )

    rows = [rows_by_qi[qi] for qi in range(len(qas)) if qi in rows_by_qi]
    return rows


def summarize_locomo_rows(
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
    by_cat_acc: dict[str, list[bool]] = {}
    by_cat_f1: dict[str, list[float]] = {}
    by_cat_b1: dict[str, list[float]] = {}
    cat14_rows = []
    cat5_rows = []
    dialogue_storage: dict[str, Any] = {}
    dialogue_ingest: dict[str, Any] = {}

    for r in rows:
        c = str(r.get("category"))
        by_cat_acc.setdefault(c, []).append(bool(r["correct"]))
        by_cat_f1.setdefault(c, []).append(float(r.get("token_f1", 0.0)))
        by_cat_b1.setdefault(c, []).append(float(r.get("bleu1", 0.0)))
        if int(r.get("category") or 0) == 5:
            cat5_rows.append(r)
        else:
            cat14_rows.append(r)
        sid = str(r.get("sample_id"))
        if sid not in dialogue_storage and r.get("store_usage") is not None:
            dialogue_storage[sid] = r.get("store_usage")
        if sid not in dialogue_ingest and r.get("dialogue_ingest_delta") is not None:
            dialogue_ingest[sid] = {
                "ingest_time_s": r.get("dialogue_ingest_time_s", 0.0),
                **dict(r.get("dialogue_ingest_delta") or {}),
            }

    n = max(1, len(rows))
    n14 = max(1, len(cat14_rows))
    n5 = max(1, len(cat5_rows))
    return {
        "benchmark": "LoCoMo",
        "arm": arm,
        "capacity_kb": capacity_kb,
        "model": model,
        "reply_reasoning_effort": reply_reasoning_effort,
        "reply_max_tokens": reply_max_tokens,
        "n_questions": len(rows),
        "n_cat1_4": len(cat14_rows),
        "n_cat5_adversarial": len(cat5_rows),
        "accuracy": round(sum(1 for r in rows if r["correct"]) / n, 4),
        "accuracy_cat1_4": round(sum(1 for r in cat14_rows if r["correct"]) / n14, 4) if cat14_rows else 0.0,
        "accuracy_cat5_adversarial": round(sum(1 for r in cat5_rows if r["correct"]) / n5, 4) if cat5_rows else 0.0,
        "token_f1_all": round(sum(float(r.get("token_f1", 0.0)) for r in rows) / n, 4),
        "token_f1_cat1_4": round(sum(float(r.get("token_f1", 0.0)) for r in cat14_rows) / n14, 4) if cat14_rows else 0.0,
        "bleu1_cat1_4": round(sum(float(r.get("bleu1", 0.0)) for r in cat14_rows) / n14, 4) if cat14_rows else 0.0,
        "by_category": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_acc.items())},
        "by_category_counts": {k: len(v) for k, v in sorted(by_cat_acc.items())},
        "by_category_f1": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_f1.items())},
        "by_category_bleu1": {k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat_b1.items())},
        "mean_prompt_tokens": round(sum(int(r.get("prompt_tokens", 0)) for r in rows) / n, 1),
        "mean_completion_tokens": round(sum(int(r.get("completion_tokens", 0)) for r in rows) / n, 1),
        "mean_reasoning_tokens": round(sum(int(r.get("reasoning_tokens", 0)) for r in rows) / n, 1),
        "mean_cached_tokens": round(sum(int(r.get("cached_tokens", 0)) for r in rows) / n, 1),
        "n_truncated": sum(1 for r in rows if r.get("finish_reason") == "length"),
        "probe_latency_ms": C.summarize([float(r.get("latency_ms", 0.0)) for r in rows], nd=1),
        "mean_recalled": round(sum(int(r.get("n_recalled", 0)) for r in rows) / n, 2),
        "dialogue_ingest": dialogue_ingest,
        "dialogue_storage": dialogue_storage,
        "llm_stats": llm_stats or {},
        "retrieval_stats": retrieval_stats or {},
        "quota_history": quota_history or [],
        "results": rows,
    }


def run_locomo(
    samples: list[dict[str, Any]],
    cfg: MemKernelConfig,
    *,
    arm: str = "memkernel",
    limit: Optional[int] = None,
    judge_fn: Optional[Callable[[str, str, str], bool]] = None,
    use_official_judge: bool = False,
    lazy_retrieval: bool = False,
    checkpoint_path: Optional[Path | str] = None,
    snapshot_dir: Optional[Path | str] = None,
    enable_quota_guard: bool = False,
    rolling_pause_pct: float = 80.0,
    quota_check_every: int = 50,
    http_workers: int = 1,
) -> dict[str, Any]:
    llm = build_llm_client(cfg.llm)
    tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=lazy_retrieval)
    tok, emb, rr = serialize_retrieval_stack(tok, emb, rr)
    judge = LoCoMoJudge(llm, model=cfg.llm.model) if (use_official_judge and judge_fn is None) else None
    checkpoint = CheckpointStore(checkpoint_path, _locomo_qa_key) if checkpoint_path else None
    snap_dir = Path(snapshot_dir) if snapshot_dir else None
    qguard = QuotaGuard(llm, rolling_pause_pct=rolling_pause_pct, enabled=enable_quota_guard)

    subset = samples[:limit] if limit else samples
    rows: list[dict[str, Any]] = []
    try:
        if enable_quota_guard:
            qguard.check_and_wait(f"locomo/{arm} preflight", on_pause=lambda: flush_retrieval(emb, rr))
        for di, s in enumerate(subset, start=1):
            C.log(f"[LoCoMo/{arm}] Dialogue {di}/{len(subset)}: {s.get('sample_id')} ({len(s.get('qa') or [])} QAs)")
            d_rows = evaluate_locomo_dialogue(
                s, cfg, llm, tok, emb, rr,
                arm=arm,
                judge_fn=judge_fn,
                judge=judge,
                checkpoint=checkpoint,
                snapshot_dir=snap_dir,
                quota_guard=qguard if enable_quota_guard else None,
                quota_check_every=quota_check_every,
                http_workers=http_workers,
            )
            rows.extend(d_rows)
            d_acc14 = [r["correct"] for r in d_rows if int(r.get("category") or 0) != 5]
            d_acc5 = [r["correct"] for r in d_rows if int(r.get("category") or 0) == 5]
            C.log(
                f"[LoCoMo/{arm}] {s.get('sample_id')} done: "
                f"cat1-4={sum(d_acc14)/max(1, len(d_acc14)):.4f} ({len(d_acc14)}), "
                f"cat5={sum(d_acc5)/max(1, len(d_acc5)):.4f} ({len(d_acc5)}), "
                f"mean_ptok={sum(r['prompt_tokens'] for r in d_rows)/max(1, len(d_rows)):.1f}"
            )
    finally:
        flush_retrieval(emb, rr)

    ret_stats = {
        "embed": emb.stats() if hasattr(emb, "stats") else {},
        "rerank": rr.stats() if (rr is not None and hasattr(rr, "stats")) else {},
        "vram": C.vram_stats(),
    }
    return summarize_locomo_rows(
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
    ap = argparse.ArgumentParser(description="Run LoCoMo with MemKernel")
    ap.add_argument("--data", required=True, help="Path to locomo10.json")
    ap.add_argument("--config", default=None)
    ap.add_argument("--arm", choices=ARMS, default="memkernel")
    ap.add_argument("--capacity-kb", type=int, default=None, help="Optional capacity override (preserves other store fields)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--judge", choices=("official", "substring"), default="official")
    ap.add_argument("--checkpoint", default=None, help="Per-QA JSONL checkpoint path (defaults to <out>.jsonl)")
    ap.add_argument("--snapshot-dir", default=None, help="Directory for memkernel dialogue .npz snapshots")
    ap.add_argument("--rolling-pause-pct", type=float, default=80.0)
    ap.add_argument("--quota-check-every", type=int, default=50)
    ap.add_argument("--http-workers", type=int, default=8, help="Concurrent read-only HTTP probe+judge threads (GPU stays strictly serial)")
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
    ap.add_argument("--out", default="runs/locomo.json")
    args = ap.parse_args()

    samples = json.loads(Path(args.data).read_text(encoding="utf-8"))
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
    snap_d = Path(args.snapshot_dir) if args.snapshot_dir else (out_p.parent / f"{out_p.stem}_snapshots")

    rep = run_locomo(
        samples,
        cfg,
        arm=args.arm,
        limit=args.limit,
        use_official_judge=(args.judge == "official"),
        lazy_retrieval=(args.arm in ("nomem", "full_context")),
        checkpoint_path=ckpt_p,
        snapshot_dir=snap_d if args.arm == "memkernel" else None,
        enable_quota_guard=(not args.no_quota_guard) and bool(cfg.llm.usage_url),
        rolling_pause_pct=args.rolling_pause_pct,
        quota_check_every=args.quota_check_every,
        http_workers=args.http_workers,
    )
    if cfg.llm.audit_path:
        rep["billing_audit"] = summarize_audit_log(cfg.llm.audit_path)
    C.write_json(out_p, rep)
    C.log(
        f"LoCoMo ({args.arm}, {cfg.store.capacity_kb}KB): "
        f"cat1-4={rep['accuracy_cat1_4']:.4f}, cat5={rep['accuracy_cat5_adversarial']:.4f}, "
        f"all={rep['accuracy']:.4f}, f1_1-4={rep['token_f1_cat1_4']:.4f}, "
        f"mean_ptok={rep['mean_prompt_tokens']} -> {out_p}"
    )


if __name__ == "__main__":
    main()
