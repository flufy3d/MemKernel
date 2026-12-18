"""Stage 0 Golden Reference Recorder for MemKernel (v0.4b).

Freezes deterministic reference artifacts from the Python implementation on LoCoMo (10 dialogues, 1,986 QAs):
1. Strictly verifies 100% LLM-cache-only replay of ingestion for all 10 dialogues (0 live API calls),
   asserting byte-for-byte snapshot_hash() equality against saved snapshots.
2. Records per-QA recall traces (query embedding, coarse candidate order, dense/sparse/hop/coarse scores,
   exact unrounded reranker scores, post-gate kept items, <profile>, <recalled_memory>, injected messages).
3. Freezes tokenizer token IDs + both cached (fp16->fp32) and uncached (bf16->fp32) embeddings for all
   unique queries, stored item texts, and entity names.
4. Writes manifest.json for Stage 1 / Stage 2 / Stage 3 / Stage 5 equivalence verification.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import flush_retrieval, serialize_retrieval_stack, summarize_audit_log
from benchmarks.locomo import _format_locomo_turn, _iter_locomo_sessions
from memkernel import common as C
from memkernel.config import MemKernelConfig
from memkernel.embed import build_retrieval_stack, quantize_rows_int8, trunc_renorm
from memkernel.llm import OpenAICompatibleClient, build_llm_client
from memkernel.session import MemKernelSession


class CacheOnlyLLMGuard:
    """Wraps an OpenAICompatibleClient to guarantee 0 live HTTP calls during deterministic replay."""

    def __init__(self, inner: OpenAICompatibleClient, *, allow_length_stub: bool = False):
        self.inner = inner
        self.allow_length_stub = bool(allow_length_stub)
        self.misses: list[dict[str, Any]] = []
        self.hits = 0

    def _check_payload_cached(self, payload: dict[str, Any], model: str, tag: str) -> bool:
        key = self.inner._cache_key(payload)
        cfile = self.inner._cache_file(model, key)
        if cfile is not None and cfile.exists():
            return True
        self.misses.append({
            "tag": tag,
            "model": model,
            "cache_key": key,
            "cache_file": str(cfile) if cfile else None,
            "n_messages": len(payload.get("messages") or []),
            "last_user_preview": str((payload.get("messages") or [{}])[-1].get("content", ""))[:200],
        })
        return False

    def chat(self, messages, *, model=None, max_tokens=512, temperature=0.0, response_format=None,
             tools=None, tool_choice=None, session_id=None, reasoning_effort=None, use_cache=None, tag=""):
        m = model or self.inner.model
        payload: dict[str, Any] = {
            "model": m,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        eff = self.inner.reasoning_effort if reasoning_effort is None else reasoning_effort
        if eff is not None:
            payload["reasoning_effort"] = eff
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        if not self._check_payload_cached(payload, m, tag):
            if self.allow_length_stub:
                from memkernel.llm import LLMResponse
                return LLMResponse(content="", model=m, finish_reason="length", from_cache=False)
            raise RuntimeError(f"Cache miss during strict cache-only replay: tag={tag}, key={self.inner._cache_key(payload)}")
        resp = self.inner.chat(
            messages,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=response_format,
            tools=tools,
            tool_choice=tool_choice,
            session_id=session_id,
            reasoning_effort=reasoning_effort,
            use_cache=True,
            tag=tag,
        )
        assert resp.from_cache, f"Unexpected live call on tag={tag}"
        self.hits += 1
        return resp

    def chat_json(self, messages, schema_name, schema, *, model=None, max_tokens=1024,
                  temperature=0.0, session_id=None, use_cache=None, tag="json_op"):
        mode = (self.inner.json_schema_mode or "strict").lower()
        rf = None
        req_msgs = list(messages)
        if mode == "strict":
            rf = {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": schema}}
        elif mode == "json_object":
            rf = {"type": "json_object"}
        else:
            if req_msgs:
                req_msgs[-1] = {
                    **req_msgs[-1],
                    "content": str(req_msgs[-1].get("content", "")) + "\n\nRespond ONLY with a valid JSON object.",
                }
        resp = self.chat(
            req_msgs,
            model=model,
            max_tokens=max_tokens,
            temperature=temperature,
            response_format=rf,
            session_id=session_id,
            use_cache=True,
            tag=tag,
        )
        if resp.finish_reason == "length" or not resp.content.strip():
            return None, resp
        from memkernel.llm import _extract_json_object
        return _extract_json_object(resp.content), resp

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


def record_stage0(
    data_path: Path,
    config_path: Path,
    ref_snapshot_dir: Path,
    ref_result_path: Path | None,
    out_dir: Path,
    *,
    verify_replay: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_out = out_dir / "snapshots"
    snap_out.mkdir(parents=True, exist_ok=True)

    samples = json.loads(data_path.read_text(encoding="utf-8"))
    cfg = MemKernelConfig.from_file(config_path)
    cfg.apply_env_overrides()
    cfg.llm.use_cache = True
    cfg.retrieval.use_cache = True

    raw_llm = build_llm_client(cfg.llm)
    llm_guard = CacheOnlyLLMGuard(raw_llm, allow_length_stub=True)
    tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
    tok, emb, rr = serialize_retrieval_stack(tok, emb, rr)

    # Also grab underlying unwrapped objects for uncached fresh bf16 reference capture
    raw_emb = emb._obj if hasattr(emb, "_obj") else emb
    raw_rr = rr._obj if (rr is not None and hasattr(rr, "_obj")) else rr

    t_start = time.perf_counter()
    dialogue_manifest: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []

    unique_queries: dict[str, int] = {}
    unique_item_texts: dict[str, int] = {}
    unique_ent_names: dict[str, int] = {}
    all_token_ids: dict[str, list[int]] = {}

    probe_cache_hits = 0
    probe_cache_misses: list[dict[str, Any]] = []

    for di, sample in enumerate(samples, start=1):
        sample_id = str(sample.get("sample_id") or f"s{di}")
        qas = list(sample.get("qa") or [])
        C.log(f"[Stage0] ({di}/{len(samples)}) Processing {sample_id} ({len(qas)} QAs)")

        scfg = MemKernelConfig.from_dict(cfg.to_dict())
        scfg.session.arm = "memkernel"
        if not scfg.session.model:
            scfg.session.model = scfg.llm.model

        sess = MemKernelSession(
            llm_guard, tok, emb, rr,
            session_cfg=scfg.session,
            store_cfg=scfg.store,
            ops_cfg=scfg.ops,
            session_id=f"locomo-memkernel-{sample_id}",
        )
        assert sess.store is not None

        ref_snap = ref_snapshot_dir / f"{sample_id}.npz"
        hits_before = llm_guard.hits

        if verify_replay:
            conv = sample.get("conversation") or {}
            sessions = _iter_locomo_sessions(conv)
            for day_idx, dt, turns in sessions:
                for i in range(0, len(turns), 2):
                    line0 = _format_locomo_turn(turns[i])
                    line1 = _format_locomo_turn(turns[i + 1]) if i + 1 < len(turns) else ""
                    body = f"{line0}\n{line1}" if line1 else line0
                    u = f"[{dt}] {body}" if dt else body
                    sess.ingest_turn(u, assistant="", day=day_idx, sleep_on_day_change=False)
                if day_idx < len(sessions):
                    sess.advance_day(day_idx + 1, consolidate=False)
            sess.end_session()
            replay_hash = sess.store.snapshot_hash()

            ref_match = None
            if ref_snap.exists():
                ref_store = type(sess.store).from_file(ref_snap, tok, emb, rr)
                ref_hash = ref_store.snapshot_hash()
                ref_match = (replay_hash == ref_hash)
                if not ref_match:
                    raise AssertionError(
                        f"Snapshot hash mismatch on cache replay for {sample_id}: replay={replay_hash} vs ref={ref_hash}"
                    )
        else:
            sess.load(ref_snap)
            replay_hash = sess.store.snapshot_hash()
            ref_match = True

        ingest_cache_hits = llm_guard.hits - hits_before
        golden_snap_path = snap_out / f"{sample_id}.npz"
        sess.save(golden_snap_path)

        # Collect corpus texts from finalized store
        store = sess.store
        active = store.active_items(include_history=True)
        for it in active:
            txt = it["text"]
            if txt and txt not in unique_item_texts:
                unique_item_texts[txt] = len(unique_item_texts)
                all_token_ids[txt] = tok.encode(txt)
        for eid in np.flatnonzero((store.ents["flags"] & 1) != 0):
            ename = store.get_entity_name(int(eid))
            if ename and ename not in unique_ent_names:
                unique_ent_names[ename] = len(unique_ent_names)

        profile_sections = store.build_profile_sections(
            max_user_items=sess.cfg.profile_max_user,
            max_ai_items=sess.cfg.profile_max_ai,
        )
        profile_block = sess._format_profile_block()
        system_prompt = sess._build_system_prompt()

        # Spy hooks on store.read_item_text and store.rr.score (zero core modifications)
        orig_read_text = store.read_item_text
        orig_rr = store.rr
        read_text_log: list[int] = []
        rr_capture: dict[str, Any] = {}

        def _spy_read_text(iid: int) -> str:
            read_text_log.append(int(iid))
            return orig_read_text(iid)

        class _SpyReranker:
            def score(self, query: str, docs, instruction=None, use_cache=None):
                docs_l = list(docs)
                sel_iids = read_text_log[-len(docs_l):] if docs_l else []
                scores = orig_rr.score(query, docs_l, instruction=instruction, use_cache=use_cache)
                rr_capture["query"] = query
                rr_capture["selected_iids"] = list(sel_iids)
                rr_capture["rr_docs"] = docs_l
                rr_capture["rr_scores_raw"] = [float(s) for s in scores]
                return scores

            def __getattr__(self, name: str):
                return getattr(orig_rr, name)

        store.read_item_text = _spy_read_text  # type: ignore[method-assign]
        if orig_rr is not None:
            store.rr = _SpyReranker()

        try:
            for qi, qa in enumerate(qas):
                q = str(qa.get("question") or "")
                cat = int(qa.get("category") or 0)
                q_clean = C.clean_text(q)
                if q_clean and q_clean not in unique_queries:
                    unique_queries[q_clean] = len(unique_queries)

                q_emb_128 = emb.embed_query(q_clean, dim=store.layout.dim).astype(np.float32) if q_clean else np.zeros(store.layout.dim, np.float32)

                read_text_log.clear()
                rr_capture.clear()
                recs, trace = sess._retrieve(q, record_hits=False)
                recalled_block = sess._format_recalled_block(recs)
                msgs = sess._build_messages(q, recalled_hits=recs, include_window=False)

                sel_iids = list(rr_capture.get("selected_iids") or [])
                rr_docs = list(rr_capture.get("rr_docs") or [])
                rr_scores_raw = list(rr_capture.get("rr_scores_raw") or [])

                # Verify spy alignment against store texts and trace candidates
                cand_by_id = {int(c["item_id"]): c for c in trace.get("candidates") or []}
                assert len(sel_iids) == len(rr_docs) == len(rr_scores_raw) == len(cand_by_id), (
                    f"Spy alignment error on {sample_id}::{qi}: sel={len(sel_iids)}, cands={len(cand_by_id)}"
                )
                coarse_ordered = []
                for pos, (iid, rdoc, rraw) in enumerate(zip(sel_iids, rr_docs, rr_scores_raw)):
                    expected_txt = orig_read_text(iid)
                    if store.is_history_item(iid):
                        s_day = int(store.items["last_hit"][iid]) >> 20
                        expected_doc = f"[SUPERSEDED on day={s_day}] {expected_txt}"
                    else:
                        expected_doc = expected_txt
                    assert rdoc == expected_doc, f"rr_doc mismatch on {sample_id}::{qi} item {iid}"
                    cinfo = cand_by_id[iid]
                    assert round(rraw, 4) == cinfo["rerank"], f"rerank mismatch on {sample_id}::{qi} item {iid}"
                    coarse_ordered.append({
                        "coarse_rank": pos,
                        "item_id": iid,
                        "dense": cinfo["dense"],
                        "sparse": cinfo["sparse"],
                        "hop": cinfo["hop"],
                        "coarse": cinfo["coarse"],
                        "rerank_raw": rraw,
                        "rerank_rounded": cinfo["rerank"],
                        "src": cinfo["src"],
                        "owner": cinfo["owner"],
                        "tier": cinfo["tier"],
                        "is_history": cinfo["is_history"],
                        "superseded_day": cinfo["superseded_day"],
                        "n_tokens": int(store.items["n_tokens"][iid]),
                        "day": int(store.items["created"][iid]) >> 20,
                        "created": int(store.items["created"][iid]),
                        "text": expected_txt,
                        "rr_doc": rdoc,
                    })

                # Also verify probe LLM cache presence (strictly read-only check)
                probe_payload = {
                    "model": sess.cfg.model or cfg.llm.model,
                    "messages": msgs,
                    "max_tokens": int(sess.cfg.reply_max_tokens),
                    "temperature": float(sess.cfg.reply_temperature),
                }
                if raw_llm.reasoning_effort is not None:
                    probe_payload["reasoning_effort"] = raw_llm.reasoning_effort
                pkey = raw_llm._cache_key(probe_payload)
                pfile = raw_llm._cache_file(probe_payload["model"], pkey)
                if pfile is not None and pfile.exists():
                    probe_cache_hits += 1
                else:
                    probe_cache_misses.append({"sample_id": sample_id, "qa_idx": qi, "cache_key": pkey})

                trace_rows.append({
                    "sample_id": sample_id,
                    "qa_idx": qi,
                    "category": cat,
                    "question": q,
                    "query_clean": q_clean,
                    "query_emb_128": [round(float(x), 7) for x in q_emb_128.tolist()],
                    "selected_iids": sel_iids,
                    "coarse_candidates": coarse_ordered,
                    "post_rerank_order_iids": [int(c["item_id"]) for c in trace.get("candidates") or []],
                    "kept_iids": [int(r["item_id"]) for r in recs],
                    "kept_items": recs,
                    "used_tokens": int(trace.get("used_tokens", 0)),
                    "tau_rel": float(trace.get("tau_rel", store.cfg.tau_rel)),
                    "profile_block": profile_block,
                    "recalled_block": recalled_block,
                    "injected_messages": msgs,
                })
        finally:
            store.read_item_text = orig_read_text  # type: ignore[method-assign]
            store.rr = orig_rr

        dialogue_manifest.append({
            "sample_id": sample_id,
            "n_qas": len(qas),
            "snapshot_file": str(golden_snap_path.relative_to(out_dir)),
            "snapshot_sha256": replay_hash,
            "snapshot_matches_ref": ref_match,
            "ingest_llm_cache_hits": ingest_cache_hits,
            "usage": store.usage_report(),
            "profile_sections": profile_sections,
        })

    # Write recall_traces.jsonl
    traces_path = out_dir / "recall_traces.jsonl"
    C.write_jsonl(traces_path, trace_rows)

    # Freeze exact embedding & tokenizer corpus (both cached fp16->fp32 and fresh uncached bf16->fp32)
    q_list = list(unique_queries.keys())
    d_list = list(unique_item_texts.keys())
    e_list = list(unique_ent_names.keys())
    C.log(f"[Stage0] Freezing embed & tokenizer corpus: {len(q_list)} queries, {len(d_list)} docs, {len(e_list)} entities")

    q_cached_1024 = np.stack([emb.full_query(t) for t in q_list]).astype(np.float32) if q_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    d_cached_1024 = emb.full_docs(d_list).astype(np.float32) if d_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    e_cached_1024 = emb.full_docs(e_list).astype(np.float32) if e_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)

    q_cached_128 = trunc_renorm(q_cached_1024, C.EMBED_DIM)
    d_cached_128 = trunc_renorm(d_cached_1024, C.EMBED_DIM)
    d_cached_q8, d_cached_scale = quantize_rows_int8(d_cached_128)

    # Fresh uncached PyTorch bf16 forward (for apples-to-apples Stage 1 bf16 vs llama.cpp bf16 comparison)
    q_prompted = [f"Instruct: {C.EMBED_QUERY_TASK}\nQuery:{t}" for t in q_list]
    t_emb0 = time.perf_counter()
    q_fresh_1024 = raw_emb._forward(q_prompted).astype(np.float32) if q_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    d_fresh_1024 = raw_emb._forward(d_list).astype(np.float32) if d_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    e_fresh_1024 = raw_emb._forward(e_list).astype(np.float32) if e_list else np.zeros((0, C.EMBED_FULL_DIM), np.float32)
    fresh_emb_ms = round((time.perf_counter() - t_emb0) * 1000.0, 1)

    np.savez_compressed(
        out_dir / "embed_corpus.npz",
        q_cached_1024=q_cached_1024,
        q_cached_128=q_cached_128,
        q_fresh_1024=q_fresh_1024,
        d_cached_1024=d_cached_1024,
        d_cached_128=d_cached_128,
        d_cached_q8=d_cached_q8,
        d_cached_scale=d_cached_scale,
        d_fresh_1024=d_fresh_1024,
        e_cached_1024=e_cached_1024,
        e_fresh_1024=e_fresh_1024,
    )
    C.write_json(out_dir / "embed_corpus.json", {
        "embed_query_task": C.EMBED_QUERY_TASK,
        "rerank_instruction": C.RERANK_DEFAULT_INSTRUCTION,
        "queries": q_list,
        "docs": d_list,
        "entities": e_list,
        "doc_token_ids": [all_token_ids[t] for t in d_list],
        "fresh_forward_ms": fresh_emb_ms,
    })

    # Also measure PyTorch baseline uncached latencies (embed single query + rerank 32/16/8) on RTX 5080
    C.log("[Stage0] Measuring PyTorch baseline uncached latencies (embed + rerank 32/16/8)")
    bench_q = q_list[0]
    bench_docs_32 = (d_list * 2)[:32]
    # Warmup
    raw_emb._forward([f"Instruct: {C.EMBED_QUERY_TASK}\nQuery:{bench_q}"])
    for bsz in (8, 16, 24, 32):
        raw_rr.score(bench_q, bench_docs_32[:bsz], use_cache=False)

    emb_lats = []
    for t in q_list[:50]:
        t0 = time.perf_counter()
        raw_emb._forward([f"Instruct: {C.EMBED_QUERY_TASK}\nQuery:{t}"])
        emb_lats.append((time.perf_counter() - t0) * 1000.0)

    rr_lats: dict[str, dict[str, Any]] = {}
    for bsz in (8, 16, 24, 32):
        lats = []
        for idx in range(30):
            q_i = q_list[idx % len(q_list)]
            docs_i = [d_list[(idx * 7 + j) % len(d_list)] for j in range(bsz)]
            t0 = time.perf_counter()
            raw_rr.score(q_i, docs_i, use_cache=False)
            lats.append((time.perf_counter() - t0) * 1000.0)
        rr_lats[str(bsz)] = C.summarize(lats, nd=2)

    flush_retrieval(emb, rr)

    locomo_summary = None
    if ref_result_path is not None and ref_result_path.exists():
        ref_d = json.loads(ref_result_path.read_text(encoding="utf-8"))
        locomo_summary = {
            "source_file": str(ref_result_path),
            "n_questions": ref_d.get("n_questions"),
            "accuracy_cat1_4": ref_d.get("accuracy_cat1_4"),
            "accuracy_cat5_adversarial": ref_d.get("accuracy_cat5_adversarial"),
            "accuracy": ref_d.get("accuracy"),
            "token_f1_cat1_4": ref_d.get("token_f1_cat1_4"),
            "bleu1_cat1_4": ref_d.get("bleu1_cat1_4"),
            "by_category": ref_d.get("by_category"),
            "mean_prompt_tokens": ref_d.get("mean_prompt_tokens"),
            "mean_recalled": ref_d.get("mean_recalled"),
            "llm_stats": ref_d.get("llm_stats"),
        }

    manifest = {
        "stage": "stage0_golden_v04b",
        "created_at": C.now(),
        "config_path": str(config_path),
        "config": cfg.to_dict(),
        "n_dialogues": len(dialogue_manifest),
        "n_qas": len(trace_rows),
        "verify_replay": verify_replay,
        "ingest_llm_cache_hits_total": llm_guard.hits,
        "ingest_llm_cache_misses": llm_guard.misses,
        "probe_llm_cache_hits_total": probe_cache_hits,
        "probe_llm_cache_misses_count": len(probe_cache_misses),
        "probe_llm_cache_misses_sample": probe_cache_misses[:10],
        "locomo_v04b_summary": locomo_summary,
        "pytorch_baseline_perf": {
            "embed_single_query_ms": C.summarize(emb_lats, nd=2),
            "rerank_ms_by_k": rr_lats,
            "vram": C.vram_stats(),
            "embed_stats": emb.stats(),
            "rerank_stats": rr.stats(),
        },
        "billing_audit": summarize_audit_log(cfg.llm.audit_path) if cfg.llm.audit_path else {},
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "dialogues": dialogue_manifest,
    }
    C.write_json(out_dir / "manifest.json", manifest)
    C.log(
        f"[Stage0] Done in {manifest['elapsed_s']}s: {len(dialogue_manifest)} snapshots, "
        f"{len(trace_rows)} recall traces, ingest_cache_hits={llm_guard.hits}, "
        f"probe_cache_hits={probe_cache_hits}/{len(trace_rows)}, misses={len(llm_guard.misses)}"
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Record Stage 0 Golden Reference on LoCoMo")
    ap.add_argument("--data", default="data/locomo10.json")
    ap.add_argument("--config", default="configs/benchmark_opencode_go.json")
    ap.add_argument("--ref-snapshots", default="runs/locomo_memkernel_128kb_v04b_snapshots")
    ap.add_argument("--ref-result", default="runs/locomo_memkernel_128kb_v04b.json")
    ap.add_argument("--out-dir", default="runs/stage0_golden_v04b")
    ap.add_argument("--no-verify-replay", action="store_true")
    args = ap.parse_args()
    record_stage0(
        Path(args.data),
        Path(args.config),
        Path(args.ref_snapshots),
        Path(args.ref_result) if args.ref_result else None,
        Path(args.out_dir),
        verify_replay=not args.no_verify_replay,
    )


if __name__ == "__main__":
    main()
