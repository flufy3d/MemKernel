"""Stage 1 Verification & Benchmark Suite: llama.cpp Qwen3-Embedding + Shared-Prefix Reranker.

Verifies against Stage 0 PyTorch bf16 golden reference (`runs/stage0_golden_v04b/`):
1. Tokenizer exact parity across all 1,844 stored item texts.
2. Embedding parity (1024-dim cosine, 128-dim trunc_renorm cosine & max abs diff) for BF16 & Q8_0.
3. Reranker parity across all 1,986 LoCoMo QAs (BF16 GPU, Q8_0 GPU, plus Q8_0 CPU AVX2 subset):
   - max / mean / p95 / p99 abs score error vs PyTorch bf16
   - candidate ranking agreement (Spearman, Top-1, Top-5 overlap)
   - post-gate (`tau_rel=0.05`, `budget=640`, `max_items=14`) kept_iids exact & Jaccard agreement
4. Performance benchmarks (GPU BF16, GPU Q8_0, CPU AVX2 Q8_0):
   - single query embedding p50/p95
   - rerank k=8, 16, 24, 32 p50/p95 (chunk_size=8 and chunk_size=32)
   - GPU VRAM delta via ggml_backend_dev_memory (no nvidia-smi)
5. End-to-end LoCoMo QA score comparison on 3 dialogues (conv-26, conv-41, conv-47) with Q8_0.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memkernel import _native
from memkernel import common as C
from memkernel.config import MemKernelConfig
from memkernel.llm import build_llm_client
from memkernel.session import MemKernelSession
from memkernel.store import MemKernelStore
from benchmarks.judges import LoCoMoJudge


def _spearman(a: list[float], b: list[float]) -> float:
    n = len(a)
    if n < 2:
        return 1.0
    ra = np.argsort(np.argsort(np.asarray(a, dtype=np.float64))).astype(np.float64)
    rb = np.argsort(np.argsort(np.asarray(b, dtype=np.float64))).astype(np.float64)
    da = ra - ra.mean()
    db = rb - rb.mean()
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    return float(np.sum(da * db) / denom) if denom > 0 else 1.0


def _apply_gate(cands: list[dict[str, Any]], scores: list[float], tau: float = 0.05,
                budget: int = 640, max_items: int = 14) -> tuple[list[int], list[int]]:
    """Exact mirror of memkernel/store.py lines 1354-1375 gating & sort order."""
    items = []
    for c, sc in zip(cands, scores):
        items.append((
            -round(float(sc), 4),
            1 if c["is_history"] else 0,
            -float(c["coarse"]),
            -int(c["day"]),
            int(c["item_id"]),
            int(c["n_tokens"]),
            round(float(sc), 4),
        ))
    items.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    order_iids = [x[4] for x in items]
    kept: list[int] = []
    used = 0
    for x in items:
        iid, ntok, rsc = x[4], x[5], x[6]
        if rsc < tau:
            continue
        if used + ntok > budget and kept:
            continue
        kept.append(iid)
        used += ntok
        if len(kept) >= max_items:
            break
    return order_iids, kept


def _make_cfg(path: Path, n_gpu_layers: int, chunk_size: int = 8, max_len: int = 512, n_ctx: int = 4096):
    cfg = _native.LlamaBackendConfig()
    cfg.model_path = str(path)
    cfg.n_gpu_layers = int(n_gpu_layers)
    cfg.chunk_size = int(chunk_size)
    cfg.max_len = int(max_len)
    cfg.n_ctx = int(n_ctx)
    cfg.n_batch = int(n_ctx)
    cfg.n_ubatch = int(n_ctx)
    cfg.flash_attn = (n_gpu_layers > 0)
    return cfg


def eval_tokenizer_and_embed(
    emb_path: Path,
    corp: dict[str, Any],
    corp_npz: Any,
    *,
    n_gpu_layers: int,
    max_samples: int | None = None,
) -> dict[str, Any]:
    mem0 = _native.query_gpu_mem_info()
    emb = _native.LlamaEmbedder(_make_cfg(emb_path, n_gpu_layers=n_gpu_layers, max_len=512, n_ctx=4096))
    mem1 = _native.query_gpu_mem_info()

    docs = corp["docs"]
    doc_tok_ref = corp["doc_token_ids"]
    tok_exact = 0
    tok_mismatches = []
    for i, (txt, ref_ids) in enumerate(zip(docs, doc_tok_ref)):
        got_ids = list(emb.encode_tokens(txt))
        if got_ids == ref_ids:
            tok_exact += 1
        elif len(tok_mismatches) < 5:
            tok_mismatches.append({"idx": i, "text": txt[:80], "ref_len": len(ref_ids), "got_len": len(got_ids)})

    qs = corp["queries"][:max_samples] if max_samples else corp["queries"]
    ds = docs[:max_samples] if max_samples else docs
    q_ref_1024 = corp_npz["q_fresh_1024"][:len(qs)]
    d_ref_1024 = corp_npz["d_fresh_1024"][:len(ds)]

    t0 = time.perf_counter()
    q_got_1024 = emb.embed_full(qs, True)
    d_got_1024 = emb.embed_full(ds, False)
    bulk_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    q_cos_1024 = np.sum(q_got_1024 * q_ref_1024, axis=1)
    d_cos_1024 = np.sum(d_got_1024 * d_ref_1024, axis=1)

    # 128-dim trunc_renorm comparison
    def _tr128(m):
        y = m[:, :128]
        n = np.linalg.norm(y, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return y / n

    q_got_128 = _tr128(q_got_1024)
    q_ref_128 = _tr128(q_ref_1024)
    d_got_128 = _tr128(d_got_1024)
    d_ref_128 = _tr128(d_ref_1024)

    q_cos_128 = np.sum(q_got_128 * q_ref_128, axis=1)
    d_cos_128 = np.sum(d_got_128 * d_ref_128, axis=1)

    # Single-query latency benchmark (n=50 GPU or n=15 CPU)
    n_lat = 50 if n_gpu_layers > 0 else 15
    emb.embed_query(qs[0], 128)  # warmup
    lats = []
    for t in qs[:n_lat]:
        t1 = time.perf_counter()
        emb.embed_query(t, 128)
        lats.append((time.perf_counter() - t1) * 1000.0)

    res = {
        "model": emb_path.name,
        "device": "gpu" if n_gpu_layers > 0 else "cpu_avx2",
        "load_ms": round(emb.load_ms, 1),
        "vram_delta_mb": round(mem1.used_mb - mem0.used_mb, 1) if mem1.available else 0.0,
        "vram_after_mb": round(mem1.used_mb, 1) if mem1.available else 0.0,
        "tokenizer_exact_match": f"{tok_exact}/{len(docs)}",
        "tokenizer_exact_rate": round(tok_exact / max(1, len(docs)), 6),
        "tokenizer_mismatches": tok_mismatches,
        "n_queries_checked": len(qs),
        "n_docs_checked": len(ds),
        "bulk_embed_ms": bulk_ms,
        "query_1024_cos": {"mean": round(float(q_cos_1024.mean()), 6), "min": round(float(q_cos_1024.min()), 6), "p05": round(float(np.percentile(q_cos_1024, 5)), 6)},
        "doc_1024_cos": {"mean": round(float(d_cos_1024.mean()), 6), "min": round(float(d_cos_1024.min()), 6), "p05": round(float(np.percentile(d_cos_1024, 5)), 6)},
        "query_128_cos": {"mean": round(float(q_cos_128.mean()), 6), "min": round(float(q_cos_128.min()), 6), "p05": round(float(np.percentile(q_cos_128, 5)), 6)},
        "doc_128_cos": {"mean": round(float(d_cos_128.mean()), 6), "min": round(float(d_cos_128.min()), 6), "p05": round(float(np.percentile(d_cos_128, 5)), 6)},
        "single_query_ms": C.summarize(lats, nd=2),
    }
    del emb
    gc.collect()
    return res


def eval_reranker(
    rr_path: Path,
    traces: list[dict[str, Any]],
    corp: dict[str, Any],
    *,
    n_gpu_layers: int,
    chunk_size: int = 8,
    max_qas: int | None = None,
    bench_ks: tuple[int, ...] = (8, 16, 24, 32),
    bench_n: int = 30,
) -> dict[str, Any]:
    n_ctx = 4096 if chunk_size <= 16 else 8192
    mem0 = _native.query_gpu_mem_info()
    rr = _native.LlamaReranker(_make_cfg(rr_path, n_gpu_layers=n_gpu_layers, chunk_size=chunk_size, max_len=1024, n_ctx=n_ctx))
    mem1 = _native.query_gpu_mem_info()

    subset = traces[:max_qas] if max_qas else traces
    abs_errs: list[float] = []
    spearmans: list[float] = []
    top1_hits = 0
    top5_overlaps: list[float] = []
    gate_exact_seq = 0
    gate_exact_set = 0
    gate_jaccards: list[float] = []
    worst_cases: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for row in subset:
        cands = row["coarse_candidates"]
        if not cands:
            continue
        q_clean = row["query_clean"]
        rr_docs = [c["rr_doc"] for c in cands]
        ref_scores = [float(c["rerank_raw"]) for c in cands]
        got_scores = rr.score(q_clean, rr_docs, C.RERANK_DEFAULT_INSTRUCTION)

        errs = [abs(g - r) for g, r in zip(got_scores, ref_scores)]
        abs_errs.extend(errs)
        mx = max(errs)
        if mx > 0.05 and len(worst_cases) < 5:
            worst_cases.append({"sample_id": row["sample_id"], "qa_idx": row["qa_idx"], "max_err": round(mx, 5)})

        ref_order, ref_kept = _apply_gate(cands, ref_scores, tau=row["tau_rel"])
        got_order, got_kept = _apply_gate(cands, got_scores, tau=row["tau_rel"])
        # Sanity check our gate mirror matches Stage 0 exactly
        assert ref_kept == row["kept_iids"], f"Gate mirror mismatch on {row['sample_id']}::{row['qa_idx']}"

        spearmans.append(_spearman(ref_scores, got_scores))
        if ref_order and got_order and ref_order[0] == got_order[0]:
            top1_hits += 1
        k5 = min(5, len(ref_order))
        if k5 > 0:
            top5_overlaps.append(len(set(ref_order[:k5]) & set(got_order[:k5])) / k5)

        if got_kept == ref_kept:
            gate_exact_seq += 1
        s_ref, s_got = set(ref_kept), set(got_kept)
        if s_got == s_ref:
            gate_exact_set += 1
        union = len(s_ref | s_got)
        gate_jaccards.append(1.0 if union == 0 else len(s_ref & s_got) / union)

    eval_s = round(time.perf_counter() - t0, 2)

    # Latency benchmark matching Stage 0 exact queries/docs
    qs, ds = corp["queries"], corp["docs"]
    rr.score(qs[0], ds[:min(8, len(ds))], C.RERANK_DEFAULT_INSTRUCTION)  # warmup
    lat_by_k: dict[str, Any] = {}
    for bsz in bench_ks:
        lats = []
        for idx in range(bench_n):
            q_i = qs[idx % len(qs)]
            docs_i = [ds[(idx * 7 + j) % len(ds)] for j in range(bsz)]
            t1 = time.perf_counter()
            rr.score(q_i, docs_i, C.RERANK_DEFAULT_INSTRUCTION)
            lats.append((time.perf_counter() - t1) * 1000.0)
        lat_by_k[str(bsz)] = C.summarize(lats, nd=2)

    n_q = max(1, len(subset))
    err_arr = np.asarray(abs_errs, dtype=np.float64)
    res = {
        "model": rr_path.name,
        "device": "gpu" if n_gpu_layers > 0 else "cpu_avx2",
        "chunk_size": chunk_size,
        "load_ms": round(rr.load_ms, 1),
        "vram_delta_mb": round(mem1.used_mb - mem0.used_mb, 1) if mem1.available else 0.0,
        "vram_after_mb": round(mem1.used_mb, 1) if mem1.available else 0.0,
        "n_qas_checked": len(subset),
        "n_pairs_checked": len(abs_errs),
        "eval_elapsed_s": eval_s,
        "score_abs_err": {
            "max": round(float(err_arr.max()), 6) if len(err_arr) else 0.0,
            "mean": round(float(err_arr.mean()), 6) if len(err_arr) else 0.0,
            "p50": round(float(np.percentile(err_arr, 50)), 6) if len(err_arr) else 0.0,
            "p95": round(float(np.percentile(err_arr, 95)), 6) if len(err_arr) else 0.0,
            "p99": round(float(np.percentile(err_arr, 99)), 6) if len(err_arr) else 0.0,
        },
        "ranking_agreement": {
            "spearman_mean": round(float(np.mean(spearmans)), 5),
            "top1_exact_rate": round(top1_hits / n_q, 5),
            "top5_overlap_mean": round(float(np.mean(top5_overlaps)), 5),
        },
        "gate_agreement": {
            "exact_seq_rate": round(gate_exact_seq / n_q, 5),
            "exact_set_rate": round(gate_exact_set / n_q, 5),
            "jaccard_mean": round(float(np.mean(gate_jaccards)), 5),
        },
        "worst_cases": worst_cases,
        "latency_ms_by_k": lat_by_k,
    }
    del rr
    gc.collect()
    return res


class _LlamaAdapterTok:
    def __init__(self, emb):
        self._emb = emb
    def encode(self, text: str) -> list[int]:
        return list(self._emb.encode_tokens(text or ""))
    def decode(self, ids) -> str:
        return self._emb.decode_tokens([int(x) for x in ids])
    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class _LlamaAdapterEmb:
    def __init__(self, emb):
        self._emb = emb
    def embed_docs(self, texts, dim: int = 128):
        return self._emb.embed_docs(list(texts), dim)
    def embed_query(self, text: str, dim: int = 128):
        return self._emb.embed_query(text, dim)
    def embed_names(self, names, dim=None):
        return self._emb.embed_docs(list(names), dim or self._emb.full_dim)


class _LlamaAdapterRR:
    def __init__(self, rr):
        self._rr = rr
    def score(self, query: str, docs, instruction=None, use_cache=None):
        return list(self._rr.score(query, list(docs), instruction or C.RERANK_DEFAULT_INSTRUCTION))


def eval_q8_end_to_end_dialogues(
    emb_q8_path: Path,
    rr_q8_path: Path,
    data_path: Path,
    config_path: Path,
    golden_dir: Path,
    ref_result_path: Path,
    dialogue_ids: list[str],
) -> dict[str, Any]:
    """Run 3 LoCoMo dialogues end-to-end with Q8_0 embedder+reranker and compare accuracy vs Stage 0."""
    samples_by_id = {s["sample_id"]: s for s in json.loads(data_path.read_text(encoding="utf-8"))}
    ref_d = json.loads(ref_result_path.read_text(encoding="utf-8"))
    ref_by_key = {(r["sample_id"], int(r["qa_idx"])): r for r in ref_d["results"]}

    cfg = MemKernelConfig.from_file(config_path)
    cfg.apply_env_overrides()
    cfg.llm.use_cache = True
    llm = build_llm_client(cfg.llm)
    judge = LoCoMoJudge(llm, model=cfg.llm.model)

    emb_native = _native.LlamaEmbedder(_make_cfg(emb_q8_path, n_gpu_layers=999, max_len=512, n_ctx=4096))
    rr_native = _native.LlamaReranker(_make_cfg(rr_q8_path, n_gpu_layers=999, chunk_size=8, max_len=1024, n_ctx=4096))
    mem_both = _native.query_gpu_mem_info()

    tok = _LlamaAdapterTok(emb_native)
    emb = _LlamaAdapterEmb(emb_native)
    rr = _LlamaAdapterRR(rr_native)

    per_dialogue: list[dict[str, Any]] = []
    tot_c14_ref = tot_c14_q8 = tot_c14_n = 0
    tot_c5_ref = tot_c5_q8 = tot_c5_n = 0
    prompt_exact_same = 0
    tot_qas = 0

    for sid in dialogue_ids:
        sample = samples_by_id[sid]
        qas = sample["qa"]
        scfg = MemKernelConfig.from_dict(cfg.to_dict())
        scfg.session.arm = "memkernel"
        if not scfg.session.model:
            scfg.session.model = scfg.llm.model
        sess = MemKernelSession(llm, tok, emb, rr, session_cfg=scfg.session, store_cfg=scfg.store, ops_cfg=scfg.ops,
                                session_id=f"locomo-memkernel-{sid}")
        sess.load(golden_dir / "snapshots" / f"{sid}.npz")

        d_c14_ref = d_c14_q8 = d_c14_n = 0
        d_c5_ref = d_c5_q8 = d_c5_n = 0
        d_same = 0
        flips = []

        for qi, qa in enumerate(qas):
            tot_qas += 1
            q = str(qa.get("question") or "")
            cat = int(qa.get("category") or 0)
            gold = str(qa.get("answer") or "")
            adv = str(qa.get("adversarial_answer") or "")
            ref_row = ref_by_key[(sid, qi)]
            ref_ok = bool(ref_row["correct"])

            recs, _ = sess._retrieve(q, record_hits=False)
            msgs = sess._build_messages(q, recalled_hits=recs, include_window=False)
            resp = llm.chat(
                msgs,
                model=sess.cfg.model,
                max_tokens=int(sess.cfg.reply_max_tokens),
                temperature=float(sess.cfg.reply_temperature),
                session_id=sess.session_id,
                tag="stage1_q8_probe",
            )
            if resp.from_cache and resp.content == ref_row["prediction"]:
                d_same += 1
                prompt_exact_same += 1
                q8_ok = ref_ok
            else:
                verdict = judge.grade(category=cat, question=q, gold=gold, prediction=resp.content, adversarial_answer=adv)
                q8_ok = bool(verdict.correct)
                if q8_ok != ref_ok:
                    flips.append({"qa_idx": qi, "cat": cat, "ref": ref_ok, "q8": q8_ok, "q": q[:80]})

            if cat == 5:
                d_c5_n += 1; d_c5_ref += int(ref_ok); d_c5_q8 += int(q8_ok)
                tot_c5_n += 1; tot_c5_ref += int(ref_ok); tot_c5_q8 += int(q8_ok)
            else:
                d_c14_n += 1; d_c14_ref += int(ref_ok); d_c14_q8 += int(q8_ok)
                tot_c14_n += 1; tot_c14_ref += int(ref_ok); tot_c14_q8 += int(q8_ok)

        per_dialogue.append({
            "sample_id": sid,
            "n_qas": len(qas),
            "exact_prompt_match": f"{d_same}/{len(qas)}",
            "ref_cat1_4": round(d_c14_ref / max(1, d_c14_n), 4),
            "q8_cat1_4": round(d_c14_q8 / max(1, d_c14_n), 4),
            "ref_cat5": round(d_c5_ref / max(1, d_c5_n), 4),
            "q8_cat5": round(d_c5_q8 / max(1, d_c5_n), 4),
            "flips": flips,
        })
        C.log(f"[Stage1/Q8-E2E] {sid}: prompt_match={d_same}/{len(qas)}, cat1-4 {d_c14_ref}/{d_c14_n} -> {d_c14_q8}/{d_c14_n}, cat5 {d_c5_ref}/{d_c5_n} -> {d_c5_q8}/{d_c5_n}")

    del rr_native, emb_native
    gc.collect()
    return {
        "dialogues": dialogue_ids,
        "dual_q8_vram_used_mb": round(mem_both.used_mb, 1) if mem_both.available else 0.0,
        "total_qas": tot_qas,
        "exact_prompt_match_rate": round(prompt_exact_same / max(1, tot_qas), 4),
        "ref_cat1_4": round(tot_c14_ref / max(1, tot_c14_n), 4),
        "q8_cat1_4": round(tot_c14_q8 / max(1, tot_c14_n), 4),
        "delta_cat1_4_pp": round((tot_c14_q8 - tot_c14_ref) * 100.0 / max(1, tot_c14_n), 2),
        "ref_cat5": round(tot_c5_ref / max(1, tot_c5_n), 4),
        "q8_cat5": round(tot_c5_q8 / max(1, tot_c5_n), 4),
        "ref_all": round((tot_c14_ref + tot_c5_ref) / max(1, tot_qas), 4),
        "q8_all": round((tot_c14_q8 + tot_c5_q8) / max(1, tot_qas), 4),
        "llm_stats": llm.stats(),
        "per_dialogue": per_dialogue,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="data/models")
    ap.add_argument("--golden-dir", default="runs/stage0_golden_v04b")
    ap.add_argument("--out", default="runs/stage1_eval.json")
    ap.add_argument("--skip-e2e", action="store_true")
    args = ap.parse_args()

    mdir = Path(args.models_dir)
    gdir = Path(args.golden_dir)
    corp = json.loads((gdir / "embed_corpus.json").read_text(encoding="utf-8"))
    corp_npz = np.load(gdir / "embed_corpus.npz")
    traces = C.read_jsonl(gdir / "recall_traces.jsonl")

    report: dict[str, Any] = {
        "created_at": C.now(),
        "gpu_info": {
            "available": _native.query_gpu_mem_info().available,
            "device_name": _native.query_gpu_mem_info().device_name,
            "total_mb": round(_native.query_gpu_mem_info().total_mb, 1),
        },
    }

    C.log("[Stage1] 1/6 Evaluating Embedder BF16 (GPU)...")
    report["embed_bf16_gpu"] = eval_tokenizer_and_embed(mdir / "qwen3-embedding-0.6b-bf16.gguf", corp, corp_npz, n_gpu_layers=999)
    C.log(f"  -> tok={report['embed_bf16_gpu']['tokenizer_exact_match']}, q128_cos={report['embed_bf16_gpu']['query_128_cos']}, lat={report['embed_bf16_gpu']['single_query_ms']}")

    C.log("[Stage1] 2/6 Evaluating Embedder Q8_0 (GPU)...")
    report["embed_q8_gpu"] = eval_tokenizer_and_embed(mdir / "qwen3-embedding-0.6b-q8_0.gguf", corp, corp_npz, n_gpu_layers=999)
    C.log(f"  -> q128_cos={report['embed_q8_gpu']['query_128_cos']}, lat={report['embed_q8_gpu']['single_query_ms']}")

    C.log("[Stage1] 3/6 Evaluating Embedder Q8_0 (CPU AVX2, 200-sample subset)...")
    report["embed_q8_cpu"] = eval_tokenizer_and_embed(mdir / "qwen3-embedding-0.6b-q8_0.gguf", corp, corp_npz, n_gpu_layers=0, max_samples=200)
    C.log(f"  -> q128_cos={report['embed_q8_cpu']['query_128_cos']}, lat={report['embed_q8_cpu']['single_query_ms']}")

    C.log("[Stage1] 4/6 Evaluating Reranker BF16 (GPU, chunk=8 & chunk=32, all 1,986 QAs)...")
    report["rerank_bf16_gpu_c8"] = eval_reranker(mdir / "qwen3-reranker-0.6b-bf16.gguf", traces, corp, n_gpu_layers=999, chunk_size=8)
    C.log(f"  -> BF16 c8 err={report['rerank_bf16_gpu_c8']['score_abs_err']}, gate={report['rerank_bf16_gpu_c8']['gate_agreement']}, lat32={report['rerank_bf16_gpu_c8']['latency_ms_by_k']['32']}")
    report["rerank_bf16_gpu_c32"] = eval_reranker(mdir / "qwen3-reranker-0.6b-bf16.gguf", traces, corp, n_gpu_layers=999, chunk_size=32, max_qas=100)
    C.log(f"  -> BF16 c32 lat32={report['rerank_bf16_gpu_c32']['latency_ms_by_k']['32']}")

    C.log("[Stage1] 5/6 Evaluating Reranker Q8_0 (GPU all 1,986 QAs + CPU AVX2 60 QAs)...")
    report["rerank_q8_gpu_c8"] = eval_reranker(mdir / "qwen3-reranker-0.6b-q8_0.gguf", traces, corp, n_gpu_layers=999, chunk_size=8)
    C.log(f"  -> Q8 c8 err={report['rerank_q8_gpu_c8']['score_abs_err']}, gate={report['rerank_q8_gpu_c8']['gate_agreement']}, lat32={report['rerank_q8_gpu_c8']['latency_ms_by_k']['32']}")
    report["rerank_q8_gpu_c32"] = eval_reranker(mdir / "qwen3-reranker-0.6b-q8_0.gguf", traces, corp, n_gpu_layers=999, chunk_size=32, max_qas=100)
    C.log(f"  -> Q8 c32 lat32={report['rerank_q8_gpu_c32']['latency_ms_by_k']['32']}")
    report["rerank_q8_cpu_c8"] = eval_reranker(mdir / "qwen3-reranker-0.6b-q8_0.gguf", traces, corp, n_gpu_layers=0, chunk_size=8, max_qas=60, bench_ks=(8, 16), bench_n=10)
    C.log(f"  -> Q8 CPU err={report['rerank_q8_cpu_c8']['score_abs_err']}, lat8={report['rerank_q8_cpu_c8']['latency_ms_by_k']['8']}, lat16={report['rerank_q8_cpu_c8']['latency_ms_by_k']['16']}")

    if not args.skip_e2e:
        C.log("[Stage1] 6/6 Running Q8_0 end-to-end LoCoMo QA on 3 dialogues (conv-26, conv-41, conv-47)...")
        report["q8_e2e_3dialogues"] = eval_q8_end_to_end_dialogues(
            mdir / "qwen3-embedding-0.6b-q8_0.gguf",
            mdir / "qwen3-reranker-0.6b-q8_0.gguf",
            Path("data/locomo10.json"),
            Path("configs/benchmark_opencode_go.json"),
            gdir,
            Path("runs/locomo_memkernel_128kb_v04b.json"),
            ["conv-26", "conv-41", "conv-47"],
        )

    C.write_json(Path(args.out), report)
    C.log(f"[Stage1] Saved report -> {args.out}")


if __name__ == "__main__":
    main()
