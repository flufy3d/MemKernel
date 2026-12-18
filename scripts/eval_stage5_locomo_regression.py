#!/usr/bin/env python3
"""Stage 5 Full LoCoMo 10-Dialogue (1,986 QAs) Regression Runner via Python Bindings -> C++ Core.

Modes:
  - exact_replay : Stage 0 snapshots + frozen Stage 0 embed/rerank scores via host callbacks +
                   C++ MemKernelSession + .memkernel_cache/llm/ + official LoCoMoJudge.
                   Proves C++ core matches frozen v0.4b baseline (Cat1-4 61.36%, Cat5 93.27%, All 68.53%).
  - bf16         : Live llama.cpp GPU BF16 (qwen3-embedding/reranker-0.6b-bf16.gguf, chunk_size=8,
                   retrieval use_cache=False) + C++ MemKernelSession + .memkernel_cache/llm/ +
                   strict OpenCode Go billing guard (cost == 0, rolling < 80%) for any changed prompts.
  - q8_0         : Live llama.cpp GPU Q8_0 (qwen3-embedding/reranker-0.6b-q8_0.gguf, chunk_size=8,
                   retrieval use_cache=False) + C++ MemKernelSession + official LoCoMoJudge.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import (
    CheckpointStore,
    QuotaGuard,
    llm_counter_delta,
    llm_counter_snapshot,
    serialize_retrieval_stack,
    summarize_audit_log,
)
from benchmarks.judges import LoCoMoJudge
from benchmarks.locomo import _locomo_qa_key, evaluate_locomo_dialogue, summarize_locomo_rows
from memkernel import common as C
from memkernel.config import MemKernelConfig
from memkernel.embed import build_retrieval_stack
from memkernel.llm import build_llm_client


class Stage0FrozenRetrieval:
    """Host callbacks serving exact Stage 0 frozen tokenizer, query embeddings, and rerank scores."""

    def __init__(self, golden_dir: Path) -> None:
        corpus_meta = json.loads((golden_dir / "embed_corpus.json").read_text(encoding="utf-8"))
        corpus_npz = np.load(golden_dir / "embed_corpus.npz")

        self._tok_map: dict[str, list[int]] = {}
        self._id2str: dict[int, str] = {}
        # Build token map from embed_corpus.json
        for item in corpus_meta.get("items", []):
            txt = str(item.get("text", ""))
            ids = [int(x) for x in item.get("token_ids", [])]
            self._tok_map[txt] = ids

        # Load query embeddings & rerank score maps from recall_traces.jsonl
        self._q_emb: dict[str, np.ndarray] = {}
        self._rr_scores: dict[tuple[str, str], float] = {}
        with (golden_dir / "recall_traces.jsonl").open("r", encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                qc = str(row["query_clean"])
                self._q_emb[qc] = np.asarray(row["query_emb_128"], dtype=np.float32)
                for c in row.get("coarse_candidates", []):
                    rr_doc = str(c.get("rr_doc") or c.get("text") or "")
                    self._rr_scores[(qc, rr_doc)] = float(c["rerank_raw"])

        # Fallback real llama.cpp tokenizer for exact BPE encode/decode of any store item text
        from memkernel.embed import LlamaCppEmbedder, LlamaCppTokenizer
        self._tok_emb = LlamaCppEmbedder(
            model_path="qwen3-embedding-0.6b-bf16.gguf",
            device="cpu",
            n_gpu_layers=0,
            lazy=False,
            use_cache=False,
        )
        self._native_tok = LlamaCppTokenizer(self._tok_emb)

        self.dim = 128
        self.n_emb_calls = 0
        self.n_rr_calls = 0
        self.n_rr_hits = 0
        self.n_rr_misses = 0

    def encode(self, text: str) -> list[int]:
        if text in self._tok_map:
            return list(self._tok_map[text])
        return list(self._native_tok.encode(text))

    def decode(self, ids: list[int]) -> str:
        return str(self._native_tok.decode([int(x) for x in ids]))

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))

    def embed_query(self, text: str, dim: int = 128) -> np.ndarray:
        self.n_emb_calls += 1
        qc = C.clean_text(text)
        v = self._q_emb.get(qc)
        if v is None:
            raise KeyError(f"Frozen Stage 0 query embedding missing for: {qc[:100]!r}")
        return v[:dim].astype(np.float32)

    def embed_docs(self, texts: list[str], dim: int = 128) -> np.ndarray:
        raise RuntimeError("embed_docs should not be called during read-only snapshot replay")

    def score(self, query: str, docs: list[str], instruction: str = "") -> list[float]:
        self.n_rr_calls += 1
        qc = C.clean_text(query)
        out = []
        for d in docs:
            sc = self._rr_scores.get((qc, d))
            if sc is None:
                self.n_rr_misses += 1
                out.append(0.0)
            else:
                self.n_rr_hits += 1
                out.append(sc)
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "backend": "stage0_frozen_replay",
            "n_emb_calls": self.n_emb_calls,
            "n_rr_calls": self.n_rr_calls,
            "n_rr_hits": self.n_rr_hits,
            "n_rr_misses": self.n_rr_misses,
        }


def run_mode(
    mode: str,
    samples: list[dict[str, Any]],
    cfg_path: Path,
    golden_dir: Path,
    out_dir: Path,
    *,
    http_workers: int = 6,
    rolling_pause_pct: float = 80.0,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg = MemKernelConfig.from_file(cfg_path)
    cfg.apply_env_overrides()
    cfg.llm.use_cache = True
    cfg.llm.enforce_go_billing = True

    if mode == "exact_replay":
        frozen = Stage0FrozenRetrieval(golden_dir)
        tok, emb, rr = frozen, frozen, frozen
        precision_label = "stage0_frozen_bf16"
    elif mode in ("bf16", "q8_0"):
        cfg.retrieval.backend = "llama_cpp"
        cfg.retrieval.embed_model = f"qwen3-embedding-0.6b-{mode}.gguf"
        cfg.retrieval.rerank_model = f"qwen3-reranker-0.6b-{mode}.gguf"
        cfg.retrieval.device = "cuda"
        cfg.retrieval.n_gpu_layers = 999
        cfg.retrieval.rerank_chunk_size = 8
        cfg.retrieval.use_cache = False  # Live GPU inference on every single QA!
        tok, emb, rr = build_retrieval_stack(cfg.retrieval, lazy=False)
        tok, emb, rr = serialize_retrieval_stack(tok, emb, rr)
        precision_label = f"llama_cpp_gpu_{mode}"
    else:
        raise ValueError(f"unknown mode {mode}")

    llm = build_llm_client(cfg.llm)
    judge = LoCoMoJudge(llm, model=cfg.llm.model)
    qguard = QuotaGuard(llm, rolling_pause_pct=rolling_pause_pct, enabled=True)
    snap_dir = golden_dir / "snapshots"
    ckpt_path = out_dir / f"stage5_locomo_{mode}.jsonl"
    checkpoint = CheckpointStore(ckpt_path, _locomo_qa_key)

    before_llm = llm_counter_snapshot(llm)
    qguard.check_and_wait(f"stage5/{mode} preflight")

    rows: list[dict[str, Any]] = []
    for di, sample in enumerate(samples, start=1):
        sid = str(sample.get("sample_id"))
        C.log(f"[Stage5/{mode}] Dialogue {di}/{len(samples)}: {sid} ({len(sample.get('qa') or [])} QAs)")
        d_rows = evaluate_locomo_dialogue(
            sample,
            cfg,
            llm,
            tok,
            emb,
            rr,
            arm="memkernel",
            judge=judge,
            checkpoint=checkpoint,
            snapshot_dir=snap_dir,
            quota_guard=qguard,
            quota_check_every=100,
            http_workers=http_workers,
        )
        rows.extend(d_rows)
        d14 = [r["correct"] for r in d_rows if int(r.get("category") or 0) != 5]
        d5 = [r["correct"] for r in d_rows if int(r.get("category") or 0) == 5]
        C.log(
            f"[Stage5/{mode}] {sid} done: cat1-4={sum(d14)/max(1, len(d14)):.4f}, "
            f"cat5={sum(d5)/max(1, len(d5)):.4f}, "
            f"probe_cache_hits={sum(1 for r in d_rows if r.get('from_cache'))}/{len(d_rows)}"
        )

    after_llm = llm_counter_snapshot(llm)
    delta = llm_counter_delta(before_llm, after_llm)
    elapsed_s = round(time.perf_counter() - t0, 2)

    ret_stats = {
        "mode": mode,
        "precision": precision_label,
        "embed": emb.stats() if hasattr(emb, "stats") else {},
        "rerank": rr.stats() if (rr is not None and hasattr(rr, "stats")) else {},
        "vram": C.vram_stats(),
    }
    summary = summarize_locomo_rows(
        rows,
        arm="memkernel",
        capacity_kb=cfg.store.capacity_kb,
        model=cfg.llm.model,
        llm_stats=llm.stats(),
        retrieval_stats=ret_stats,
        quota_history=qguard.history,
    )
    probe_cache_hits = sum(1 for r in rows if r.get("from_cache"))
    total_calls = delta["live_calls"] + delta["cache_hits"]
    summary["stage5_meta"] = {
        "mode": mode,
        "precision": precision_label,
        "elapsed_s": elapsed_s,
        "probe_cache_hits": probe_cache_hits,
        "probe_total": len(rows),
        "probe_cache_hit_rate": round(probe_cache_hits / max(1, len(rows)), 4),
        "total_llm_calls_delta": total_calls,
        "total_llm_cache_hits_delta": delta["cache_hits"],
        "total_llm_live_calls_delta": delta["live_calls"],
        "total_llm_cache_hit_rate": round(delta["cache_hits"] / max(1, total_calls), 4) if total_calls else 1.0,
        "llm_cost_usd": delta["cost_usd"],
        "billing_audit": summarize_audit_log(),
    }

    out_path = out_dir / f"stage5_locomo_{mode}.json"
    C.write_json(out_path, summary)

    # Compare vs frozen Stage 0 v0.4b
    ref_manifest = json.loads((golden_dir / "manifest.json").read_text(encoding="utf-8"))
    ref = ref_manifest["locomo_v04b_summary"]
    d14_pp = round((summary["accuracy_cat1_4"] - ref["accuracy_cat1_4"]) * 100.0, 2)
    d5_pp = round((summary["accuracy_cat5_adversarial"] - ref["accuracy_cat5_adversarial"]) * 100.0, 2)
    dall_pp = round((summary["accuracy"] - ref["accuracy"]) * 100.0, 2)
    print(
        f"\n=== Stage 5 [{mode}] Summary ({elapsed_s:.1f}s) ===\n"
        f"  Cat 1-4 : {summary['accuracy_cat1_4']*100:.2f}% (ref {ref['accuracy_cat1_4']*100:.2f}%, delta {d14_pp:+.2f} pp)\n"
        f"  Cat 5   : {summary['accuracy_cat5_adversarial']*100:.2f}% (ref {ref['accuracy_cat5_adversarial']*100:.2f}%, delta {d5_pp:+.2f} pp)\n"
        f"  All 5   : {summary['accuracy']*100:.2f}% (ref {ref['accuracy']*100:.2f}%, delta {dall_pp:+.2f} pp)\n"
        f"  By Cat  : {summary['by_category']}\n"
        f"  Probe Cache Hits : {probe_cache_hits}/{len(rows)} ({summary['stage5_meta']['probe_cache_hit_rate']*100:.2f}%)\n"
        f"  All LLM Calls    : cache={delta['cache_hits']} live={delta['live_calls']} cost=${delta['cost_usd']:.6f}\n"
        f"  Saved -> {out_path}\n"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", nargs="+", choices=("exact_replay", "bf16", "q8_0"), default=["exact_replay"])
    ap.add_argument("--data", type=Path, default=ROOT / "data/locomo10.json")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/benchmark_opencode_go.json")
    ap.add_argument("--golden-dir", type=Path, default=ROOT / "runs/stage0_golden_v04b")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--http-workers", type=int, default=6)
    ap.add_argument("--rolling-pause-pct", type=float, default=80.0)
    args = ap.parse_args()

    samples = json.loads(args.data.read_text(encoding="utf-8"))
    for mode in args.modes:
        run_mode(
            mode,
            samples,
            args.config,
            args.golden_dir,
            args.out_dir,
            http_workers=args.http_workers,
            rolling_pause_pct=args.rolling_pause_pct,
        )


if __name__ == "__main__":
    main()
