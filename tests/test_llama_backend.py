"""Stage 1 unit & golden parity tests for the native llama.cpp retrieval backend."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from memkernel.config import MemKernelConfig, RetrievalConfig
from memkernel.embed import (
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    build_retrieval_stack,
    resolve_gguf_path,
)

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = ROOT / "runs" / "stage0_golden_v04b"


def _has_gguf(name: str) -> bool:
    try:
        resolve_gguf_path(name)
        return True
    except FileNotFoundError:
        return False


def test_all_configs_load_with_llama_cpp_backend():
    for path in sorted((ROOT / "configs").glob("*.json")):
        cfg = MemKernelConfig.from_file(path)
        assert cfg.retrieval.backend == "llama_cpp", f"{path.name} expected llama_cpp"
        assert cfg.retrieval.embed_model.endswith(".gguf")
        assert cfg.retrieval.rerank_model.endswith(".gguf")


def test_no_pytorch_import_in_memkernel_embed():
    src = (ROOT / "memkernel" / "embed.py").read_text(encoding="utf-8")
    assert "import torch" not in src
    assert "_RerankGraphs" not in src
    assert "local_qwen" not in src


def test_build_retrieval_stack_cpu_hash():
    tok, emb, rr = build_retrieval_stack(RetrievalConfig(backend="cpu_hash"))
    assert tok.count_tokens("hello") == 5
    v = emb.embed_query("hello", dim=128)
    assert v.shape == (128,)
    assert rr is not None and len(rr.score("hello", ["hello world"])) == 1


@pytest.mark.skipif(
    not (_has_gguf("qwen3-embedding-0.6b-bf16.gguf") and _has_gguf("qwen3-reranker-0.6b-bf16.gguf") and GOLDEN_DIR.exists()),
    reason="GGUF models or Stage 0 golden corpus not present",
)
def test_llama_cpp_bf16_gpu_golden_parity(tmp_path):
    cfg = RetrievalConfig(
        backend="llama_cpp",
        embed_model="qwen3-embedding-0.6b-bf16.gguf",
        rerank_model="qwen3-reranker-0.6b-bf16.gguf",
        n_gpu_layers=999,
        rerank_chunk_size=8,
        use_cache=False,
        cache_dir=str(tmp_path / "cache"),
    )
    tok, emb, rr = build_retrieval_stack(cfg, lazy=True)
    assert isinstance(tok, LlamaCppTokenizer)
    assert isinstance(emb, LlamaCppEmbedder)
    assert isinstance(rr, LlamaCppReranker)

    try:
        corp = json.loads((GOLDEN_DIR / "embed_corpus.json").read_text(encoding="utf-8"))
        npz = np.load(GOLDEN_DIR / "embed_corpus.npz")

        # Tokenizer 100% exact parity on first 100 golden docs
        for text, ref_ids in zip(corp["docs"][:100], corp["doc_token_ids"][:100]):
            assert tok.encode(text) == ref_ids

        # Embedder 128-dim cosine similarity vs Stage 0 PyTorch bf16
        ref_q128 = npz["q_cached_128"][:20]
        got_q128 = np.stack([emb.embed_query(q, dim=128) for q in corp["queries"][:20]])
        cos = np.sum(got_q128 * ref_q128, axis=1)
        assert float(cos.mean()) >= 0.9995
        assert float(cos.min()) >= 0.9990

        # Reranker parity on first 5 golden QAs
        errs = []
        with open(GOLDEN_DIR / "recall_traces.jsonl", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= 5:
                    break
                row = json.loads(line)
                cands = row["coarse_candidates"]
                docs = [c["rr_doc"] for c in cands]
                ref = np.array([c["rerank_raw"] for c in cands], dtype=np.float64)
                got = np.array(rr.score(row["query_clean"], docs, use_cache=False), dtype=np.float64)
                errs.append(np.abs(got - ref))
        all_errs = np.concatenate(errs)
        assert float(all_errs.mean()) <= 0.015
        assert float(np.median(all_errs)) <= 0.005
    finally:
        rr.close()
        emb.close()


@pytest.mark.skipif(
    not (_has_gguf("qwen3-embedding-0.6b-q8_0.gguf") and _has_gguf("qwen3-reranker-0.6b-q8_0.gguf") and GOLDEN_DIR.exists()),
    reason="Q8_0 GGUF models or Stage 0 golden corpus not present",
)
def test_llama_cpp_q8_cpu_avx2_smoke(tmp_path):
    cfg = RetrievalConfig(
        backend="llama_cpp",
        embed_model="qwen3-embedding-0.6b-q8_0.gguf",
        rerank_model="qwen3-reranker-0.6b-q8_0.gguf",
        device="cpu",
        rerank_chunk_size=8,
        use_cache=False,
        cache_dir=str(tmp_path / "cache_cpu"),
    )
    tok, emb, rr = build_retrieval_stack(cfg, lazy=True)
    try:
        assert emb.n_gpu_layers == 0
        assert rr.n_gpu_layers == 0
        corp = json.loads((GOLDEN_DIR / "embed_corpus.json").read_text(encoding="utf-8"))
        npz = np.load(GOLDEN_DIR / "embed_corpus.npz")

        v = emb.embed_query(corp["queries"][0], dim=128)
        cos = float(np.dot(v, npz["q_cached_128"][0]))
        assert cos >= 0.998

        with open(GOLDEN_DIR / "recall_traces.jsonl", encoding="utf-8") as f:
            row = json.loads(f.readline())
        cands = row["coarse_candidates"][:4]
        scores = rr.score(row["query_clean"], [c["rr_doc"] for c in cands], use_cache=False)
        ref = [c["rerank_raw"] for c in cands]
        assert len(scores) == 4
        assert max(abs(a - b) for a, b in zip(scores, ref)) < 0.12
    finally:
        rr.close()
        emb.close()
