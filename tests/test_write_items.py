from __future__ import annotations

import numpy as np
import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.store import MemKernelStore


class CountingEmbedder(HashEmbedder):
    def __init__(self, dim: int = 32) -> None:
        super().__init__(dim=dim)
        self.batch_sizes: list[int] = []
        self.total_docs: int = 0

    def embed_docs(self, texts, dim: int | None = None):
        texts = list(texts)
        self.batch_sizes.append(len(texts))
        self.total_docs += len(texts)
        return super().embed_docs(texts, dim=dim)


def _make_store() -> tuple[MemKernelStore, CountingEmbedder]:
    cfg = StoreConfig(capacity_kb=64, use_reranker=False)
    emb = CountingEmbedder(dim=cfg.dim)
    st = MemKernelStore(
        CharTokenizer(),
        emb,
        reranker=LexReranker(),
        config=cfg,
    )
    return st, emb


def test_write_items_batches_once_and_matches_read() -> None:
    st, emb = _make_store()
    texts = [f"User preference item {i}: prefers tool-{i}" for i in range(40)]
    ids = st.write_items(texts, entities=["prefs"])

    assert len(ids) == 40
    # 40 items split across two GPU-sized batches (32 + 8), with zero duplicate embedding passes
    assert emb.batch_sizes == [32, 8]
    assert emb.total_docs == 40

    res = st.read("prefers tool-37", use_reranker=False)
    assert any("tool-37" in it.text for it in res)


def test_write_items_empty_and_no_index() -> None:
    st, emb = _make_store()
    assert st.write_items([]) == []
    assert emb.batch_sizes == []

    ids = st.write_items(["alpha note", "beta note"], index_vec=False)
    assert len(ids) == 2
    assert emb.batch_sizes == []


def test_write_items_empty_element_raises() -> None:
    st, emb = _make_store()
    with pytest.raises(ValueError):
        st.write_items(["valid note", "   "])
    # Only the non-empty text was embedded; the empty text triggers the same validation error as write_item().
    assert emb.total_docs == 1
