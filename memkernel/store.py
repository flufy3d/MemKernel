"""Thin Python binding wrapper around the native C++ MemKernel 5-zone semantic paging store (`libmemkernel`).

All storage buffers, invariants, transactions, MVCC cold history, tiered eviction, binary `.npz`
persistence, and dual-seed + 1-hop + recognition-gate read paths execute in C++ (`cpp/src/mk_store.cpp`).
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from . import _native as _N
from . import common as C
from .config import StoreConfig

# ---------------------------------------------------------------- Physical byte constants
TOKEN_BYTES = 3
PAGE_HEADER_BYTES = 4
DEFAULT_PAGE_TOKENS = 16
PAGE_BYTES = PAGE_HEADER_BYTES + DEFAULT_PAGE_TOKENS * TOKEN_BYTES  # 52 B
DEFAULT_DIM = C.EMBED_DIM                                           # 128
INDEX_META_BYTES = 8
INDEX_ENTRY_BYTES = DEFAULT_DIM + INDEX_META_BYTES                  # 136 B
ITEM_ENTRY_BYTES = 28
ENT_ENTRY_BYTES = 14
NAME_BYTES_PER_ENT = 15
EDGE_ENTRY_BYTES = 4

NONE16 = 0xFFFF
MAX_TOKEN_ID = (1 << 24) - 1
DAY_SHIFT = 20
TICK_MASK = (1 << DAY_SHIFT) - 1
MAX_DAY = (1 << (32 - DAY_SHIFT)) - 1

PF_USED = 1
IF_USED, IF_CHUNK, IF_MERGED, IF_DISTILLED, IF_HISTORY = 1, 2, 4, 8, 16
EF_USED, EF_DIRTY, EF_EVENT, EF_LITERAL = 1, 2, 4, 8

ITEM_DTYPE = np.dtype([
    ("item_id", "<u2"), ("head_page", "<u2"), ("n_tokens", "<u2"), ("n_pages", "u1"), ("n_index", "u1"),
    ("kind", "u1"), ("meta", "u1"), ("status", "u1"), ("flags", "u1"),
    ("created", "<u4"), ("last_hit", "<u4"), ("useful_hits", "<u2"), ("src_count", "<u2"),
    ("lit_count", "u1"), ("merge_gen", "u1"), ("parent_event", "<u2"),
])
ENT_DTYPE = np.dtype([
    ("ent_id", "<u2"), ("canonical_id", "<u2"), ("name_off", "<u4"), ("name_len", "u1"), ("flags", "u1"),
    ("degree", "<u2"), ("last_day", "<u2"),
])
EDGE_DTYPE = np.dtype([("ent_id", "<u2"), ("item_id", "<u2")])
INDEX_META_DTYPE = np.dtype([("item_id", "<u2"), ("seg_off", "<u2"), ("seg_len", "<u2"), ("scale", "<f2")])

# Re-export native exception types so C++ errors match Python except clauses directly.
StoreError = _N.StoreError
InvariantError = _N.InvariantError
SourceLockError = _N.SourceLockError
WriteRejectedError = _N.WriteRejectedError
TxBudgetError = _N.TxBudgetError


# ---------------------------------------------------------------- Semantic enums & bit-packing
class ItemKind(IntEnum):
    BUFFER = 0
    EPISODIC = 1
    FACT = 2
    STYLE_FOCUS = 3


class ItemSrc(IntEnum):
    U = 0
    T = 1
    A = 2


class ItemOwner(IntEnum):
    USER = 0
    ASSISTANT = 1
    OTHER = 2
    TOOL = 3


class ItemTier(IntEnum):
    CORE = 0
    DURABLE = 1
    EVENT = 2
    BUFFER = 3


class ItemStatus(IntEnum):
    FREE = 0
    ACTIVE = 1


def pack_meta(src: ItemSrc, owner: ItemOwner, tier: ItemTier) -> int:
    return (int(src) & 0x3) | ((int(owner) & 0x3) << 2) | ((int(tier) & 0x3) << 4)


def unpack_meta(meta: int) -> tuple[ItemSrc, ItemOwner, ItemTier]:
    return ItemSrc(meta & 0x3), ItemOwner((meta >> 2) & 0x3), ItemTier((meta >> 4) & 0x3)


def as_src(v) -> ItemSrc:
    if isinstance(v, ItemSrc):
        return v
    if isinstance(v, str):
        return ItemSrc[v.strip().upper()]
    return ItemSrc(int(v))


def as_owner(v) -> ItemOwner:
    if isinstance(v, ItemOwner):
        return v
    if isinstance(v, str):
        k = v.strip().upper()
        return ItemOwner[k] if k in ItemOwner.__members__ else ItemOwner.OTHER
    return ItemOwner(int(v))


def as_tier(v) -> ItemTier:
    if isinstance(v, ItemTier):
        return v
    if isinstance(v, str):
        k = v.strip().upper()
        return ItemTier[k] if k in ItemTier.__members__ else ItemTier.EVENT
    return ItemTier(int(v))


# ---------------------------------------------------------------- Layout & ReadHit
@dataclass(frozen=True)
class StoreLayout:
    capacity_bytes: int
    page_tokens: int
    page_bytes: int
    dim: int
    index_entry_bytes: int
    P: int
    I: int
    M: int
    E: int
    G: int
    name_arena_bytes: int
    tx_bytes: int
    page_pool_bytes: int
    index_bytes: int
    item_bytes: int
    ent_bytes: int
    edge_bytes: int
    graph_bytes: int
    layout_bytes: int
    slack_bytes: int

    def as_dict(self) -> dict:
        return asdict(self)


def _to_native_config(cfg: StoreConfig) -> _N.StoreConfig:
    c = _N.StoreConfig()
    c.capacity_bytes = int(cfg.capacity_bytes)
    c.page_tokens = int(cfg.page_tokens)
    c.dim = int(cfg.dim)
    c.tx_bytes = int(cfg.tx_bytes or 0)
    c.index_mult = float(cfg.index_mult)
    c.ent_mult = float(cfg.ent_mult)
    c.edge_mult = float(cfg.edge_mult)
    c.item_mult = float(cfg.item_mult)
    c.low_water_online = float(cfg.low_water_online)
    c.low_water_sleep = float(cfg.low_water_sleep)
    c.low_water_archive = float(cfg.low_water_archive)
    c.archive_superseded = bool(cfg.archive_superseded)
    c.history_coarse_penalty = float(cfg.history_coarse_penalty)
    c.max_entities_per_item = int(cfg.max_entities_per_item)
    c.max_name_bytes = int(cfg.max_name_bytes)
    c.theta_syn = float(cfg.theta_syn)
    c.merge_entities_by_embedding = bool(cfg.merge_entities_by_embedding)
    c.tool_chunk_tokens = int(cfg.tool_chunk_tokens)
    c.tool_max_chunks = int(cfg.tool_max_chunks)
    c.style_max_tokens = int(cfg.style_max_tokens)
    c.m_dense = int(cfg.m_dense)
    c.k_cand = int(cfg.k_cand)
    c.k_one_hop_reserve = int(cfg.k_one_hop_reserve)
    c.use_one_hop = bool(cfg.use_one_hop)
    c.use_reranker = bool(cfg.use_reranker)
    c.use_tier_eviction = bool(cfg.use_tier_eviction)
    c.tau_rel = float(cfg.tau_rel)
    c.tau_gate = float(cfg.tau_gate)
    c.read_token_budget = int(cfg.read_token_budget)
    c.logdet_tau = float(cfg.logdet_tau)
    c.logdet_gamma = float(cfg.logdet_gamma)
    c.logdet_beta = float(cfg.logdet_beta)
    c.lex_weight = float(cfg.lex_weight)
    c.ent_weight = float(cfg.ent_weight)
    c.bridge_alpha = float(cfg.bridge_alpha)
    c.facloc_lam_e = float(cfg.facloc_lam_e)
    c.facloc_lam_t = float(cfg.facloc_lam_t)
    c.evict_alpha = float(cfg.evict_alpha)
    c.evict_beta = float(cfg.evict_beta)
    c.verify_every_op = bool(cfg.verify_every_op)
    return c


def _from_native_layout(L: _N.StoreLayout) -> StoreLayout:
    return StoreLayout(
        capacity_bytes=int(L.capacity_bytes),
        page_tokens=int(L.page_tokens),
        page_bytes=int(L.page_bytes),
        dim=int(L.dim),
        index_entry_bytes=int(L.index_entry_bytes),
        P=int(L.P), I=int(L.I), M=int(L.M), E=int(L.E), G=int(L.G),
        name_arena_bytes=int(L.name_arena_bytes),
        tx_bytes=int(L.tx_bytes),
        page_pool_bytes=int(L.page_pool_bytes),
        index_bytes=int(L.index_bytes),
        item_bytes=int(L.item_bytes),
        ent_bytes=int(L.ent_bytes),
        edge_bytes=int(L.edge_bytes),
        graph_bytes=int(L.graph_bytes),
        layout_bytes=int(L.layout_bytes),
        slack_bytes=int(L.slack_bytes),
    )


def compute_layout(
    capacity_bytes: int = 128 * 1024,
    page_tokens: int = DEFAULT_PAGE_TOKENS,
    dim: int = DEFAULT_DIM,
    tx_bytes: Optional[int] = None,
    ent_mult: float = 0.95,
    edge_mult: float = 0.48,
    index_mult: float = 1.42,
    item_mult: float = 0.95,
) -> StoreLayout:
    c = _N.StoreConfig()
    c.capacity_bytes = int(capacity_bytes)
    c.page_tokens = int(page_tokens)
    c.dim = int(dim)
    c.tx_bytes = 0 if tx_bytes is None else int(tx_bytes)
    c.ent_mult = float(ent_mult)
    c.edge_mult = float(edge_mult)
    c.index_mult = float(index_mult)
    c.item_mult = float(item_mult)
    return _from_native_layout(_N.compute_layout(c))


@dataclass
class ReadHit:
    item_id: int
    text: str
    kind: ItemKind
    src: ItemSrc
    owner: ItemOwner
    tier: ItemTier
    day: int
    n_tokens: int
    dense_score: float
    sparse_score: float
    hop_score: float
    coarse_score: float
    rerank_score: float
    entities: list[str] = field(default_factory=list)
    is_history: bool = False
    superseded_day: int = 0


def _from_native_hit(h: _N.ReadHit) -> ReadHit:
    return ReadHit(
        item_id=int(h.item_id),
        text=str(h.text),
        kind=ItemKind(int(h.kind)),
        src=ItemSrc(int(h.src)),
        owner=ItemOwner(int(h.owner)),
        tier=ItemTier(int(h.tier)),
        day=int(h.day),
        n_tokens=int(h.n_tokens),
        dense_score=float(h.dense_score),
        sparse_score=float(h.sparse_score),
        hop_score=float(h.hop_score),
        coarse_score=float(h.coarse_score),
        rerank_score=float(h.rerank_score),
        entities=list(h.entities),
        is_history=bool(h.is_history),
        superseded_day=int(h.superseded_day),
    )


# ================================================================== MemKernelStore (thin C++ shell)
class MemKernelStore:
    """Thin Python wrapper over native C++ `mk::Store` (`libmemkernel`)."""

    def __init__(self, tokenizer, embedder, reranker=None, config: Optional[StoreConfig] = None):
        self.tok = tokenizer
        self.emb = embedder
        self.rr = reranker
        self.cfg = config or StoreConfig()
        assert self.cfg.capacity_bytes is not None

        # Zero-overhead direct C++ pointer path when using uncached preloaded LlamaCpp models
        native_emb = None
        native_rr = None
        if getattr(embedder, "_native", None) is not None and not getattr(embedder, "use_cache", True):
            native_emb = embedder._native
        if reranker is not None and getattr(reranker, "_native", None) is not None and not getattr(reranker, "use_cache", True):
            native_rr = reranker._native

        self._native = _N.Store(
            _to_native_config(self.cfg),
            tok=None if (native_emb is not None and getattr(tokenizer, "_embedder", None) is embedder) else tokenizer,
            emb=embedder,
            rr=reranker,
            native_emb=native_emb,
            native_rr=native_rr,
        )
        self.layout = _from_native_layout(self._native.layout)

    # ---------------------------------------------------------------- Buffer views & properties
    @property
    def pages(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_pages_bytes(), dtype=np.uint8).reshape((self.layout.P, self.layout.page_bytes))

    @property
    def idx_vecs(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_idx_vecs_bytes(), dtype=np.int8).reshape((self.layout.I, self.layout.dim))

    @property
    def idx_meta(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_idx_meta_bytes(), dtype=INDEX_META_DTYPE)

    @property
    def items(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_items_bytes(), dtype=ITEM_DTYPE)

    @property
    def ents(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_ents_bytes(), dtype=ENT_DTYPE)

    @property
    def name_arena(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_name_arena_bytes(), dtype=np.uint8)

    @property
    def edges(self) -> np.ndarray:
        return np.frombuffer(self._native.raw_edges_bytes(), dtype=EDGE_DTYPE)

    @property
    def cur_day(self) -> int:
        return int(self._native.cur_day)

    @property
    def tick(self) -> int:
        return int(self._native.tick)

    @property
    def style_item_id(self) -> int:
        return int(self._native.style_item_id)

    @property
    def stats_counters(self) -> dict[str, int]:
        return dict(self._native.counters())

    # ---------------------------------------------------------------- Byte accounting & atomic Tx
    def buffer_bytes(self) -> int:
        return int(self._native.buffer_bytes())

    def snapshot_bytes(self):
        return self._native.snapshot_bytes()

    def restore_bytes(self, snap) -> None:
        self._native.restore_bytes(snap)

    def snapshot_hash(self) -> str:
        return str(self._native.snapshot_hash())

    def verify_invariants(self) -> None:
        self._native.verify_invariants()

    @contextmanager
    def transaction(self, staged_bytes: int = 0):
        self._native.begin_tx(int(staged_bytes))
        try:
            yield self
            self._native.commit_tx()
        except Exception:
            self._native.rollback_tx()
            raise

    def tx_charge(self, n_bytes: int) -> None:
        self._native.tx_charge(int(n_bytes))

    # ---------------------------------------------------------------- Watermarks & inspection
    def pressure(self) -> float:
        return float(self._native.pressure())

    def usage_report(self) -> dict[str, Any]:
        return json.loads(self._native.usage_json())

    def read_item_text(self, item_id: int) -> str:
        return str(self._native.read_item_text(int(item_id)))

    def get_entity_name(self, ent_id: int) -> str:
        return str(self._native.get_entity_name(int(ent_id)))

    def item_entities(self, item_id: int) -> list[str]:
        return list(self._native.item_entities(int(item_id)))

    def item_canonical_ids(self, item_id: int) -> set[int]:
        return {int(x) for x in self._native.item_canonical_ids(int(item_id))}

    def is_history_item(self, item_id: int) -> bool:
        return bool(self._native.is_history_item(int(item_id)))

    def active_items(self, *, include_history: bool = True) -> list[dict[str, Any]]:
        out = []
        for it in self._native.active_items(include_history=bool(include_history)):
            out.append({
                "item_id": int(it.item_id),
                "text": str(it.text),
                "kind": ItemKind(int(it.kind)).name,
                "src": ItemSrc(int(it.src)).name,
                "owner": ItemOwner(int(it.owner)).name.lower(),
                "tier": ItemTier(int(it.tier)).name.lower(),
                "day": int(it.day),
                "n_tokens": int(it.n_tokens),
                "useful_hits": int(it.useful_hits),
                "entities": list(it.entities),
                "is_history": bool(it.is_history),
                "superseded_day": int(it.superseded_day),
            })
        return out

    def dirty_canonical_clusters(self) -> dict[int, list[int]]:
        return {int(cid): [int(i) for i in iids] for cid, iids in self._native.dirty_canonical_clusters()}

    def clear_dirty_flags(self) -> None:
        self._native.clear_dirty_flags()

    def compact_name_arena(self) -> int:
        return int(self._native.compact_name_arena())

    def gc_orphan_entities(self) -> int:
        return int(self._native.gc_orphan_entities())

    def shadow_price(self) -> float:
        return float(self._native.shadow_price())

    def _eviction_key(self, iid: int) -> tuple[int, float, int]:
        band, ret, cr = self._native.eviction_key(int(iid))
        return (int(band), float(ret), int(cr))

    def _evict_one(self, *, protect: set[int] = frozenset(), allow_core: bool = True) -> Optional[int]:
        got = self._native.evict_one({int(x) for x in protect}, bool(allow_core))
        return None if got is None else int(got)

    def evict_to_low_water(self, target_water: Optional[float] = None) -> int:
        return int(self._native.evict_to_low_water(None if target_water is None else float(target_water)))

    def _find_or_create_entity(self, raw_name: str, *, is_event: bool = False) -> Optional[int]:
        got = self._native.find_or_create_entity(str(raw_name), bool(is_event))
        return None if got is None else int(got)

    # ---------------------------------------------------------------- Writes
    def advance_day(self, day: Optional[int] = None) -> None:
        self._native.advance_day(None if day is None else int(day))

    def write_item(
        self,
        text: str,
        *,
        kind: ItemKind = ItemKind.FACT,
        src: ItemSrc | str = ItemSrc.U,
        owner: ItemOwner | str = ItemOwner.USER,
        tier: ItemTier | str = ItemTier.DURABLE,
        entities: Sequence[str] = (),
        parent_event: int = NONE16,
        flags: int = 0,
        index_vec: bool = True,
        protect: set[int] = frozenset(),
    ) -> int:
        return int(self._native.write_item(
            str(text),
            kind=int(ItemKind(kind)),
            src=int(as_src(src)),
            owner=int(as_owner(owner)),
            tier=int(as_tier(tier)),
            entities=[str(e) for e in entities],
            parent_event=int(parent_event),
            flags=int(flags),
            index_vec=bool(index_vec),
            protect={int(x) for x in protect},
        ))

    def write_items(
        self,
        texts: Sequence[str],
        *,
        kind: ItemKind = ItemKind.FACT,
        src: ItemSrc | str = ItemSrc.U,
        owner: ItemOwner | str = ItemOwner.USER,
        tier: ItemTier | str = ItemTier.DURABLE,
        entities: Sequence[str] = (),
        parent_event: int = NONE16,
        flags: int = 0,
        index_vec: bool = True,
        protect: set[int] = frozenset(),
    ) -> list[int]:
        """Bulk write_item(): embeds texts in batched passes outside the write lock and passes
        each precomputed vector straight into write_item_unlocked() so embeddings are computed once."""
        return [int(x) for x in self._native.write_items(
            [str(t) for t in texts],
            kind=int(ItemKind(kind)),
            src=int(as_src(src)),
            owner=int(as_owner(owner)),
            tier=int(as_tier(tier)),
            entities=[str(e) for e in entities],
            parent_event=int(parent_event),
            flags=int(flags),
            index_vec=bool(index_vec),
            protect={int(x) for x in protect},
        )]

    def supersede_items(
        self,
        target_ids: Sequence[int],
        new_text: str,
        *,
        src: ItemSrc | str = ItemSrc.U,
        owner: ItemOwner | str = ItemOwner.USER,
        tier: ItemTier | str = ItemTier.DURABLE,
        entities: Sequence[str] = (),
        kind: ItemKind = ItemKind.FACT,
        is_merge: bool = False,
    ) -> int:
        return int(self._native.supersede_items(
            [int(i) for i in target_ids],
            str(new_text),
            src=int(as_src(src)),
            owner=int(as_owner(owner)),
            tier=int(as_tier(tier)),
            entities=[str(e) for e in entities],
            kind=int(ItemKind(kind)),
            is_merge=bool(is_merge),
        ))

    def delete_item(self, item_id: int) -> bool:
        return bool(self._native.delete_item(int(item_id)))

    def write_style_focus(self, text: str) -> int:
        return int(self._native.write_style_focus(str(text)))

    def write_tool_output(self, tool_text: str, *, event_label: str = "", entities: Sequence[str] = ()) -> list[int]:
        return [int(i) for i in self._native.write_tool_output(str(tool_text), str(event_label), [str(e) for e in entities])]

    # ---------------------------------------------------------------- Retrieval & Profile
    def read(
        self,
        query: str,
        *,
        record_hits: bool = True,
        tau_rel: Optional[float] = None,
        token_budget: Optional[int] = None,
        max_items: Optional[int] = None,
        use_reranker: Optional[bool] = None,
        use_one_hop: Optional[bool] = None,
        include_history: bool = True,
        include_src_a: bool = True,
        return_trace: bool = False,
    ) -> list[ReadHit] | tuple[list[ReadHit], dict[str, Any]]:
        ro = _N.ReadOptions()
        ro.record_hits = bool(record_hits)
        if tau_rel is not None:
            ro.tau_rel = float(tau_rel)
        if token_budget is not None:
            ro.token_budget = int(token_budget)
        if max_items is not None:
            ro.max_items = int(max_items)
        if use_reranker is not None:
            ro.use_reranker = bool(use_reranker)
        if use_one_hop is not None:
            ro.use_one_hop = bool(use_one_hop)
        ro.include_history = bool(include_history)
        ro.include_src_a = bool(include_src_a)

        res = self._native.read(str(query), ro)
        kept = [_from_native_hit(h) for h in res.hits]
        if return_trace:
            trace = {
                "query": str(res.query_clean),
                "n_candidates": len(res.selected_iids),
                "n_kept": len(kept),
                "used_tokens": int(res.used_tokens),
                "tau_rel": float(res.tau_rel),
                "use_reranker": bool(res.use_reranker),
                "use_one_hop": bool(res.use_one_hop),
                "candidates": [
                    {
                        "item_id": int(h.item_id), "rerank": float(h.rerank_score), "coarse": float(h.coarse_score),
                        "dense": float(h.dense_score), "sparse": float(h.sparse_score), "hop": float(h.hop_score),
                        "src": ItemSrc(int(h.src)).name, "owner": ItemOwner(int(h.owner)).name.lower(),
                        "tier": ItemTier(int(h.tier)).name.lower(),
                        "is_history": bool(h.is_history), "superseded_day": int(h.superseded_day),
                        "text": str(h.text)[:120],
                    }
                    for h in res.candidates
                ],
            }
            return kept, trace
        return kept

    def build_profile_sections(self, max_user_items: int = 12, max_ai_items: int = 6) -> dict[str, Any]:
        p = self._native.build_profile_sections(int(max_user_items), int(max_ai_items))
        return {
            "user_core": list(p.user_core),
            "assistant_identity": list(p.assistant_identity),
            "style_focus": str(p.style_focus),
        }

    # ---------------------------------------------------------------- Persistence (.npz)
    def save(self, path: Path | str) -> None:
        self._native.save(str(path))

    def load(self, path: Path | str) -> None:
        self._native.load(str(path))

    @classmethod
    def from_file(cls, path: Path | str, tokenizer, embedder, reranker=None, **overrides) -> "MemKernelStore":
        d = np.load(path)
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        cfg = StoreConfig(
            capacity_bytes=int(meta["capacity_bytes"]),
            tx_bytes=int(meta["tx_bytes"]),
            index_mult=float(meta.get("index_mult", 1.42)),
            ent_mult=float(meta.get("ent_mult", 0.95)),
            edge_mult=float(meta.get("edge_mult", 0.48)),
            item_mult=float(meta.get("item_mult", 0.95)),
            **overrides,
        )
        store = cls(tokenizer, embedder, reranker, config=cfg)
        store.load(path)
        return store
