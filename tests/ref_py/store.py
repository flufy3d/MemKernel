"""MemKernel configurable fixed-byte 5-zone semantic paging store (pure CPU, zero regex, zero PPR).

Physical 5-zone fixed-byte layout (layout_bytes <= capacity_bytes strictly enforced):
  1. Page Pool     P pages x 52 B    (4 B header + 16 x 3 B uint24 token IDs)
  2. Dense Index   I slots x 136 B   (128 B int8 unit vector + 8 B metadata)
  3. Item Table    M items x 28 B    (1 B bit-packed src={U,T,A} x owner={user,assistant,other,tool} x tier={core,durable,event,buffer})
  4. Entity Table  E ents  x 14 B + Name Arena E x 15 B (compact UTF-8 arena with compaction + uint32 offset)
  5. Edge Table    G edges x 4 B     (Entity <-> Item bipartite edges)
  6. Tx Workspace  tx_bytes          (atomic snapshot/rollback workspace budget)

Hard architectural invariants:
- Hardware source lock: U(3) > T(2) > A(1); untrusted [T] or [A] can NEVER override or merge into [U].
- Deterministic tier-first eviction: buffer -> event -> durable(tool) -> durable(user/assistant/other) -> core.
- Dual-seed + 1-hop shared canonical_id expansion (no PPR) + 0-decode recognition gate.
- All 8 physical invariants verified atomically on every state transition.
"""
from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from memkernel import common as C
from memkernel.config import StoreConfig, default_tx_bytes
from memkernel.embed import quantize_int8, unit_rows_int8

# ---------------------------------------------------------------- Physical byte constants
TOKEN_BYTES = 3
PAGE_HEADER_BYTES = 4
DEFAULT_PAGE_TOKENS = 16
PAGE_BYTES = PAGE_HEADER_BYTES + DEFAULT_PAGE_TOKENS * TOKEN_BYTES  # 52 B
DEFAULT_DIM = C.EMBED_DIM                                           # 128
INDEX_META_BYTES = 8
INDEX_ENTRY_BYTES = DEFAULT_DIM + INDEX_META_BYTES                  # 136 B
ITEM_ENTRY_BYTES = 28
ENT_ENTRY_BYTES = 14                                                # uint32 name_off supports multi-MB+ Name Arena safely
NAME_BYTES_PER_ENT = 15
EDGE_ENTRY_BYTES = 4
REF_TX_BYTES = 2816

REF_AVAIL = 32768 - REF_TX_BYTES
BASE_E, BASE_G, BASE_I, BASE_M = 112, 384, 72, 112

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

assert ITEM_DTYPE.itemsize == ITEM_ENTRY_BYTES
assert ENT_DTYPE.itemsize == ENT_ENTRY_BYTES
assert EDGE_DTYPE.itemsize == EDGE_ENTRY_BYTES
assert INDEX_META_DTYPE.itemsize == INDEX_META_BYTES

_EMPTY_ITEM = (NONE16, NONE16, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, NONE16)
_EMPTY_ENT = (NONE16, NONE16, 0, 0, 0, 0, 0)
_EMPTY_EDGE = (NONE16, NONE16)
_EMPTY_IDX_META = (NONE16, 0, 0, np.float16(0.0))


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


_SRC_RANK = {ItemSrc.U: 3, ItemSrc.T: 2, ItemSrc.A: 1}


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


def src_rank(src) -> int:
    return _SRC_RANK[as_src(src)]


def can_override(new_src, old_src) -> bool:
    """Hardware-enforced privilege check: only src_rank(new) >= src_rank(old) (U > T > A)."""
    return src_rank(new_src) >= src_rank(old_src)


def pack_ts(day: int, tick: int) -> int:
    return ((max(0, min(MAX_DAY, int(day))) << DAY_SHIFT) | (int(tick) & TICK_MASK))


def unpack_ts(ts: int) -> tuple[int, int]:
    return int(ts) >> DAY_SHIFT, int(ts) & TICK_MASK


# ---------------------------------------------------------------- Exceptions
class StoreError(RuntimeError):
    pass


class InvariantError(AssertionError):
    """Physical capacity or structural invariant violation."""


class SourceLockError(StoreError):
    """Attempted violation of U > T > A source isolation lock."""


class WriteRejectedError(StoreError):
    """Unable to reclaim sufficient physical capacity."""


class TxBudgetError(StoreError):
    """Transaction workspace staging exceeded tx_bytes."""


# ---------------------------------------------------------------- Layout computation
def _scaled(base: int, avail: int, mult: float = 1.0) -> int:
    if float(mult) == 1.0:
        return (base * avail) // REF_AVAIL
    return int(math.floor(base * float(mult) * avail / REF_AVAIL + 1e-9))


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
    cap = int(capacity_bytes)
    if cap < C.MIN_CAPACITY_BYTES:
        raise ValueError(f"capacity_bytes={cap} below minimum {C.MIN_CAPACITY_BYTES} (32 KB)")
    tx_b = default_tx_bytes(cap) if tx_bytes is None else int(tx_bytes)
    avail = cap - tx_b
    if avail <= 0:
        raise ValueError(f"capacity_bytes {cap} <= tx_bytes {tx_b}")

    E = min(NONE16 - 1, max(16, _scaled(BASE_E, avail, ent_mult)))
    G = min(NONE16 - 1, max(32, _scaled(BASE_G, avail, edge_mult)))
    I = min(NONE16 - 1, max(16, _scaled(BASE_I, avail, index_mult)))
    M = min(NONE16 - 1, max(24, _scaled(BASE_M, avail, item_mult)))
    page_bytes = PAGE_HEADER_BYTES + page_tokens * TOKEN_BYTES
    idx_entry = dim + INDEX_META_BYTES
    name_arena = E * NAME_BYTES_PER_ENT
    fixed = I * idx_entry + M * ITEM_ENTRY_BYTES + E * ENT_ENTRY_BYTES + name_arena + G * EDGE_ENTRY_BYTES
    rem = avail - fixed
    if rem < page_bytes * 8:
        raise ValueError(f"insufficient page space ({rem} B) for capacity {cap}")
    P = min(NONE16 - 1, rem // page_bytes)

    page_pool_bytes = P * page_bytes
    index_bytes = I * idx_entry
    item_bytes = M * ITEM_ENTRY_BYTES
    ent_bytes = E * ENT_ENTRY_BYTES
    edge_bytes = G * EDGE_ENTRY_BYTES
    graph_bytes = ent_bytes + name_arena + edge_bytes
    layout_bytes = page_pool_bytes + index_bytes + item_bytes + graph_bytes + tx_b
    assert layout_bytes <= cap
    return StoreLayout(
        capacity_bytes=cap,
        page_tokens=page_tokens,
        page_bytes=page_bytes,
        dim=dim,
        index_entry_bytes=idx_entry,
        P=P,
        I=I,
        M=M,
        E=E,
        G=G,
        name_arena_bytes=name_arena,
        tx_bytes=tx_b,
        page_pool_bytes=page_pool_bytes,
        index_bytes=index_bytes,
        item_bytes=item_bytes,
        ent_bytes=ent_bytes,
        edge_bytes=edge_bytes,
        graph_bytes=graph_bytes,
        layout_bytes=layout_bytes,
        slack_bytes=cap - layout_bytes,
    )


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


# ================================================================== MemKernelStore
class MemKernelStore:
    """Configurable fixed-byte 5-zone semantic paging engine (pure CPU)."""

    def __init__(self, tokenizer, embedder, reranker=None, config: Optional[StoreConfig] = None):
        self.tok = tokenizer
        self.emb = embedder
        self.rr = reranker
        self.cfg = config or StoreConfig()
        assert self.cfg.capacity_bytes is not None
        self.layout = compute_layout(
            capacity_bytes=self.cfg.capacity_bytes,
            page_tokens=self.cfg.page_tokens,
            dim=self.cfg.dim,
            tx_bytes=self.cfg.tx_bytes,
            ent_mult=self.cfg.ent_mult,
            edge_mult=self.cfg.edge_mult,
            index_mult=self.cfg.index_mult,
            item_mult=self.cfg.item_mult,
        )
        L = self.layout

        # Five fixed-size NumPy byte buffers (total bytes strictly == layout_bytes <= capacity_bytes)
        self.pages = np.zeros((L.P, L.page_bytes), dtype=np.uint8)
        self.idx_vecs = np.zeros((L.I, L.dim), dtype=np.int8)
        self.idx_meta = np.zeros((L.I,), dtype=INDEX_META_DTYPE)
        self.idx_meta[:] = _EMPTY_IDX_META
        self.items = np.zeros((L.M,), dtype=ITEM_DTYPE)
        self.items[:] = _EMPTY_ITEM
        self.ents = np.zeros((L.E,), dtype=ENT_DTYPE)
        self.ents[:] = _EMPTY_ENT
        self.name_arena = np.zeros((L.name_arena_bytes,), dtype=np.uint8)
        self.edges = np.zeros((L.G,), dtype=EDGE_DTYPE)
        self.edges[:] = _EMPTY_EDGE

        self.name_used = 0
        self.cur_day = 1
        self.tick = 0
        self.style_item_id = NONE16
        self._in_tx = False
        self._tx_staged_bytes = 0

        # Ephemeral read-only runtime cache (not counted against physical budget; rebuilt from Name Arena)
        self._ent_emb_cache: dict[int, np.ndarray] = {}
        self.stats_counters: dict[str, int] = {
            "writes": 0, "supersedes": 0, "merges": 0, "evictions": 0,
            "tx_commits": 0, "tx_rollbacks": 0, "lock_blocks": 0, "compactions": 0,
            "reads": 0, "zero_inject_reads": 0, "archived_history": 0,
        }
        self._check_inv()

    # ---------------------------------------------------------------- Byte accounting & atomic Tx
    def buffer_bytes(self) -> int:
        return (
            self.pages.nbytes
            + self.idx_vecs.nbytes
            + self.idx_meta.nbytes
            + self.items.nbytes
            + self.ents.nbytes
            + self.name_arena.nbytes
            + self.edges.nbytes
            + self.layout.tx_bytes
        )

    def snapshot_bytes(self) -> dict[str, Any]:
        return {
            "pages": self.pages.tobytes(),
            "idx_vecs": self.idx_vecs.tobytes(),
            "idx_meta": self.idx_meta.tobytes(),
            "items": self.items.tobytes(),
            "ents": self.ents.tobytes(),
            "name_arena": self.name_arena.tobytes(),
            "edges": self.edges.tobytes(),
            "scalars": (self.name_used, self.cur_day, self.tick, self.style_item_id),
        }

    def restore_bytes(self, snap: dict[str, Any]) -> None:
        self.pages[:] = np.frombuffer(snap["pages"], dtype=np.uint8).reshape(self.pages.shape)
        self.idx_vecs[:] = np.frombuffer(snap["idx_vecs"], dtype=np.int8).reshape(self.idx_vecs.shape)
        self.idx_meta[:] = np.frombuffer(snap["idx_meta"], dtype=INDEX_META_DTYPE).reshape(self.idx_meta.shape)
        self.items[:] = np.frombuffer(snap["items"], dtype=ITEM_DTYPE).reshape(self.items.shape)
        self.ents[:] = np.frombuffer(snap["ents"], dtype=ENT_DTYPE).reshape(self.ents.shape)
        self.name_arena[:] = np.frombuffer(snap["name_arena"], dtype=np.uint8).reshape(self.name_arena.shape)
        self.edges[:] = np.frombuffer(snap["edges"], dtype=EDGE_DTYPE).reshape(self.edges.shape)
        self.name_used, self.cur_day, self.tick, self.style_item_id = snap["scalars"]
        self._ent_emb_cache.clear()

    def snapshot_hash(self) -> str:
        h = hashlib.sha256()
        for arr in (self.pages, self.idx_vecs, self.idx_meta, self.items, self.ents, self.name_arena, self.edges):
            h.update(arr.tobytes())
        h.update(f"{self.name_used}:{self.cur_day}:{self.tick}:{self.style_item_id}".encode("ascii"))
        return h.hexdigest()

    @contextmanager
    def transaction(self, staged_bytes: int = 0):
        if staged_bytes > self.layout.tx_bytes:
            self.stats_counters["tx_rollbacks"] += 1
            raise TxBudgetError(f"staged_bytes {staged_bytes} > tx_bytes {self.layout.tx_bytes}")
        snap = self.snapshot_bytes()
        prev_tx = self._in_tx
        self._in_tx = True
        self._tx_staged_bytes = int(staged_bytes)
        try:
            yield self
            self.verify_invariants()
            self.stats_counters["tx_commits"] += 1
        except Exception:
            self.restore_bytes(snap)
            self.stats_counters["tx_rollbacks"] += 1
            raise
        finally:
            self._in_tx = prev_tx
            self._tx_staged_bytes = 0

    def tx_charge(self, n_bytes: int) -> None:
        if self._in_tx:
            self._tx_staged_bytes += int(n_bytes)
            if self._tx_staged_bytes > self.layout.tx_bytes:
                raise TxBudgetError(f"tx staged {self._tx_staged_bytes} > {self.layout.tx_bytes}")

    # ---------------------------------------------------------------- 8 physical invariants
    def _check_inv(self) -> None:
        if self.cfg.verify_every_op and not self._in_tx:
            self.verify_invariants()

    def verify_invariants(self) -> None:
        L = self.layout
        # 1. Physical byte budget never exceeded
        bb = self.buffer_bytes()
        if bb != L.layout_bytes or bb > L.capacity_bytes:
            raise InvariantError(f"byte budget mismatch: {bb} vs layout={L.layout_bytes}, cap={L.capacity_bytes}")

        # 2. Acyclic, unshared page chains + exact token counts
        statuses = self.items["status"]
        bad_free = np.flatnonzero(
            (statuses == ItemStatus.FREE)
            & ((self.items["head_page"] != NONE16) | (self.items["n_pages"] != 0) | (self.items["n_index"] != 0))
        )
        if len(bad_free) > 0:
            raise InvariantError(f"free item {int(bad_free[0])} holds leaked pages or index slots")
        bad_st = np.flatnonzero((statuses != ItemStatus.FREE) & (statuses != ItemStatus.ACTIVE))
        if len(bad_st) > 0:
            raise InvariantError(f"unknown item status on {int(bad_st[0])}")

        active_arr = np.flatnonzero(statuses == ItemStatus.ACTIVE)
        active_items: set[int] = set(int(i) for i in active_arr)
        used_pages: set[int] = set()
        style_count = 0
        for iid in active_items:
            if int(self.items["kind"][iid]) == ItemKind.STYLE_FOCUS:
                style_count += 1
            cur = int(self.items["head_page"][iid])
            n_pg = 0
            n_tok = 0
            while cur != NONE16:
                if cur >= L.P:
                    raise InvariantError(f"page id {cur} out of range on item {iid}")
                if cur in used_pages:
                    raise InvariantError(f"page {cur} shared or cyclic on item {iid}")
                if (int(self.pages[cur, 3]) & PF_USED) == 0:
                    raise InvariantError(f"page {cur} reachable from item {iid} lacks PF_USED")
                used_pages.add(cur)
                n_used = int(self.pages[cur, 2])
                if n_used > L.page_tokens:
                    raise InvariantError(f"page {cur} n_used={n_used} > {L.page_tokens}")
                n_tok += n_used
                n_pg += 1
                cur = int(self.pages[cur, 0]) | (int(self.pages[cur, 1]) << 8)
            if n_pg != int(self.items["n_pages"][iid]) or n_tok != int(self.items["n_tokens"][iid]):
                raise InvariantError(
                    f"item {iid} page/token mismatch: ({n_pg},{n_tok}) vs ({self.items['n_pages'][iid]},{self.items['n_tokens'][iid]})"
                )
        marked_pages = set(int(p) for p in np.flatnonzero((self.pages[:, 3] & PF_USED) != 0))
        if marked_pages != used_pages:
            raise InvariantError(f"orphan/unmarked pages mismatch: {marked_pages ^ used_pages}")

        # 3. Dense index reference consistency
        idx_counts: dict[int, int] = {}
        for sid in np.flatnonzero(self.idx_meta["item_id"] != NONE16):
            iid = int(self.idx_meta["item_id"][int(sid)])
            if iid not in active_items:
                raise InvariantError(f"index slot {int(sid)} points to inactive item {iid}")
            idx_counts[iid] = idx_counts.get(iid, 0) + 1
        for iid in active_items:
            if idx_counts.get(iid, 0) != int(self.items["n_index"][iid]):
                raise InvariantError(f"item {iid} n_index mismatch")

        # 4, 5, 6. Entity table, Name Arena bounds, canonical_id validity, and edge degrees
        if self.name_used > L.name_arena_bytes:
            raise InvariantError(f"name_used {self.name_used} > {L.name_arena_bytes}")
        used_ents = set(int(e) for e in np.flatnonzero((self.ents["flags"] & EF_USED) != 0))
        for eid in used_ents:
            off = int(self.ents["name_off"][eid])
            ln = int(self.ents["name_len"][eid])
            if off + ln > L.name_arena_bytes:
                raise InvariantError(f"entity {eid} name slice [{off}:{off+ln}] exceeds arena")
            cid = int(self.ents["canonical_id"][eid])
            if cid not in used_ents:
                raise InvariantError(f"entity {eid} canonical_id {cid} not active")

        deg_counts: dict[int, int] = {}
        edge_set: set[tuple[int, int]] = set()
        used_edge_ids = np.flatnonzero((self.edges["ent_id"] != NONE16) | (self.edges["item_id"] != NONE16))
        for gid in used_edge_ids:
            eid = int(self.edges["ent_id"][int(gid)])
            iid = int(self.edges["item_id"][int(gid)])
            if eid not in used_ents or iid not in active_items:
                raise InvariantError(f"dangling edge {int(gid)}: ({eid}, {iid})")
            pair = (eid, iid)
            if pair in edge_set:
                raise InvariantError(f"duplicate edge {pair}")
            edge_set.add(pair)
            deg_counts[eid] = deg_counts.get(eid, 0) + 1
        for eid in used_ents:
            if deg_counts.get(eid, 0) != int(self.ents["degree"][eid]):
                raise InvariantError(f"entity {eid} degree mismatch")

        # 8. Singleton STYLE_FOCUS
        if style_count > 1:
            raise InvariantError(f"multiple STYLE_FOCUS items: {style_count}")

    # ---------------------------------------------------------------- Watermarks & usage
    def _used_counts(self) -> dict[str, int]:
        return {
            "pages": int(np.count_nonzero(self.pages[:, 3] & PF_USED)),
            "index": int(np.count_nonzero(self.idx_meta["item_id"] != NONE16)),
            "items": int(np.count_nonzero(self.items["status"] == ItemStatus.ACTIVE)),
            "ents": int(np.count_nonzero(self.ents["flags"] & EF_USED)),
            "edges": int(np.count_nonzero(self.edges["ent_id"] != NONE16)),
            "name_bytes": int(self.name_used),
        }

    def pressure(self) -> float:
        L = self.layout
        u = self._used_counts()
        return max(u["pages"] / L.P, u["index"] / L.I, u["items"] / L.M, u["edges"] / L.G)

    def usage_report(self) -> dict[str, Any]:
        L = self.layout
        u = self._used_counts()
        return {
            "capacity_kb": L.capacity_bytes // 1024,
            "capacity_bytes": L.capacity_bytes,
            "layout_bytes": L.layout_bytes,
            "pressure": round(self.pressure(), 4),
            "pages": [u["pages"], L.P],
            "index": [u["index"], L.I],
            "items": [u["items"], L.M],
            "ents": [u["ents"], L.E],
            "edges": [u["edges"], L.G],
            "name_bytes": [u["name_bytes"], L.name_arena_bytes],
            "day": self.cur_day,
            "counters": dict(self.stats_counters),
        }

    # ---------------------------------------------------------------- Page pool
    def _encode_tokens(self, text: str) -> list[int]:
        return [min(MAX_TOKEN_ID, max(0, int(x))) for x in self.tok.encode(text)]

    def _read_page_tokens(self, head_page: int) -> list[int]:
        ids: list[int] = []
        cur = int(head_page)
        while cur != NONE16:
            row = self.pages[cur]
            n_used = int(row[2])
            for j in range(n_used):
                off = PAGE_HEADER_BYTES + j * TOKEN_BYTES
                tid = int(row[off]) | (int(row[off + 1]) << 8) | (int(row[off + 2]) << 16)
                ids.append(tid)
            cur = int(row[0]) | (int(row[1]) << 8)
        return ids

    def read_item_text(self, item_id: int) -> str:
        if int(self.items["status"][item_id]) != ItemStatus.ACTIVE:
            return ""
        return self.tok.decode(self._read_page_tokens(int(self.items["head_page"][item_id])))

    def _free_pages_list(self) -> list[int]:
        return [int(i) for i in np.flatnonzero((self.pages[:, 3] & PF_USED) == 0)]

    def _alloc_pages(self, tok_ids: Sequence[int]) -> tuple[int, int]:
        pt = self.layout.page_tokens
        n_need = max(1, (len(tok_ids) + pt - 1) // pt)
        free = self._free_pages_list()
        if len(free) < n_need:
            raise WriteRejectedError(f"need {n_need} pages, only {len(free)} free")
        chosen = free[:n_need]
        for idx, pid in enumerate(chosen):
            nxt = chosen[idx + 1] if idx + 1 < n_need else NONE16
            chunk = tok_ids[idx * pt:(idx + 1) * pt]
            row = self.pages[pid]
            row[:] = 0
            row[0] = nxt & 0xFF
            row[1] = (nxt >> 8) & 0xFF
            row[2] = len(chunk)
            row[3] = PF_USED
            for j, tid in enumerate(chunk):
                off = PAGE_HEADER_BYTES + j * TOKEN_BYTES
                row[off] = tid & 0xFF
                row[off + 1] = (tid >> 8) & 0xFF
                row[off + 2] = (tid >> 16) & 0xFF
        return chosen[0], n_need

    def _free_item_pages(self, head_page: int) -> None:
        cur = int(head_page)
        while cur != NONE16:
            nxt = int(self.pages[cur, 0]) | (int(self.pages[cur, 1]) << 8)
            self.pages[cur, :] = 0
            cur = nxt

    # ---------------------------------------------------------------- Entity table & Name Arena
    def get_entity_name(self, ent_id: int) -> str:
        if (int(self.ents["flags"][ent_id]) & EF_USED) == 0:
            return ""
        off = int(self.ents["name_off"][ent_id])
        ln = int(self.ents["name_len"][ent_id])
        return bytes(self.name_arena[off:off + ln]).decode("utf-8", errors="ignore")

    def compact_name_arena(self) -> int:
        L = self.layout
        new_arena = np.zeros((L.name_arena_bytes,), dtype=np.uint8)
        cursor = 0
        for eid in np.flatnonzero((self.ents["flags"] & EF_USED) != 0):
            eid = int(eid)
            off = int(self.ents["name_off"][eid])
            ln = int(self.ents["name_len"][eid])
            new_arena[cursor:cursor + ln] = self.name_arena[off:off + ln]
            self.ents["name_off"][eid] = cursor
            cursor += ln
        freed = max(0, self.name_used - cursor)
        self.name_arena[:] = new_arena
        self.name_used = cursor
        self.stats_counters["compactions"] += 1
        return freed

    def gc_orphan_entities(self) -> int:
        groups: dict[int, list[int]] = {}
        active_eids = [int(e) for e in np.flatnonzero((self.ents["flags"] & EF_USED) != 0)]
        for eid in active_eids:
            cid = int(self.ents["canonical_id"][eid])
            groups.setdefault(cid, []).append(eid)

        for cid, members in groups.items():
            alive = [e for e in members if int(self.ents["degree"][e]) > 0]
            if alive and cid not in alive:
                new_rep = max(alive, key=lambda e: int(self.ents["degree"][e]))
                for e in alive:
                    self.ents["canonical_id"][e] = new_rep

        removed = 0
        for eid in active_eids:
            if int(self.ents["degree"][eid]) == 0:
                self.ents[eid] = _EMPTY_ENT
                self._ent_emb_cache.pop(eid, None)
                removed += 1
        if removed:
            self.compact_name_arena()
        return removed

    def _find_or_create_entity(self, raw_name: str, *, is_event: bool = False) -> Optional[int]:
        clean = C.clean_text(raw_name)
        if not clean:
            return None
        clean = C.truncate_bytes_utf8(clean, self.cfg.max_name_bytes)
        key = C.norm_key(clean)
        if not key:
            return None
        L = self.layout

        active_eids = [int(e) for e in np.flatnonzero((self.ents["flags"] & EF_USED) != 0)]
        for eid in active_eids:
            if C.norm_key(self.get_entity_name(eid)) == key:
                self.ents["last_day"][eid] = self.cur_day
                return eid

        name_bytes = clean.encode("utf-8")
        if self.name_used + len(name_bytes) > L.name_arena_bytes:
            self.gc_orphan_entities()
            self.compact_name_arena()
        free_e = np.flatnonzero((self.ents["flags"] & EF_USED) == 0)
        if len(free_e) == 0:
            self.gc_orphan_entities()
            free_e = np.flatnonzero((self.ents["flags"] & EF_USED) == 0)
        if len(free_e) == 0 or self.name_used + len(name_bytes) > L.name_arena_bytes:
            return None

        eid = int(free_e[0])
        off = self.name_used
        self.name_arena[off:off + len(name_bytes)] = np.frombuffer(name_bytes, dtype=np.uint8)
        self.name_used += len(name_bytes)

        is_lit = bool(C.extract_hard_literals(clean))
        flags = EF_USED | (EF_EVENT if is_event else 0) | (EF_LITERAL if is_lit else 0)
        canon = eid

        if self.cfg.merge_entities_by_embedding and (not is_event) and (not is_lit):
            vec = self.emb.embed_names([clean])[0]
            self._ent_emb_cache[eid] = vec
            best_sim, best_cid = -1.0, eid
            for oid in active_eids:
                if (int(self.ents["flags"][oid]) & EF_USED) == 0:
                    continue
                oflags = int(self.ents["flags"][oid])
                if (oflags & EF_EVENT) or (oflags & EF_LITERAL):
                    continue
                ovec = self._ent_emb_cache.get(oid)
                if ovec is None:
                    ovec = self.emb.embed_names([self.get_entity_name(oid)])[0]
                    self._ent_emb_cache[oid] = ovec
                sim = float(np.dot(vec, ovec))
                if sim > best_sim:
                    best_sim = sim
                    best_cid = int(self.ents["canonical_id"][oid])
            if best_sim >= self.cfg.theta_syn:
                canon = best_cid

        self.ents[eid] = (eid, canon, off, len(name_bytes), flags, 0, self.cur_day)
        return eid

    def _add_edge(self, ent_id: int, item_id: int) -> bool:
        if np.any((self.edges["ent_id"] == ent_id) & (self.edges["item_id"] == item_id)):
            return True
        free_g = np.flatnonzero(self.edges["ent_id"] == NONE16)
        if len(free_g) == 0:
            return False
        gid = int(free_g[0])
        self.edges[gid] = (ent_id, item_id)
        self.ents["degree"][ent_id] = int(self.ents["degree"][ent_id]) + 1
        self.ents["flags"][ent_id] = int(self.ents["flags"][ent_id]) | EF_DIRTY
        self.ents["last_day"][ent_id] = self.cur_day
        return True

    def item_entities(self, item_id: int) -> list[str]:
        gids = np.flatnonzero(self.edges["item_id"] == item_id)
        return [self.get_entity_name(int(self.edges["ent_id"][g])) for g in gids]

    def item_canonical_ids(self, item_id: int) -> set[int]:
        gids = np.flatnonzero(self.edges["item_id"] == item_id)
        return {int(self.ents["canonical_id"][int(self.edges["ent_id"][g])]) for g in gids}

    # ---------------------------------------------------------------- Deletion & tiered eviction
    def delete_item(self, item_id: int) -> bool:
        if item_id < 0 or item_id >= self.layout.M:
            return False
        if int(self.items["status"][item_id]) != ItemStatus.ACTIVE:
            return False
        self._free_item_pages(int(self.items["head_page"][item_id]))

        for sid in np.flatnonzero(self.idx_meta["item_id"] == item_id):
            self.idx_meta[int(sid)] = _EMPTY_IDX_META
            self.idx_vecs[int(sid), :] = 0

        for gid in np.flatnonzero(self.edges["item_id"] == item_id):
            eid = int(self.edges["ent_id"][int(gid)])
            self.edges[int(gid)] = _EMPTY_EDGE
            if eid != NONE16 and int(self.ents["degree"][eid]) > 0:
                self.ents["degree"][eid] = int(self.ents["degree"][eid]) - 1

        if self.style_item_id == item_id:
            self.style_item_id = NONE16
        self.items[item_id] = _EMPTY_ITEM
        self.gc_orphan_entities()
        return True

    def is_history_item(self, item_id: int) -> bool:
        return (int(self.items["flags"][item_id]) & IF_HISTORY) != 0

    def _eviction_key(self, iid: int) -> tuple[int, float, int]:
        src, owner, tier = unpack_meta(int(self.items["meta"][iid]))
        if self.cfg.use_tier_eviction:
            if self.is_history_item(iid):
                band = -1
            elif tier == ItemTier.BUFFER or (tier == ItemTier.EVENT and src == ItemSrc.A):
                band = 0
            elif tier == ItemTier.EVENT:
                band = 1
            elif tier == ItemTier.DURABLE:
                band = 2 if (owner == ItemOwner.TOOL or src in (ItemSrc.T, ItemSrc.A)) else 3
            else:
                band = 4
        else:
            band = -1 if self.is_history_item(iid) else 0

        gids = np.flatnonzero(self.edges["item_id"] == iid)
        max_deg = max((int(self.ents["degree"][int(self.edges["ent_id"][g])]) for g in gids), default=0)
        useful = int(self.items["useful_hits"][iid])
        lits = int(self.items["lit_count"][iid])
        day_c, _ = unpack_ts(int(self.items["created"][iid]))
        day_h, _ = unpack_ts(int(self.items["last_hit"][iid]))
        age = max(0, self.cur_day - max(day_c, day_h))
        retain = (
            1.5 * math.log1p(useful)
            + 0.8 * math.log1p(max_deg)
            + 0.4 * min(lits, 6)
            + 0.5 * src_rank(src)
            - 0.35 * age
        )
        return (band, round(retain, 6), int(self.items["created"][iid]))

    def _evict_one(self, *, protect: set[int] = frozenset(), allow_core: bool = True) -> Optional[int]:
        cands = []
        for iid in np.flatnonzero(self.items["status"] == ItemStatus.ACTIVE):
            iid = int(iid)
            if iid in protect or iid == self.style_item_id:
                continue
            _, _, tier = unpack_meta(int(self.items["meta"][iid]))
            if (not allow_core) and tier == ItemTier.CORE:
                continue
            cands.append((self._eviction_key(iid), iid))
        if not cands:
            return None
        cands.sort(key=lambda x: x[0])
        victim = cands[0][1]
        self.delete_item(victim)
        self.stats_counters["evictions"] += 1
        return victim

    def ensure_space(
        self,
        *,
        need_pages: int = 1,
        need_items: int = 1,
        need_index: int = 1,
        need_ents: int = 0,
        need_edges: int = 0,
        need_name_bytes: int = 0,
        protect: set[int] = frozenset(),
    ) -> None:
        L = self.layout
        for _ in range(L.M + 4):
            u = self._used_counts()
            ok = (
                (L.P - u["pages"] >= need_pages)
                and (L.M - u["items"] >= need_items)
                and (L.I - u["index"] >= need_index)
                and (L.E - u["ents"] >= need_ents)
                and (L.G - u["edges"] >= need_edges)
                and (L.name_arena_bytes - u["name_bytes"] >= need_name_bytes)
            )
            if ok:
                return
            if L.name_arena_bytes - u["name_bytes"] < need_name_bytes:
                if self.compact_name_arena() > 0:
                    continue
            if self._evict_one(protect=protect, allow_core=True) is None:
                break
        raise WriteRejectedError("unable to reclaim enough physical capacity")

    def evict_to_low_water(self, target_water: Optional[float] = None) -> int:
        water = self.cfg.low_water_sleep if target_water is None else float(target_water)
        n = 0
        while self.pressure() > water:
            victim = self._evict_one(allow_core=False)
            if victim is None:
                victim = self._evict_one(allow_core=True)
            if victim is None:
                break
            n += 1
        self._check_inv()
        return n

    # ---------------------------------------------------------------- Write, supersede & [T] channel
    def advance_day(self, day: Optional[int] = None) -> None:
        self.cur_day = (self.cur_day + 1) if day is None else max(self.cur_day, int(day))
        self.tick = 0

    def _next_ts(self) -> int:
        self.tick = (self.tick + 1) & TICK_MASK
        return pack_ts(self.cur_day, self.tick)

    def _attach_index_vector(self, item_id: int, text: str) -> None:
        vec = self.emb.embed_docs([text], dim=self.layout.dim)[0]
        q, scale = quantize_int8(vec)
        free_i = np.flatnonzero(self.idx_meta["item_id"] == NONE16)
        if len(free_i) == 0:
            raise WriteRejectedError("no free dense index slot")
        sid = int(free_i[0])
        self.idx_vecs[sid, :] = q
        self.idx_meta[sid] = (item_id, 0, int(self.items["n_tokens"][item_id]), np.float16(scale))
        self.items["n_index"][item_id] = int(self.items["n_index"][item_id]) + 1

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
        clean = C.neutralize_xml(C.clean_text(text))
        if not clean:
            raise ValueError("cannot write empty item text")
        src_e = as_src(src)
        owner_e = as_owner(owner)
        tier_e = as_tier(tier)

        if tier_e == ItemTier.BUFFER and self.pressure() >= self.cfg.low_water_online:
            return NONE16

        tok_ids = self._encode_tokens(clean)
        if not tok_ids:
            raise ValueError("empty token sequence")
        pt = self.layout.page_tokens
        n_pages = max(1, (len(tok_ids) + pt - 1) // pt)
        if n_pages > self.layout.P // 2:
            tok_ids = tok_ids[: (self.layout.P // 4) * pt]
            n_pages = max(1, (len(tok_ids) + pt - 1) // pt)

        ent_names = []
        seen_k = set()
        for e in list(entities)[: self.cfg.max_entities_per_item]:
            ek = C.norm_key(e)
            if ek and ek not in seen_k:
                seen_k.add(ek)
                ent_names.append(e)
        if not ent_names and kind != ItemKind.STYLE_FOCUS:
            ent_names = [owner_e.name.lower()]

        need_name_b = sum(min(self.cfg.max_name_bytes, len(e.encode("utf-8"))) for e in ent_names)
        self.ensure_space(
            need_pages=n_pages,
            need_items=1,
            need_index=(1 if index_vec else 0),
            need_ents=len(ent_names),
            need_edges=len(ent_names) + (1 if parent_event != NONE16 else 0),
            need_name_bytes=need_name_b,
            protect=protect,
        )

        free_m = np.flatnonzero(self.items["status"] == ItemStatus.FREE)
        if len(free_m) == 0:
            raise WriteRejectedError("no free item slot")
        iid = int(free_m[0])
        head_page, alloc_pages = self._alloc_pages(tok_ids)
        ts = self._next_ts()
        lits = C.extract_hard_literals(clean)
        meta = pack_meta(src_e, owner_e, tier_e)

        self.items[iid] = (
            iid, head_page, len(tok_ids), alloc_pages, 0,
            int(kind), meta, int(ItemStatus.ACTIVE), IF_USED | int(flags),
            ts, ts, 0, 1, min(255, len(lits)), 0, parent_event,
        )

        if index_vec:
            self._attach_index_vector(iid, clean)

        for ename in ent_names:
            eid = self._find_or_create_entity(ename)
            if eid is not None:
                self._add_edge(eid, iid)
        if parent_event != NONE16 and (int(self.ents["flags"][parent_event]) & EF_USED) != 0:
            self._add_edge(parent_event, iid)

        self.stats_counters["writes"] += 1
        self._check_inv()
        return iid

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
        src_e = as_src(src)
        valid_targets = [
            int(i) for i in target_ids
            if 0 <= int(i) < self.layout.M and int(self.items["status"][int(i)]) == ItemStatus.ACTIVE
        ]

        for tid in valid_targets:
            old_src, _, _ = unpack_meta(int(self.items["meta"][tid]))
            if not can_override(src_e, old_src):
                self.stats_counters["lock_blocks"] += 1
                raise SourceLockError(
                    f"source lock blocked: src={src_e.name} cannot override item {tid} with src={old_src.name}"
                )

        inherited_hits = 0
        inherited_ents: list[str] = list(entities)
        max_gen = 0
        for tid in valid_targets:
            inherited_hits += int(self.items["useful_hits"][tid])
            max_gen = max(max_gen, int(self.items["merge_gen"][tid]))
            if not inherited_ents:
                inherited_ents.extend(self.item_entities(tid))

        keep_history = (
            (not is_merge)
            and self.cfg.archive_superseded
            and (self.pressure() < self.cfg.low_water_archive)
        )
        new_norm = C.norm_key(new_text)
        sup_ts = pack_ts(self.cur_day, self.tick)

        for tid in valid_targets:
            if keep_history and (not self.is_history_item(tid)):
                old_norm = C.norm_key(self.read_item_text(tid))
                if old_norm and (old_norm not in new_norm) and (new_norm not in old_norm):
                    old_src, old_owner, _ = unpack_meta(int(self.items["meta"][tid]))
                    self.items["meta"][tid] = pack_meta(old_src, old_owner, ItemTier.BUFFER)
                    self.items["kind"][tid] = int(ItemKind.EPISODIC)
                    self.items["flags"][tid] = int(self.items["flags"][tid]) | IF_HISTORY
                    self.items["last_hit"][tid] = sup_ts
                    self.items["useful_hits"][tid] = 0
                    self.stats_counters["archived_history"] += 1
                    continue
            self.delete_item(tid)

        new_iid = self.write_item(
            new_text,
            kind=kind,
            src=src_e,
            owner=owner,
            tier=tier,
            entities=inherited_ents,
            flags=(IF_MERGED if is_merge else 0),
        )
        if new_iid != NONE16:
            self.items["useful_hits"][new_iid] = min(65535, inherited_hits)
            self.items["src_count"][new_iid] = min(65535, max(1, len(valid_targets)))
            self.items["merge_gen"][new_iid] = min(255, max_gen + 1)
            self.stats_counters["merges" if is_merge else "supersedes"] += 1
        self._check_inv()
        return new_iid

    def write_style_focus(self, text: str) -> int:
        clean = C.neutralize_xml(C.clean_text(text))
        if not clean:
            return self.style_item_id
        ids = self._encode_tokens(clean)[: self.cfg.style_max_tokens]
        trimmed = self.tok.decode(ids)
        if self.style_item_id != NONE16:
            self.delete_item(self.style_item_id)
        iid = self.write_item(
            trimmed,
            kind=ItemKind.STYLE_FOCUS,
            src=ItemSrc.U,
            owner=ItemOwner.USER,
            tier=ItemTier.CORE,
            entities=(),
            index_vec=False,
        )
        self.style_item_id = iid
        self._check_inv()
        return iid

    def write_tool_output(self, tool_text: str, *, event_label: str = "", entities: Sequence[str] = ()) -> list[int]:
        clean = C.neutralize_xml(tool_text or "").strip()
        if not clean:
            return []
        tok_ids = self._encode_tokens(clean)
        chunk_sz = max(32, self.cfg.tool_chunk_tokens)
        chunks = [self.tok.decode(tok_ids[i:i + chunk_sz]) for i in range(0, len(tok_ids), chunk_sz)]
        if len(chunks) > self.cfg.tool_max_chunks:
            half = self.cfg.tool_max_chunks // 2
            chunks = chunks[:half] + chunks[-(self.cfg.tool_max_chunks - half):]

        ev_name = event_label or f"ev_d{self.cur_day}_{self.tick}"
        ev_id = self._find_or_create_entity(ev_name, is_event=True)
        ev_id = NONE16 if ev_id is None else ev_id

        written: list[int] = []
        base_ents = list(entities)[:2]
        for ch in chunks:
            lits = C.extract_hard_literals(ch)[:2]
            iid = self.write_item(
                ch,
                kind=ItemKind.EPISODIC,
                src=ItemSrc.T,
                owner=ItemOwner.TOOL,
                tier=ItemTier.EVENT,
                entities=base_ents + lits,
                parent_event=ev_id,
                flags=IF_CHUNK,
                index_vec=True,
                protect=set(written),
            )
            if iid != NONE16:
                written.append(iid)
        self._check_inv()
        return written

    # ---------------------------------------------------------------- Retrieval (dual-seed + 1-hop + rerank)
    def active_items(self, *, include_history: bool = True) -> list[dict[str, Any]]:
        out = []
        for iid in np.flatnonzero(self.items["status"] == ItemStatus.ACTIVE):
            iid = int(iid)
            is_hist = self.is_history_item(iid)
            if (not include_history) and is_hist:
                continue
            src, owner, tier = unpack_meta(int(self.items["meta"][iid]))
            day, _ = unpack_ts(int(self.items["created"][iid]))
            sup_day, _ = unpack_ts(int(self.items["last_hit"][iid])) if is_hist else (0, 0)
            out.append({
                "item_id": iid,
                "text": self.read_item_text(iid),
                "kind": ItemKind(int(self.items["kind"][iid])).name,
                "src": src.name,
                "owner": owner.name.lower(),
                "tier": tier.name.lower(),
                "day": day,
                "n_tokens": int(self.items["n_tokens"][iid]),
                "useful_hits": int(self.items["useful_hits"][iid]),
                "entities": self.item_entities(iid),
                "is_history": is_hist,
                "superseded_day": sup_day,
            })
        return out

    def dirty_canonical_clusters(self) -> dict[int, list[int]]:
        clusters: dict[int, set[int]] = {}
        dirty_cids: set[int] = set()
        for eid in np.flatnonzero((self.ents["flags"] & EF_USED) != 0):
            eid = int(eid)
            if (int(self.ents["flags"][eid]) & EF_EVENT) != 0:
                continue
            cid = int(self.ents["canonical_id"][eid])
            if (int(self.ents["flags"][eid]) & EF_DIRTY) != 0:
                dirty_cids.add(cid)
            for g in np.flatnonzero(self.edges["ent_id"] == eid):
                iid = int(self.edges["item_id"][int(g)])
                if (
                    int(self.items["status"][iid]) == ItemStatus.ACTIVE
                    and iid != self.style_item_id
                    and (not self.is_history_item(iid))
                ):
                    clusters.setdefault(cid, set()).add(iid)
        eligible = [
            (cid, sorted(iids))
            for cid, iids in clusters.items()
            if len(iids) >= 2 and (cid in dirty_cids)
        ]
        eligible.sort(key=lambda kv: (-len(kv[1]), kv[0]))
        return dict(eligible)

    def clear_dirty_flags(self) -> None:
        self.ents["flags"] &= np.uint8(0xFF ^ EF_DIRTY)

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
        self.stats_counters["reads"] += 1
        q_clean = C.clean_text(query)
        q_key = C.norm_key(q_clean)
        q_lits = [x.lower() for x in C.extract_hard_literals(q_clean)]

        def _eligible(iid: int) -> bool:
            if iid == self.style_item_id or int(self.items["status"][iid]) != ItemStatus.ACTIVE:
                return False
            if (not include_history) and self.is_history_item(iid):
                return False
            if (not include_src_a) and unpack_meta(int(self.items["meta"][iid]))[0] == ItemSrc.A:
                return False
            return True

        # 1. Dense semantic channel (fair-queued across U/T vs A so assistant notes cannot crowd out user facts)
        dense_scores: dict[int, float] = {}
        valid_idx = np.flatnonzero(self.idx_meta["item_id"] != NONE16)
        if len(valid_idx) > 0 and q_clean:
            qv = self.emb.embed_query(q_clean, dim=self.layout.dim).astype(np.float32)
            mat = unit_rows_int8(self.idx_vecs[valid_idx])
            sims = mat @ qv
            order = np.argsort(-sims)
            cap_ut = max(self.cfg.m_dense, self.cfg.k_cand)
            cap_a = max(8, cap_ut // 2)
            n_ut, n_a = 0, 0
            for pos in order:
                sid = int(valid_idx[int(pos)])
                iid = int(self.idx_meta["item_id"][sid])
                if not _eligible(iid):
                    continue
                is_a = unpack_meta(int(self.items["meta"][iid]))[0] == ItemSrc.A
                if iid not in dense_scores:
                    if is_a:
                        if n_a >= cap_a:
                            continue
                        n_a += 1
                    else:
                        if n_ut >= cap_ut:
                            continue
                        n_ut += 1
                sc = float(sims[int(pos)])
                if sc > dense_scores.get(iid, -1e9):
                    dense_scores[iid] = sc
                if n_ut >= cap_ut and ((not include_src_a) or n_a >= cap_a):
                    break

        # 2. Sparse literal & IDF-weighted canonical entity channel
        sparse_scores: dict[int, float] = {}
        seed_cids: set[int] = set()
        used_eids = [int(e) for e in np.flatnonzero((self.ents["flags"] & EF_USED) != 0)]
        for eid in used_eids:
            ekey = C.norm_key(self.get_entity_name(eid))
            if not ekey or len(ekey) < 2:
                continue
            if ekey in q_key or (len(ekey) >= 3 and any(ekey in lit or lit in ekey for lit in q_lits)):
                seed_cids.add(int(self.ents["canonical_id"][eid]))

        if seed_cids:
            for eid in used_eids:
                if int(self.ents["canonical_id"][eid]) in seed_cids:
                    w_ent = 1.0 / math.sqrt(max(1, int(self.ents["degree"][eid])))
                    for g in np.flatnonzero(self.edges["ent_id"] == eid):
                        iid = int(self.edges["item_id"][int(g)])
                        if _eligible(iid):
                            sparse_scores[iid] = sparse_scores.get(iid, 0.0) + w_ent

        if q_lits:
            for iid in np.flatnonzero(self.items["status"] == ItemStatus.ACTIVE):
                iid = int(iid)
                if not _eligible(iid):
                    continue
                txt_low = self.read_item_text(iid).lower()
                hits = sum(1 for lit in q_lits if lit in txt_low)
                if hits:
                    sparse_scores[iid] = sparse_scores.get(iid, 0.0) + 1.5 * hits

        # 3. 1-hop IDF-weighted shared canonical_id expansion (no PPR; damps mega-hub entities)
        hop_scores: dict[int, float] = {}
        do_hop = self.cfg.use_one_hop if use_one_hop is None else bool(use_one_hop)
        if do_hop:
            top_dense = sorted(dense_scores.items(), key=lambda kv: -kv[1])[: min(6, self.cfg.m_dense)]
            top_sparse = sorted(sparse_scores.items(), key=lambda kv: -kv[1])[:6]
            expand_cids = set(seed_cids)
            for iid, _ in top_dense + top_sparse:
                expand_cids.update(self.item_canonical_ids(iid))
            generic = {"user", "assistant", "other", "tool"}
            for eid in used_eids:
                cid = int(self.ents["canonical_id"][eid])
                if cid not in expand_cids:
                    continue
                if C.norm_key(self.get_entity_name(eid)) in generic:
                    continue
                w_hop = 1.0 / math.sqrt(max(1, int(self.ents["degree"][eid])))
                for g in np.flatnonzero(self.edges["ent_id"] == eid):
                    iid = int(self.edges["item_id"][int(g)])
                    if _eligible(iid):
                        hop_scores[iid] = hop_scores.get(iid, 0.0) + w_hop

        # 4. Coarse fusion + U>T>A fair-queued lanes + 1-hop reserved slots
        cand_ids = set(dense_scores.keys()) | set(sparse_scores.keys()) | set(hop_scores.keys())
        coarse: dict[int, float] = {}
        for iid in cand_ids:
            d_sc = max(0.0, dense_scores.get(iid, 0.0))
            s_sc = min(2.0, sparse_scores.get(iid, 0.0)) * 0.35
            h_sc = min(2.0, hop_scores.get(iid, 0.0)) * 0.25
            src, _, tier = unpack_meta(int(self.items["meta"][iid]))
            t_bonus = 0.04 if tier == ItemTier.CORE else (0.02 if tier == ItemTier.DURABLE else 0.0)
            src_bonus = 0.05 if src == ItemSrc.U else (0.02 if src == ItemSrc.T else 0.0)
            h_pen = self.cfg.history_coarse_penalty if self.is_history_item(iid) else 0.0
            coarse[iid] = max(0.0, d_sc + s_sc + h_sc + t_bonus + src_bonus - h_pen)

        ranked = sorted(cand_ids, key=lambda i: (-coarse[i], 1 if self.is_history_item(i) else 0, -int(self.items["created"][i])))
        k_cand = self.cfg.k_cand
        # Reserve >= 2/3 of coarse candidate pool for U/T facts while keeping top-A lane open for assistant recall
        max_a_slots = max(1, k_cand // 3)
        selected: list[int] = []
        deferred_a: list[int] = []
        a_taken = 0
        for iid in ranked:
            is_a = unpack_meta(int(self.items["meta"][iid]))[0] == ItemSrc.A
            if is_a and a_taken >= max_a_slots:
                deferred_a.append(iid)
                continue
            selected.append(iid)
            if is_a:
                a_taken += 1
            if len(selected) >= k_cand:
                break
        if len(selected) < k_cand and deferred_a:
            selected.extend(deferred_a[: k_cand - len(selected)])

        if do_hop and self.cfg.k_one_hop_reserve > 0 and len(ranked) > len(selected):
            sel_set = set(selected)
            hop_only = [
                i for i in ranked
                if (i not in sel_set)
                and hop_scores.get(i, 0.0) > 0
                and unpack_meta(int(self.items["meta"][i]))[0] != ItemSrc.A
            ]
            hop_only.sort(key=lambda i: (-hop_scores[i], -coarse[i]))
            take = hop_only[: self.cfg.k_one_hop_reserve]
            if take:
                selected = selected[: max(1, k_cand - len(take))] + take

        # 5. 0-decode recognition gate (status-tagged cold history enables semantic provenance routing)
        do_rr = (self.cfg.use_reranker if use_reranker is None else bool(use_reranker)) and (self.rr is not None)
        tau = self.cfg.tau_rel if tau_rel is None else float(tau_rel)
        budget = self.cfg.read_token_budget if token_budget is None else int(token_budget)

        texts = [self.read_item_text(iid) for iid in selected]
        rr_docs = []
        for iid, txt in zip(selected, texts):
            if self.is_history_item(iid):
                s_day, _ = unpack_ts(int(self.items["last_hit"][iid]))
                rr_docs.append(f"[SUPERSEDED on day={s_day}] {txt}")
            else:
                rr_docs.append(txt)
        rr_scores = self.rr.score(q_clean, rr_docs) if (do_rr and selected) else [coarse[iid] for iid in selected]

        scored_hits: list[ReadHit] = []
        for iid, txt, rsc in zip(selected, texts, rr_scores):
            src, owner, tier = unpack_meta(int(self.items["meta"][iid]))
            day, _ = unpack_ts(int(self.items["created"][iid]))
            is_hist = self.is_history_item(iid)
            sup_day, _ = unpack_ts(int(self.items["last_hit"][iid])) if is_hist else (0, 0)
            scored_hits.append(ReadHit(
                item_id=iid,
                text=txt,
                kind=ItemKind(int(self.items["kind"][iid])),
                src=src,
                owner=owner,
                tier=tier,
                day=day,
                n_tokens=int(self.items["n_tokens"][iid]),
                dense_score=round(dense_scores.get(iid, 0.0), 4),
                sparse_score=round(sparse_scores.get(iid, 0.0), 4),
                hop_score=round(hop_scores.get(iid, 0.0), 4),
                coarse_score=round(coarse.get(iid, 0.0), 4),
                rerank_score=round(float(rsc), 4),
                entities=self.item_entities(iid),
                is_history=is_hist,
                superseded_day=sup_day,
            ))

        scored_hits.sort(key=lambda h: (-h.rerank_score, 1 if h.is_history else 0, -h.coarse_score, -h.day))
        kept: list[ReadHit] = []
        used_tok = 0
        for h in scored_hits:
            if do_rr and h.rerank_score < tau:
                continue
            if used_tok + h.n_tokens > budget and kept:
                continue
            kept.append(h)
            used_tok += h.n_tokens
            if record_hits and (not h.is_history):
                self.items["useful_hits"][h.item_id] = min(65535, int(self.items["useful_hits"][h.item_id]) + 1)
                self.items["last_hit"][h.item_id] = pack_ts(self.cur_day, self.tick)
            if max_items is not None and len(kept) >= int(max_items):
                break

        if not kept:
            self.stats_counters["zero_inject_reads"] += 1

        if return_trace:
            trace = {
                "query": q_clean,
                "n_candidates": len(selected),
                "n_kept": len(kept),
                "used_tokens": used_tok,
                "tau_rel": tau,
                "use_reranker": do_rr,
                "use_one_hop": do_hop,
                "candidates": [
                    {
                        "item_id": h.item_id, "rerank": h.rerank_score, "coarse": h.coarse_score,
                        "dense": h.dense_score, "sparse": h.sparse_score, "hop": h.hop_score,
                        "src": h.src.name, "owner": h.owner.name.lower(), "tier": h.tier.name.lower(),
                        "is_history": h.is_history, "superseded_day": h.superseded_day,
                        "text": h.text[:120],
                    }
                    for h in scored_hits
                ],
            }
            return kept, trace
        return kept

    # ---------------------------------------------------------------- 3-section <profile>
    def build_profile_sections(self, max_user_items: int = 12, max_ai_items: int = 6) -> dict[str, Any]:
        user_core: list[tuple[tuple, str]] = []
        ai_id: list[tuple[tuple, str]] = []
        style_focus = self.read_item_text(self.style_item_id) if self.style_item_id != NONE16 else ""

        for iid in np.flatnonzero(self.items["status"] == ItemStatus.ACTIVE):
            iid = int(iid)
            if iid == self.style_item_id or self.is_history_item(iid):
                continue
            src, owner, tier = unpack_meta(int(self.items["meta"][iid]))
            if src == ItemSrc.T or tier not in (ItemTier.CORE, ItemTier.DURABLE):
                continue
            txt = self.read_item_text(iid)
            rank_key = (0 if tier == ItemTier.CORE else 1, -int(self.items["useful_hits"][iid]), -int(self.items["created"][iid]))
            if owner == ItemOwner.USER:
                user_core.append((rank_key, txt))
            elif owner == ItemOwner.ASSISTANT:
                ai_id.append((rank_key, txt))

        user_core.sort(key=lambda x: x[0])
        ai_id.sort(key=lambda x: x[0])
        return {
            "user_core": [t for _, t in user_core[:max_user_items]],
            "assistant_identity": [t for _, t in ai_id[:max_ai_items]],
            "style_focus": style_focus,
        }

    # ---------------------------------------------------------------- Persistence (.npz)
    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "name_used": self.name_used,
            "cur_day": self.cur_day,
            "tick": self.tick,
            "style_item_id": self.style_item_id,
            "capacity_bytes": self.layout.capacity_bytes,
            "tx_bytes": self.layout.tx_bytes,
            "index_mult": self.cfg.index_mult,
            "ent_mult": self.cfg.ent_mult,
            "edge_mult": self.cfg.edge_mult,
            "item_mult": self.cfg.item_mult,
            "counters": self.stats_counters,
        }
        np.savez_compressed(
            p,
            pages=self.pages,
            idx_vecs=self.idx_vecs,
            idx_meta=self.idx_meta,
            items=self.items,
            ents=self.ents,
            name_arena=self.name_arena,
            edges=self.edges,
            meta_json=np.frombuffer(json.dumps(meta).encode("utf-8"), dtype=np.uint8),
        )

    def load(self, path: Path | str) -> None:
        d = np.load(path)
        self.pages[:] = d["pages"]
        self.idx_vecs[:] = d["idx_vecs"]
        self.idx_meta[:] = d["idx_meta"]
        self.items[:] = d["items"]
        self.ents[:] = d["ents"]
        self.name_arena[:] = d["name_arena"]
        self.edges[:] = d["edges"]
        meta = json.loads(bytes(d["meta_json"]).decode("utf-8"))
        self.name_used = int(meta["name_used"])
        self.cur_day = int(meta["cur_day"])
        self.tick = int(meta["tick"])
        self.style_item_id = int(meta["style_item_id"])
        self.stats_counters.update(meta.get("counters") or {})
        self._ent_emb_cache.clear()
        self.verify_invariants()

    @classmethod
    def from_file(cls, path: Path | str, tokenizer, embedder, reranker=None, **overrides) -> "MemKernelStore":
        """Restore a MemKernelStore from a saved .npz snapshot with its exact original layout."""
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
