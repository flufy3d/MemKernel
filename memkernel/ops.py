"""Thin Python wrapper over native C++ memory operations (`cpp/src/mk_ops.cpp`).

Zero regex calls; all extraction prompts, strict JSON schemas, provenance checks, chronological
freshness guards, lossless merge guards, and transactional sleep consolidation run in C++.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from . import _native as _N
from . import store as S
from .config import OpsConfig

EXTRACT_SYS: str = _N.EXTRACT_SYS
TOOL_EXTRACT_SYS: str = _N.TOOL_EXTRACT_SYS
SLEEP_SYS: str = _N.SLEEP_SYS
STYLE_SYS: str = _N.STYLE_SYS

MICRO_BATCH_SCHEMA: dict[str, Any] = json.loads(_N.micro_batch_schema_json())
TOOL_SCHEMA: dict[str, Any] = json.loads(_N.tool_schema_json())
SLEEP_SCHEMA: dict[str, Any] = json.loads(_N.sleep_schema_json())


@dataclass
class Turn:
    day: int
    user: str
    assistant: str = ""
    tool: str = ""
    ref: int = 0


def _to_native_turn(t: Turn) -> _N.Turn:
    return _N.Turn(int(t.day), str(t.user or ""), str(t.assistant or ""), str(t.tool or ""), int(t.ref))


def _to_native_ops_cfg(cfg: OpsConfig) -> _N.OpsConfig:
    c = _N.OpsConfig()
    c.evict_chunk = int(cfg.evict_chunk)
    c.k_ctx = int(cfg.k_ctx)
    c.include_core_in_ctx = bool(cfg.include_core_in_ctx)
    c.extract_max_tokens = int(cfg.extract_max_tokens)
    c.tool_extract_enabled = bool(cfg.tool_extract_enabled)
    c.tool_extract_max_tokens = int(cfg.tool_extract_max_tokens)
    c.tool_fallback_raw = bool(cfg.tool_fallback_raw)
    c.sleep_enabled = bool(cfg.sleep_enabled)
    c.sleep_max_clusters = int(cfg.sleep_max_clusters)
    c.sleep_max_tokens = int(cfg.sleep_max_tokens)
    c.update_style_focus = bool(cfg.update_style_focus)
    c.provenance_check = bool(cfg.provenance_check)
    c.provenance_fallback_episodic = bool(cfg.provenance_fallback_episodic)
    c.residual_audit_enabled = bool(cfg.residual_audit_enabled)
    c.residual_cov_threshold = float(cfg.residual_cov_threshold)
    c.residual_uncovered_ratio = float(cfg.residual_uncovered_ratio)
    c.model = str(cfg.model or "")
    return c


def _ensure_native_llm(llm) -> _N.LLMClient:
    if hasattr(llm, "_native") and isinstance(llm._native, _N.LLMClient):
        return llm._native
    # Adapter for any arbitrary custom Python LLM duck-type
    nc = _N.LLMConfig()
    nc.provider = "custom"
    nc.base_url = "http://127.0.0.1:1/custom"
    nc.model = str(getattr(llm, "model", "custom-llm"))
    nc.use_cache = False
    nc.audit_path = ""

    def _bridge(payload_str: str, _key: str, tag: str) -> _N.LLMResponse:
        p = json.loads(payload_str)
        r = llm.chat(
            p.get("messages") or [],
            model=p.get("model"),
            max_tokens=int(p.get("max_tokens", 512)),
            temperature=float(p.get("temperature", 0.0)),
            response_format=p.get("response_format"),
            tag=tag,
        )
        nr = _N.LLMResponse()
        nr.content = str(r.content)
        nr.model = str(r.model)
        nr.finish_reason = str(r.finish_reason)
        nr.prompt_tokens = int(r.prompt_tokens)
        nr.completion_tokens = int(r.completion_tokens)
        nr.reasoning_tokens = int(r.reasoning_tokens)
        nr.cached_tokens = int(r.cached_tokens)
        nr.billing_source = str(r.billing_source)
        nr.cost = float(r.cost)
        nr.allowance_usd = float(r.allowance_usd)
        nr.latency_ms = float(r.latency_ms)
        nr.from_cache = bool(r.from_cache)
        return nr

    return _N.LLMClient(nc, override_fn=_bridge)


def check_hard_literal_provenance(fact: str, source_texts: Sequence[str]) -> tuple[bool, list[str]]:
    """Ensure every structural hard literal in `fact` originates from `source_texts`."""
    ok, miss = _N.check_hard_literal_provenance(str(fact), [str(s) for s in source_texts])
    return bool(ok), list(miss)


class ToolChannelIngestor:
    """Isolated [T] channel for untrusted tool/CI/subagent outputs (delegates to C++)."""

    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm = llm
        self.cfg = cfg or OpsConfig()
        self._native_llm = _ensure_native_llm(llm)

    def ingest(
        self,
        store: S.MemKernelStore,
        turn: Turn,
        session_id: Optional[str] = None,
        prior_context: Sequence[Turn] = (),
    ) -> dict[str, Any]:
        r = _N.run_tool_ingest(
            self._native_llm,
            _to_native_ops_cfg(self.cfg),
            store._native,
            _to_native_turn(turn),
            str(session_id or ""),
            [_to_native_turn(pt) for pt in prior_context],
        )
        return {
            "chunk_ids": [int(i) for i in r.chunk_ids],
            "fact_ids": [int(i) for i in r.fact_ids],
            "fabricated_rejected": int(r.fabricated_rejected),
        }


class MicroBatchUpdater:
    """Single-shot strict JSON updater for sliding-window [U]/[A] micro-batches + [T] isolation (C++)."""

    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm = llm
        self.cfg = cfg or OpsConfig()
        self._native_llm = _ensure_native_llm(llm)
        self.tool_ingestor = ToolChannelIngestor(llm, self.cfg)

    def process(
        self,
        store: S.MemKernelStore,
        turns: Sequence[Turn],
        session_id: Optional[str] = None,
        prev_turns: Sequence[Turn] = (),
    ) -> dict[str, Any]:
        r = _N.run_micro_batch(
            self._native_llm,
            _to_native_ops_cfg(self.cfg),
            store._native,
            [_to_native_turn(t) for t in turns],
            str(session_id or ""),
            [_to_native_turn(pt) for pt in prev_turns],
        )
        return {
            "per_turn_ids": [[int(x) for x in row] for row in r.per_turn_ids],
            "n_ops": int(r.n_ops),
            "fabricated_rejected": int(r.fabricated_rejected),
            "lock_blocked": int(r.lock_blocked),
            "audit_triggered": int(r.audit_triggered),
            "audit_ops_added": int(r.audit_ops_added),
            "parse_ok": bool(r.parse_ok),
        }


class NightlyConsolidator:
    """Atomic transactional sleep consolidator (delegates to C++)."""

    def __init__(self, llm, cfg: Optional[OpsConfig] = None):
        self.llm = llm
        self.cfg = cfg or OpsConfig()
        self._native_llm = _ensure_native_llm(llm)

    def sleep(
        self,
        store: S.MemKernelStore,
        *,
        day: Optional[int] = None,
        recent_user_notes: Sequence[str] = (),
        session_id: Optional[str] = None,
    ) -> dict[str, Any]:
        r = _N.run_sleep(
            self._native_llm,
            _to_native_ops_cfg(self.cfg),
            store._native,
            None if day is None else int(day),
            [str(x) for x in recent_user_notes],
            str(session_id or ""),
        )
        return {
            "day": int(r.day),
            "pressure_before": float(r.pressure_before),
            "pressure_after": float(r.pressure_after),
            "reached_low_water": bool(r.reached_low_water),
            "n_clusters": int(r.n_clusters),
            "commits": int(r.commits),
            "rollbacks": int(r.rollbacks),
            "ops_applied": int(r.ops_applied),
            "ops_rejected": int(r.ops_rejected),
            "evicted": int(r.evicted),
            "lineage": [(int(nid), [int(t) for t in tids]) for nid, tids in r.lineage],
        }
