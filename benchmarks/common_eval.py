"""Shared benchmark infrastructure: OpenCode Go quota guard, JSONL checkpointing, and metrics."""
from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from memkernel import common as C
from memkernel.config import MemKernelConfig, StoreConfig


class SerializedProxy:
    """Thread-safe proxy enforcing strict single-threaded serialized access to local GPU / cache objects."""

    def __init__(self, target: Any, lock: threading.RLock):
        self._target = target
        self._lock = lock

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._target, name)
        if not callable(attr):
            return attr

        def _wrapped(*args, **kwargs):
            with self._lock:
                return attr(*args, **kwargs)

        return _wrapped


def serialize_retrieval_stack(tok: Any, emb: Any, rr: Any) -> tuple[Any, Any, Any]:
    """Wrap (tok, emb, rr) behind one shared RLock so local GPU + disk caches are strictly serial."""
    lock = getattr(emb, "gpu_lock", None) or threading.RLock()
    s_tok = SerializedProxy(tok, lock) if tok is not None else None
    s_emb = SerializedProxy(emb, lock) if emb is not None else None
    s_rr = SerializedProxy(rr, lock) if rr is not None else None
    return s_tok, s_emb, s_rr


class CountingLLMProxy:
    """Per-session LLM wrapper tracking exact isolated call/token counts over a shared client."""

    def __init__(self, llm: Any):
        self._llm = llm
        self.live_calls = 0
        self.cache_hits = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0
        self.allowance_usd = 0.0
        self.cost_usd = 0.0

    def _record(self, resp: Any) -> None:
        if getattr(resp, "from_cache", False):
            self.cache_hits += 1
        else:
            self.live_calls += 1
            self.prompt_tokens += int(getattr(resp, "prompt_tokens", 0) or 0)
            self.completion_tokens += int(getattr(resp, "completion_tokens", 0) or 0)
            self.cached_tokens += int(getattr(resp, "cached_tokens", 0) or 0)
            self.allowance_usd += float(getattr(resp, "allowance_usd", 0.0) or 0.0)
            self.cost_usd += float(getattr(resp, "cost", 0.0) or 0.0)

    def chat(self, *args, **kwargs):
        resp = self._llm.chat(*args, **kwargs)
        self._record(resp)
        return resp

    def chat_json(self, *args, **kwargs):
        obj, resp = self._llm.chat_json(*args, **kwargs)
        self._record(resp)
        return obj, resp

    def snapshot_delta(self) -> dict[str, Any]:
        return {
            "live_calls": self.live_calls,
            "cache_hits": self.cache_hits,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "allowance_usd": round(self.allowance_usd, 6),
            "cost_usd": round(self.cost_usd, 6),
        }

    def __getattr__(self, name: str) -> Any:
        return getattr(self._llm, name)


class QuotaExhaustedError(RuntimeError):
    """Raised when weekly or monthly subscription quota hits safety ceiling."""


def override_capacity_kb(cfg: MemKernelConfig, capacity_kb: Optional[int]) -> None:
    """Safely override only store.capacity_kb while preserving all other StoreConfig fields."""
    if capacity_kb is None:
        return
    d = asdict(cfg.store)
    d["capacity_kb"] = int(capacity_kb)
    d["capacity_bytes"] = None
    d["tx_bytes"] = None
    cfg.store = StoreConfig(**d)


def flush_retrieval(emb: Any, rr: Any) -> None:
    """Flush local embedding and reranker disk caches safely."""
    for obj in (emb, rr):
        if obj is not None and hasattr(obj, "flush"):
            try:
                obj.flush()
            except Exception:
                pass


def parse_iso_utc(ts: Optional[str]) -> Optional[float]:
    if not ts:
        return None
    try:
        s = str(ts).strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        return datetime.fromisoformat(s).astimezone(timezone.utc).timestamp()
    except Exception:
        return None


class QuotaGuard:
    """Enforces OpenCode Go rolling/weekly/monthly watermark ceilings with automatic rolling pause."""

    def __init__(
        self,
        llm: Any,
        *,
        rolling_pause_pct: float = 80.0,
        weekly_stop_pct: float = 92.0,
        monthly_stop_pct: float = 92.0,
        poll_interval_s: float = 180.0,
        max_wait_s: float = 21600.0,
        enabled: bool = True,
    ):
        self.llm = llm
        self.rolling_pause_pct = float(rolling_pause_pct)
        self.weekly_stop_pct = float(weekly_stop_pct)
        self.monthly_stop_pct = float(monthly_stop_pct)
        self.poll_interval_s = float(poll_interval_s)
        self.max_wait_s = float(max_wait_s)
        self.enabled = bool(enabled)
        self.history: list[dict[str, Any]] = []

    def fetch_usage(self) -> dict[str, Any]:
        if not self.enabled or not hasattr(self.llm, "get_usage"):
            return {}
        raw = self.llm.get_usage()
        usage = raw.get("usage") if isinstance(raw, dict) else None
        if not isinstance(usage, dict) or "rolling" not in usage:
            return {}
        snap = {
            "ts": C.now(),
            "rolling_pct": float((usage.get("rolling") or {}).get("percent", 0.0)),
            "rolling_resets_at": (usage.get("rolling") or {}).get("resetsAt"),
            "weekly_pct": float((usage.get("weekly") or {}).get("percent", 0.0)),
            "weekly_resets_at": (usage.get("weekly") or {}).get("resetsAt"),
            "monthly_pct": float((usage.get("monthly") or {}).get("percent", 0.0)),
            "monthly_resets_at": (usage.get("monthly") or {}).get("resetsAt"),
        }
        self.history.append(snap)
        return snap

    def check_and_wait(self, label: str = "", *, on_pause=None) -> dict[str, Any]:
        """Check /v1/usage; auto-pause if rolling >= 80%, raise if weekly/monthly >= ceiling."""
        if not self.enabled:
            return {}
        waited = 0.0
        while True:
            snap = self.fetch_usage()
            if not snap:
                return {}
            r_pct = snap["rolling_pct"]
            w_pct = snap["weekly_pct"]
            m_pct = snap["monthly_pct"]
            C.log(
                f"[QuotaGuard] {label or 'check'}: rolling={r_pct:.1f}% "
                f"(resets {snap['rolling_resets_at']}), weekly={w_pct:.1f}%, monthly={m_pct:.1f}%"
            )
            if w_pct >= self.weekly_stop_pct or m_pct >= self.monthly_stop_pct:
                raise QuotaExhaustedError(
                    f"Subscription safety ceiling reached: weekly={w_pct:.1f}% (limit {self.weekly_stop_pct}%), "
                    f"monthly={m_pct:.1f}% (limit {self.monthly_stop_pct}%)"
                )
            if r_pct < self.rolling_pause_pct:
                return snap

            if on_pause is not None:
                try:
                    on_pause()
                except Exception:
                    pass
            reset_ts = parse_iso_utc(snap.get("rolling_resets_at"))
            now_ts = time.time()
            if reset_ts is not None and reset_ts > now_ts:
                sleep_s = min(self.poll_interval_s, max(30.0, (reset_ts - now_ts) + 20.0))
            else:
                sleep_s = self.poll_interval_s
            if waited + sleep_s > self.max_wait_s:
                raise QuotaExhaustedError(
                    f"Rolling quota stayed >= {self.rolling_pause_pct}% for > {self.max_wait_s}s"
                )
            C.log(
                f"[QuotaGuard] rolling={r_pct:.1f}% >= {self.rolling_pause_pct:.0f}% — "
                f"pausing {sleep_s:.0f}s for window refresh..."
            )
            time.sleep(sleep_s)
            waited += sleep_s


class CheckpointStore:
    """Thread-safe append-only JSONL checkpoint supporting crash-safe per-item resume."""

    def __init__(self, path: Path | str, key_fn):
        self.path = Path(path)
        self.key_fn = key_fn
        self._lock = threading.RLock()
        self.rows_by_key: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        for raw in self.path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = str(self.key_fn(row))
            if key not in self.rows_by_key:
                self.order.append(key)
            self.rows_by_key[key] = row

    def has(self, key: str) -> bool:
        with self._lock:
            return str(key) in self.rows_by_key

    def get(self, key: str) -> Optional[dict[str, Any]]:
        with self._lock:
            return self.rows_by_key.get(str(key))

    def append(self, row: dict[str, Any]) -> None:
        key = str(self.key_fn(row))
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            if key not in self.rows_by_key:
                self.order.append(key)
            self.rows_by_key[key] = row

    def all_rows(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self.rows_by_key[k] for k in self.order]


def llm_counter_snapshot(llm: Any) -> dict[str, float]:
    """Capture monotonic counters from an LLM client for per-item delta accounting."""
    return {
        "n_live_calls": float(getattr(llm, "n_live_calls", 0)),
        "n_cache_hits": float(getattr(llm, "n_cache_hits", 0)),
        "total_prompt_tokens": float(getattr(llm, "total_prompt_tokens", 0)),
        "total_completion_tokens": float(getattr(llm, "total_completion_tokens", 0)),
        "total_cached_tokens": float(getattr(llm, "total_cached_tokens", 0)),
        "total_allowance_usd": float(getattr(llm, "total_allowance_usd", 0.0)),
        "total_cost_usd": float(getattr(llm, "total_cost_usd", 0.0)),
    }


def llm_counter_delta(before: dict[str, float], after: dict[str, float]) -> dict[str, Any]:
    return {
        "live_calls": int(after["n_live_calls"] - before["n_live_calls"]),
        "cache_hits": int(after["n_cache_hits"] - before["n_cache_hits"]),
        "prompt_tokens": int(after["total_prompt_tokens"] - before["total_prompt_tokens"]),
        "completion_tokens": int(after["total_completion_tokens"] - before["total_completion_tokens"]),
        "cached_tokens": int(after["total_cached_tokens"] - before["total_cached_tokens"]),
        "allowance_usd": round(after["total_allowance_usd"] - before["total_allowance_usd"], 6),
        "cost_usd": round(after["total_cost_usd"] - before["total_cost_usd"], 6),
    }


def summarize_audit_log(audit_path: Path | str = ".memkernel_cache/llm_audit.jsonl") -> dict[str, Any]:
    """Audit OpenCode Go billing compliance across recorded LLM calls."""
    p = Path(audit_path)
    if not p.exists():
        return {"exists": False, "n_rows": 0}
    n_rows = 0
    n_live = 0
    n_cache = 0
    sources: dict[str, int] = {}
    total_cost = 0.0
    total_allowance = 0.0
    total_ptok = 0
    total_ctok = 0
    total_cached_tok = 0
    violations = 0
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        n_rows += 1
        src = str(r.get("billing_source", ""))
        sources[src] = sources.get(src, 0) + 1
        cost = float(r.get("cost", 0.0) or 0.0)
        total_cost += cost
        if r.get("from_cache"):
            n_cache += 1
        else:
            n_live += 1
            total_allowance += float(r.get("allowance_usd", 0.0) or 0.0)
            total_ptok += int(r.get("prompt_tokens", 0) or 0)
            total_ctok += int(r.get("completion_tokens", 0) or 0)
            total_cached_tok += int(r.get("cached_tokens", 0) or 0)
            if src not in ("go", "go-plus", "mock") or cost != 0.0:
                violations += 1
    return {
        "exists": True,
        "n_rows": n_rows,
        "n_live": n_live,
        "n_cache_hits": n_cache,
        "billing_sources": sources,
        "total_cost_usd": round(total_cost, 6),
        "total_allowance_usd": round(total_allowance, 6),
        "live_prompt_tokens": total_ptok,
        "live_completion_tokens": total_ctok,
        "live_cached_tokens": total_cached_tok,
        "billing_violations": violations,
    }
