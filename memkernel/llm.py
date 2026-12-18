"""Thin Python wrapper over native C++ OpenAI-compatible LLM client (`libmemkernel`).

All HTTP/HTTPS transport (`libcurl`), retries/backoff, SSE streaming, OpenCode Go billing
circuit breaker, SHA-256 disk caching, and JSONL audit logging run in C++ (`cpp/src/mk_llm.cpp`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import _native as _N
from .config import LLMConfig

OPENCODE_GO_BASE = "https://opencode.ai/inference/go"
ALLOWED_GO_BILLING_SOURCES = ("go", "go-plus")

BillingViolationError = _N.BillingViolationError
LLMRequestError = _N.LLMRequestError


@dataclass
class LLMResponse:
    content: str
    model: str
    finish_reason: str = "stop"
    tool_calls: list[dict] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    cached_tokens: int = 0
    billing_source: str = ""
    cost: float = 0.0
    allowance_usd: float = 0.0
    latency_ms: float = 0.0
    from_cache: bool = False
    raw_usage: dict = field(default_factory=dict)

    def to_cache_dict(self) -> dict:
        return {
            "content": self.content,
            "model": self.model,
            "finish_reason": self.finish_reason,
            "tool_calls": self.tool_calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cached_tokens": self.cached_tokens,
            "billing_source": self.billing_source,
            "cost": self.cost,
            "allowance_usd": self.allowance_usd,
            "latency_ms": self.latency_ms,
            "raw_usage": self.raw_usage,
        }

    @classmethod
    def from_cache_dict(cls, d: dict) -> "LLMResponse":
        return cls(
            content=str(d.get("content", "")),
            model=str(d.get("model", "")),
            finish_reason=str(d.get("finish_reason", "stop")),
            tool_calls=list(d.get("tool_calls") or []),
            prompt_tokens=int(d.get("prompt_tokens", 0)),
            completion_tokens=int(d.get("completion_tokens", 0)),
            reasoning_tokens=int(d.get("reasoning_tokens", 0)),
            cached_tokens=int(d.get("cached_tokens", 0)),
            billing_source=str(d.get("billing_source", "")),
            cost=float(d.get("cost", 0.0)),
            allowance_usd=float(d.get("allowance_usd", 0.0)),
            latency_ms=float(d.get("latency_ms", 0.0)),
            from_cache=True,
            raw_usage=dict(d.get("raw_usage") or {}),
        )


def _from_native_resp(r: _N.LLMResponse) -> LLMResponse:
    return LLMResponse(
        content=str(r.content),
        model=str(r.model),
        finish_reason=str(r.finish_reason),
        tool_calls=json.loads(r.tool_calls_json) if r.tool_calls_json else [],
        prompt_tokens=int(r.prompt_tokens),
        completion_tokens=int(r.completion_tokens),
        reasoning_tokens=int(r.reasoning_tokens),
        cached_tokens=int(r.cached_tokens),
        billing_source=str(r.billing_source),
        cost=float(r.cost),
        allowance_usd=float(r.allowance_usd),
        latency_ms=float(r.latency_ms),
        from_cache=bool(r.from_cache),
        raw_usage=json.loads(r.raw_usage_json) if r.raw_usage_json else {},
    )


def _extract_json_object(text: str) -> Optional[dict]:
    """Parse a JSON dict cleanly, tolerating fenced markdown blocks without regex."""
    s = (text or "").strip()
    if not s:
        return None
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    lo = s.find("{")
    hi = s.rfind("}")
    if lo != -1 and hi > lo:
        try:
            obj = json.loads(s[lo:hi + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def verify_go_billing(usage: dict) -> tuple[str, float, float]:
    """Assert OpenCode Go subscription billing metadata via native C++ circuit breaker."""
    src, cost, allow = _N.verify_go_billing_json(json.dumps(usage if isinstance(usage, dict) else {}))
    return str(src), float(cost), float(allow)


class OpenAICompatibleClient:
    """Thin wrapper over native C++ `mk::LLMClient` (HTTPS, cache, audit, Go billing guard, streaming)."""

    def __init__(
        self,
        *,
        base_url: str = "https://api.openai.com/v1",
        model: str = "deepseek-chat",
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        reasoning_effort: Optional[str] = None,
        json_schema_mode: str = "strict",
        extra_headers: Optional[dict[str, str]] = None,
        user_agent: str = "memkernel/0.1",
        cache_dir: Optional[Path | str] = ".memkernel_cache/llm",
        audit_path: Optional[Path | str] = ".memkernel_cache/llm_audit.jsonl",
        use_cache: bool = False,
        timeout_s: float = 90.0,
        max_retries: int = 4,
        min_interval_s: float = 0.02,
        default_session_id: str = "memkernel-default",
        usage_url: Optional[str] = None,
        enforce_go_billing: bool = False,
        override_fn: Optional[Callable] = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.reasoning_effort = reasoning_effort
        self.json_schema_mode = json_schema_mode
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.audit_path = Path(audit_path) if audit_path else None
        self.use_cache = bool(use_cache)
        self.enforce_go_billing = bool(enforce_go_billing)
        self.usage_url = usage_url

        nc = _N.LLMConfig()
        nc.base_url = self.base_url
        nc.model = model
        nc.api_key = "" if api_key is None else str(api_key)
        nc.api_key_env = api_key_env
        if reasoning_effort is not None:
            nc.reasoning_effort = str(reasoning_effort)
        nc.json_schema_mode = json_schema_mode
        nc.extra_headers = dict(extra_headers or {})
        nc.user_agent = user_agent
        nc.cache_dir = "" if cache_dir is None else str(cache_dir)
        nc.audit_path = "" if audit_path is None else str(audit_path)
        nc.use_cache = bool(use_cache)
        nc.timeout_s = float(timeout_s)
        nc.max_retries = int(max_retries)
        nc.min_interval_s = float(min_interval_s)
        nc.default_session_id = default_session_id
        nc.usage_url = "" if usage_url is None else str(usage_url)
        nc.enforce_go_billing = bool(enforce_go_billing)

        self._native = _N.LLMClient(nc, override_fn=override_fn)
        self.chat_url = str(self._native.chat_url)

    @staticmethod
    def _cache_key(payload: dict) -> str:
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_file(self, model: str, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_m = model.replace("/", "_").replace(":", "_")
        return self.cache_dir / safe_m / f"{key[:2]}" / f"{key}.json"

    def get_usage(self) -> dict:
        return json.loads(self._native.get_usage_json())

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        response_format: Optional[dict] = None,
        tools: Optional[list[dict]] = None,
        tool_choice: Any = None,
        session_id: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        use_cache: Optional[bool] = None,
        tag: str = "",
    ) -> LLMResponse:
        opts = _N.ChatRequestOptions()
        if model:
            opts.model = str(model)
        opts.max_tokens = int(max_tokens)
        opts.temperature = float(temperature)
        if session_id:
            opts.session_id = str(session_id)
        if reasoning_effort is not None:
            opts.reasoning_effort = str(reasoning_effort)
        if use_cache is not None:
            opts.use_cache = bool(use_cache)
        opts.tag = str(tag)

        r = self._native.chat_json_str(
            json.dumps(messages, ensure_ascii=False),
            opts,
            json.dumps(response_format, ensure_ascii=False) if response_format is not None else "",
            json.dumps(tools, ensure_ascii=False) if tools is not None else "",
            json.dumps(tool_choice, ensure_ascii=False) if tool_choice is not None else "",
        )
        return _from_native_resp(r)

    def chat_stream(
        self,
        messages: list[dict[str, Any]],
        on_delta: Optional[Callable[[str], None]] = None,
        *,
        model: Optional[str] = None,
        max_tokens: int = 512,
        temperature: float = 0.0,
        session_id: Optional[str] = None,
        use_cache: Optional[bool] = None,
        tag: str = "",
    ) -> LLMResponse:
        opts = _N.ChatRequestOptions()
        if model:
            opts.model = str(model)
        opts.max_tokens = int(max_tokens)
        opts.temperature = float(temperature)
        if session_id:
            opts.session_id = str(session_id)
        if use_cache is not None:
            opts.use_cache = bool(use_cache)
        opts.tag = str(tag)
        r = self._native.chat_stream(json.dumps(messages, ensure_ascii=False), on_delta, opts)
        return _from_native_resp(r)

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema_name: str,
        schema: dict,
        *,
        model: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        session_id: Optional[str] = None,
        use_cache: Optional[bool] = None,
        tag: str = "json_op",
    ) -> tuple[Optional[dict], LLMResponse]:
        opts = _N.ChatRequestOptions()
        if model:
            opts.model = str(model)
        opts.max_tokens = int(max_tokens)
        opts.temperature = float(temperature)
        if session_id:
            opts.session_id = str(session_id)
        if use_cache is not None:
            opts.use_cache = bool(use_cache)
        opts.tag = str(tag)
        obj_str, resp = self._native.chat_structured(
            json.dumps(messages, ensure_ascii=False),
            str(schema_name),
            json.dumps(schema, ensure_ascii=False),
            opts,
        )
        return (json.loads(obj_str) if obj_str is not None else None), _from_native_resp(resp)

    def stats(self) -> dict:
        return json.loads(self._native.stats_json())

    @property
    def n_live_calls(self) -> int:
        return int(self.stats()["n_live_calls"])

    @property
    def n_cache_hits(self) -> int:
        return int(self.stats()["n_cache_hits"])


class OpenCodeGoClient(OpenAICompatibleClient):
    """Convenience subclass enforcing OpenCode Go subscription endpoints and zero-balance billing."""

    def __init__(
        self,
        model: str = "deepseek-v4.1-flash",
        *,
        chat_url: str = f"{OPENCODE_GO_BASE}/openai/v1/chat/completions",
        usage_url: str = f"{OPENCODE_GO_BASE}/v1/usage",
        api_key: Optional[str] = None,
        reasoning_effort: Optional[str] = "none",
        **kwargs,
    ):
        super().__init__(
            base_url=chat_url,
            model=model,
            api_key=api_key,
            api_key_env="OPENCODE_API_KEY",
            reasoning_effort=reasoning_effort,
            usage_url=usage_url,
            enforce_go_billing=True,
            **kwargs,
        )


class MockLLMBackend:
    """Deterministic pure-CPU test double backed by native `_N.LLMClient` override callback."""

    def __init__(
        self,
        handler: Optional[Callable[[list[dict], dict], Any]] = None,
        responses: Optional[list[Any]] = None,
        model: str = "mock-llm",
    ):
        self.handler = handler
        self.queue = list(responses or [])
        self.model = model
        self.calls: list[dict] = []
        self.n_live_calls = 0
        self.n_cache_hits = 0

        nc = _N.LLMConfig()
        nc.provider = "mock"
        nc.base_url = "http://127.0.0.1:1/mock"
        nc.model = model
        nc.use_cache = False
        nc.audit_path = ""
        self._native = _N.LLMClient(nc, override_fn=self._native_override)

    def _native_override(self, payload_str: str, cache_key: str, tag: str) -> _N.LLMResponse:
        _ = cache_key
        p = json.loads(payload_str)
        msgs = p.get("messages") or []
        kw: dict[str, Any] = {
            "model": p.get("model") or self.model,
            "max_tokens": p.get("max_tokens", 512),
            "temperature": p.get("temperature", 0.0),
            "tag": tag,
        }
        rf = p.get("response_format")
        if isinstance(rf, dict) and isinstance(rf.get("json_schema"), dict):
            kw["schema_name"] = rf["json_schema"].get("name", "")
            kw["schema"] = rf["json_schema"].get("schema", {})
        if "tools" in p:
            kw["tools"] = p["tools"]
        if "tool_choice" in p:
            kw["tool_choice"] = p["tool_choice"]

        r = self.chat(msgs, **kw)
        nr = _N.LLMResponse()
        nr.content = r.content
        nr.model = r.model
        nr.finish_reason = r.finish_reason
        nr.prompt_tokens = r.prompt_tokens
        nr.completion_tokens = r.completion_tokens
        nr.reasoning_tokens = r.reasoning_tokens
        nr.cached_tokens = r.cached_tokens
        nr.billing_source = r.billing_source
        nr.cost = r.cost
        nr.allowance_usd = r.allowance_usd
        nr.latency_ms = r.latency_ms
        nr.from_cache = r.from_cache
        return nr

    def chat(self, messages: list[dict], **kwargs) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs})
        self.n_live_calls += 1
        if self.queue:
            out = self.queue.pop(0)
        elif self.handler is not None:
            out = self.handler(messages, kwargs)
        else:
            out = "ok"
        if isinstance(out, LLMResponse):
            return out
        txt = json.dumps(out, ensure_ascii=False) if isinstance(out, dict) else str(out)
        ptok = sum(len(str(m.get("content", ""))) for m in messages) // 3
        ctok = max(1, len(txt) // 3)
        return LLMResponse(
            content=txt,
            model=kwargs.get("model") or self.model,
            prompt_tokens=ptok,
            completion_tokens=ctok,
            reasoning_tokens=0,
            billing_source="mock",
            cost=0.0,
            latency_ms=1.0,
        )

    def chat_stream(self, messages: list[dict], on_delta: Optional[Callable[[str], None]] = None, **kwargs) -> LLMResponse:
        resp = self.chat(messages, **kwargs)
        if on_delta is not None and resp.content:
            on_delta(resp.content)
        return resp

    def chat_json(self, messages: list[dict], schema_name: str, schema: dict, **kwargs) -> tuple[Optional[dict], LLMResponse]:
        resp = self.chat(messages, schema_name=schema_name, schema=schema, **kwargs)
        return _extract_json_object(resp.content), resp

    def get_usage(self) -> dict:
        return {"usage": {"mode": "mock"}}

    def stats(self) -> dict:
        return {"model": self.model, "n_live_calls": self.n_live_calls, "n_cache_hits": 0, "total_cost_usd": 0.0}


def build_llm_client(cfg: LLMConfig, *, mock_handler: Optional[Callable] = None):
    """Instantiate an LLM backend from LLMConfig."""
    prov = (cfg.provider or "openai_compatible").lower()
    if prov == "mock":
        return MockLLMBackend(handler=mock_handler, model=cfg.model or "mock-llm")
    if prov == "opencode_go" or cfg.enforce_go_billing:
        return OpenCodeGoClient(
            model=cfg.model,
            chat_url=cfg.base_url if cfg.base_url.endswith("/chat/completions") else f"{cfg.base_url.rstrip('/')}/chat/completions",
            usage_url=cfg.usage_url or f"{OPENCODE_GO_BASE}/v1/usage",
            api_key=cfg.api_key,
            reasoning_effort=cfg.reasoning_effort,
            json_schema_mode=cfg.json_schema_mode,
            extra_headers=cfg.extra_headers,
            user_agent=cfg.user_agent,
            cache_dir=cfg.cache_dir,
            audit_path=cfg.audit_path,
            use_cache=cfg.use_cache,
            timeout_s=cfg.timeout_s,
            max_retries=cfg.max_retries,
            min_interval_s=cfg.min_interval_s,
            default_session_id=cfg.default_session_id,
        )
    return OpenAICompatibleClient(
        base_url=cfg.base_url,
        model=cfg.model,
        api_key=cfg.api_key,
        api_key_env=cfg.api_key_env,
        reasoning_effort=cfg.reasoning_effort,
        json_schema_mode=cfg.json_schema_mode,
        extra_headers=cfg.extra_headers,
        user_agent=cfg.user_agent,
        cache_dir=cfg.cache_dir,
        audit_path=cfg.audit_path,
        use_cache=cfg.use_cache,
        timeout_s=cfg.timeout_s,
        max_retries=cfg.max_retries,
        min_interval_s=cfg.min_interval_s,
        default_session_id=cfg.default_session_id,
        usage_url=cfg.usage_url,
        enforce_go_billing=False,
    )
