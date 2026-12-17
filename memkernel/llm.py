"""Pluggable LLM backends for MemKernel.

Supports ANY OpenAI-compatible endpoint (OpenAI, DeepSeek, OpenRouter, Ollama, vLLM,
llama.cpp server, LM Studio, OpenCode Go) with zero third-party SDK dependencies,
optional disk caching, sanitized JSONL audit logging, and strict/fallback JSON parsing.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from . import common as C
from .config import LLMConfig

OPENCODE_GO_BASE = "https://opencode.ai/inference/go"
ALLOWED_GO_BILLING_SOURCES = ("go", "go-plus")


class BillingViolationError(RuntimeError):
    """Raised when OpenCode Go subscription circuit breaker detects non-subscription billing."""


class LLMRequestError(RuntimeError):
    """Unrecoverable LLM request error."""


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
    """Assert OpenCode Go subscription billing metadata; trip circuit breaker on violation."""
    oc = usage.get("opencode") if isinstance(usage, dict) else None
    if not isinstance(oc, dict):
        raise BillingViolationError(f"missing usage.opencode metadata: {usage}")
    src = str(oc.get("billing_source", ""))
    cost = float(oc.get("cost", usage.get("cost", -1.0)))
    allowance = float(oc.get("allowance", oc.get("allowance_usd", oc.get("usage_usd", 0.0))) or 0.0)
    if src not in ALLOWED_GO_BILLING_SOURCES or cost != 0.0:
        raise BillingViolationError(
            f"OpenCode Go circuit breaker tripped: billing_source={src!r}, cost={cost!r}"
        )
    return src, cost, allowance


class OpenAICompatibleClient:
    """Universal OpenAI-compatible Chat Completions client (cloud APIs & local servers)."""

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
    ):
        base = base_url.rstrip("/")
        self.base_url = base
        self.chat_url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
        self.usage_url = usage_url
        self.enforce_go_billing = bool(enforce_go_billing)
        if self.enforce_go_billing:
            if not self.chat_url.startswith(OPENCODE_GO_BASE + "/"):
                raise BillingViolationError(f"refusing non-Go chat endpoint: {self.chat_url}")
            if self.usage_url and not self.usage_url.startswith(OPENCODE_GO_BASE + "/"):
                raise BillingViolationError(f"refusing non-Go usage endpoint: {self.usage_url}")

        self.model = model
        self._explicit_key = api_key
        self.api_key_env = api_key_env
        self.reasoning_effort = reasoning_effort
        self.json_schema_mode = json_schema_mode
        self.extra_headers = dict(extra_headers or {})
        self.user_agent = user_agent
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.audit_path = Path(audit_path) if audit_path else None
        self.use_cache = bool(use_cache)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.min_interval_s = float(min_interval_s)
        self.default_session_id = default_session_id

        self._lock = threading.RLock()
        self._last_req_ts = 0.0
        self.n_live_calls = 0
        self.n_cache_hits = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_reasoning_tokens = 0
        self.total_cached_tokens = 0
        self.total_allowance_usd = 0.0
        self.total_cost_usd = 0.0
        self.live_latencies_ms: list[float] = []

    def _get_api_key(self) -> str:
        if self._explicit_key is not None:
            return self._explicit_key
        C.load_dotenv()
        return os.environ.get(self.api_key_env, "").strip()

    @staticmethod
    def _cache_key(payload: dict) -> str:
        blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_file(self, model: str, key: str) -> Optional[Path]:
        if self.cache_dir is None:
            return None
        safe_m = model.replace("/", "_").replace(":", "_")
        return self.cache_dir / safe_m / f"{key[:2]}" / f"{key}.json"

    def _headers(self, session_id: Optional[str] = None) -> dict[str, str]:
        h = {"Content-Type": "application/json", "User-Agent": self.user_agent}
        key = self._get_api_key()
        if key:
            h["Authorization"] = f"Bearer {key}"
        h.update(self.extra_headers)
        sid = session_id or self.default_session_id
        if sid and self.enforce_go_billing:
            h["x-opencode-session"] = sid
        return h

    def _http_json(self, url: str, payload: Optional[dict] = None, session_id: Optional[str] = None) -> dict:
        data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        method = "GET" if payload is None else "POST"
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            with self._lock:
                wait = self.min_interval_s - (time.monotonic() - self._last_req_ts)
                if wait > 0:
                    time.sleep(wait)
                self._last_req_ts = time.monotonic()

            req = urllib.request.Request(url, data=data, headers=self._headers(session_id), method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = resp.read().decode("utf-8")
                return json.loads(raw)
            except urllib.error.HTTPError as e:
                body = ""
                try:
                    body = e.read().decode("utf-8", errors="replace")[:500]
                except Exception:
                    pass
                code = e.code
                if code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                    retry_after = e.headers.get("Retry-After") if e.headers else None
                    sleep_s = (
                        float(retry_after)
                        if (retry_after and retry_after.isdigit())
                        else min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.5))
                    )
                    time.sleep(sleep_s)
                    last_err = e
                    continue
                raise LLMRequestError(f"HTTP {code} from {url}: {body}") from e
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
                if attempt < self.max_retries:
                    time.sleep(min(15.0, (1.5 ** attempt) + random.uniform(0.1, 0.4)))
                    last_err = e
                    continue
                raise LLMRequestError(f"request error for {url}: {e}") from e
        raise LLMRequestError(f"exhausted retries for {url}: {last_err}")

    def get_usage(self) -> dict:
        if not self.usage_url:
            return {"stats": self.stats()}
        return self._http_json(self.usage_url, payload=None, session_id=None)

    def _record_audit(self, resp: LLMResponse, session_id: str, tag: str) -> None:
        if self.audit_path is None:
            return
        row = {
            "ts": C.now(),
            "tag": tag,
            "model": resp.model,
            "session_id": session_id,
            "from_cache": resp.from_cache,
            "latency_ms": round(resp.latency_ms, 1),
            "finish_reason": resp.finish_reason,
            "prompt_tokens": resp.prompt_tokens,
            "completion_tokens": resp.completion_tokens,
            "reasoning_tokens": resp.reasoning_tokens,
            "cached_tokens": resp.cached_tokens,
            "billing_source": resp.billing_source,
            "cost": resp.cost,
            "allowance_usd": round(resp.allowance_usd, 6),
        }
        try:
            C.append_jsonl(self.audit_path, row)
        except Exception:
            pass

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
        m = model or self.model
        sid = session_id or self.default_session_id
        payload: dict[str, Any] = {
            "model": m,
            "messages": messages,
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
        }
        eff = self.reasoning_effort if reasoning_effort is None else reasoning_effort
        if eff is not None:
            payload["reasoning_effort"] = eff
        if response_format is not None:
            payload["response_format"] = response_format
        if tools is not None:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice

        cache_on = self.use_cache if use_cache is None else bool(use_cache)
        cfile = self._cache_file(m, self._cache_key(payload)) if cache_on else None
        if cfile is not None and cfile.exists():
            cached = json.loads(cfile.read_text(encoding="utf-8"))
            resp = LLMResponse.from_cache_dict(cached)
            with self._lock:
                self.n_cache_hits += 1
            self._record_audit(resp, sid, tag)
            return resp

        t0 = time.perf_counter()
        raw = self._http_json(self.chat_url, payload=payload, session_id=sid)
        lat_ms = (time.perf_counter() - t0) * 1000.0

        usage = raw.get("usage") or {}
        if self.enforce_go_billing:
            billing_src, cost, allowance = verify_go_billing(usage)
        else:
            billing_src = str((usage.get("opencode") or {}).get("billing_source", "standard"))
            cost = float(usage.get("cost", 0.0) or 0.0)
            allowance = 0.0

        choices = raw.get("choices") or []
        if not choices:
            raise LLMRequestError(f"empty choices in LLM response: {raw}")
        ch0 = choices[0]
        msg = ch0.get("message") or {}
        content = msg.get("content") or ""
        finish = str(ch0.get("finish_reason") or "stop")
        tool_calls = list(msg.get("tool_calls") or [])

        p_det = usage.get("prompt_tokens_details") or {}
        c_det = usage.get("completion_tokens_details") or {}
        resp = LLMResponse(
            content=content,
            model=str(raw.get("model") or m),
            finish_reason=finish,
            tool_calls=tool_calls,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(c_det.get("reasoning_tokens") or 0),
            cached_tokens=int(p_det.get("cached_tokens") or 0),
            billing_source=billing_src,
            cost=cost,
            allowance_usd=allowance,
            latency_ms=lat_ms,
            from_cache=False,
            raw_usage=usage,
        )

        with self._lock:
            self.n_live_calls += 1
            self.total_prompt_tokens += resp.prompt_tokens
            self.total_completion_tokens += resp.completion_tokens
            self.total_reasoning_tokens += resp.reasoning_tokens
            self.total_cached_tokens += resp.cached_tokens
            self.total_allowance_usd += resp.allowance_usd
            self.total_cost_usd += resp.cost
            self.live_latencies_ms.append(lat_ms)

        if cfile is not None and finish != "length":
            cfile.parent.mkdir(parents=True, exist_ok=True)
            tmp = cfile.with_suffix(".tmp")
            tmp.write_text(json.dumps(resp.to_cache_dict(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(cfile)

        self._record_audit(resp, sid, tag)
        return resp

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
        """Request structured JSON respecting json_schema_mode (strict | json_object | prompt)."""
        mode = (self.json_schema_mode or "strict").lower()
        rf: Optional[dict] = None
        req_msgs = list(messages)
        if mode == "strict":
            rf = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        elif mode == "json_object":
            rf = {"type": "json_object"}
        else:
            rf = None
            if req_msgs:
                req_msgs = list(req_msgs)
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
            use_cache=use_cache,
            tag=tag,
        )
        if resp.finish_reason == "length" or not resp.content.strip():
            return None, resp
        return _extract_json_object(resp.content), resp

    def stats(self) -> dict:
        return {
            "base_url": self.base_url,
            "model": self.model,
            "n_live_calls": self.n_live_calls,
            "n_cache_hits": self.n_cache_hits,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_cached_tokens": self.total_cached_tokens,
            "total_allowance_usd": round(self.total_allowance_usd, 6),
            "total_cost_usd": round(self.total_cost_usd, 6),
            "live_latency_ms": C.summarize(self.live_latencies_ms, nd=1),
        }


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
    """Deterministic pure-CPU test double for CI and offline development."""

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
