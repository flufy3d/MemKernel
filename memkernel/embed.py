"""Pluggable embedding, 0-decode reranker, and tokenizer backends for MemKernel.

Supported backends:
1. local_qwen: Qwen/Qwen3-Embedding-0.6B (128-dim Matryoshka int8) +
   Qwen/Qwen3-Reranker-0.6B (0-decode CUDA Graph recognition gate, <4 GB VRAM).
2. openai_api: Any OpenAI-compatible `/v1/embeddings` API (cloud or llama.cpp/vLLM, zero local GPU).
3. cpu_hash:   Deterministic pure-CPU CharTokenizer + HashEmbedder + LexReranker (CI / offline / tests).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.request
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from . import common as C
from .config import RetrievalConfig

RERANK_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
RERANK_PREFIX = f"<|im_start|>system\n{RERANK_SYSTEM}<|im_end|>\n<|im_start|>user\n"
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_YES_ID = 9693
RERANK_NO_ID = 2152


def rerank_body(instruction: str, query: str, doc: str) -> str:
    return f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {doc}"


# ---------------------------------------------------------------- int8 quantization helpers
def quantize_int8(v: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.asarray(v, dtype=np.float32)
    scale = float(np.max(np.abs(v))) or 1.0
    q = np.clip(np.rint(v / scale * 127.0), -127, 127).astype(np.int8)
    return q, float(np.float16(scale))


def quantize_rows_int8(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = np.atleast_2d(np.asarray(m, dtype=np.float32))
    qs, ss = zip(*(quantize_int8(r) for r in m)) if len(m) else ((), ())
    return (np.stack(qs) if qs else np.zeros((0, m.shape[1]), np.int8)), np.asarray(ss, dtype=np.float16)


def unit_rows_int8(q: np.ndarray) -> np.ndarray:
    x = np.atleast_2d(q).astype(np.float32)
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def trunc_renorm(x: np.ndarray, dim: int) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)[..., :dim]
    n = np.linalg.norm(y, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return (y / n).astype(np.float32)


# ---------------------------------------------------------------- Pure-CPU deterministic stack
class CharTokenizer:
    """Zero-dependency Unicode code-point tokenizer (for CPU tests & lightweight mode)."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) for c in (text or "")]

    def decode(self, ids: Sequence[int]) -> str:
        return "".join(chr(int(i)) for i in ids)

    def count_tokens(self, text: str) -> int:
        return len(text or "")


class HashEmbedder:
    """Deterministic character 3-gram random-projection embedder (pure CPU)."""

    def __init__(self, dim: int = C.EMBED_FULL_DIM, buckets: int = 4096, seed: int = 47):
        self.full_dim = int(dim)
        rng = np.random.default_rng(seed)
        self.proj = rng.standard_normal((buckets, self.full_dim)).astype(np.float32)
        self.buckets = buckets
        self.gpu_lock = threading.RLock()

    def _one(self, text: str) -> np.ndarray:
        s = "".join(C.norm_key(text).split())
        v = np.zeros(self.full_dim, dtype=np.float32)
        for i in range(max(1, len(s) - 2)):
            g = s[i:i + 3]
            h = int.from_bytes(hashlib.md5(g.encode("utf-8")).digest()[:4], "little") % self.buckets
            v += self.proj[h]
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.full_dim), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._one(text)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {"backend": "cpu_hash"}

    def close(self) -> None:
        pass


class LexReranker:
    """Pure-CPU lexical 2-gram overlap recognition gate (test double / no-GPU fallback)."""

    def __init__(self, sharpness: float = 8.0, center: float = 0.25):
        self.sharpness = float(sharpness)
        self.center = float(center)
        self.gpu_lock = threading.RLock()
        self.n_calls = 0
        self.n_pairs = 0

    @staticmethod
    def _grams(s: str) -> set[str]:
        k = "".join(C.norm_key(s).split())
        return {k[i:i + 2] for i in range(max(1, len(k) - 1))} if k else set()

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        self.n_calls += 1
        self.n_pairs += len(docs)
        gq = self._grams(query)
        out = []
        for d in docs:
            gd = self._grams(d)
            ov = len(gq & gd) / max(1, min(len(gq), len(gd)))
            out.append(float(1.0 / (1.0 + np.exp(-self.sharpness * (ov - self.center)))))
        return out

    def stats(self) -> dict:
        return {"backend": "cpu_lex", "n_calls": self.n_calls, "n_pairs": self.n_pairs}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- OpenAI-compatible Embeddings API
class OpenAIEmbeddingClient:
    """Zero-GPU OpenAI-compatible `/v1/embeddings` client (cloud API, llama.cpp, or vLLM)."""

    def __init__(
        self,
        base_url: str,
        model: str = "text-embedding-3-small",
        *,
        api_key: Optional[str] = None,
        api_key_env: str = "OPENAI_API_KEY",
        dim: int = C.EMBED_DIM,
        cache_dir: Optional[Path] = None,
        use_cache: bool = True,
        timeout_s: float = 45.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.url = self.base_url if self.base_url.endswith("/embeddings") else f"{self.base_url}/embeddings"
        self.model = model
        self._explicit_key = api_key
        self.api_key_env = api_key_env
        self.dim = int(dim)
        self.timeout_s = float(timeout_s)
        self.use_cache = bool(use_cache)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._cache: dict[str, np.ndarray] = {}
        self.n_requests = 0
        self.n_hit = 0
        self.gpu_lock = threading.RLock()

    def _get_key(self) -> str:
        if self._explicit_key:
            return self._explicit_key
        C.load_dotenv()
        return os.environ.get(self.api_key_env, "").strip()

    def _request(self, texts: list[str]) -> np.ndarray:
        headers = {"Content-Type": "application/json", "User-Agent": "memkernel/0.1"}
        key = self._get_key()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": self.model, "input": texts}
        req = urllib.request.Request(
            self.url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        self.n_requests += 1
        data = sorted(raw.get("data") or [], key=lambda d: int(d.get("index", 0)))
        mat = np.asarray([d["embedding"] for d in data], dtype=np.float32)
        return mat

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        keys = [hashlib.sha1(f"{self.model}\x00{kind}\x00{t}".encode("utf-8")).hexdigest() for t in texts]
        miss = [i for i, k in enumerate(keys) if (not self.use_cache) or (k not in self._cache)]
        if miss:
            uniq: dict[str, str] = {}
            for i in miss:
                uniq.setdefault(keys[i], texts[i])
            vecs = self._request(list(uniq.values()))
            for k, v in zip(uniq.keys(), vecs):
                if self.use_cache:
                    self._cache[k] = v
                else:
                    self._cache = {}
            if not self.use_cache:
                key_to_v = dict(zip(uniq.keys(), vecs))
                return np.stack([key_to_v[k] for k in keys]).astype(np.float32)
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._cache[k] for k in keys]).astype(np.float32)

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("d", list(texts))
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if len(mat) else np.zeros((0, dim), np.float32)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        mat = self._get("q", [text])
        return trunc_renorm(mat[0], min(dim, mat.shape[-1]))

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        mat = self._get("d", list(names))
        if not len(mat):
            return np.zeros((0, dim or self.dim), np.float32)
        return trunc_renorm(mat, min(dim, mat.shape[-1])) if dim else trunc_renorm(mat, mat.shape[-1])

    def stats(self) -> dict:
        return {"backend": "openai_api", "model": self.model, "n_requests": self.n_requests, "n_hit": self.n_hit}

    def close(self) -> None:
        pass


# ---------------------------------------------------------------- Local Qwen3-0.6B stack
class QwenTokenizer:
    """HF AutoTokenizer wrapper for 3-byte uint24 token page packing."""

    def __init__(self, model_name: str = C.DEFAULT_EMBED_MODEL):
        self.model_name = model_name
        self._tok = None

    def _load(self):
        if self._tok is None:
            from transformers import AutoTokenizer
            self._tok = AutoTokenizer.from_pretrained(self.model_name)
        return self._tok

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return list(self._load().encode(text, add_special_tokens=False))

    def decode(self, ids: Sequence[int]) -> str:
        if not ids:
            return ""
        return self._load().decode(list(ids), skip_special_tokens=True)

    def count_tokens(self, text: str) -> int:
        return len(self.encode(text))


class QwenEmbedder:
    """Local Qwen3-Embedding-0.6B with Matryoshka truncation, int8 quantization, and disk cache."""

    def __init__(
        self,
        model_name: str = C.DEFAULT_EMBED_MODEL,
        device: Optional[str] = None,
        cache_dir: Path | str = ".memkernel_cache/retrieval/emb",
        max_len: int = 512,
        batch_size: int = 16,
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
    ):
        self.model_name = model_name
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self._model = None
        self._tok = None
        self._keys: dict[str, int] = {}
        self._vecs: list[np.ndarray] = []
        self._dirty = 0
        self.n_forward = 0
        self.n_hit = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._load_cache()
        if not lazy:
            self.load()

    def _load_cache(self) -> None:
        kp, vp = self.cache_dir / "keys.json", self.cache_dir / "vecs.npy"
        if kp.exists() and vp.exists():
            keys = json.loads(kp.read_text(encoding="utf-8"))
            vecs = np.load(vp)
            if len(keys) == len(vecs):
                self._keys = {k: i for i, k in enumerate(keys)}
                self._vecs = [v for v in vecs]

    def flush(self) -> None:
        if not self._dirty or not self.use_cache:
            return
        keys = [None] * len(self._keys)
        for k, i in self._keys.items():
            keys[i] = k
        tmp_v = self.cache_dir / "vecs.tmp.npy"
        np.save(tmp_v, np.stack(self._vecs).astype(np.float16))
        tmp_v.replace(self.cache_dir / "vecs.npy")
        tmp_k = self.cache_dir / "keys.tmp.json"
        tmp_k.write_text(json.dumps(keys), encoding="utf-8")
        tmp_k.replace(self.cache_dir / "keys.json")
        self._dirty = 0

    @staticmethod
    def _key(kind: str, text: str) -> str:
        return hashlib.sha1((kind + "\x00" + text).encode("utf-8")).hexdigest()

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        import torch
        from transformers import AutoModel, AutoTokenizer

        t0 = time.perf_counter()
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        self._tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        with self.gpu_lock:
            self._model = AutoModel.from_pretrained(self.model_name, dtype=dtype).eval().to(dev)
            if dev.startswith("cuda"):
                torch.cuda.synchronize()
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return self.load_ms

    def _forward(self, texts: list[str]) -> np.ndarray:
        import torch

        self.load()
        outs = []
        t0 = time.perf_counter()
        with self.gpu_lock, torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i:i + self.batch_size]
                enc = self._tok(batch, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt").to(self.device)
                h = self._model(**enc).last_hidden_state[:, -1, :].float()
                outs.append(torch.nn.functional.normalize(h, dim=-1))
            res = torch.cat(outs, dim=0).cpu().numpy()
        self.forward_ms += (time.perf_counter() - t0) * 1000.0
        self.n_forward += len(texts)
        return res

    def _get(self, kind: str, texts: list[str]) -> np.ndarray:
        keys = [self._key(kind, t) for t in texts]
        miss = [i for i, k in enumerate(keys) if k not in self._keys]
        if miss:
            uniq: dict[str, str] = {}
            for i in miss:
                uniq.setdefault(keys[i], texts[i])
            raw = list(uniq.values())
            if kind == "q":
                raw = [f"Instruct: {C.EMBED_QUERY_TASK}\nQuery:{t}" for t in raw]
            vecs = self._forward(raw)
            for k, v in zip(uniq.keys(), vecs):
                self._keys[k] = len(self._vecs)
                self._vecs.append(v.astype(np.float16))
            self._dirty += len(uniq)
            if self._dirty >= 2000:
                self.flush()
        self.n_hit += len(texts) - len(miss)
        return np.stack([self._vecs[self._keys[k]] for k in keys]).astype(np.float32)

    def full_docs(self, texts: Sequence[str]) -> np.ndarray:
        texts = list(texts)
        return self._get("d", texts) if texts else np.zeros((0, C.EMBED_FULL_DIM), np.float32)

    def full_query(self, text: str) -> np.ndarray:
        return self._get("q", [text])[0]

    def embed_docs(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_docs(texts), dim)

    def embed_query(self, text: str, dim: int = C.EMBED_DIM) -> np.ndarray:
        return trunc_renorm(self.full_query(text), dim)

    def docs_int8(self, texts: Sequence[str], dim: int = C.EMBED_DIM) -> tuple[np.ndarray, np.ndarray]:
        return quantize_rows_int8(self.embed_docs(texts, dim))

    def embed_names(self, names: Sequence[str], dim: Optional[int] = None) -> np.ndarray:
        x = self.full_docs(list(names))
        return trunc_renorm(x, dim) if dim else x

    def stats(self) -> dict:
        return {
            "backend": "local_qwen",
            "model": self.model_name,
            "n_forward": self.n_forward,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
        }

    def close(self) -> None:
        self.flush()
        if self._model is not None:
            import torch
            self._model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------- CUDA-Graph-capturable Qwen3 Reranker
def _bucket(n: int, buckets: Sequence[int]) -> Optional[int]:
    for b in buckets:
        if n <= b:
            return b
    return None


class _LeanQwen3:
    """Static-shape Qwen3 forward pass with zero host sync (CUDA Graph capturable)."""

    def __init__(self, hf_base):
        import torch

        self.torch = torch
        cfg = hf_base.config
        self.nh = int(cfg.num_attention_heads)
        self.nkv = int(cfg.num_key_value_heads)
        self.hd = int(getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads)
        self.eps = float(cfg.rms_norm_eps)
        self.emb = hf_base.embed_tokens.weight
        self.norm_w = hf_base.norm.weight
        self.layers = []
        for layer in hf_base.layers:
            a, m = layer.self_attn, layer.mlp
            self.layers.append((
                layer.input_layernorm.weight, a.q_proj.weight, a.k_proj.weight, a.v_proj.weight,
                a.q_norm.weight, a.k_norm.weight, a.o_proj.weight,
                layer.post_attention_layernorm.weight, m.gate_proj.weight, m.up_proj.weight, m.down_proj.weight,
            ))
        self.inv_freq = hf_base.rotary_emb.inv_freq.float()
        self.rope_scale = float(getattr(hf_base.rotary_emb, "attention_scaling", 1.0) or 1.0)

    def _rms(self, x, w):
        xf = x.float()
        xf = xf * self.torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return w * xf.to(x.dtype)

    def _cos_sin(self, pos, dtype):
        fr = pos.float()[..., None] * self.inv_freq[None, None, :]
        e = self.torch.cat((fr, fr), dim=-1)
        return (e.cos() * self.rope_scale).to(dtype)[:, None], (e.sin() * self.rope_scale).to(dtype)[:, None]

    @staticmethod
    def _rope(x, cos, sin, torch):
        h = x.shape[-1] // 2
        return x * cos + torch.cat((-x[..., h:], x[..., :h]), dim=-1) * sin

    def forward(self, ids, pos, mask, pre_kv=None):
        torch, F = self.torch, self.torch.nn.functional
        B, T = ids.shape
        x = F.embedding(ids, self.emb)
        cos, sin = self._cos_sin(pos, x.dtype)
        kvs = []
        for li, (ln1, wq, wk, wv, qn, kn, wo, ln2, wg, wu, wd) in enumerate(self.layers):
            h = self._rms(x, ln1)
            q = self._rms(F.linear(h, wq).view(B, T, self.nh, self.hd), qn).transpose(1, 2)
            k = self._rms(F.linear(h, wk).view(B, T, self.nkv, self.hd), kn).transpose(1, 2)
            v = F.linear(h, wv).view(B, T, self.nkv, self.hd).transpose(1, 2)
            q = self._rope(q, cos, sin, torch)
            k = self._rope(k, cos, sin, torch)
            kvs.append((k, v))
            if pre_kv is not None:
                pk, pv = pre_kv[li]
                k = torch.cat((pk.expand(B, -1, -1, -1), k), dim=2)
                v = torch.cat((pv.expand(B, -1, -1, -1), v), dim=2)
            o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=self.hd ** -0.5, enable_gqa=True)
            x = x + F.linear(o.transpose(1, 2).reshape(B, T, self.nh * self.hd), wo)
            h = self._rms(x, ln2)
            x = x + F.linear(F.silu(F.linear(h, wg)) * F.linear(h, wu), wd)
        return x, kvs


class _RerankGraphs:
    """Two-stage shared-prefix CUDA Graphs for 0-decode P(yes) scoring."""

    P_BUCKETS = (64, 96, 128, 160, 192, 256, 320, 384, 512)
    L_BUCKETS = (16, 24, 32, 40, 48, 64, 80, 96, 128, 160, 192, 256, 384, 512)
    B_BUCKETS = (1, 2, 4, 8, 12, 16, 24)

    def __init__(self, lean: _LeanQwen3, w2, pad_id: int, device: str):
        import torch

        self.torch = torch
        self.lean, self.w2, self.pad_id, self.dev = lean, w2, int(pad_id), device
        self.pool = torch.cuda.graph_pool_handle()
        self.A: dict = {}
        self.Bg: dict = {}
        self.n_capture = 0

    def _capture(self, fn):
        torch = self.torch
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(2):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            out = fn()
        self.n_capture += 1
        return g, out

    def _get_A(self, Pb: int) -> dict:
        st = self.A.get(Pb)
        if st is not None:
            return st
        torch = self.torch
        ids = torch.full((1, Pb), self.pad_id, dtype=torch.long, device=self.dev)
        a = torch.zeros((1,), dtype=torch.long, device=self.dev)

        def fn():
            ar = torch.arange(Pb, device=self.dev)
            pos = (ar - a).clamp(min=0)[None, :]
            qi, kj = ar[:, None], ar[None, :]
            mask = (((kj <= qi) & (kj >= a)) | (kj == qi))[None, None]
            _, kvs = self.lean.forward(ids, pos, mask)
            return kvs

        st = {"ids": ids, "a": a}
        st["graph"], st["kv"] = self._capture(fn)
        self.A[Pb] = st
        return st

    def _get_B(self, Pb: int, Bb: int, Lb: int) -> dict:
        key = (Pb, Bb, Lb)
        st = self.Bg.get(key)
        if st is not None:
            return st
        torch = self.torch
        A = self._get_A(Pb)
        ids = torch.full((Bb, Lb), self.pad_id, dtype=torch.long, device=self.dev)
        s = torch.zeros((Bb,), dtype=torch.long, device=self.dev)
        a, pre = A["a"], A["kv"]

        def fn():
            ar = torch.arange(Lb, device=self.dev)
            p_real = Pb - a
            pos = p_real[:, None] + (ar[None, :] - s[:, None]).clamp(min=0)
            qi, kj = ar[None, :, None], ar[None, None, :]
            sv = s[:, None, None]
            doc_m = ((kj <= qi) & (kj >= sv)) | (kj == qi)
            pre_m = (torch.arange(Pb, device=self.dev)[None, None, :] >= a).expand(Bb, Lb, Pb)
            mask = torch.cat((pre_m, doc_m), dim=-1)[:, None]
            x, _ = self.lean.forward(ids, pos, mask, pre_kv=pre)
            h = self.lean._rms(x[:, -1, :], self.lean.norm_w)
            lg = torch.nn.functional.linear(h, self.w2).float()
            return torch.log_softmax(lg, dim=-1)[:, 1].exp()

        st = {"ids": ids, "s": s}
        st["graph"], st["out"] = self._capture(fn)
        self.Bg[key] = st
        return st

    def run(self, p_ids: list[int], tails: list[list[int]]) -> Optional[list[float]]:
        torch = self.torch
        Pb = _bucket(len(p_ids), self.P_BUCKETS)
        Lb = _bucket(max(len(t) for t in tails), self.L_BUCKETS)
        Bb = _bucket(len(tails), self.B_BUCKETS)
        if Pb is None or Lb is None or Bb is None:
            return None
        A = self._get_A(Pb)
        Bst = self._get_B(Pb, Bb, Lb)
        a_h = torch.full((1, Pb), self.pad_id, dtype=torch.long)
        a_h[0, Pb - len(p_ids):] = torch.tensor(p_ids, dtype=torch.long)
        b_h = torch.full((Bb, Lb), self.pad_id, dtype=torch.long)
        s_h = torch.full((Bb,), Lb - 1, dtype=torch.long)
        for r, t in enumerate(tails):
            b_h[r, Lb - len(t):] = torch.tensor(t, dtype=torch.long)
            s_h[r] = Lb - len(t)
        A["ids"].copy_(a_h)
        A["a"].fill_(Pb - len(p_ids))
        Bst["ids"].copy_(b_h)
        Bst["s"].copy_(s_h)
        A["graph"].replay()
        Bst["graph"].replay()
        return Bst["out"][:len(tails)].tolist()


class QwenReranker:
    """0-decode recognition gate: single batch prefill, 2-row yes/no softmax -> P(yes)."""

    def __init__(
        self,
        model_name: str = C.DEFAULT_RERANK_MODEL,
        device: Optional[str] = None,
        cache_dir: Path | str = ".memkernel_cache/retrieval/rerank",
        max_len: int = 1024,
        batch_size: int = 16,
        gpu_lock=None,
        lazy: bool = True,
        use_cache: bool = True,
        instruction: str = C.RERANK_DEFAULT_INSTRUCTION,
        mode: str = "graph",
    ):
        assert mode in ("graph", "shared", "full")
        self.model_name = model_name
        self.mode = mode
        self.device = device
        self.cache_dir = Path(cache_dir)
        self.max_len = int(max_len)
        self.batch_size = int(batch_size)
        self.gpu_lock = gpu_lock if gpu_lock is not None else threading.RLock()
        self.use_cache = bool(use_cache)
        self.instruction = instruction
        self._model = None
        self._tok = None
        self._w2 = None
        self._graphs = None
        self.prefix_ids: list[int] = []
        self.suffix_ids: list[int] = []
        self.pad_id = 0
        self.yes_id = RERANK_YES_ID
        self.no_id = RERANK_NO_ID
        self._cache: dict[str, float] = {}
        self._dirty = 0
        self.n_calls = 0
        self.n_pairs = 0
        self.n_hit = 0
        self.n_graph = 0
        self.n_shared = 0
        self.n_full = 0
        self.forward_ms = 0.0
        self.load_ms = 0.0
        self.last_ms = 0.0
        if self.use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            p = self.cache_dir / "scores.json"
            if p.exists():
                self._cache = json.loads(p.read_text(encoding="utf-8"))
        if not lazy:
            self.load()

    def load(self) -> float:
        if self._model is not None:
            return 0.0
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.perf_counter()
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = dev
        tok = AutoTokenizer.from_pretrained(self.model_name, padding_side="left")
        yes_ids = tok.encode("yes", add_special_tokens=False)
        no_ids = tok.encode("no", add_special_tokens=False)
        self.yes_id = int(yes_ids[0]) if len(yes_ids) == 1 else RERANK_YES_ID
        self.no_id = int(no_ids[0]) if len(no_ids) == 1 else RERANK_NO_ID
        self.prefix_ids = tok.encode(RERANK_PREFIX, add_special_tokens=False)
        self.suffix_ids = tok.encode(RERANK_SUFFIX, add_special_tokens=False)
        self.pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
        dtype = torch.bfloat16 if dev.startswith("cuda") else torch.float32
        with self.gpu_lock:
            model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype).eval().to(dev)
            w = model.get_output_embeddings().weight
            self._w2 = w[[self.no_id, self.yes_id]].detach().clone().contiguous()
            if dev.startswith("cuda"):
                self._graphs = _RerankGraphs(_LeanQwen3(model.model), self._w2, self.pad_id, dev)
                torch.cuda.synchronize()
            elif self.mode == "graph":
                self.mode = "shared"
        self._model = model
        self._tok = tok
        self.load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return self.load_ms

    @staticmethod
    def _ckey(instruction: str, query: str, doc: str) -> str:
        return hashlib.sha1(f"{instruction}\x00{query}\x00{doc}".encode("utf-8")).hexdigest()

    def flush(self) -> None:
        if not self._dirty or not self.use_cache:
            return
        tmp = self.cache_dir / "scores.tmp.json"
        tmp.write_text(json.dumps(self._cache), encoding="utf-8")
        tmp.replace(self.cache_dir / "scores.json")
        self._dirty = 0

    def _build_ids(self, query: str, docs: Sequence[str], instruction: str) -> list[list[int]]:
        self.load()
        cap = self.max_len - len(self.prefix_ids) - len(self.suffix_ids)
        bodies = self._tok(
            [rerank_body(instruction, query, d) for d in docs],
            padding=False,
            truncation="longest_first",
            return_attention_mask=False,
            max_length=cap,
        )["input_ids"]
        return [self.prefix_ids + b + self.suffix_ids for b in bodies]

    def _shared_tails(self, query: str, docs: Sequence[str], instruction: str):
        self.load()
        head = f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>:"
        head_ids = self._tok(head, add_special_tokens=False)["input_ids"]
        bodies = self._tok([rerank_body(instruction, query, d) for d in docs], add_special_tokens=False)["input_ids"]
        tails = []
        for b in bodies:
            if b[:len(head_ids)] != head_ids or len(b) <= len(head_ids):
                return None
            tails.append(b[len(head_ids):] + self.suffix_ids)
        if len(self.prefix_ids) + len(head_ids) + max(len(t) for t in tails) > self.max_len:
            return None
        return head_ids, tails

    def _forward_shared(self, head_ids: list[int], tails: list[list[int]]) -> list[float]:
        import torch

        t0 = time.perf_counter()
        p_ids = self.prefix_ids + head_ids
        P = len(p_ids)
        with self.gpu_lock, torch.inference_mode():
            res = []
            for i in range(0, len(tails), self.batch_size):
                chunk = tails[i:i + self.batch_size]
                B, L = len(chunk), max(len(t) for t in chunk)
                ids = torch.full((B, L), self.pad_id, dtype=torch.long)
                att = torch.zeros((B, P + L), dtype=torch.long)
                pos = torch.full((B, L), P, dtype=torch.long)
                att[:, :P] = 1
                for r, t in enumerate(chunk):
                    ids[r, L - len(t):] = torch.tensor(t, dtype=torch.long)
                    att[r, P + L - len(t):] = 1
                    pos[r, L - len(t):] = torch.arange(P, P + len(t), dtype=torch.long)
                head = torch.tensor([p_ids], dtype=torch.long).to(self.device)
                cache = self._model.model(input_ids=head, use_cache=True).past_key_values
                cache.batch_repeat_interleave(B)
                h = self._model.model(
                    input_ids=ids.to(self.device),
                    attention_mask=att.to(self.device),
                    position_ids=pos.to(self.device),
                    past_key_values=cache,
                    use_cache=True,
                ).last_hidden_state[:, -1, :]
                lg = torch.nn.functional.linear(h, self._w2).float()
                res.append(torch.log_softmax(lg, dim=-1)[:, 1].exp())
            out = torch.cat(res).tolist()
        ms = (time.perf_counter() - t0) * 1000.0
        self.forward_ms += ms
        self.last_ms = ms
        return out

    def _forward_graph(self, head_ids: list[int], tails: list[list[int]]) -> Optional[list[float]]:
        import torch

        t0 = time.perf_counter()
        p_ids = self.prefix_ids + head_ids
        out: list[float] = []
        with self.gpu_lock, torch.inference_mode():
            for i in range(0, len(tails), _RerankGraphs.B_BUCKETS[-1]):
                got = self._graphs.run(p_ids, tails[i:i + _RerankGraphs.B_BUCKETS[-1]])
                if got is None:
                    return None
                out += got
        ms = (time.perf_counter() - t0) * 1000.0
        self.forward_ms += ms
        self.last_ms = ms
        return out

    def _forward_ids(self, seqs: list[list[int]]) -> list[float]:
        import torch

        t0 = time.perf_counter()
        with self.gpu_lock, torch.inference_mode():
            res = []
            for i in range(0, len(seqs), self.batch_size):
                chunk = seqs[i:i + self.batch_size]
                T = max(len(s) for s in chunk)
                ids = torch.full((len(chunk), T), self.pad_id, dtype=torch.long)
                att = torch.zeros((len(chunk), T), dtype=torch.long)
                for r, s in enumerate(chunk):
                    ids[r, T - len(s):] = torch.tensor(s, dtype=torch.long)
                    att[r, T - len(s):] = 1
                h = self._model.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device)).last_hidden_state[:, -1, :]
                lg = torch.nn.functional.linear(h, self._w2).float()
                res.append(torch.log_softmax(lg, dim=-1)[:, 1].exp())
            out = torch.cat(res).tolist()
        ms = (time.perf_counter() - t0) * 1000.0
        self.forward_ms += ms
        self.last_ms = ms
        return out

    def score(
        self,
        query: str,
        docs: Sequence[str],
        instruction: Optional[str] = None,
        use_cache: Optional[bool] = None,
    ) -> list[float]:
        docs = list(docs)
        if not docs:
            return []
        ins = instruction or self.instruction
        cache_on = self.use_cache if use_cache is None else bool(use_cache)
        self.n_calls += 1
        self.n_pairs += len(docs)
        keys = [self._ckey(ins, query, d) for d in docs]
        scores: list[Optional[float]] = [self._cache.get(k) if cache_on else None for k in keys]
        miss = [i for i, s in enumerate(scores) if s is None]
        self.n_hit += len(docs) - len(miss)
        if miss:
            sub = [docs[i] for i in miss]
            got = None
            split = self._shared_tails(query, sub, ins) if self.mode in ("shared", "graph") else None
            if split is not None and self.mode == "graph" and self._graphs is not None:
                got = self._forward_graph(*split)
                if got is not None:
                    self.n_graph += 1
            if got is None and split is not None:
                self.n_shared += 1
                got = self._forward_shared(*split)
            if got is None:
                self.n_full += 1
                got = self._forward_ids(self._build_ids(query, sub, ins))
            for i, s in zip(miss, got):
                scores[i] = float(s)
                if cache_on:
                    self._cache[keys[i]] = float(s)
                    self._dirty += 1
            if cache_on and self._dirty >= 500:
                self.flush()
        else:
            self.last_ms = 0.0
        return [float(s) for s in scores]

    def stats(self) -> dict:
        return {
            "backend": "local_qwen",
            "model": self.model_name,
            "n_calls": self.n_calls,
            "n_pairs": self.n_pairs,
            "n_hit": self.n_hit,
            "forward_ms": round(self.forward_ms, 1),
            "load_ms": self.load_ms,
            "mode": self.mode,
            "n_graph_calls": self.n_graph,
            "n_graphs_captured": self._graphs.n_capture if self._graphs is not None else 0,
        }

    def close(self) -> None:
        self.flush()
        if self._model is not None:
            import torch
            self._model = None
            self._w2 = None
            self._graphs = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ---------------------------------------------------------------- Factory
def build_retrieval_stack(cfg: RetrievalConfig, *, gpu_lock=None, lazy: bool = True):
    """Build (tokenizer, embedder, reranker_or_None) from RetrievalConfig."""
    backend = (cfg.backend or "local_qwen").lower()
    lock = gpu_lock if gpu_lock is not None else threading.RLock()
    cache_root = Path(cfg.cache_dir)

    if backend == "cpu_hash":
        return CharTokenizer(), HashEmbedder(), (LexReranker() if cfg.rerank_enabled else None)

    if backend == "openai_api":
        if not cfg.embed_api_base_url:
            raise ValueError("retrieval.embed_api_base_url is required when backend='openai_api'")
        emb = OpenAIEmbeddingClient(
            base_url=cfg.embed_api_base_url,
            model=cfg.embed_api_model,
            api_key=cfg.embed_api_key,
            api_key_env=cfg.embed_api_key_env,
            dim=cfg.embed_dim,
            cache_dir=cache_root / "emb_api",
            use_cache=cfg.use_cache,
        )
        rr = LexReranker() if cfg.rerank_enabled else None
        return CharTokenizer(), emb, rr

    if backend == "local_qwen":
        tok = QwenTokenizer(cfg.embed_model)
        emb = QwenEmbedder(
            model_name=cfg.embed_model,
            device=cfg.device,
            cache_dir=cache_root / "emb",
            gpu_lock=lock,
            lazy=lazy,
            use_cache=cfg.use_cache,
        )
        rr = (
            QwenReranker(
                model_name=cfg.rerank_model,
                device=cfg.device,
                cache_dir=cache_root / "rerank",
                gpu_lock=lock,
                lazy=lazy,
                use_cache=cfg.use_cache,
                mode=cfg.rerank_mode,
            )
            if cfg.rerank_enabled
            else None
        )
        return tok, emb, rr

    raise ValueError(f"unknown retrieval backend {cfg.backend!r}")
