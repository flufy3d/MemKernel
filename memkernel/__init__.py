"""MemKernel: Configurable fixed-byte semantic paging memory kernel for frontier LLM agents."""
from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "1.0.0"

_DLL_DIR_HANDLES: list[object] = []


def _configure_windows_dll_dirs() -> None:
    """Register native runtime DLL search paths on Windows before importing `memkernel._native`."""
    if sys.platform != "win32" or not hasattr(os, "add_dll_directory"):
        return
    pkg_dir = Path(__file__).resolve().parent
    repo_dir = pkg_dir.parent
    candidates: list[Path] = []
    for env_var in ("MEMKERNEL_DLL_DIR", "LLAMA_CPP_BIN_DIR"):
        raw = os.environ.get(env_var, "").strip()
        if raw:
            for part in raw.split(os.pathsep):
                if part.strip():
                    candidates.append(Path(part.strip()))
    candidates.extend([
        pkg_dir,
        repo_dir / "build" / "win",
        repo_dir / "build" / "win" / "Release",
        repo_dir.parent / "llama.cpp" / "build-memkernel-win" / "bin",
        repo_dir.parent / "llama.cpp" / "build-memkernel-win" / "bin" / "Release",
    ])
    cuda_path = os.environ.get("CUDA_PATH", "").strip()
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
        candidates.append(Path(cuda_path) / "bin" / "x64")
    else:
        cuda_base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if cuda_base.is_dir():
            for ver_dir in sorted(cuda_base.iterdir(), reverse=True):
                candidates.append(ver_dir / "bin")
                candidates.append(ver_dir / "bin" / "x64")

    seen: set[str] = set()
    for d in candidates:
        try:
            if not d.is_dir():
                continue
            key = str(d.resolve()).lower()
            if key in seen:
                continue
            seen.add(key)
            _DLL_DIR_HANDLES.append(os.add_dll_directory(str(d.resolve())))
        except OSError:
            continue


_configure_windows_dll_dirs()

from .common import audit_elegance
from .config import (
    LLMConfig,
    MemKernelConfig,
    OpsConfig,
    RetrievalConfig,
    SessionConfig,
    StoreConfig,
)
from .embed import (
    CharTokenizer,
    HashEmbedder,
    LexReranker,
    LlamaCppEmbedder,
    LlamaCppReranker,
    LlamaCppTokenizer,
    OpenAIEmbeddingClient,
    build_retrieval_stack,
)
from .llm import (
    BillingViolationError,
    LLMRequestError,
    LLMResponse,
    MockLLMBackend,
    OpenAICompatibleClient,
    OpenCodeGoClient,
    build_llm_client,
)
from .ops import (
    MicroBatchUpdater,
    NightlyConsolidator,
    ToolChannelIngestor,
    Turn,
    check_hard_literal_provenance,
)
from .session import ChatTurnResult, LRURagStore, MemKernelSession, SubagentBrief
from .store import (
    InvariantError,
    ItemKind,
    ItemOwner,
    ItemSrc,
    ItemStatus,
    ItemTier,
    MemKernelStore,
    ReadHit,
    SourceLockError,
    StoreLayout,
    TxBudgetError,
    WriteRejectedError,
    compute_layout,
)

__all__ = [
    "__version__",
    "audit_elegance",
    "MemKernelConfig",
    "StoreConfig",
    "LLMConfig",
    "RetrievalConfig",
    "OpsConfig",
    "SessionConfig",
    "MemKernelStore",
    "StoreLayout",
    "ReadHit",
    "ItemKind",
    "ItemSrc",
    "ItemOwner",
    "ItemTier",
    "ItemStatus",
    "InvariantError",
    "SourceLockError",
    "WriteRejectedError",
    "TxBudgetError",
    "compute_layout",
    "LLMResponse",
    "LLMRequestError",
    "BillingViolationError",
    "OpenAICompatibleClient",
    "OpenCodeGoClient",
    "MockLLMBackend",
    "build_llm_client",
    "CharTokenizer",
    "HashEmbedder",
    "LexReranker",
    "LlamaCppTokenizer",
    "LlamaCppEmbedder",
    "LlamaCppReranker",
    "OpenAIEmbeddingClient",
    "build_retrieval_stack",
    "Turn",
    "MicroBatchUpdater",
    "ToolChannelIngestor",
    "NightlyConsolidator",
    "check_hard_literal_provenance",
    "MemKernelSession",
    "LRURagStore",
    "ChatTurnResult",
    "SubagentBrief",
]
