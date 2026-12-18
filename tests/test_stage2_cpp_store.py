"""Stage 2 parity & concurrency tests: C++ core store vs pure-Python reference (`tests/ref_py/store.py`) + C11 ABI."""
from __future__ import annotations

import subprocess
import threading
from pathlib import Path

import pytest

from memkernel.config import StoreConfig
from memkernel.embed import CharTokenizer, HashEmbedder, LexReranker
from memkernel.store import MemKernelStore as CppStore
from tests.ref_py.store import MemKernelStore as PyRefStore

ROOT = Path(__file__).resolve().parent.parent


def test_cpp_vs_python_ref_byte_for_byte_operations_and_npz(tmp_path: Path):
    cfg = StoreConfig(capacity_kb=64, use_reranker=True, low_water_archive=0.75)
    cpp = CppStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=cfg)
    ref = PyRefStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=cfg)

    ops = [
        ("advance", 1),
        ("write", "User lives in Kyoto and works on svc-auth port 54321.", "U", "user", "core", ["user", "Kyoto", "svc-auth"]),
        ("write", "Colleague Maya manages atlas-gw.", "U", "other", "durable", ["Maya", "atlas-gw"]),
        ("write", "Service atlas-gw forwards traffic to svc-auth.", "U", "user", "durable", ["atlas-gw", "svc-auth"]),
        ("write", "Assistant suggested testing curl on port 8080.", "A", "assistant", "event", ["assistant", "svc-auth"]),
        ("style", "Direct concise technical responses."),
        ("advance", 3),
        ("tool", "CI run #4021 failed with ERR_TIMEOUT in module auth/jwt.py", "ci_4021", ["svc-auth"]),
        ("advance", 5),
    ]

    for op in ops:
        if op[0] == "advance":
            cpp.advance_day(op[1]); ref.advance_day(op[1])
        elif op[0] == "write":
            _, txt, src, owner, tier, ents = op
            i1 = cpp.write_item(txt, src=src, owner=owner, tier=tier, entities=ents)
            i2 = ref.write_item(txt, src=src, owner=owner, tier=tier, entities=ents)
            assert i1 == i2
        elif op[0] == "style":
            assert cpp.write_style_focus(op[1]) == ref.write_style_focus(op[1])
        elif op[0] == "tool":
            assert cpp.write_tool_output(op[1], event_label=op[2], entities=op[3]) == ref.write_tool_output(op[1], event_label=op[2], entities=op[3])

    # Supersede with MVCC cold history archival
    assert cpp.supersede_items([0], "User moved to Osaka and svc-auth runs on port 54322.", src="U", owner="user", tier="core", entities=["user", "Osaka", "svc-auth"]) == \
           ref.supersede_items([0], "User moved to Osaka and svc-auth runs on port 54322.", src="U", owner="user", tier="core", entities=["user", "Osaka", "svc-auth"])

    # Exact byte-for-byte state hash equality!
    assert cpp.snapshot_hash() == ref.snapshot_hash()
    assert cpp.build_profile_sections() == ref.build_profile_sections()
    assert cpp.dirty_canonical_clusters() == ref.dirty_canonical_clusters()

    # Read coverage parity vs Stage-0 v0.4b reference (v0.5 uses submodular Facility Location ordering)
    for q in ["Where does user live?", "What port does Maya's atlas-gw connect to?", "ERR_TIMEOUT auth/jwt.py", "original port 54321"]:
        h_cpp, t_cpp = cpp.read(q, record_hits=False, return_trace=True)
        h_ref, t_ref = ref.read(q, record_hits=False, return_trace=True)
        assert {h.item_id for h in h_cpp} == {h.item_id for h in h_ref}
        assert {h.item_id: h.rerank_score for h in h_cpp} == {h.item_id: h.rerank_score for h in h_ref}
        assert t_cpp["used_tokens"] == t_ref["used_tokens"]

    # Bidirectional .npz round-trip
    cpp_npz = tmp_path / "from_cpp.npz"
    ref_npz = tmp_path / "from_ref.npz"
    cpp.save(cpp_npz)
    ref.save(ref_npz)

    ref_from_cpp = PyRefStore.from_file(cpp_npz, CharTokenizer(), HashEmbedder(), LexReranker())
    cpp_from_ref = CppStore.from_file(ref_npz, CharTokenizer(), HashEmbedder(), LexReranker())
    assert ref_from_cpp.snapshot_hash() == ref.snapshot_hash()
    assert cpp_from_ref.snapshot_hash() == cpp.snapshot_hash()


def test_cpp_store_multithreaded_concurrent_reads_and_writes():
    st = CppStore(CharTokenizer(), HashEmbedder(), LexReranker(), config=StoreConfig(capacity_kb=64))
    for i in range(10):
        st.write_item(f"Initial fact #{i} about svc-core port {50000 + i}.", src="U", owner="user", tier="durable", entities=["svc-core"])

    errors: list[Exception] = []

    def reader():
        try:
            for _ in range(40):
                hits = st.read("svc-core port 50003", record_hits=False)
                assert isinstance(hits, list)
        except Exception as e:
            errors.append(e)

    def writer():
        try:
            for i in range(25):
                st.write_item(f"Concurrent event #{i} for svc-core.", src="U", owner="user", tier="event", entities=["svc-core"])
        except Exception as e:
            errors.append(e)

    threads = [threading.Thread(target=reader) for _ in range(3)] + [threading.Thread(target=writer)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    st.verify_invariants()


def test_c11_abi_binary():
    bin_path = ROOT / "cpp" / "build" / "test_capi"
    if not bin_path.exists():
        pytest.skip("cpp/build/test_capi not built")
    res = subprocess.run([str(bin_path)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr
    assert "ALL C11 ABI & CONCURRENCY CHECKS PASSED" in res.stdout
