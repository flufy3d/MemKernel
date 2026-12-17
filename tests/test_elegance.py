"""Static AST elegance red-line verification for MemKernel."""
from __future__ import annotations

from memkernel.common import audit_elegance


def test_elegance_red_lines():
    rep = audit_elegance()
    assert rep["ok"], f"Elegance audit failed: {rep}"
    assert rep["total_re_calls"] <= 15
    assert rep["per_file"]["store.py"]["re_calls"] == 0
    assert rep["per_file"]["ops.py"]["re_calls"] == 0
    assert rep["per_file"]["session.py"]["re_calls"] == 0
    assert rep["core_3file_lines"] <= 2500
    for fname, info in rep["per_file"].items():
        assert info["exists"], f"missing {fname}"
        assert info["forbidden_symbols"] == [], f"{fname}: {info['forbidden_symbols']}"
