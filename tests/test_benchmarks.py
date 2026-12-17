"""Pure-CPU end-to-end smoke tests for LongMemEval, LoCoMo, and SWE-Bench-CL adapters."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.locomo import run_locomo
from benchmarks.longmemeval import run_longmemeval
from benchmarks.swebench_cl import WorkerOutcome, run_swebench_cl_stream
from memkernel.config import MemKernelConfig


def test_longmemeval_adapter_dry_run():
    items = [{
        "question_id": "q1",
        "question_type": "knowledge-update",
        "question": "Which port does svc-api use?",
        "question_date": "2026-03-10",
        "answer": "54321",
        "haystack_dates": ["2026-03-01", "2026-03-05"],
        "haystack_sessions": [
            [{"role": "user", "content": "svc-api uses port 8080."}, {"role": "assistant", "content": "Noted."}],
            [{"role": "user", "content": "Updated svc-api to port 54321."}, {"role": "assistant", "content": "Got it."}],
        ],
    }]
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    rep = run_longmemeval(items, cfg, arm="memkernel", judge_fn=lambda q, g, p: True, lazy_retrieval=True)
    assert rep["n_questions"] == 1 and rep["accuracy"] == 1.0


def test_locomo_adapter_dry_run():
    samples = [{
        "sample_id": "s1",
        "conversation": {
            "session_1_date_time": "1:00 pm on 5 May, 2026",
            "session_1": [
                {"speaker": "Alice", "text": "I adopted a cat named Mochi."},
                {"speaker": "Bob", "text": "That is awesome!"},
            ],
        },
        "qa": [{"question": "What is Alice's cat named?", "answer": "Mochi", "category": 1}],
    }]
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    rep = run_locomo(samples, cfg, arm="memkernel", judge_fn=lambda q, g, p: True, lazy_retrieval=True)
    assert rep["n_questions"] == 1 and rep["accuracy"] == 1.0


def test_swebench_cl_manager_worker_harness():
    issues = [
        {"instance_id": "repo__1", "repo": "demo/repo", "problem_statement": "Fix timeout in worker.py"},
        {"instance_id": "repo__2", "repo": "demo/repo", "problem_statement": "Follow-up timeout fix in worker.py"},
    ]
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    seen_briefs = []

    def fake_worker(issue, brief):
        seen_briefs.append(brief.as_prompt())
        return WorkerOutcome(resolved=True, summary=f"Fixed {issue['instance_id']} in worker.py:88", worker_prompt_tokens=200)

    for arm in ("memkernel", "lru_rag", "nomem"):
        seen_briefs.clear()
        rep = run_swebench_cl_stream(
            issues,
            cfg,
            arm=arm,
            worker_fn=fake_worker,
            repo_rules=["Always run pytest -q before merging."],
            sleep_every=2,
            lazy_retrieval=True,
        )
        assert rep["arm"] == arm and rep["n_issues"] == 2 and rep["resolved_rate"] == 1.0
        assert "pytest -q" in seen_briefs[0]
