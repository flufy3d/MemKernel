"""Pure-CPU end-to-end tests for LongMemEval, LoCoMo, SWE-Bench-CL, judges, checkpointing, and QuotaGuard."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.common_eval import (
    CheckpointStore,
    QuotaExhaustedError,
    QuotaGuard,
    override_capacity_kb,
)
from benchmarks.judges import (
    LoCoMoJudge,
    LongMemEvalJudge,
    build_longmemeval_judge_prompt,
    locomo_bleu1,
    locomo_token_f1,
)
from benchmarks.locomo import run_locomo
from benchmarks.longmemeval import ability_bucket, run_longmemeval, select_stratified_longmemeval
from benchmarks.swebench_cl import WorkerOutcome, load_swebench_cl_curriculum, run_swebench_cl_stream
from benchmarks.swebench_worker import ControlledCodingWorker, build_test_command, swebench_image_name
from memkernel.config import MemKernelConfig
from memkernel.llm import LLMResponse, MockLLMBackend
from memkernel.session import SubagentBrief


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


def test_locomo_adapter_dry_run(tmp_path):
    samples = [{
        "sample_id": "s1",
        "conversation": {
            "session_1_date_time": "1:00 pm on 5 May, 2026",
            "session_1": [
                {"speaker": "Alice", "text": "I adopted a cat named Mochi.", "blip_caption": "a white cat"},
                {"speaker": "Bob", "text": "That is awesome!"},
            ],
        },
        "qa": [
            {"question": "What is Alice's cat named?", "answer": "Mochi", "category": 4},
            {"question": "What is Alice's dog named?", "adversarial_answer": "Rex", "category": 5},
        ],
    }]
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    ckpt = tmp_path / "locomo.jsonl"
    snap = tmp_path / "snaps"
    rep = run_locomo(
        samples,
        cfg,
        arm="memkernel",
        judge_fn=lambda q, g, p: True,
        lazy_retrieval=True,
        checkpoint_path=ckpt,
        snapshot_dir=snap,
    )
    assert rep["n_questions"] == 2 and rep["accuracy"] == 1.0
    assert rep["n_cat1_4"] == 1 and rep["n_cat5_adversarial"] == 1
    assert (snap / "s1.npz").exists()

    # Re-run with same checkpoint should skip completely and keep exact results
    rep2 = run_locomo(
        samples,
        cfg,
        arm="memkernel",
        judge_fn=lambda q, g, p: False,  # ignored because checkpointed
        lazy_retrieval=True,
        checkpoint_path=ckpt,
        snapshot_dir=snap,
    )
    assert rep2["accuracy"] == 1.0 and rep2["n_questions"] == 2


def test_swebench_cl_manager_worker_harness(tmp_path):
    issues = [
        {"instance_id": "repo__1", "repo": "demo/repo", "problem_statement": "Fix timeout in worker.py", "dependencies": []},
        {"instance_id": "repo__2", "repo": "demo/repo", "problem_statement": "Follow-up timeout fix in worker.py", "dependencies": ["repo__1"]},
    ]
    cfg = MemKernelConfig.from_preset(128, provider="mock")
    seen_briefs = []

    def fake_worker(issue, brief):
        seen_briefs.append(brief.as_prompt())
        return WorkerOutcome(resolved=True, summary=f"Fixed {issue['instance_id']} in worker.py:88", worker_prompt_tokens=200, n_steps=4)

    for arm in ("memkernel", "lru_rag", "nomem"):
        seen_briefs.clear()
        ckpt = tmp_path / f"{arm}.jsonl"
        rep = run_swebench_cl_stream(
            issues,
            cfg,
            arm=arm,
            worker_fn=fake_worker,
            repo_rules=["Always run pytest -q before merging."],
            sleep_every=2,
            lazy_retrieval=True,
            checkpoint_path=ckpt,
            snapshot_path=tmp_path / f"{arm}.npz" if arm == "memkernel" else None,
        )
        assert rep["arm"] == arm and rep["n_issues"] == 2 and rep["resolved_rate"] == 1.0
        assert rep["dep_tasks_count"] == 1 and rep["dep_tasks_resolved_rate"] == 1.0
        assert "pytest -q" in seen_briefs[0]


def test_override_capacity_preserves_other_store_fields():
    cfg = MemKernelConfig.from_file("configs/benchmark_opencode_go.json")
    cfg.store.tau_rel = 0.12
    override_capacity_kb(cfg, None)
    assert cfg.store.capacity_kb == 128 and cfg.store.tau_rel == pytest.approx(0.12)
    override_capacity_kb(cfg, 64)
    assert cfg.store.capacity_kb == 64 and cfg.store.capacity_bytes == 65536
    assert cfg.store.tau_rel == pytest.approx(0.12)


def test_official_longmemeval_judge_prompts_and_verdicts():
    for qt in ("single-session-user", "single-session-assistant", "multi-session", "temporal-reasoning", "knowledge-update", "single-session-preference"):
        p = build_longmemeval_judge_prompt(qt, "Q?", "Ans", "Pred", abstention=False)
        assert "Q?" in p and "Pred" in p
    p_abs = build_longmemeval_judge_prompt("single-session-user", "Q?", "Exp", "I do not know", abstention=True)
    assert "unanswerable" in p_abs.lower()

    mock = MockLLMBackend(responses=["yes", "no", "Yes."])
    judge = LongMemEvalJudge(mock)
    assert judge.grade(question_id="q1", question_type="temporal-reasoning", question="q", gold="18 days", prediction="19 days").correct is True
    assert judge.grade(question_id="q2", question_type="knowledge-update", question="q", gold="new", prediction="old").correct is False
    assert judge.grade(question_id="q3_abs", question_type="multi-session", question="q", gold="not stated", prediction="Not mentioned").correct is True


def test_locomo_judge_and_lexical_metrics():
    mock = MockLLMBackend(responses=[
        {"correct": True, "reason": "Matches exact date."},
        {"correct": True, "reason": "Properly abstains without repeating trap."},
        {"correct": False, "reason": "Fabricated answer."},
    ])
    judge = LoCoMoJudge(mock)
    assert judge.grade(category=2, question="When?", gold="7 May 2023", prediction="May 7, 2023").correct is True
    assert judge.grade(category=5, question="Trap?", gold="", adversarial_answer="Paris", prediction="Not mentioned.").correct is True
    assert judge.grade(category=5, question="Trap?", gold="", adversarial_answer="Paris", prediction="She went to Paris.").correct is False

    assert locomo_token_f1("May 7 2023", "May 7, 2023", 2) == pytest.approx(1.0)
    assert locomo_token_f1("cats, dogs", "cats, dogs", 1) == pytest.approx(1.0)
    assert locomo_token_f1("Not mentioned in the dialogue.", "", 5) == pytest.approx(1.0)
    assert locomo_bleu1("Mochi", "Mochi", 4) == pytest.approx(1.0)


def test_stratified_longmemeval_5x20_balance():
    items = []
    specs = [
        ("single-session-user", 64, False),
        ("single-session-assistant", 56, False),
        ("single-session-preference", 30, False),
        ("multi-session", 121, False),
        ("temporal-reasoning", 127, False),
        ("knowledge-update", 72, False),
        ("single-session-user", 6, True),
        ("multi-session", 12, True),
        ("temporal-reasoning", 6, True),
        ("knowledge-update", 6, True),
    ]
    idx = 0
    for qt, cnt, is_abs in specs:
        for _ in range(cnt):
            idx += 1
            items.append({"question_id": f"q{idx:04d}{'_abs' if is_abs else ''}", "question_type": qt})
    picked = select_stratified_longmemeval(items, n=100, seed=42)
    assert len(picked) == 100
    assert len({x["question_id"] for x in picked}) == 100
    buckets: dict[str, int] = {}
    for x in picked:
        b = ability_bucket(x)
        buckets[b] = buckets.get(b, 0) + 1
    assert buckets == {
        "single-session": 20,
        "multi-session": 20,
        "temporal-reasoning": 20,
        "knowledge-update": 20,
        "abstention": 20,
    }
    # Reproducibility check
    assert [x["question_id"] for x in picked] == [x["question_id"] for x in select_stratified_longmemeval(items, n=100, seed=42)]


def test_quota_guard_and_checkpoint_store(tmp_path):
    class FakeUsageLLM:
        def __init__(self, seq):
            self.seq = list(seq)
        def get_usage(self):
            return self.seq.pop(0) if len(self.seq) > 1 else self.seq[0]

    ok_llm = FakeUsageLLM([{"usage": {"rolling": {"percent": 15}, "weekly": {"percent": 10}, "monthly": {"percent": 40}}}])
    qg = QuotaGuard(ok_llm, rolling_pause_pct=80.0, weekly_stop_pct=92.0)
    snap = qg.check_and_wait("test")
    assert snap["rolling_pct"] == 15.0

    high_w = FakeUsageLLM([{"usage": {"rolling": {"percent": 10}, "weekly": {"percent": 95}, "monthly": {"percent": 40}}}])
    with pytest.raises(QuotaExhaustedError):
        QuotaGuard(high_w, weekly_stop_pct=92.0).check_and_wait("boom")

    ckpt = CheckpointStore(tmp_path / "c.jsonl", lambda r: r["id"])
    ckpt.append({"id": "a", "val": 1})
    ckpt.append({"id": "b", "val": 2})
    ckpt2 = CheckpointStore(tmp_path / "c.jsonl", lambda r: r["id"])
    assert ckpt2.has("a") and ckpt2.has("b") and len(ckpt2.all_rows()) == 2


def test_controlled_coding_worker_tool_loop_and_curriculum_loader(tmp_path):
    assert swebench_image_name("django__django-9296") == "swebench/sweb.eval.x86_64.django_1776_django-9296:latest"
    assert "./tests/runtests.py" in build_test_command("django/django", ["test_foo (pkg.Tests)"])
    assert "pytest -rA" in build_test_command("pytest-dev/pytest", ["testing/test_x.py::test_a"])

    class FakeSession:
        def __init__(self):
            self.cmds = []
        def exec_bash(self, cmd, timeout_s=60):
            self.cmds.append(cmd)
            return 0, "1 passed"
        def git_diff(self):
            return "diff --git a/x.py b/x.py\n+fixed\n"
        def close(self):
            pass

    class FakeExec:
        def start_issue_container(self, issue):
            return FakeSession()
        def evaluate_patch(self, issue, patch):
            return {
                "resolved": "+fixed" in patch,
                "patch_applied": True,
                "f2p_passed": 1, "f2p_total": 1,
                "p2p_passed": 3, "p2p_total": 3,
                "eval_log": "all passed",
            }

    mock = MockLLMBackend(responses=[
        LLMResponse(
            content="",
            model="mock",
            tool_calls=[{"id": "c1", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": "pytest"})}}],
            prompt_tokens=100,
            completion_tokens=20,
        ),
        LLMResponse(
            content="",
            model="mock",
            tool_calls=[{"id": "c2", "type": "function", "function": {"name": "submit_patch", "arguments": json.dumps({"summary": "Fixed x.py; pytest passed."})}}],
            prompt_tokens=150,
            completion_tokens=25,
        ),
    ])
    worker = ControlledCodingWorker(mock, FakeExec(), model="mock", max_steps=5)
    brief = SubagentBrief(task="Fix bug in x.py", system_constraints="", recalled_context="", recalled_items=[], trace={})
    out = worker({"instance_id": "demo__1", "repo": "demo/repo"}, brief)
    assert out.resolved is True and out.n_steps == 2 and out.tool_calls_count == 2
    assert out.worker_prompt_tokens == 250 and "x.py" in out.summary

    cur_p = tmp_path / "cur.json"
    cur_p.write_text(json.dumps({
        "sequences": [{
            "repo": "pytest-dev/pytest",
            "tasks": [{
                "metadata": {"instance_id": "pytest-dev__pytest-1", "repo": "pytest-dev/pytest", "base_commit": "abc", "created_at": "2020-01-01", "difficulty": "easy"},
                "task": {"problem_statement": "Bug", "hints_text": "SECRET_HINT"},
                "evaluation": {"patch": "p", "test_patch": "tp", "FAIL_TO_PASS": ["t1"], "PASS_TO_PASS": ["t2"]},
                "continual_learning": {"sequence_position": 1, "dependencies": ["pytest-dev__pytest-0"], "modified_files": ["a.py"]},
            }],
        }]
    }), encoding="utf-8")
    loaded = load_swebench_cl_curriculum(cur_p, repos=["pytest-dev/pytest"])
    assert len(loaded) == 1 and "hints_text" not in loaded[0] and loaded[0]["FAIL_TO_PASS"] == ["t1"]
