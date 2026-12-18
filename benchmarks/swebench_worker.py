"""Controlled-variable ephemeral Coding Worker and Docker test grader for SWE-Bench-CL.

Fairness invariant:
- Every arm (`nomem`, `lru_rag`, `memkernel`) executes the EXACT SAME `ControlledCodingWorker`
  (identical model, tools, `max_steps`, output truncation ceiling, context window ceiling,
  temperature, and Docker test container at pristine `base_commit`).
- The ONLY variable across arms is the read-only `SubagentBrief` provided by the memory kernel.
"""
from __future__ import annotations

import json
import shlex
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol

from memkernel.session import SubagentBrief


WORKER_SYSTEM_PROMPT = """You are an autonomous software engineering worker operating inside a repository container at `/testbed`.
Your goal is to diagnose and fix the given GitHub issue cleanly with minimal, well-targeted edits, then verify your fix with tests and call `submit_patch`.

Rules:
1. Follow any repository constraints or recalled prior-issue lessons provided in `<profile>` / `<recalled_memory>` when relevant, while always verifying against the actual code in `/testbed`.
2. Use `search_repo`, `read_file`, `bash`, and `edit_file` systematically. Avoid dumping huge files—read targeted line ranges.
3. Run focused unit tests via `bash` to confirm your fix before calling `submit_patch`.
4. When done, call `submit_patch` with a concise technical summary covering: root cause, modified file paths and symbols, exact test command used, and any repo-specific pitfalls discovered."""

WORKER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command inside `/testbed` (conda `testbed` env active).",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run inside /testbed."}
                },
                "required": ["command"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a line range from a repository file relative to `/testbed`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer", "default": 1},
                    "end_line": {"type": "integer", "default": 120},
                },
                "required": ["path"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_repo",
            "description": "Search for a pattern across files under `/testbed` using git grep.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string", "default": "."},
                },
                "required": ["pattern"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique string in a repository file relative to `/testbed`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_str": {"type": "string"},
                    "new_str": {"type": "string"},
                },
                "required": ["path", "old_str", "new_str"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_patch",
            "description": "Finish the issue, submit the current git diff, and return a concise technical summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {
                        "type": "string",
                        "description": "Concise root cause, modified files, test command, and reusable repo pitfalls.",
                    }
                },
                "required": ["summary"],
                "additionalProperties": False,
            },
        },
    },
]


@dataclass
class WorkerOutcome:
    resolved: bool
    summary: str
    worker_prompt_tokens: int = 0
    worker_completion_tokens: int = 0
    patch: str = ""
    n_steps: int = 0
    tool_calls_count: int = 0
    wall_time_s: float = 0.0
    patch_applied: bool = False
    f2p_passed: int = 0
    f2p_total: int = 0
    p2p_passed: int = 0
    p2p_total: int = 0
    eval_log: str = ""


class ContainerSession(Protocol):
    def exec_bash(self, command: str, timeout_s: int = 60) -> tuple[int, str]: ...
    def git_diff(self) -> str: ...
    def close(self) -> None: ...


class ContainerExecutor(Protocol):
    def start_issue_container(self, issue: dict[str, Any]) -> ContainerSession: ...
    def evaluate_patch(self, issue: dict[str, Any], patch: str) -> dict[str, Any]: ...


def swebench_image_name(instance_id: str, prefix: str = "swebench/sweb.eval.x86_64") -> str:
    """Official SWE-bench prebuilt evaluation image name (`__` -> `_1776_`, lowercased)."""
    slug = str(instance_id).replace("__", "_1776_").lower()
    return f"{prefix}.{slug}:latest"


def _conda_wrap(cmd: str) -> str:
    return (
        "set -o pipefail; "
        "if [ -f /opt/miniconda3/etc/profile.d/conda.sh ]; then "
        "source /opt/miniconda3/etc/profile.d/conda.sh && conda activate testbed; "
        "fi; "
        "cd /testbed && " + cmd
    )


def _format_django_test_target(test_name: str) -> str:
    """Convert SWE-bench Django test spec (`method (module.Class)` -> `module.Class.method`)."""
    s = test_name.strip()
    if " (" in s and s.endswith(")"):
        meth, rest = s.split(" (", 1)
        cls_path = rest[:-1].strip()
        return f"{cls_path}.{meth.strip()}"
    return s


def build_test_command(repo: str, test_targets: list[str]) -> str:
    """Build the repository's native unit test command for FAIL_TO_PASS / PASS_TO_PASS targets."""
    repo_l = repo.lower()
    if "django/django" in repo_l:
        labels = [_format_django_test_target(t) for t in test_targets]
        quoted = " ".join(shlex.quote(x) for x in labels)
        return f"./tests/runtests.py --verbosity 1 --parallel 1 {quoted}"
    if "sympy/sympy" in repo_l:
        quoted = " ".join(shlex.quote(x) for x in test_targets)
        return f"PYTHONWARNINGS='ignore::UserWarning,ignore::SyntaxWarning' bin/test -C --verbose {quoted}"
    quoted = " ".join(shlex.quote(x) for x in test_targets)
    return f"pytest -rA --tb=short {quoted}"


class _DockerSession:
    def __init__(self, container_id: str, docker_bin: str = "docker"):
        self.container_id = container_id
        self.docker_bin = docker_bin

    def exec_bash(self, command: str, timeout_s: int = 60) -> tuple[int, str]:
        try:
            proc = subprocess.run(
                [self.docker_bin, "exec", self.container_id, "bash", "-lc", _conda_wrap(command)],
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
            out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            return int(proc.returncode), out.strip()
        except subprocess.TimeoutExpired as e:
            return 124, f"[TIMEOUT after {timeout_s}s] {(e.stdout or '')[:1000]}"

    def git_diff(self) -> str:
        _, out = self.exec_bash("git diff", timeout_s=30)
        return out

    def close(self) -> None:
        subprocess.run(
            [self.docker_bin, "rm", "-f", self.container_id],
            capture_output=True,
            text=True,
            timeout=30,
        )


class DockerContainerExecutor:
    """Real Docker execution & SWE-bench unit-test evaluator (clean base_commit per issue)."""

    def __init__(
        self,
        *,
        docker_bin: str = "docker",
        image_prefix: str = "swebench/sweb.eval.x86_64",
        eval_timeout_s: int = 240,
        auto_pull: bool = True,
    ):
        self.docker_bin = docker_bin
        self.image_prefix = image_prefix
        self.eval_timeout_s = int(eval_timeout_s)
        self.auto_pull = bool(auto_pull)

    def _ensure_image(self, image: str) -> None:
        chk = subprocess.run([self.docker_bin, "image", "inspect", image], capture_output=True, text=True)
        if chk.returncode == 0:
            return
        if not self.auto_pull:
            raise RuntimeError(f"Docker image missing locally: {image}")
        pull = subprocess.run([self.docker_bin, "pull", image], capture_output=True, text=True, timeout=600)
        if pull.returncode != 0:
            raise RuntimeError(f"Failed to pull {image}: {pull.stderr[:400]}")

    def _spawn(self, image: str, base_commit: str = "") -> _DockerSession:
        self._ensure_image(image)
        proc = subprocess.run(
            [self.docker_bin, "run", "-d", "--rm", image, "sleep", "7200"],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to start container {image}: {proc.stderr[:400]}")
        sess = _DockerSession(proc.stdout.strip(), docker_bin=self.docker_bin)
        if base_commit:
            sess.exec_bash(f"git reset --hard {shlex.quote(base_commit)} && git clean -fd", timeout_s=60)
        return sess

    def start_issue_container(self, issue: dict[str, Any]) -> ContainerSession:
        image = issue.get("docker_image") or swebench_image_name(issue["instance_id"], self.image_prefix)
        return self._spawn(image, base_commit=str(issue.get("base_commit") or ""))

    def _copy_and_apply(self, sess: _DockerSession, patch_text: str, remote_path: str) -> tuple[bool, str]:
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8") as f:
            f.write(patch_text)
            local_p = Path(f.name)
        try:
            cp = subprocess.run(
                [self.docker_bin, "cp", str(local_p), f"{sess.container_id}:{remote_path}"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if cp.returncode != 0:
                return False, f"docker cp failed: {cp.stderr}"
            rc, out = sess.exec_bash(f"git apply -v {shlex.quote(remote_path)}", timeout_s=60)
            if rc != 0:
                rc, out = sess.exec_bash(f"git apply --reject --whitespace=fix {shlex.quote(remote_path)}", timeout_s=60)
            return rc == 0, out
        finally:
            local_p.unlink(missing_ok=True)

    def evaluate_patch(self, issue: dict[str, Any], patch: str) -> dict[str, Any]:
        f2p = list(issue.get("FAIL_TO_PASS") or [])
        p2p = list(issue.get("PASS_TO_PASS") or [])
        if not (patch or "").strip():
            return {
                "resolved": False, "patch_applied": False,
                "f2p_passed": 0, "f2p_total": len(f2p),
                "p2p_passed": 0, "p2p_total": len(p2p),
                "eval_log": "empty patch",
            }
        image = issue.get("docker_image") or swebench_image_name(issue["instance_id"], self.image_prefix)
        sess = self._spawn(image, base_commit=str(issue.get("base_commit") or ""))
        try:
            ok_p, out_p = self._copy_and_apply(sess, patch, "/tmp/worker.patch")
            if not ok_p:
                return {
                    "resolved": False, "patch_applied": False,
                    "f2p_passed": 0, "f2p_total": len(f2p),
                    "p2p_passed": 0, "p2p_total": len(p2p),
                    "eval_log": f"patch apply failed: {out_p[:800]}",
                }
            test_patch = str(issue.get("test_patch") or "")
            if test_patch.strip():
                ok_t, out_t = self._copy_and_apply(sess, test_patch, "/tmp/test.patch")
                if not ok_t:
                    return {
                        "resolved": False, "patch_applied": True,
                        "f2p_passed": 0, "f2p_total": len(f2p),
                        "p2p_passed": 0, "p2p_total": len(p2p),
                        "eval_log": f"test_patch apply failed: {out_t[:800]}",
                    }
            repo = str(issue.get("repo") or "")
            f2p_ok = True
            f2p_log = ""
            if f2p:
                rc1, f2p_log = sess.exec_bash(build_test_command(repo, f2p), timeout_s=self.eval_timeout_s)
                f2p_ok = (rc1 == 0)
            p2p_ok = True
            p2p_log = ""
            if f2p_ok and p2p:
                # Batch PASS_TO_PASS in chunks of 40 to stay under shell ARG_MAX
                for i in range(0, len(p2p), 40):
                    rc2, out2 = sess.exec_bash(build_test_command(repo, p2p[i:i + 40]), timeout_s=self.eval_timeout_s)
                    p2p_log += out2[-800:] + "\n"
                    if rc2 != 0:
                        p2p_ok = False
                        break
            resolved = bool(f2p_ok and p2p_ok)
            return {
                "resolved": resolved,
                "patch_applied": True,
                "f2p_passed": len(f2p) if f2p_ok else 0,
                "f2p_total": len(f2p),
                "p2p_passed": len(p2p) if (f2p_ok and p2p_ok) else 0,
                "p2p_total": len(p2p),
                "eval_log": (f"F2P_OK={f2p_ok}\n{f2p_log[-1000:]}\nP2P_OK={p2p_ok}\n{p2p_log[-600:]}").strip(),
            }
        finally:
            sess.close()


class ControlledCodingWorker:
    """Identical multi-step tool-calling Coding Worker shared verbatim across all SWE-Bench-CL arms."""

    def __init__(
        self,
        llm: Any,
        executor: ContainerExecutor,
        *,
        model: Optional[str] = None,
        max_steps: int = 20,
        tool_timeout_s: int = 60,
        max_tool_chars: int = 4000,
        max_history_msgs: int = 26,
        max_tokens_per_step: int = 1024,
    ):
        self.llm = llm
        self.executor = executor
        self.model = model
        self.max_steps = int(max_steps)
        self.tool_timeout_s = int(tool_timeout_s)
        self.max_tool_chars = int(max_tool_chars)
        self.max_history_msgs = int(max_history_msgs)
        self.max_tokens_per_step = int(max_tokens_per_step)

    def _clip(self, text: str) -> str:
        s = text or ""
        if len(s) <= self.max_tool_chars:
            return s
        half = self.max_tool_chars // 2
        return s[:half] + f"\n... [truncated {len(s) - self.max_tool_chars} chars] ...\n" + s[-half:]

    def _dispatch_tool(self, sess: ContainerSession, name: str, args: dict[str, Any]) -> tuple[str, Optional[str]]:
        if name == "submit_patch":
            return "Patch submitted.", str(args.get("summary") or "")
        if name == "bash":
            cmd = str(args.get("command") or "")
            rc, out = sess.exec_bash(cmd, timeout_s=self.tool_timeout_s)
            return self._clip(f"[exit_code={rc}]\n{out}"), None
        if name == "read_file":
            path = str(args.get("path") or "")
            s_ln = max(1, int(args.get("start_line") or 1))
            e_ln = max(s_ln, min(s_ln + 200, int(args.get("end_line") or (s_ln + 119))))
            cmd = f"nl -ba {shlex.quote(path)} | sed -n '{s_ln},{e_ln}p'"
            rc, out = sess.exec_bash(cmd, timeout_s=30)
            return self._clip(f"[exit_code={rc}]\n{out}"), None
        if name == "search_repo":
            pat = str(args.get("pattern") or "")
            sub = str(args.get("path") or ".")
            cmd = f"git grep -n -I -- {shlex.quote(pat)} -- {shlex.quote(sub)} | head -n 80"
            rc, out = sess.exec_bash(cmd, timeout_s=30)
            return self._clip(f"[exit_code={rc}]\n{out}"), None
        if name == "edit_file":
            path = str(args.get("path") or "")
            old_s = str(args.get("old_str") or "")
            new_s = str(args.get("new_str") or "")
            payload = json.dumps({"path": path, "old": old_s, "new": new_s})
            py = (
                "python3 -c 'import json, sys; from pathlib import Path; "
                "d = json.loads(sys.argv[1]); p = Path(d[\"path\"]); "
                "txt = p.read_text(encoding=\"utf-8\"); "
                "cnt = txt.count(d[\"old\"]); "
                "assert cnt == 1, f\"expected 1 match, found {cnt}\"; "
                "p.write_text(txt.replace(d[\"old\"], d[\"new\"], 1), encoding=\"utf-8\"); "
                "print(\"OK: edited\", p)' " + shlex.quote(payload)
            )
            rc, out = sess.exec_bash(py, timeout_s=30)
            return self._clip(f"[exit_code={rc}]\n{out}"), None
        return f"Unknown tool: {name}", None

    def _trim_history(self, msgs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Enforce identical worker context ceiling across all arms (keep system + initial brief + tail)."""
        if len(msgs) <= self.max_history_msgs:
            return msgs
        head = msgs[:2]
        tail = msgs[-(self.max_history_msgs - 2):]
        # Avoid orphaned leading tool messages when slicing
        while tail and tail[0].get("role") == "tool":
            tail.pop(0)
        return head + tail

    def __call__(self, issue: dict[str, Any], brief: SubagentBrief) -> WorkerOutcome:
        t0 = time.perf_counter()
        sys_msg = WORKER_SYSTEM_PROMPT
        if brief.system_constraints.strip():
            sys_msg = f"{sys_msg}\n\n{brief.system_constraints.strip()}"

        msgs: list[dict[str, Any]] = [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": brief.as_prompt()},
        ]

        total_ptok = 0
        total_ctok = 0
        n_steps = 0
        n_tool_calls = 0
        submitted_summary: Optional[str] = None
        last_assistant_text = ""

        container = self.executor.start_issue_container(issue)
        try:
            for step in range(1, self.max_steps + 1):
                n_steps = step
                req_msgs = self._trim_history(msgs)
                resp = self.llm.chat(
                    req_msgs,
                    model=self.model,
                    max_tokens=self.max_tokens_per_step,
                    temperature=0.0,
                    tools=WORKER_TOOLS,
                    tool_choice="auto",
                    session_id=f"swebench-worker-{issue.get('instance_id', 'x')}",
                    tag="swebench_worker_step",
                )
                total_ptok += resp.prompt_tokens
                total_ctok += resp.completion_tokens
                if resp.content:
                    last_assistant_text = resp.content

                asst_msg: dict[str, Any] = {"role": "assistant", "content": resp.content or ""}
                if resp.tool_calls:
                    asst_msg["tool_calls"] = resp.tool_calls
                msgs.append(asst_msg)

                if not resp.tool_calls:
                    break

                done = False
                for tc in resp.tool_calls:
                    n_tool_calls += 1
                    tc_id = str(tc.get("id") or f"call_{n_tool_calls}")
                    fn = tc.get("function") or {}
                    fname = str(fn.get("name") or "")
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except Exception:
                        parsed_args = {}
                    tool_out, maybe_summary = self._dispatch_tool(container, fname, parsed_args)
                    msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fname, "content": tool_out})
                    if maybe_summary is not None:
                        submitted_summary = maybe_summary
                        done = True
                if done:
                    break

            patch = container.git_diff()
        finally:
            container.close()

        ev = self.executor.evaluate_patch(issue, patch)
        summary = (submitted_summary or last_assistant_text or "No summary produced.").strip()
        return WorkerOutcome(
            resolved=bool(ev.get("resolved", False)),
            summary=summary,
            worker_prompt_tokens=total_ptok,
            worker_completion_tokens=total_ctok,
            patch=patch,
            n_steps=n_steps,
            tool_calls_count=n_tool_calls,
            wall_time_s=round(time.perf_counter() - t0, 2),
            patch_applied=bool(ev.get("patch_applied", False)),
            f2p_passed=int(ev.get("f2p_passed", 0)),
            f2p_total=int(ev.get("f2p_total", 0)),
            p2p_passed=int(ev.get("p2p_passed", 0)),
            p2p_total=int(ev.get("p2p_total", 0)),
            eval_log=str(ev.get("eval_log") or ""),
        )
