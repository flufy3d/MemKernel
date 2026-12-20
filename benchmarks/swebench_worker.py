"""Controlled-variable ephemeral Coding Worker and Docker test grader for SWE-Bench-CL.

Fairness invariant:
- Every arm (`nomem`, `lru_rag`, `memkernel`) executes the EXACT SAME `ControlledCodingWorker`
  (identical model, tools, `max_steps`, output truncation ceiling, context window ceiling,
  temperature, and Docker test container at pristine `base_commit`).
- The ONLY variable across arms is the read-only `SubagentBrief` provided by the memory kernel.
"""
from __future__ import annotations

import json
import re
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


_DIFF_PLUS_RE = re.compile(r"^\+\+\+ b/(.+)$", re.MULTILINE)


def _sanitize_test_targets(repo: str, test_targets: list[str], test_patch: str = "") -> list[str]:
    """Filter malformed SWE-bench log-parser noise (e.g. '[100%]' or pytester tmp files) from pytest nodeids."""
    repo_l = repo.lower()
    if "django/django" in repo_l or "sympy/sympy" in repo_l:
        return list(test_targets)
    patch_files = set(_DIFF_PLUS_RE.findall(test_patch or ""))
    out: list[str] = []
    for t in test_targets:
        s = str(t or "").strip()
        if not s:
            continue
        if "::" not in s:
            if s.endswith(".py"):
                out.append(s)
            continue
        fp = s.split("::", 1)[0]
        if "/" not in fp and patch_files and fp not in patch_files:
            continue
        out.append(s)
    return out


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


def parse_pytest_log(log: str) -> dict[str, str]:
    """Official SWE-bench `parse_log_pytest` semantics with failure-dominance on truncated prefixes."""
    statuses: dict[str, str] = {}
    bad = {"FAILED", "ERROR"}
    for line in (log or "").splitlines():
        s = line.strip()
        for st in ("PASSED", "FAILED", "ERROR", "XFAIL", "XPASS", "SKIPPED"):
            prefix = st + " "
            if s.startswith(prefix):
                rest = s[len(prefix):].strip()
                if not rest:
                    break
                tok = rest.split()[0]
                exact = rest.split(" - ", 1)[0].strip()
                for key in (tok, exact):
                    prev = statuses.get(key)
                    if prev in bad and st not in bad:
                        continue
                    statuses[key] = st
                break
    return statuses


def _pytest_test_files(f2p: list[str], p2p: list[str], test_patch: str) -> list[str]:
    """Derive the exact pytest test files to run (matching official SWE-bench eval.sh)."""
    patch_files = set(_DIFF_PLUS_RE.findall(test_patch or ""))
    files: list[str] = []
    seen: set[str] = set()
    for t in (*f2p, *p2p):
        fp = t.split("::", 1)[0] if "::" in t else (t if t.endswith(".py") else "")
        if not fp or fp.endswith("conftest.py") or fp in seen:
            continue
        if "/" in fp or fp in patch_files:
            seen.add(fp)
            files.append(fp)
    if not files:
        for pf in sorted(patch_files):
            if pf.endswith(".py") and not pf.endswith("conftest.py") and pf not in seen:
                seen.add(pf)
                files.append(pf)
    return files


def _evaluate_patch_on_session(
    sess: ContainerSession,
    apply_fn: Any,
    issue: dict[str, Any],
    patch: str,
    *,
    eval_timeout_s: int,
) -> dict[str, Any]:
    """Shared SWE-bench patch grading protocol (matches official SWE-bench eval.sh & parse_log_pytest)."""
    repo = str(issue.get("repo") or "")
    repo_l = repo.lower()
    test_patch = str(issue.get("test_patch") or "")
    f2p = _sanitize_test_targets(repo, list(issue.get("FAIL_TO_PASS") or []), test_patch)
    p2p = _sanitize_test_targets(repo, list(issue.get("PASS_TO_PASS") or []), test_patch)
    ok_p, out_p = apply_fn(sess, patch, "/tmp/worker.patch")
    if not ok_p:
        return {
            "resolved": False, "patch_applied": False,
            "f2p_passed": 0, "f2p_total": len(f2p),
            "p2p_passed": 0, "p2p_total": len(p2p),
            "eval_log": f"patch apply failed: {out_p[:800]}",
        }
    if test_patch.strip():
        # Match official SWE-bench eval.sh: restore test_patch files to base_commit before applying official tests
        # so worker-added/edited unit tests never cause spurious test_patch apply conflicts.
        patch_files = sorted(set(_DIFF_PLUS_RE.findall(test_patch)))
        if patch_files:
            quoted_pf = " ".join(shlex.quote(p) for p in patch_files)
            sess.exec_bash(f"git checkout -- {quoted_pf} 2>/dev/null || true", timeout_s=30)
        ok_t, out_t = apply_fn(sess, test_patch, "/tmp/test.patch")
        if not ok_t:
            return {
                "resolved": False, "patch_applied": True,
                "f2p_passed": 0, "f2p_total": len(f2p),
                "p2p_passed": 0, "p2p_total": len(p2p),
                "eval_log": f"test_patch apply failed: {out_t[:800]}",
            }

    # For pytest-based repositories, run the test files once with `pytest -rA` and grade via official
    # `parse_log_pytest` semantics (handles truncated parameterized nodeids like `test_basic[not` cleanly).
    if "django/django" not in repo_l and "sympy/sympy" not in repo_l:
        test_files = _pytest_test_files(f2p, p2p, test_patch)
        if test_files:
            rc, log = sess.exec_bash(build_test_command(repo, test_files), timeout_s=eval_timeout_s)
            statuses = parse_pytest_log(log)
            ok_states = {"PASSED", "XFAIL"}
            f2p_pass_n = sum(1 for t in f2p if statuses.get(t) in ok_states)
            p2p_pass_n = sum(1 for t in p2p if statuses.get(t) in ok_states)
            f2p_ok = (f2p_pass_n == len(f2p))
            p2p_ok = (p2p_pass_n == len(p2p))
            missing_f2p = [t for t in f2p if statuses.get(t) not in ok_states][:5]
            missing_p2p = [t for t in p2p if statuses.get(t) not in ok_states][:5]
            summary_tail = log[-1400:]
            return {
                "resolved": bool(f2p_ok and p2p_ok),
                "patch_applied": True,
                "f2p_passed": f2p_pass_n,
                "f2p_total": len(f2p),
                "p2p_passed": p2p_pass_n,
                "p2p_total": len(p2p),
                "eval_log": (
                    f"rc={rc} F2P={f2p_pass_n}/{len(f2p)} P2P={p2p_pass_n}/{len(p2p)} "
                    f"miss_f2p={missing_f2p} miss_p2p={missing_p2p}\n{summary_tail}"
                ).strip(),
            }

    f2p_ok = True
    f2p_log = ""
    if f2p:
        rc1, f2p_log = sess.exec_bash(build_test_command(repo, f2p), timeout_s=eval_timeout_s)
        f2p_ok = (rc1 == 0)
    p2p_ok = True
    p2p_log = ""
    if f2p_ok and p2p:
        for i in range(0, len(p2p), 150):
            rc2, out2 = sess.exec_bash(build_test_command(repo, p2p[i:i + 150]), timeout_s=eval_timeout_s)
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
                errors="replace",
                timeout=timeout_s,
            )
            out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            return int(proc.returncode), out.strip()
        except subprocess.TimeoutExpired as e:
            return 124, f"[TIMEOUT after {timeout_s}s] {(e.stdout or '')[:1000]}"

    def git_diff(self) -> str:
        # Preserve raw stdout verbatim (never .strip() — trailing blank context lines & final \n are required by git apply)
        proc = subprocess.run(
            [self.docker_bin, "exec", self.container_id, "bash", "-lc", _conda_wrap("git diff")],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        return proc.stdout or ""

    def close(self) -> None:
        subprocess.run(
            [self.docker_bin, "rm", "-f", self.container_id],
            capture_output=True,
            text=True,
            errors="replace",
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
        text = patch_text if patch_text.endswith("\n") else (patch_text + "\n")
        with tempfile.NamedTemporaryFile("w", suffix=".patch", delete=False, encoding="utf-8", newline="\n") as f:
            f.write(text)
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
        repo = str(issue.get("repo") or "")
        test_patch = str(issue.get("test_patch") or "")
        f2p = _sanitize_test_targets(repo, list(issue.get("FAIL_TO_PASS") or []), test_patch)
        p2p = _sanitize_test_targets(repo, list(issue.get("PASS_TO_PASS") or []), test_patch)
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
            return _evaluate_patch_on_session(sess, self._copy_and_apply, issue, patch, eval_timeout_s=self.eval_timeout_s)
        finally:
            sess.close()


def _udocker_container_name(instance_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(instance_id or "issue"))
    return f"mk_sweb_{safe}"


class _UdockerSession:
    def __init__(
        self,
        container_name: str,
        *,
        udocker_bin: str = "udocker",
        allow_root: bool = True,
        base_commit: str = "",
        remove_on_close: bool = False,
    ):
        self.container_name = container_name
        self.udocker_bin = udocker_bin
        self.allow_root = allow_root
        self.base_commit = base_commit
        self.remove_on_close = remove_on_close

    def _base_cmd(self, *, quiet: bool = True) -> list[str]:
        cmd = [self.udocker_bin]
        if quiet:
            cmd.append("--quiet")
        if self.allow_root:
            cmd.append("--allow-root")
        return cmd

    def exec_bash(
        self,
        command: str,
        timeout_s: int = 60,
        *,
        volumes: Optional[list[str]] = None,
    ) -> tuple[int, str]:
        cmd = [*self._base_cmd(quiet=True), "run", "--nobanner"]
        for vol in (volumes or []):
            cmd.extend(["-v", vol])
        cmd.extend([self.container_name, "bash", "-lc", _conda_wrap(command)])
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout_s,
            )
            out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
            return int(proc.returncode), out.strip()
        except subprocess.TimeoutExpired as e:
            return 124, f"[TIMEOUT after {timeout_s}s] {(e.stdout or '')[:1000]}"

    def reset_pristine(self) -> None:
        if self.base_commit:
            self.exec_bash(
                f"git reset --hard {shlex.quote(self.base_commit)} && git clean -fd && rm -f /tmp/worker.patch /tmp/test.patch",
                timeout_s=60,
            )
        else:
            self.exec_bash("git reset --hard && git clean -fd && rm -f /tmp/worker.patch /tmp/test.patch", timeout_s=60)

    def git_diff(self) -> str:
        # Preserve raw stdout verbatim (never .strip() — trailing blank context lines & final \n are required by git apply)
        cmd = [*self._base_cmd(quiet=True), "run", "--nobanner", self.container_name, "bash", "-lc", _conda_wrap("git diff")]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
        )
        return proc.stdout or ""

    def close(self) -> None:
        if self.remove_on_close:
            subprocess.run(
                [*self._base_cmd(quiet=True), "rm", self.container_name],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
        else:
            self.reset_pristine()


class UdockerContainerExecutor:
    """Daemonless udocker execution & SWE-bench unit-test evaluator (e.g. Google Colab / HPC without dockerd).

    Fairness invariant:
    - When `reuse_containers=True`, each issue's unpacked rootfs container is reused across arms/evals
      to avoid redundant image extraction, while EVERY session start and patch evaluation unconditionally
      runs `git reset --hard <base_commit> && git clean -fd` to restore the exact pristine repository state.
    """

    def __init__(
        self,
        *,
        udocker_bin: str = "udocker",
        allow_root: bool = True,
        execmode: Optional[str] = None,
        image_prefix: str = "swebench/sweb.eval.x86_64",
        eval_timeout_s: int = 240,
        auto_pull: bool = True,
        reuse_containers: bool = True,
    ):
        self.udocker_bin = udocker_bin
        self.allow_root = bool(allow_root)
        self.execmode = execmode
        self.image_prefix = image_prefix
        self.eval_timeout_s = int(eval_timeout_s)
        self.auto_pull = bool(auto_pull)
        self.reuse_containers = bool(reuse_containers)
        self._ready_containers: set[str] = set()

    def _base_cmd(self, *, quiet: bool = False) -> list[str]:
        cmd = [self.udocker_bin]
        if quiet:
            cmd.append("--quiet")
        if self.allow_root:
            cmd.append("--allow-root")
        return cmd

    def _list_containers(self) -> str:
        p = subprocess.run([*self._base_cmd(), "ps"], capture_output=True, text=True, errors="replace", timeout=30)
        return p.stdout or ""

    def _list_images(self) -> str:
        p = subprocess.run([*self._base_cmd(), "images"], capture_output=True, text=True, errors="replace", timeout=30)
        return p.stdout or ""

    def _ensure_image(self, image: str) -> None:
        if image in self._list_images():
            return
        if not self.auto_pull:
            raise RuntimeError(f"udocker image missing locally: {image}")
        pull = subprocess.run(
            [*self._base_cmd(), "pull", image],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=600,
        )
        if pull.returncode != 0:
            raise RuntimeError(f"udocker pull failed for {image}: {(pull.stderr or pull.stdout)[:400]}")

    def _container_exists(self, cname: str) -> bool:
        for line in self._list_containers().splitlines():
            if f"'{cname}'" in line or f'"{cname}"' in line or cname in line.split():
                return True
        return False

    def _ensure_container(self, image: str, cname: str) -> None:
        if cname in self._ready_containers:
            return
        if self.reuse_containers and self._container_exists(cname):
            self._ready_containers.add(cname)
            return
        self._ensure_image(image)
        if not self.reuse_containers:
            subprocess.run([*self._base_cmd(quiet=True), "rm", cname], capture_output=True, text=True, timeout=60)
        cr = subprocess.run(
            [*self._base_cmd(quiet=True), "create", f"--name={cname}", image],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=300,
        )
        if cr.returncode != 0:
            raise RuntimeError(f"udocker create failed for {image}: {(cr.stderr or cr.stdout)[:400]}")
        if self.execmode:
            st = subprocess.run(
                [*self._base_cmd(quiet=True), "setup", f"--execmode={self.execmode}", cname],
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
            if st.returncode != 0:
                raise RuntimeError(f"udocker setup --execmode={self.execmode} failed: {(st.stderr or st.stdout)[:400]}")
        self._ready_containers.add(cname)

    def _spawn(self, instance_id: str, image: str, base_commit: str = "") -> _UdockerSession:
        cname = _udocker_container_name(instance_id)
        if not self.reuse_containers:
            cname = f"{cname}_{int(time.time() * 1000) % 1000000}"
        self._ensure_container(image, cname)
        sess = _UdockerSession(
            cname,
            udocker_bin=self.udocker_bin,
            allow_root=self.allow_root,
            base_commit=base_commit,
            remove_on_close=(not self.reuse_containers),
        )
        sess.reset_pristine()
        return sess

    def start_issue_container(self, issue: dict[str, Any]) -> ContainerSession:
        iid = str(issue["instance_id"])
        image = issue.get("docker_image") or swebench_image_name(iid, self.image_prefix)
        return self._spawn(iid, image, base_commit=str(issue.get("base_commit") or ""))

    def _copy_and_apply(self, sess: _UdockerSession, patch_text: str, remote_path: str) -> tuple[bool, str]:
        text = patch_text if patch_text.endswith("\n") else (patch_text + "\n")
        with tempfile.TemporaryDirectory(prefix="mk_udocker_patch_") as tmpd:
            patch_file = Path(tmpd) / "patch.diff"
            patch_file.write_text(text, encoding="utf-8", newline="\n")
            rc_cp, out_cp = sess.exec_bash(
                f"cp /mk_patch_io/patch.diff {shlex.quote(remote_path)}",
                timeout_s=30,
                volumes=[f"{tmpd}:/mk_patch_io"],
            )
            if rc_cp != 0:
                return False, f"udocker patch copy failed: {out_cp}"
        rc, out = sess.exec_bash(f"git apply -v {shlex.quote(remote_path)}", timeout_s=60)
        if rc != 0:
            rc, out = sess.exec_bash(f"git apply --reject --whitespace=fix {shlex.quote(remote_path)}", timeout_s=60)
        return rc == 0, out

    def evaluate_patch(self, issue: dict[str, Any], patch: str) -> dict[str, Any]:
        repo = str(issue.get("repo") or "")
        test_patch = str(issue.get("test_patch") or "")
        f2p = _sanitize_test_targets(repo, list(issue.get("FAIL_TO_PASS") or []), test_patch)
        p2p = _sanitize_test_targets(repo, list(issue.get("PASS_TO_PASS") or []), test_patch)
        if not (patch or "").strip():
            return {
                "resolved": False, "patch_applied": False,
                "f2p_passed": 0, "f2p_total": len(f2p),
                "p2p_passed": 0, "p2p_total": len(p2p),
                "eval_log": "empty patch",
            }
        iid = str(issue["instance_id"])
        image = issue.get("docker_image") or swebench_image_name(iid, self.image_prefix)
        sess = self._spawn(iid, image, base_commit=str(issue.get("base_commit") or ""))
        try:
            return _evaluate_patch_on_session(sess, self._copy_and_apply, issue, patch, eval_timeout_s=self.eval_timeout_s)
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
        max_tool_chars: int = 6000,
        max_history_msgs: int = 50,
        max_tokens_per_step: int = 1024,
        reasoning_effort: Optional[str] = None,
    ):
        self.llm = llm
        self.executor = executor
        self.model = model
        self.max_steps = int(max_steps)
        self.tool_timeout_s = int(tool_timeout_s)
        self.max_tool_chars = int(max_tool_chars)
        self.max_history_msgs = int(max_history_msgs)
        self.max_tokens_per_step = int(max_tokens_per_step)
        self.reasoning_effort = reasoning_effort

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
                chat_kw: dict[str, Any] = {
                    "model": self.model,
                    "max_tokens": self.max_tokens_per_step,
                    "temperature": 0.0,
                    "tools": WORKER_TOOLS,
                    "tool_choice": "auto",
                    "session_id": f"swebench-worker-{issue.get('instance_id', 'x')}",
                    "tag": "swebench_worker_step",
                }
                if self.reasoning_effort is not None:
                    chat_kw["reasoning_effort"] = self.reasoning_effort
                resp = self.llm.chat(req_msgs, **chat_kw)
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
