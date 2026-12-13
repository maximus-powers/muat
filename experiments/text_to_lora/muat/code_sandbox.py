"""Isolated subprocess execution and graders for generated code.

Every program runs in a fresh `python -I` interpreter inside a throwaway
directory, in its own session (so a timeout kills the whole process group),
with an address-space, CPU-time, and file-size cap applied by a small wrapper
before the untrusted code is executed. Graders cover HumanEval-style `check`
functions, MBPP-style assertion lists, and both LiveCodeBench interfaces
(stdin/stdout programs and functional `Solution` methods). Canary programs
with known verdicts verify the sandbox before any score is trusted.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_TIMEOUT_SEC = 10.0
DEFAULT_MEMORY_MB = 1024
MAX_CAPTURE_CHARS = 20_000

_WRAPPER = """
import resource
import sys

_mem = int(sys.argv[2]) * 1024 * 1024
_cpu = int(sys.argv[3])
for _lim, _val in (
    (resource.RLIMIT_AS, _mem),
    (resource.RLIMIT_CPU, _cpu),
    (resource.RLIMIT_FSIZE, 16 * 1024 * 1024),
    (resource.RLIMIT_CORE, 0),
):
    try:
        resource.setrlimit(_lim, (_val, _val))
    except (ValueError, OSError):
        pass
_path = sys.argv[1]
sys.argv = [_path]
with open(_path, encoding="utf-8") as _fh:
    _code = compile(_fh.read(), _path, "exec")
exec(_code, {"__name__": "__main__", "__file__": _path})
"""

_FENCE_RE = re.compile(r"```(?:python|py|Python)?[ \t]*\n(.*?)```", re.DOTALL)


@dataclass(frozen=True)
class ExecutionResult:
    """Outcome of one sandboxed program run."""

    returncode: int | None
    timed_out: bool
    stdout: str
    stderr_tail: str

    @property
    def ok(self) -> bool:
        return (not self.timed_out) and self.returncode == 0


def run_program_isolated(
    program: str,
    *,
    stdin: str = "",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
    memory_mb: int = DEFAULT_MEMORY_MB,
) -> ExecutionResult:
    """Run `program` in a resource-capped child interpreter and capture output."""
    with tempfile.TemporaryDirectory(prefix="muat_sandbox_") as tmp:
        tmp_path = Path(tmp)
        prog_path = tmp_path / "program.py"
        wrapper_path = tmp_path / "wrapper.py"
        prog_path.write_text(program, encoding="utf-8")
        wrapper_path.write_text(_WRAPPER, encoding="utf-8")
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": tmp,
            "PYTHONHASHSEED": "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
        }
        cpu_cap = max(1, int(timeout_sec) + 1)
        cmd = [
            sys.executable,
            "-I",
            str(wrapper_path),
            str(prog_path),
            str(int(memory_mb)),
            str(cpu_cap),
        ]
        proc = subprocess.Popen(
            cmd,
            cwd=tmp,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(input=stdin, timeout=timeout_sec)
            timed_out = False
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            out, err = proc.communicate()
            timed_out = True
        return ExecutionResult(
            returncode=None if timed_out else proc.returncode,
            timed_out=timed_out,
            stdout=(out or "")[:MAX_CAPTURE_CHARS],
            stderr_tail=(err or "")[-2000:],
        )


def _kill_group(proc: subprocess.Popen[str]) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        proc.kill()


def extract_code_block(text: str) -> str:
    """Return the last fenced Python block, or the raw text when unfenced."""
    blocks = _FENCE_RE.findall(text)
    if blocks:
        return blocks[-1]
    if "```" in text:
        return text.split("```")[0]
    return text


def check_humaneval_style(
    solution: str,
    test_code: str,
    entry_point: str,
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run a HumanEval `check(candidate)` harness against `solution`."""
    program = f"{solution}\n\n{test_code}\n\ncheck({entry_point})\n"
    res = run_program_isolated(program, timeout_sec=timeout_sec)
    return {"passed": res.ok, **asdict(res)}


def check_assertion_list(
    solution: str,
    assertions: Sequence[str],
    *,
    setup_code: str = "",
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Run MBPP-style `assert` statements against `solution`."""
    if not assertions:
        raise ValueError("At least one assertion is required.")
    program = "\n".join([solution, setup_code, *assertions, ""])
    res = run_program_isolated(program, timeout_sec=timeout_sec)
    return {"passed": res.ok, **asdict(res)}


def _normalize_stdout(text: str) -> list[str]:
    lines = [line.rstrip() for line in text.strip().splitlines()]
    return [line for line in lines if line]


def grade_stdin_program(
    code: str,
    tests: Sequence[Mapping[str, str]],
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """LiveCodeBench stdin interface: every test's stdout must match exactly."""
    if not tests:
        raise ValueError("stdin grading needs at least one test case.")
    n_pass = 0
    for case in tests:
        res = run_program_isolated(
            code, stdin=str(case["input"]), timeout_sec=timeout_sec
        )
        if res.ok and _normalize_stdout(res.stdout) == _normalize_stdout(
            str(case["output"])
        ):
            n_pass += 1
    return {"passed": n_pass == len(tests), "n_pass": n_pass, "n_tests": len(tests)}


def _functional_harness(code: str, func_name: str, raw_input: str) -> str:
    args_json = json.dumps(raw_input)
    return (
        f"{code}\n\n"
        "import json as _json\n"
        f"_raw = {args_json}\n"
        "_args = [_json.loads(_l) for _l in _raw.split('\\n') if _l.strip()]\n"
        "if 'Solution' in globals():\n"
        f"    _fn = getattr(Solution(), {func_name!r})\n"
        "else:\n"
        f"    _fn = globals()[{func_name!r}]\n"
        "print(_json.dumps(_fn(*_args)))\n"
    )


def grade_functional_program(
    code: str,
    func_name: str,
    tests: Sequence[Mapping[str, str]],
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """LiveCodeBench functional interface: JSON-decoded return values must match."""
    if not tests:
        raise ValueError("functional grading needs at least one test case.")
    if not func_name.isidentifier():
        raise ValueError(f"Invalid function name {func_name!r}.")
    n_pass = 0
    for case in tests:
        program = _functional_harness(code, func_name, str(case["input"]))
        res = run_program_isolated(program, timeout_sec=timeout_sec)
        if not res.ok:
            continue
        try:
            got = json.loads(res.stdout.strip().splitlines()[-1])
            want = json.loads(str(case["output"]))
        except (json.JSONDecodeError, IndexError):
            continue
        if got == want:
            n_pass += 1
    return {"passed": n_pass == len(tests), "n_pass": n_pass, "n_tests": len(tests)}


def grade_livecodebench_item(
    code: str,
    item: Mapping[str, Any],
    *,
    timeout_sec: float = DEFAULT_TIMEOUT_SEC,
) -> dict[str, Any]:
    """Dispatch on the item's interface (`stdin` or `functional`)."""
    tests = list(item["tests"])
    interface = str(item["interface"])
    if interface == "stdin":
        return grade_stdin_program(code, tests, timeout_sec=timeout_sec)
    if interface == "functional":
        return grade_functional_program(
            code, str(item["func_name"]), tests, timeout_sec=timeout_sec
        )
    raise ValueError(f"Unknown LiveCodeBench interface {interface!r}.")


CANARY_STDIN_ITEM: dict[str, Any] = {
    "interface": "stdin",
    "tests": [{"input": "3 4\n", "output": "7\n"}, {"input": "10 -2\n", "output": "8"}],
}
CANARY_FUNCTIONAL_ITEM: dict[str, Any] = {
    "interface": "functional",
    "func_name": "twoSum",
    "tests": [{"input": "[2, 7, 11, 15]\n9", "output": "[0, 1]"}],
}
_CANARY_PROGRAMS: tuple[tuple[str, dict[str, Any], str, bool], ...] = (
    (
        "stdin_correct",
        CANARY_STDIN_ITEM,
        "a, b = map(int, input().split())\nprint(a + b)\n",
        True,
    ),
    (
        "stdin_wrong",
        CANARY_STDIN_ITEM,
        "a, b = map(int, input().split())\nprint(a - b)\n",
        False,
    ),
    ("stdin_hang", CANARY_STDIN_ITEM, "while True:\n    pass\n", False),
    (
        "functional_correct",
        CANARY_FUNCTIONAL_ITEM,
        "class Solution:\n"
        "    def twoSum(self, nums, target):\n"
        "        seen = {}\n"
        "        for i, x in enumerate(nums):\n"
        "            if target - x in seen:\n"
        "                return [seen[target - x], i]\n"
        "            seen[x] = i\n",
        True,
    ),
    (
        "functional_wrong",
        CANARY_FUNCTIONAL_ITEM,
        "class Solution:\n    def twoSum(self, nums, target):\n        return [1, 0]\n",
        False,
    ),
)


def run_grader_canaries(*, timeout_sec: float = 3.0) -> dict[str, Any]:
    """Grade canary programs with known verdicts; raise if any is misgraded."""
    verdicts: dict[str, bool] = {}
    for name, item, code, expected in _CANARY_PROGRAMS:
        got = grade_livecodebench_item(code, item, timeout_sec=timeout_sec)["passed"]
        verdicts[name] = bool(got)
        if bool(got) != expected:
            raise RuntimeError(
                f"Sandbox canary {name!r} misgraded: expected {expected}, got {got}."
            )
    return {"canaries_passed": True, "verdicts": verdicts}
