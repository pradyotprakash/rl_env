"""
sandbox.py — safely execute model-generated Python and score it against unit tests.

This is the *core mechanic* of a coding RL environment: the agent (an LLM) emits
code, and we need a trustworthy, side-effect-isolated way to turn that code into a
number (the reward). We use a fresh `python` subprocess with a wall-clock timeout so
that crashes, exceptions, and infinite loops can't take down the host process (your
notebook kernel).

Design:
  - The candidate code is written to `solution.py` in a throwaway temp dir.
  - A generated `runner.py` does `from solution import *`, then runs each unit test
    (a small string of Python that `assert`s something) in isolation, counting how
    many pass.
  - The runner prints a single machine-readable line `__RESULT__{json}` that we parse.

Note on isolation: a subprocess + timeout is a pragmatic level of isolation for a
single-user laptop and a trusted-ish model. It does NOT sandbox filesystem/network
access — production RL infra uses containers/VMs (gVisor, firejail, Docker) for that.
We flag where that boundary is in the tutorial.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field


@dataclass
class RunResult:
    """Outcome of executing candidate code against a list of unit tests."""
    passed: int
    total: int
    timed_out: bool = False
    import_error: str | None = None  # candidate code failed to even import/parse
    failures: list[str] = field(default_factory=list)  # repr() of each failing test's exception
    stdout: str = ""
    stderr: str = ""

    @property
    def fraction(self) -> float:
        """Fraction of unit tests passed — the dense reward signal (0.0 .. 1.0)."""
        if self.total == 0:
            return 0.0
        return self.passed / self.total

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed == self.total


_RUNNER_TEMPLATE = '''\
import json, sys
TOTAL = {total}
CHECKS = {checks!r}
try:
    from solution import *  # noqa: F401,F403  (brings the candidate's top-level names into scope)
except BaseException as e:  # SyntaxError, ImportError, anything raised at import time
    print("__RESULT__" + json.dumps({{"passed": 0, "total": TOTAL, "import_error": repr(e)}}))
    sys.exit(0)

passed = 0
failures = []
for src in CHECKS:
    try:
        exec(src, globals())
        passed += 1
    except BaseException as e:
        failures.append(repr(e))
print("__RESULT__" + json.dumps({{"passed": passed, "total": TOTAL, "failures": failures}}))
'''


def run_tests(code: str, checks: list[str], timeout: float = 5.0) -> RunResult:
    """Run `code` against `checks` in an isolated subprocess.

    Args:
        code:    Candidate Python source (defines the function(s) under test at top level).
        checks:  List of small Python snippets, each of which raises (e.g. via `assert`)
                 if the candidate is wrong. Each snippet is one "unit test".
        timeout: Wall-clock seconds before we kill the subprocess and count it as failed.

    Returns:
        RunResult with passed/total, timeout/crash flags, and captured streams.
    """
    with tempfile.TemporaryDirectory() as tmp:
        solution_path = os.path.join(tmp, "solution.py")
        runner_path = os.path.join(tmp, "runner.py")
        with open(solution_path, "w") as f:
            f.write(code)
        with open(runner_path, "w") as f:
            f.write(_RUNNER_TEMPLATE.format(total=len(checks), checks=checks))

        try:
            proc = subprocess.run(
                [sys.executable, "runner.py"],
                cwd=tmp,                       # so `from solution import *` resolves
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as e:
            # Infinite loop / pathological runtime — the timeout is what makes the env safe.
            return RunResult(
                passed=0,
                total=len(checks),
                timed_out=True,
                stdout=(e.stdout or "") if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "") if isinstance(e.stderr, str) else "",
            )

        # Parse the single __RESULT__ line out of stdout.
        result_line = None
        for line in proc.stdout.splitlines():
            if line.startswith("__RESULT__"):
                result_line = line[len("__RESULT__"):]
                break

        if result_line is None:
            # Runner produced no result line — treat as a total crash.
            return RunResult(
                passed=0,
                total=len(checks),
                import_error="no __RESULT__ line (runner crashed)",
                stdout=proc.stdout,
                stderr=proc.stderr,
            )

        data = json.loads(result_line)
        return RunResult(
            passed=data["passed"],
            total=data["total"],
            import_error=data.get("import_error"),
            failures=data.get("failures", []),
            stdout=proc.stdout,
            stderr=proc.stderr,
        )


if __name__ == "__main__":
    # Tiny self-check so `python sandbox.py` demonstrates the three interesting cases.
    good = "def add(a, b):\n    return a + b\n"
    bad = "def add(a, b):\n    return a - b\n"
    loops = "def add(a, b):\n    while True:\n        pass\n"
    checks = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]

    for label, code in [("correct", good), ("wrong", bad), ("infinite-loop", loops)]:
        r = run_tests(code, checks, timeout=2.0)
        print(f"{label:14s} -> passed {r.passed}/{r.total}  "
              f"fraction={r.fraction:.2f}  timed_out={r.timed_out}")
