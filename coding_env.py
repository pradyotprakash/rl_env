"""
coding_env.py — a Gymnasium-style RL environment for LLM code generation.

This is the consolidated "answer key" that notebooks 01–03 develop piece by piece and
notebooks 04–07 import. It mirrors the classic RL environment interface so the shape is
familiar to anyone who has touched Gym/Gymnasium:

    obs            = env.reset()             # pose a task
    obs, r, done, info = env.step(action)    # score a submission

Two environments live here:
  - CodingEnv:          single-step ("bandit") — one task, one answer, one reward, done.
  - MultiTurnCodingEnv: agentic — the model sees test feedback and may revise, up to
                        `max_turns`. This is where real state transitions appear.

And two policies (the thing that maps observation -> action/code):
  - mock_policy:   returns canned code, zero cost/latency, for learning env mechanics.
  - openai_policy: calls a real OpenAI model (default gpt-4o), reads OPENAI_API_KEY.

Why this looks the way it does is explained in the notebooks; the docstrings here are
the quick reference.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass

from sandbox import RunResult, run_tests
from tasks import TASKS, Task


# --------------------------------------------------------------------------------------
# Turning a raw model response into runnable code
# --------------------------------------------------------------------------------------

_CODE_BLOCK = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    """Pull the first ```python ...``` block out of an LLM response.

    LLMs wrap code in markdown fences. The env must parse that back into runnable
    source. If there's no fenced block we fall back to the raw text (the model may have
    replied with bare code). Returning "" is possible and is treated as a format failure
    by the reward (the format gate)."""
    m = _CODE_BLOCK.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


# --------------------------------------------------------------------------------------
# Single-step (bandit) environment
# --------------------------------------------------------------------------------------

@dataclass
class StepInfo:
    """The `info` dict's typed cousin — diagnostics that aren't the reward itself."""
    task_name: str
    passed: int
    total: int
    timed_out: bool
    import_error: str | None
    extracted_code: str
    raw_action: str


class CodingEnv:
    """Single-step coding environment.

    An *episode* is: reset() poses a task -> the policy emits code -> step(code) runs the
    hidden unit tests and returns a reward in [0, 1] -> done. There is no state
    transition; this is a contextual bandit, which is exactly how most production LLM RL
    on verifiable rewards (e.g. GRPO) is structured today.
    """

    def __init__(self, tasks: list[Task] = TASKS, timeout: float = 5.0,
                 seed: int | None = None):
        self.tasks = tasks
        self.timeout = timeout
        self._rng = random.Random(seed)
        self.current_task: Task | None = None

    def reset(self, task_index: int | None = None) -> dict:
        """Start a new episode. Returns the observation: a dict the policy conditions on.

        If `task_index` is None we sample uniformly from the task distribution; pass an
        index for a deterministic task (useful in demos)."""
        if task_index is None:
            self.current_task = self._rng.choice(self.tasks)
        else:
            self.current_task = self.tasks[task_index]
        return {"prompt": self.current_task.prompt,
                "entry_point": self.current_task.entry_point,
                "task_name": self.current_task.name}

    def _reward(self, result: RunResult, code: str) -> float:
        """Dense reward = fraction of unit tests passing, gated by a format check.

        The format gate: if we couldn't extract any code, the answer scores 0 regardless
        — you can't get partial credit for a non-answer. Otherwise reward is graded so
        the policy gets a smooth signal (0.0, 0.33, 0.66, 1.0, ...) instead of pure
        all-or-nothing."""
        if not code.strip():
            return 0.0
        return result.fraction

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        """Score one submission. `action` is the raw model response (or bare code).

        Returns (obs, reward, done, info). done is always True — single-step."""
        if self.current_task is None:
            raise RuntimeError("Call reset() before step().")

        code = extract_code(action)
        result = run_tests(code, self.current_task.checks, timeout=self.timeout)
        reward = self._reward(result, code)

        info = StepInfo(
            task_name=self.current_task.name,
            passed=result.passed,
            total=result.total,
            timed_out=result.timed_out,
            import_error=result.import_error,
            extracted_code=code,
            raw_action=action,
        ).__dict__

        obs = {}  # episode is over; nothing more to observe
        done = True
        return obs, reward, done, info


# --------------------------------------------------------------------------------------
# Multi-turn (agentic) environment
# --------------------------------------------------------------------------------------

class MultiTurnCodingEnv(CodingEnv):
    """Agentic coding environment: the model may revise after seeing test feedback.

    Now there ARE state transitions. The observation evolves: turn 0 shows the task;
    later turns also show the *feedback* (which tests failed, stderr, timeouts) from the
    previous attempt. The episode ends when all tests pass or `max_turns` is exhausted.
    This is the structure of a real coding agent, and it's where sequential credit
    assignment becomes a live concern.
    """

    def __init__(self, tasks: list[Task] = TASKS, timeout: float = 5.0,
                 seed: int | None = None, max_turns: int = 3):
        super().__init__(tasks=tasks, timeout=timeout, seed=seed)
        self.max_turns = max_turns
        self.turn = 0

    def reset(self, task_index: int | None = None) -> dict:
        obs = super().reset(task_index)
        self.turn = 0
        obs["turn"] = 0
        obs["feedback"] = None
        return obs

    def _feedback(self, result: RunResult, code: str) -> str:
        """Human/LLM-readable description of what went wrong — the new observation."""
        if not code.strip():
            return "No code block was found in your response. Reply with a ```python block."
        if result.timed_out:
            return "Your code timed out (possible infinite loop). Make it terminate."
        if result.import_error:
            return f"Your code failed to import/parse: {result.import_error}"
        if result.failures:
            shown = "\n".join(f"  - {f}" for f in result.failures[:5])
            return (f"{result.passed}/{result.total} hidden tests passed. "
                    f"Failing assertions raised:\n{shown}")
        return "All tests passed."

    def step(self, action: str) -> tuple[dict, float, bool, dict]:
        if self.current_task is None:
            raise RuntimeError("Call reset() before step().")

        self.turn += 1
        code = extract_code(action)
        result = run_tests(code, self.current_task.checks, timeout=self.timeout)
        reward = self._reward(result, code)
        feedback = self._feedback(result, code)

        info = StepInfo(
            task_name=self.current_task.name,
            passed=result.passed,
            total=result.total,
            timed_out=result.timed_out,
            import_error=result.import_error,
            extracted_code=code,
            raw_action=action,
        ).__dict__
        info["turn"] = self.turn
        info["feedback"] = feedback

        solved = result.all_passed
        done = solved or self.turn >= self.max_turns

        # Next observation carries the feedback so the policy can revise.
        obs = {
            "prompt": self.current_task.prompt,
            "entry_point": self.current_task.entry_point,
            "task_name": self.current_task.name,
            "turn": self.turn,
            "feedback": None if done else feedback,
        }
        return obs, reward, done, info


# --------------------------------------------------------------------------------------
# Policies: observation -> action (code)
# --------------------------------------------------------------------------------------

def mock_policy(obs: dict) -> str:
    """A trivial scripted 'policy' for learning env mechanics with zero API cost.

    It returns a hardcoded correct answer for `add` and a deliberately wrong stub for
    everything else, so you can watch the reward move without involving a real model."""
    name = obs.get("task_name")
    if name == "add":
        return "```python\ndef add(a, b):\n    return a + b\n```"
    entry = obs.get("entry_point", "f")
    return f"```python\ndef {entry}(*args, **kwargs):\n    return None  # stub\n```"


def build_prompt(obs: dict) -> list[dict]:
    """Construct the chat messages sent to the LLM policy.

    Includes the task spec and, for multi-turn, any feedback from the prior attempt."""
    system = ("You are an expert Python programmer. Respond with a single Python code "
              "block (```python ... ```) defining the requested function. No prose.")
    user = obs["prompt"]
    if obs.get("feedback"):
        user += ("\n\nYour previous attempt was scored by hidden tests. Feedback:\n"
                 f"{obs['feedback']}\n\nFix it and resubmit the full function.")
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def openai_policy(obs: dict, model: str = "gpt-4o", temperature: float = 0.7) -> str:
    """Real LLM policy. Reads OPENAI_API_KEY from the environment (never hardcode it).

    Returns the raw model response; the env's extract_code() turns it into runnable
    source. Kept dependency-light so notebooks can import it lazily."""
    from openai import OpenAI  # imported here so the module loads without the SDK
    client = OpenAI()
    resp = client.chat.completions.create(
        model=model,
        messages=build_prompt(obs),
        temperature=temperature,
    )
    return resp.choices[0].message.content or ""


if __name__ == "__main__":
    # End-to-end smoke test with the mock policy (no API needed).
    env = CodingEnv(seed=0)
    for i in range(len(TASKS)):
        obs = env.reset(task_index=i)
        action = mock_policy(obs)
        _, reward, done, info = env.step(action)
        print(f"{obs['task_name']:18s} reward={reward:.2f}  "
              f"passed={info['passed']}/{info['total']}  done={done}")
