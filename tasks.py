"""
tasks.py — the task distribution for our coding RL environment.

In RL terms, a *task* is one draw from the environment's task distribution. Each task
bundles everything `reset()` needs to pose a problem and everything the reward function
needs to score an answer:

  - prompt:       natural-language spec shown to the policy (the LLM)
  - entry_point:  the function name the solution must define
  - checks:       hidden unit tests (Python snippets that raise on a wrong answer)
  - difficulty:   our own label, handy for analyzing reward-vs-difficulty

Two design points worth internalizing:
  1. The `checks` are *hidden* from the policy. The model sees `prompt`, not the tests.
     This is what makes the reward "verifiable" yet non-trivial to hack.
  2. We deliberately include a hard task (`parse_roman`) with nasty edge cases so a
     strong model (gpt-4o) still fails sometimes. Reward VARIANCE is what makes the
     signal useful — a task everyone passes teaches an RL algorithm nothing.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    entry_point: str
    checks: list[str]
    difficulty: str  # "easy" | "medium" | "hard"


TASKS: list[Task] = [
    Task(
        name="add",
        difficulty="easy",
        entry_point="add",
        prompt=(
            "Write a Python function `add(a, b)` that returns the sum of two numbers."
        ),
        checks=[
            "assert add(2, 3) == 5",
            "assert add(-1, 1) == 0",
            "assert add(0, 0) == 0",
            "assert add(2.5, 0.5) == 3.0",
        ],
    ),
    Task(
        name="is_palindrome",
        difficulty="easy",
        entry_point="is_palindrome",
        prompt=(
            "Write a Python function `is_palindrome(s)` that returns True if the string "
            "`s` reads the same forwards and backwards, considering only alphanumeric "
            "characters and ignoring case. Empty strings are palindromes."
        ),
        checks=[
            "assert is_palindrome('racecar') is True",
            "assert is_palindrome('hello') is False",
            "assert is_palindrome('') is True",
            "assert is_palindrome('A man, a plan, a canal: Panama') is True",
            "assert is_palindrome('No lemon, no melon') is True",
        ],
    ),
    Task(
        name="merge_intervals",
        difficulty="medium",
        entry_point="merge_intervals",
        prompt=(
            "Write a Python function `merge_intervals(intervals)` that takes a list of "
            "[start, end] integer intervals and returns a new list of non-overlapping "
            "intervals that cover all the input intervals, sorted by start. "
            "For example merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == "
            "[[1,6],[8,10],[15,18]]."
        ),
        checks=[
            "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]",
            "assert merge_intervals([[1,4],[4,5]]) == [[1,5]]",
            "assert merge_intervals([]) == []",
            "assert merge_intervals([[1,4],[0,4]]) == [[0,4]]",  # unsorted input
            "assert merge_intervals([[1,4],[2,3]]) == [[1,4]]",  # fully contained
        ],
    ),
    Task(
        name="parse_roman",
        difficulty="hard",
        entry_point="parse_roman",
        prompt=(
            "Write a Python function `parse_roman(s)` that converts a Roman numeral "
            "string to an integer. Support subtractive notation (IV=4, IX=9, XL=40, "
            "XC=90, CD=400, CM=900). Assume valid input in the range 1..3999."
        ),
        checks=[
            "assert parse_roman('III') == 3",
            "assert parse_roman('IV') == 4",
            "assert parse_roman('IX') == 9",
            "assert parse_roman('LVIII') == 58",
            "assert parse_roman('MCMXCIV') == 1994",       # subtractive chains
            "assert parse_roman('MMMCMXCIX') == 3999",      # max value, edge case
            "assert parse_roman('XLII') == 42",
            "assert parse_roman('CDXLIV') == 444",          # three subtractive pairs
        ],
    ),
]

# Index by name for convenience (e.g. tasks_by_name["parse_roman"]).
TASKS_BY_NAME = {t.name: t for t in TASKS}


# A single real HumanEval problem (HumanEval/0), hand-transcribed so we avoid a heavy
# `datasets` dependency. Used in notebook 04 to show that a standard benchmark plugs
# into the EXACT same {prompt, entry_point, checks} schema as our handmade tasks.
HUMANEVAL_0 = Task(
    name="humaneval/0:has_close_elements",
    difficulty="medium",
    entry_point="has_close_elements",
    prompt=(
        "Write a Python function `has_close_elements(numbers, threshold)` that returns "
        "True if in the given list of numbers, any two numbers are closer to each other "
        "than the given threshold, and False otherwise.\n"
        ">>> has_close_elements([1.0, 2.0, 3.0], 0.5) == False\n"
        ">>> has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True"
    ),
    checks=[
        "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.3) == True",
        "assert has_close_elements([1.0, 2.0, 3.9, 4.0, 5.0, 2.2], 0.05) == False",
        "assert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.95) == True",
        "assert has_close_elements([1.0, 2.0, 5.9, 4.0, 5.0], 0.8) == False",
        "assert has_close_elements([1.0, 2.0, 3.0, 4.0, 5.0, 2.0], 0.1) == True",
    ],
)


if __name__ == "__main__":
    for t in TASKS:
        print(f"{t.name:18s} [{t.difficulty:6s}] {len(t.checks)} checks")
    print(f"{HUMANEVAL_0.name:18s} [{HUMANEVAL_0.difficulty:6s}] {len(HUMANEVAL_0.checks)} checks")
