# Build a Coding RL Environment for LLMs — a hands-on tutorial

A guided, runnable tutorial that takes you from "I know a little RL" to building, from
scratch, a real reinforcement-learning **environment** for an LLM coding agent — and seeing
exactly how its rewards drive a policy update (GRPO), without needing a GPU.

You build every piece yourself: the `reset`/`step` contract, a sandbox that safely runs
model-written code, a dense reward from unit tests, a task distribution, a real `gpt-4o`
policy, a multi-turn agentic loop, and the bridge to training.

## What you'll end up understanding

- What an "RL environment" actually *is* (task distribution + dynamics + reward), and the
`reset()`/`step()` contract that defines it.
- Why LLMs are a peculiar RL setting (huge action space, single-step bandits, **verifiable**
rewards) and how that maps onto coding.
- Safe execution of untrusted, model-generated code (subprocess + timeout) — and where that
isolation stops.
- Reward design: dense vs sparse, format gates, and reward hacking.
- Multi-turn agentic episodes and why sequential credit assignment appears only there.
- **GRPO**: how a group of scored rollouts becomes advantages, the exact objective those
advantages feed (importance ratio, clipping, KL penalty), and the training loop that
ascends it until reward climbs — and why the *environment* (reward variance, task
difficulty) is the real lever, not the algorithm.



## Setup

Run these:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -U pip openai jupyter nbformat ipykernel
./.venv/bin/python -m ipykernel install --user --name rl-env-tutorial \
    --display-name "Python (rl-env-tutorial)"
```

Notebooks **05–07** make real OpenAI API calls (a handful of cents total). Set your key in
the shell **before** launching Jupyter so the notebooks can read it:

```bash
export OPENAI_API_KEY=sk-...        # the env reads this; it is never hardcoded
./.venv/bin/jupyter notebook        # or: jupyter lab
```

In the notebook UI, select the **Python (rl-env-tutorial)** kernel. Work through
`notebooks/` in order.

## The curriculum


| #   | Notebook            | You build / learn                                                                               | API?    |
| --- | ------------------- | ----------------------------------------------------------------------------------------------- | ------- |
| 00  | `00_rl_overview`    | RL for ML people; the env loop; a 15-line toy env; why LLM RL is weird                          | no      |
| 01  | `01_env_skeleton`   | the `reset()`/`step()` contract; rollouts with a mock policy                                    | no      |
| 02  | `02_sandbox`        | run untrusted code via subprocess + timeout; handle crashes/loops                               | no      |
| 03  | `03_reward`         | dense fraction-of-tests reward, format gate, reward hacking                                     | no      |
| 04  | `04_tasks`          | the task distribution; a real HumanEval problem in the same schema                              | no      |
| 05  | `05_real_policy`    | swap the mock for real `gpt-4o`; real rollouts + reward stats                                   | **yes** |
| 06  | `06_multiturn`      | agentic loop with test feedback; real state transitions                                         | **yes** |
| 07  | `07_grpo_bridge`    | sample a group, compute GRPO advantages (no gradients); why variance matters                    | **yes** |
| 08  | `08_grpo_objective` | the exact function GRPO maximizes: policy gradient → ratio → clip → KL; one ascent step by hand | no      |
| 09  | `09_training_loop`  | the full GRPO loop end-to-end on a toy policy; watch reward climb; hyperparameters named        | no      |




## Project layout

```
sandbox.py        # safe execution of model code (subprocess + timeout) -> RunResult
tasks.py          # the task distribution: 4 handmade tasks + one HumanEval problem
coding_env.py     # CodingEnv (bandit) + MultiTurnCodingEnv (agentic) + policies
build_notebooks.py# regenerates notebooks/ via nbformat (edit + re-run to tweak)
notebooks/        # 00..09, the tutorial itself
.venv/            # virtualenv with deps + registered kernel
```

The `.py` modules are the heavily-commented "answer key": notebooks 01–03 develop the ideas
and 04–07 import the consolidated versions. Read them alongside the notebooks.

## Self-checks (no notebook needed)

```bash
./.venv/bin/python sandbox.py      # correct / wrong / infinite-loop -> reward 1.0 / 0.0 / 0.0 (timeout)
./.venv/bin/python coding_env.py   # mock-policy rollout over all tasks
```



## Where to go next

Your `reset`/`step`/reward map directly onto real frameworks. To close the final
(training) gap for real: express this env in `[verifiers](https://github.com/willccbb/verifiers)`
or **TRL**, attach a small open model and a GRPO trainer on a GPU, and watch the reward curve
climb. The environment you built here is the part that stays.