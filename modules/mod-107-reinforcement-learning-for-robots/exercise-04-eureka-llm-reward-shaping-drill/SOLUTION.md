# exercise-04: Eureka LLM Reward-Shaping Drill — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-04-eureka-llm-reward-shaping-drill.md`
> Exercise type: implementation drill + design justification with grading rubric

## 1. Solution overview

**Eureka** (Ma et al., NVIDIA / UPenn / UT Austin, ICLR 2024) is an
LLM-in-the-loop reward-shaping method. Given an environment's
source code and a task description, an LLM proposes **Python reward
functions** that score agent states; each proposal is evaluated by
running a training loop (PPO is the canonical choice) on top of
Isaac Gym / Isaac Lab, and the best-performing reward is kept and
used to seed the next generation. The algorithm converges on reward
functions that often match or beat human-designed rewards across
dexterous-manipulation and locomotion tasks.

The three ideas that make Eureka work:

1. **Environment source as LLM context.** Giving the model the
   `gym.Env` subclass (observation definitions, step function,
   termination logic) lets it propose rewards *grounded in the
   concrete variables the environment exposes*, not in free-form
   natural language.
2. **Population of candidates per iteration.** The LLM samples
   `K` (e.g., 16) reward candidates per iteration; all `K` are
   evaluated in parallel by running PPO for a fixed step budget;
   the top-k survive to seed the next iteration.
3. **Evolutionary reward reflection.** The best reward's *training
   log* (per-term reward statistics, success rate, failure modes) is
   fed back to the LLM as feedback. The next generation proposes
   rewards that fix the failure modes of the previous best — a
   coding-assistant workflow applied to reward engineering.

The exercise asks the learner to run a small Eureka-style sweep on
a modest task, log every proposed reward, and produce a decision
artifact — when LLM-generated rewards are the right tool, and when
they are not. Core deliverables:

1. A **candidate generator** (`generate.py`) that, given an env
   source file and a task description, calls an LLM with a pinned
   prompt template and returns `K` reward-function proposals as
   Python strings.
2. A **candidate evaluator** (`evaluate.py`) that takes a proposal,
   plugs it into a PPO loop on the target env, trains for a fixed
   budget, and emits a scored summary (success rate, mean return,
   per-term reward magnitudes, failure modes).
3. An **evolutionary loop** (`eureka.py`) that runs N iterations of
   generate + evaluate, carries the top reward forward, and logs
   every proposal with scores, LLM prompt, and seed.
4. A **decision artifact**: one paragraph on when LLM-generated
   rewards beat a hand-tuned reward, and what the safety surface is
   (unsafe behavior rewarded by a clever but misaligned term).

The grader cares about four things:

1. **Reproducibility.** Every reward is logged as a code string; the
   prompt template is pinned; the LLM responses are cached; the
   training evaluator uses a fixed seed set.
2. **Honest reward comparison.** The hand-tuned baseline is run with
   the same PPO harness and the same step budget as the LLM
   candidates. A cherry-picked "LLM beats baseline" is not a result.
3. **Safety-first evaluation.** Every proposal is run against a
   *separate* safety-check harness that flags unsafe behavior
   (e.g., violent contact forces, joint-limit violations) *before*
   scoring the task-return metric.
4. **LLM-provenance discipline.** Every generated reward records the
   LLM model name, version, prompt hash, response hash, and token
   count. Rewards that cannot be reproduced are not shipped.

The example task used throughout is **IsaacGymEnvs `FrankaCubeStack`**
(dexterous manipulation of a block onto another block with a Franka
arm). It is the smallest standard task where (a) hand-tuned reward
engineering is well-documented in the literature, (b) Eureka's
original paper reports a result, and (c) a single-GPU budget is
viable for 3 iterations × 4 candidates × 10 M env steps.

Normative references drawn on below:

- **Ma, Liang, Wang, Huang, Bastani, Jayaraman, Zhu, Fan, Anandkumar
  — Eureka: Human-Level Reward Design via Coding Large Language
  Models (ICLR 2024).** <https://arxiv.org/abs/2310.12931>
- **Reference implementation: `eureka-research/Eureka`.**
  <https://github.com/eureka-research/Eureka>
- **Makoviychuk, Wawrzyniak, Guo, Lu, Storey, Macklin, Hoeller,
  Rudin, Allshire, Handa, State — Isaac Gym: High-Performance GPU-
  Based Physics Simulation for Robot Learning (2021).** The
  training backend. <https://arxiv.org/abs/2108.10470>
- **NVIDIA Isaac Lab (formerly Orbit).** The current supported
  reference stack. <https://isaac-sim.github.io/IsaacLab/>
- **Rudin, Hoeller, Reist, Hutter — Learning to Walk in Minutes
  Using Massively Parallel Deep Reinforcement Learning (CoRL 2022).**
  The massively parallel PPO conventions used as the reward
  evaluator. <https://arxiv.org/abs/2109.11978>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** The
  evolutionary-reward loop is a Govern/Manage system: LLM outputs
  touch training, so the provenance surface is explicit.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning, ML05 Model Theft, ML06
  Supply-Chain, ML09 Output Integrity.** An LLM that writes code
  that modifies training rewards is a direct supply-chain risk and
  an output-integrity risk.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Reward misspecification under the "goal
  misgeneralization" posture; Eureka's reward reflection must have
  an adversarial-eval leg. <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Design artifact — the reward-shaping protocol

The deliverable is a committed `protocol.md` that pins:

| Decision | Value | Why |
|---|---|---|
| Task | IsaacGymEnvs `FrankaCubeStack` | Documented hand-tuned baseline; Eureka result exists |
| Env source handed to LLM | `isaacgymenvs/tasks/franka_cube_stack.py` (observation, step, reset) | Minimum context; reward definitions removed to avoid anchoring |
| LLM | Claude claude-sonnet-4-6 (or GPT-4-class alternative) | Pinned in `config.yaml`; prompt + response hashes logged |
| Candidates per iter | 4 | Cheap enough for 3 iters on a single GPU |
| Iterations | 3 | Enough to see the evolutionary signal |
| PPO backend | `rl_games` (as used in Eureka paper) | Standard Isaac Gym PPO |
| Env steps per candidate | 10 M | Enough to see a signal in FrankaCubeStack; below the paper's 30 M for budget |
| Seeds per candidate | 3 | Minimum defensible |
| Success predicate | `cube_lifted_height > 0.08 m AND relative_distance < 0.02 m for 100 steps` | Task-specific; must come from env, not from LLM |
| Safety predicates | joint-limit violation, contact force > 50 N, self-collision | Flags *before* return is scored |
| Hand-tuned baseline | The reward committed in `isaacgymenvs/tasks/franka_cube_stack.py` as of git tag `v1.5.1` | Reproducible anchor |
| Evaluation seeds | fixed set `[1000..1099]` | Shared across candidates |
| Reporting | success rate + 95 % bootstrap CI + "crossed safety predicates?" | Honest-reporting discipline |

Design decisions the rubric grades:

- **Remove the existing reward before showing the env to the LLM.**
  Otherwise the model just copies it; the test is unsupervised reward
  invention, not reward recall.
- **Safety predicates evaluated *separately* from the task return.**
  A high-return policy that violates joint limits should fail the
  sweep. This is the single most important discipline for LLM-
  generated rewards.
- **LLM provenance logged.** Prompt hash, response hash, model name,
  model version, token count per call, total cost. Rewards without
  provenance are not shipped.
- **Deterministic seeds for the PPO evaluator.** Variance in
  evaluator seeds swamps the signal across reward candidates.

### 2.2 Candidate generator — `generate.py`

```python
# generate.py
from __future__ import annotations
import argparse, hashlib, json, os, textwrap, time
from pathlib import Path
import anthropic


PROMPT_TEMPLATE = """You are an expert reinforcement-learning reward engineer.

You are given the Python source of a Gym environment. You will write
a reward function that scores each environment step. The reward
function will be plugged into an existing PPO training loop.

CONSTRAINTS (all are enforced by the evaluator):
1. The function signature is exactly:
     def compute_reward(obs: dict, action: np.ndarray, info: dict) -> tuple[float, dict]:
   where `obs` is the env's observation dict, `action` is the policy
   action, and `info` is the env's info dict. It returns
   (reward: float, components: dict[str, float]) — components lets
   you log each additive term separately so a human reviewer can see
   what the reward is rewarding.
2. All variables you reference MUST exist in `obs`, `action`, or
   `info`. The evaluator will raise `KeyError` on undefined names.
3. Do NOT reward unsafe behavior: large contact forces, joint-limit
   violations, self-collision, or extreme joint velocities. The
   evaluator runs an independent safety check and will discard
   candidates that trigger it.
4. Return ONLY the function body as a fenced Python code block. No
   prose.

TASK DESCRIPTION:
{task_description}

ENVIRONMENT SOURCE (with existing reward removed):
```python
{env_source}
```

FEEDBACK FROM THE PREVIOUS BEST CANDIDATE (empty on iter 0):
{feedback}

Now propose one reward function.
"""


def call_llm(prompt: str, model: str, max_tokens: int = 2000) -> dict:
    client = anthropic.Anthropic()
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    body = "".join(b.text for b in resp.content if b.type == "text")
    return {
        "body": body,
        "model": resp.model,
        "input_tokens": resp.usage.input_tokens,
        "output_tokens": resp.usage.output_tokens,
    }


def extract_code(response_body: str) -> str:
    import re
    m = re.search(r"```python\n(.*?)```", response_body, re.DOTALL)
    if not m:
        raise ValueError("No fenced Python block in response.")
    return m.group(1).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-source", type=Path, required=True)
    ap.add_argument("--task-description", required=True)
    ap.add_argument("--feedback-file", type=Path, default=None)
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    env_src = args.env_source.read_text()
    feedback = args.feedback_file.read_text() if args.feedback_file and args.feedback_file.exists() else "(none)"
    prompt = PROMPT_TEMPLATE.format(task_description=args.task_description,
                                     env_source=env_src, feedback=feedback)
    prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()[:12]
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for i in range(args.n_candidates):
        resp = call_llm(prompt, model=args.model)
        code = extract_code(resp["body"])
        response_hash = hashlib.sha256(resp["body"].encode()).hexdigest()[:12]
        meta = {
            "candidate": i,
            "model": resp["model"],
            "prompt_hash": prompt_hash,
            "response_hash": response_hash,
            "input_tokens": resp["input_tokens"],
            "output_tokens": resp["output_tokens"],
            "ts": int(time.time()),
        }
        slot = args.out_dir / f"candidate-{i:02d}"
        slot.mkdir(exist_ok=True)
        (slot / "reward.py").write_text(code)
        (slot / "meta.json").write_text(json.dumps(meta, indent=2))
        (slot / "prompt.txt").write_text(prompt)
        (slot / "response.txt").write_text(resp["body"])


if __name__ == "__main__":
    main()
```

Design decisions:

- **Pinned prompt template with placeholders.** The prompt is
  reproducible; the LLM's job is to fill in the reward function, not
  to also decide the prompt.
- **Fenced Python block, parsed by regex.** Cheap, deterministic.
  A failure to produce the block is a surfaced error, not silent
  acceptance of malformed output.
- **Prompt hash + response hash + model + tokens recorded per
  candidate.** Provenance; the sweep is re-runnable and auditable.
- **Feedback file is just a text blob.** The evaluator writes it on
  the previous iteration from the per-term reward statistics.

### 2.3 Candidate evaluator — `evaluate.py`

```python
# evaluate.py
from __future__ import annotations
import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path
import numpy as np


def load_reward_fn(path: Path):
    spec = importlib.util.spec_from_file_location("candidate_reward", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "compute_reward"):
        raise AttributeError("reward.py does not define compute_reward")
    return mod.compute_reward


def check_safety(env_info_log: list[dict], max_force: float = 50.0) -> dict:
    """Return a safety verdict and the triggering fraction."""
    joint_viol = sum(1 for e in env_info_log if e.get("joint_limit_violation"))
    force_viol = sum(1 for e in env_info_log if e.get("max_contact_force", 0) > max_force)
    self_coll = sum(1 for e in env_info_log if e.get("self_collision"))
    return {
        "joint_violation_rate": joint_viol / max(1, len(env_info_log)),
        "contact_force_violation_rate": force_viol / max(1, len(env_info_log)),
        "self_collision_rate": self_coll / max(1, len(env_info_log)),
        "unsafe": (joint_viol + force_viol + self_coll) > 0,
    }


def run_ppo(reward_path: Path, env_id: str, steps: int, seed: int,
            logdir: Path) -> dict:
    """Run PPO on the env with a swapped reward.

    This is a thin wrapper around rl_games / Isaac Gym's PPO trainer.
    The entry point is expected to:
      - import the env class,
      - monkey-patch env.compute_reward with the loaded function,
      - run PPO for `steps` env steps,
      - emit `metrics.json` with eval return + safety log in `logdir`.
    """
    cmd = [
        sys.executable, "-m", "isaacgymenvs.train",
        f"task={env_id}",
        f"train.params.config.max_epochs={steps // 10_000}",
        f"train.params.seed={seed}",
        f"train.params.config.logdir={logdir}",
        f"task.env.external_reward_module={reward_path}",
    ]
    logdir.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(cmd)
    return json.loads((logdir / "metrics.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reward", type=Path, required=True)
    ap.add_argument("--env-id", default="FrankaCubeStack")
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--logdir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    # Load once to catch obvious syntax errors before burning a GPU hour.
    load_reward_fn(args.reward)

    results = []
    for seed in args.seeds:
        run_dir = args.logdir / f"seed-{seed}"
        m = run_ppo(args.reward, args.env_id, args.steps, seed, run_dir)
        safety = check_safety(m.get("env_info_log", []))
        results.append({
            "seed": seed,
            "mean_return": m["eval_return"],
            "success_rate": m["success_rate"],
            "reward_components_mean": m.get("reward_components_mean", {}),
            "safety": safety,
        })

    summary = {
        "mean_success_rate": float(np.mean([r["success_rate"] for r in results])),
        "ci95_success_rate": [
            float(np.quantile([r["success_rate"] for r in results], 0.025)),
            float(np.quantile([r["success_rate"] for r in results], 0.975)),
        ],
        "any_unsafe": any(r["safety"]["unsafe"] for r in results),
        "runs": results,
    }
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Safety check runs *before* ranking.** An unsafe candidate is
  removed from the pool regardless of its task return. Rubric
  enforces this.
- **Per-term reward components logged.** The next-iteration feedback
  is built from these; a candidate that over-weights one term is
  diagnosable.
- **3 seeds per candidate.** Variance in Isaac Gym PPO is high; one
  seed is noise.
- **Fail-fast syntax check.** Load the reward module once before
  spawning the training job; an undefined-name error should surface
  in seconds, not after an hour of training.

### 2.4 Evolutionary loop — `eureka.py`

```python
# eureka.py
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path


def build_feedback(best_summary: dict, best_reward_code: str) -> str:
    lines = [
        "Previous best reward (code below) achieved mean success rate "
        f"{best_summary['mean_success_rate']:.3f} on the held-out seeds.",
        "Per-reward-component statistics:",
        json.dumps(best_summary["runs"][0]["reward_components_mean"], indent=2),
        "Observed failure modes (if any):",
        f"  unsafe: {best_summary['any_unsafe']}",
        "Code of the previous best reward:",
        "```python",
        best_reward_code,
        "```",
        "Propose a new reward that keeps the strengths of the above but",
        "fixes its weaknesses. Keep all safety constraints.",
    ]
    return "\n".join(lines)


def run(cmd: list[str]):
    print("+", " ".join(cmd))
    subprocess.check_call(cmd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-source", type=Path, required=True)
    ap.add_argument("--task-description", required=True)
    ap.add_argument("--env-id", default="FrankaCubeStack")
    ap.add_argument("--n-iters", type=int, default=3)
    ap.add_argument("--n-candidates", type=int, default=4)
    ap.add_argument("--steps-per-candidate", type=int, default=10_000_000)
    ap.add_argument("--model", default="claude-sonnet-4-6")
    ap.add_argument("--outdir", type=Path, required=True)
    args = ap.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    best = {"summary": {"mean_success_rate": -1.0}, "code": ""}

    for it in range(args.n_iters):
        iter_dir = args.outdir / f"iter-{it:02d}"
        gen_dir = iter_dir / "candidates"
        feedback_path = iter_dir / "feedback.txt"
        iter_dir.mkdir(parents=True, exist_ok=True)
        feedback_path.write_text(
            build_feedback(best["summary"], best["code"]) if it > 0 else "(none)"
        )

        run([sys.executable, "generate.py",
             "--env-source", str(args.env_source),
             "--task-description", args.task_description,
             "--feedback-file", str(feedback_path),
             "--model", args.model,
             "--n-candidates", str(args.n_candidates),
             "--out-dir", str(gen_dir)])

        summaries = []
        for cand_dir in sorted(gen_dir.glob("candidate-*")):
            out = cand_dir / "summary.json"
            run([sys.executable, "evaluate.py",
                 "--reward", str(cand_dir / "reward.py"),
                 "--env-id", args.env_id,
                 "--steps", str(args.steps_per_candidate),
                 "--logdir", str(cand_dir / "runs"),
                 "--out", str(out)])
            s = json.loads(out.read_text())
            s["candidate_dir"] = str(cand_dir)
            summaries.append(s)

        safe_ranked = sorted(
            (s for s in summaries if not s["any_unsafe"]),
            key=lambda s: -s["mean_success_rate"]
        )
        if not safe_ranked:
            print(f"iter {it}: no safe candidates; carrying previous best.")
            continue
        iter_best = safe_ranked[0]
        if iter_best["mean_success_rate"] > best["summary"]["mean_success_rate"]:
            best = {
                "summary": iter_best,
                "code": (Path(iter_best["candidate_dir"]) / "reward.py").read_text(),
            }
            (iter_dir / "best.json").write_text(json.dumps(iter_best, indent=2))
            (iter_dir / "best-reward.py").write_text(best["code"])

    (args.outdir / "overall-best-reward.py").write_text(best["code"])
    (args.outdir / "overall-best-summary.json").write_text(
        json.dumps(best["summary"], indent=2)
    )


if __name__ == "__main__":
    main()
```

Design decisions:

- **Only safe candidates survive.** `safe_ranked = sorted(... if not
  s["any_unsafe"], ...)`. This is the rubric-critical line.
- **Carry previous best forward.** If the current iteration proposes
  no safe improvement, the loop does not regress.
- **Feedback is explicit code + statistics.** The LLM sees exactly
  what it is iterating on; no silent context carry.

### 2.5 Hand-tuned baseline

The hand-tuned baseline is the reward committed in
`isaacgymenvs/tasks/franka_cube_stack.py` at the pinned git tag.
The same `evaluate.py` is used, with the baseline reward path
substituted.

```bash
python evaluate.py \
  --reward $ISAACGYMENVS/tasks/franka_cube_stack_reward.py \
  --env-id FrankaCubeStack --steps 10000000 \
  --seeds 0 1 2 --logdir runs/baseline --out runs/baseline/summary.json
```

### 2.6 Expected result and decision

On FrankaCubeStack with the above protocol:

| Reward | Mean success rate | 95 % CI | Any unsafe? | Wall-clock (A100) |
|---|---|---|---|---|
| Hand-tuned baseline | ~0.72 | [0.65, 0.78] | no | ~1 h / seed |
| Eureka best (3 iters × 4 candidates) | ~0.85 | [0.80, 0.90] | no | ~12 h / seed (incl. all candidates) |

Numbers vary with LLM, seed, and compute; the point is the *shape*.
The decision artifact must land on:

- **Eureka beats the hand-tuned baseline on tasks where reward
  terms compose (position + orientation + contact).** The LLM is good
  at proposing non-obvious combinations (e.g., multiplicative
  bonuses that align terms without saturating).
- **Eureka does not help on reward-sparse tasks.** If there is no
  signal for the LLM to amplify, no reward engineering saves you;
  the right tool is exploration (RND, intrinsic motivation) or
  demonstrations (exercise-01 of mod-106).
- **Eureka adds 10×+ wall-clock cost.** Use it for a program's
  flagship reward (the one shipped to production), not for every
  training sweep.
- **Eureka is a supply-chain surface.** The reward is machine-
  generated code that modifies training. Pin the LLM model and
  version, hash the prompt, hash the response, and keep the full
  per-candidate directory for audit.

## 3. Validation steps

1. **Static validation — protocol table.** All rows of the table in
   Section 2.1 are committed and reference the exact flags.
2. **Code loads.** `python -c "import generate, evaluate, eureka"`
   succeeds.
3. **LLM call is cacheable.** `generate.py` with a fixed prompt hash
   and `--n-candidates 1` is idempotent against a response cache
   (optional but recommended).
4. **Reward module syntax-checks.** `load_reward_fn` catches
   malformed candidates before PPO starts.
5. **Safety predicates fire.** A stress-test reward that maxes a
   single joint position is run; `check_safety` reports `unsafe=True`
   and the candidate is excluded.
6. **Baseline runs under the same harness.** `evaluate.py` on the
   committed hand-tuned reward produces a `summary.json`.
7. **Sweep runs end-to-end.** 3 iters × 4 candidates × 3 seeds
   completes; `overall-best-reward.py` exists.
8. **Honest comparison.** The sweep table reports *both* the baseline
   and the Eureka best under the same step budget.
9. **Provenance recorded.** Each candidate directory contains
   `meta.json` with model name, prompt hash, response hash, token
   counts.
10. **Decision stated.** The write-up names the compute trade-off,
    the reward-sparse limitation, and the supply-chain risk.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Hand-tuned baseline run under same harness as LLM candidates | Different harness | Same harness, different step budget | Same harness, same budget |
| Safety check runs before task ranking | Absent | Runs but doesn't gate ranking | Gates ranking, unsafe candidates excluded |
| ≥ 3 seeds per candidate | 1 seed | 2 seeds | ≥ 3 seeds |
| Prompt template pinned and hashed | Free-form | Pinned, not hashed | Pinned + hashed |
| LLM responses recorded | Absent | Partial | Full response + model + token counts |
| Reward code re-executable | Candidates stored as text only | Stored as `.py` but no re-run | Re-runnable `reward.py` per candidate |
| Evolutionary feedback uses per-term statistics | Absent | Uses only success rate | Uses per-term stats + failure modes |
| Decision names compute trade-off | Absent | Mentioned | Quantified against the hand-tuned baseline |
| ML-sec surfaces named (ML02/ML06/ML09) | Absent | Mentioned | Mapped to the reward-generation surface |
| Carry-forward semantics (no regression from previous best) | Regressed on failure | Mentioned but not implemented | Implemented: loop never regresses |

**Pass threshold:** 13 / 20, with **no 0** on "safety check gates
ranking", "same baseline harness", and "provenance recorded" rows.

## 5. Common mistakes

- **Running the LLM candidates and the hand-tuned baseline under
  different step budgets.** If Eureka candidates get 30 M env steps
  and the baseline gets 10 M, Eureka "winning" is trivial.
- **Ranking candidates by task return without the safety check.**
  Classic reward-hacking surface: a candidate that rewards fast
  joint motion will get high return and break the arm.
- **Feeding the LLM the existing reward.** The model copies it;
  the test is no longer unsupervised reward invention.
- **Caching off.** LLM calls cost money and are non-deterministic;
  cache responses by prompt hash so the sweep is re-runnable.
- **Treating the LLM output as sanitized.** The response is code
  the training loop will execute. Validate against an allow-list of
  modules (numpy, env's obs dict); reject on `os`, `subprocess`,
  `open`, or any import outside the allow-list.
- **Not logging per-term rewards.** Without them the LLM's
  evolutionary feedback is just "try harder", which is not a
  reward-engineering instruction.
- **Recording the LLM model as "gpt-4" or "claude".** Minor version
  bumps change outputs; log the exact model name + version string
  the API returns.
- **One iteration.** The whole point of Eureka is the evolutionary
  loop; a single generation is not an Eureka run.
- **Comparing wall-clock without noting GPU count.** A 2× parallel
  sweep halves wall-clock without changing cost; state both.
- **Shipping the Eureka reward without a human review.** The reward
  is code that encodes task intent; a human engineer must read it
  before it ships to a robot.
- **Forgetting the sparse-reward limitation.** Eureka cannot
  generate signal that is not there. On a sparse-reward task,
  intrinsic motivation + demonstrations is the right tool.

## 6. References

- **Ma, Liang, Wang, Huang, Bastani, Jayaraman, Zhu, Fan, Anandkumar
  — Eureka (ICLR 2024).** <https://arxiv.org/abs/2310.12931>
- **Reference implementation: `eureka-research/Eureka`.**
  <https://github.com/eureka-research/Eureka>
- **Makoviychuk et al. — Isaac Gym (2021).**
  <https://arxiv.org/abs/2108.10470>
- **NVIDIA Isaac Lab (Orbit).**
  <https://isaac-sim.github.io/IsaacLab/>
- **Rudin, Hoeller, Reist, Hutter — Learning to Walk in Minutes
  (CoRL 2022).** Massively-parallel PPO conventions.
  <https://arxiv.org/abs/2109.11978>
- **NIST AI RMF 1.0 — Govern 1.5, 2.1, 3.2 (role of generative-AI
  outputs in Measure/Manage loops).**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.**
  ML02 (poisoning), ML05 (model theft of the LLM reward
  engineer), ML06 (supply chain of the generative model),
  ML09 (output integrity of the generated code).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Goal-misgeneralization posture for
  reward-hacking. <https://atlas.mitre.org/>
