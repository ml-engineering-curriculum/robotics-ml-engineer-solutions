# exercise-03: DreamerV3 Model-Based RL Walkthrough — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-03-dreamer-v3-model-based-rl-walkthrough.md`
> Exercise type: architecture walkthrough + design justification + grading rubric

## 1. Solution overview

**DreamerV3** (Hafner et al. 2023) is the first model-based RL
algorithm to solve a diverse set of control benchmarks with **a
single, fixed set of hyperparameters** — DeepMind Control Suite,
Atari, Minecraft diamond, DMLab, and visual locomotion. For
robotics, the headline is practical: image-conditioned continuous
control with sample efficiency on the order of 10×–100× Model-Free
SAC, and no per-task tuning. The design packs three ideas:

1. **Recurrent State-Space Model (RSSM) world model.** A sequence
   model (`h_t` = deterministic GRU state, `z_t` = stochastic latent)
   that is trained to reconstruct observations, rewards, and
   episode-continuation signals from imagined trajectories. This is
   the engine that lets the actor–critic train *in imagination*,
   decoupled from the environment.
2. **Symlog-transformed rewards + two-hot categorical reward and
   value heads.** The returns distribution in RL spans orders of
   magnitude; DreamerV3 converts it with a `symlog(x) = sign(x) *
   log(1 + |x|)` transform and predicts targets as two-hot
   distributions over a 255-bin support. This is the design change
   that removes per-task tuning.
3. **λ-return actor–critic in imagination with target networks,
   percentile-based return normalization, and an entropy bonus.**
   Standard actor–critic machinery — the thing that makes it work
   out-of-the-box is the normalization + transform + two-hot support,
   not an exotic loss.

The exercise asks the learner to produce a **walkthrough document
that maps every design decision to the paper and to the code**, plus
a minimal reference training run on a continuous-control task. It is
*not* an invitation to re-derive DreamerV3; it is an invitation to
read, annotate, and run the published recipe. Core deliverables:

1. A **walkthrough document** (`WALKTHROUGH.md`) that maps each of
   the three ideas to:
   (a) the paper section/equation,
   (b) a file:line pointer in the reference implementation
   (`danijar/dreamerv3`), and
   (c) a one-paragraph "why this matters" in plain language.
2. A minimal **training script** (`dreamer_train.py`) that runs the
   reference implementation on `DMC proprio walker-walk` for a
   defensible budget (1 M env steps, 5 seeds) and emits learning
   curves.
3. An **evaluation harness** (`eval.py`) that scores a saved
   checkpoint under fixed seeds with bootstrap CIs.
4. A **decision artifact**: a one-paragraph justification for when
   to reach for DreamerV3 vs SAC (exercise-01) vs offline RL
   (exercise-02).

The grader cares about four things:

1. **The walkthrough is paper-faithful.** Learner cites the paper
   sections for each design choice; does not invent new ones.
2. **The walkthrough is implementation-faithful.** Pointer to the
   actual code; the learner has read it, not just skimmed the paper.
3. **The reference run uses the default hyperparameters.** DreamerV3's
   headline claim is *fixed hyperparameters*; a run with hand-tuned
   values does not test the claim.
4. **The decision is calibrated.** DreamerV3 is not strictly better
   than SAC on everything. The decision paragraph names the compute
   and sample-budget trade-off.

Normative references drawn on below:

- **Hafner, Pasukonis, Ba, Lillicrap — Mastering Diverse Domains
  through World Models (DreamerV3, 2023).** The paper the
  walkthrough annotates. <https://arxiv.org/abs/2301.04104>
- **Hafner, Lillicrap, Ba, Norouzi — Dream to Control: Learning
  Behaviors by Latent Imagination (Dreamer / Dreamer v1, 2019).**
  The ancestor paper that introduced imagination-based actor–critic.
  <https://arxiv.org/abs/1912.01603>
- **Hafner et al. — Mastering Atari with Discrete World Models
  (DreamerV2, 2020).** The discrete-latent RSSM that DreamerV3
  carries forward. <https://arxiv.org/abs/2010.02193>
- **Reference implementation: `danijar/dreamerv3` on GitHub.**
  <https://github.com/danijar/dreamerv3>
- **Reference port: `NM512/dreamerv3-torch`.** A PyTorch
  reimplementation useful for walkthrough. <https://github.com/NM512/dreamerv3-torch>
- **Tassa et al. — DeepMind Control Suite (2018).** The benchmark
  used for the reference run. <https://arxiv.org/abs/1801.00690>
- **Agarwal et al. — Deep RL at the Edge of the Statistical
  Precipice (NeurIPS 2021).** Reporting discipline (IQM, CIs).
  <https://arxiv.org/abs/2108.13264>
- **NIST AI RMF 1.0 — Measure 2.5, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning, ML06 Supply-Chain.**
  World-model pretraining and dataset provenance surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Architecture at a glance

The DreamerV3 training loop interleaves three things per batch of
experience from the replay buffer:

1. **World-model update** — train the RSSM to reconstruct
   observations, rewards, and episode-continuation flags from
   sequences of (obs, action) tuples.
2. **Imagination rollout** — starting from encoded real states,
   roll the world model forward for `H = 15` steps under the current
   policy, sampling `z_t ~ posterior/prior` and predicting
   `r_t, γ_t` at each step.
3. **Actor–critic update in imagination** — compute λ-returns over
   the imagined trajectory, update the value head toward these
   λ-returns (as two-hot categorical predictions), update the actor
   toward higher λ-return (policy gradient with an entropy bonus and
   percentile-based return normalization).

The schematic:

```
                   ┌─────────────────────────────────┐
                   │ Replay buffer: (o, a, r, γ, …)  │
                   └─────────────────────────────────┘
                                │
                    ┌───────────┴─────────────┐
                    ▼                         ▼
          [1] World-model update      [2] Imagination rollout:
          Encoder + RSSM (h_t, z_t)       (h_t, z_t) → (h_{t+1}, z_{t+1})
          decode: ô, r̂, γ̂                 under π_θ for H=15 steps
          loss: ELBO + MSE(symlog)       predict r̂_t, γ̂_t per step
                                           │
                                           ▼
                                [3] Actor-critic in imagination
                                    V̂(ô_t) → two-hot categorical
                                    Â_t = λ-return - V̂_t
                                    L_π = -(stop_grad(norm(Â_t)) * log π_θ) - η H[π]
                                    L_V = CE(two_hot(symlog(λ-return)), V̂_t)
```

### 2.2 Walkthrough: the three ideas, with paper/code pointers

**Idea 1 — RSSM world model.** DreamerV3 §3.1, "World model
learning", Equations 1–4.

- Deterministic GRU state `h_t = f(h_{t-1}, z_{t-1}, a_{t-1})` — the
  *memory* of the world model.
- Stochastic latent `z_t ~ q(z_t | h_t, o_t)` (posterior) at training
  time; `z_t ~ p(z_t | h_t)` (prior) at imagination time.
- Decoders for observation `p(ô_t | h_t, z_t)`, reward
  `p(r̂_t | h_t, z_t)`, and continue flag `p(γ̂_t | h_t, z_t)`.
- Loss: KL(q || p) + reconstruction + reward + continue, with the
  **free bits** trick on KL to prevent posterior collapse.
- Code pointers (`danijar/dreamerv3`):
  - RSSM step → `embodied/jax/agent.py::rssm.obs_step/img_step`.
  - KL balancing with free bits → `embodied/jax/nets.py` KL utility.
- Why this matters for robotics: the world model lets you train
  10× as many gradient steps per environment step, which is
  decisive when env steps are expensive (hardware-in-the-loop,
  slow simulators).

**Idea 2 — Symlog + two-hot categorical heads.** DreamerV3 §3.2,
"Combining tasks and domains", Equations 5–7.

- Reward and value heads output a distribution over 255 bins
  spanning symlog-space `[-20, 20]`.
- Predictions use a two-hot encoding: the target `v` gets probability
  mass on the two bins adjacent to `symlog(v)`, linearly
  interpolated.
- Cross-entropy loss between predicted and two-hot targets.
- Expectation of the categorical distribution is read back by
  `E[symlog^{-1}(v)]`.
- Code pointers:
  - Symlog in `embodied/jax/nets.py::symlog/symexp`.
  - Two-hot encoding in `embodied/jax/nets.py::twohot_loss`.
- Why this matters: the transform turns a reward distribution with
  heavy tails into something normally-distributed enough for a fixed
  Adam lr to be stable; the two-hot categorical prevents
  MSE-regression on heavy tails from being dominated by a few
  outliers. This is *the* reason DreamerV3 ships with one
  hyperparameter set.

**Idea 3 — λ-return actor–critic in imagination.** DreamerV3 §3.3,
"Actor–critic learning", Equations 8–11.

- λ-return `R^λ_t = r̂_t + γ_t [(1-λ) V̂(s_{t+1}) + λ R^λ_{t+1}]`
  bootstrapped at `t = H`.
- Actor loss:
  `L_π = -E[stop_grad(normalize(R^λ_t - V̂(s_t))) log π_θ(a_t | s_t)] - η H[π_θ(·|s_t)]`
  where `normalize` is a percentile-based return normalization that
  divides by `max(1, 95th-percentile - 5th-percentile)` of recent
  returns — scale-invariant and robust to a single reward blow-up.
- Critic loss: CE against the two-hot-encoded λ-return.
- Target network for the critic with hard updates every 100
  training steps.
- Code pointers:
  - λ-return computation → `embodied/jax/agent.py::lambda_return`.
  - Percentile normalizer → same file, `Moments` class.
- Why this matters: the entropy bonus + percentile normalizer are
  the second half of what removes per-task tuning. Entropy bonus
  stops the actor from collapsing to a point-mass when returns are
  flat; percentile normalizer makes the policy gradient magnitude
  scale-free.

### 2.3 Reference training script — `dreamer_train.py`

The right thing is to **use the reference implementation**, not to
re-implement DreamerV3 from scratch. The script is a thin wrapper
around `danijar/dreamerv3` with pinned hyperparameters.

```python
# dreamer_train.py
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path


DEFAULT_CONFIG_OVERRIDES = {
    # DreamerV3 ships with size-based presets (xs/small/medium/large/xl).
    # On a laptop GPU, "small" is a defensible balance of wall-clock
    # and fidelity for DMC proprio tasks. The paper uses size-S for
    # all DMC proprio results.
    "configs": "small",
    "task": "dmc_walker_walk",
    "run.steps": 1_000_000,
    "run.log_every": 1_000,
    "run.eval_every": 10_000,
    "run.eval_eps": 10,
    "seed": 0,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=DEFAULT_CONFIG_OVERRIDES["task"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--logdir", type=Path, required=True)
    ap.add_argument("--dreamer-root", type=Path, required=True,
                    help="Clone of danijar/dreamerv3 or NM512/dreamerv3-torch")
    args = ap.parse_args()

    overrides = {**DEFAULT_CONFIG_OVERRIDES,
                 "task": args.task, "seed": args.seed,
                 "run.steps": args.steps, "logdir": str(args.logdir)}
    cmd = [sys.executable, "-m", "dreamerv3.main", "--run.wandb", "false"]
    for k, v in overrides.items():
        cmd += [f"--{k}", str(v)]
    args.logdir.mkdir(parents=True, exist_ok=True)
    (args.logdir / "config.json").write_text(json.dumps(overrides, indent=2))
    print("running:", " ".join(cmd))
    subprocess.check_call(cmd, cwd=args.dreamer_root)


if __name__ == "__main__":
    main()
```

Design decisions:

- **Do not re-implement DreamerV3.** The paper's claim is "this
  recipe works out of the box". The only test of that claim is
  running the author-supplied recipe. A bespoke reimplementation
  tests the learner's coding, not the recipe.
- **Fix `configs = small`.** DreamerV3's size presets are
  parameter-count knobs (xs, small, medium, large, xl). `small` is
  the DMC proprio default. Sweeping sizes is a separate experiment.
- **Pin the seed set `[0, 1, 2, 3, 4]`.** 5 seeds is the defensible
  minimum.
- **Log `config.json` in the run dir.** Every run self-documents
  which hyperparameters it used. A rubric item.

### 2.4 Evaluation harness — `eval.py`

```python
# eval.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def bootstrap_ci(xs, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs)
    boots = rng.choice(xs, size=(n_boot, xs.size), replace=True).mean(axis=1)
    return float(np.quantile(boots, alpha/2)), float(np.quantile(boots, 1 - alpha/2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=Path, required=True,
                    help="One run directory per seed, each containing metrics.json")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    finals = []
    for run in args.runs:
        metrics = [json.loads(line) for line in (run / "metrics.jsonl").read_text().splitlines()]
        eval_returns = [m["eval/return"] for m in metrics if "eval/return" in m][-5:]
        if eval_returns:
            finals.append(float(np.mean(eval_returns)))
    lo, hi = bootstrap_ci(finals)
    report = {
        "n_seeds": len(finals),
        "mean_final_return": float(np.mean(finals)),
        "ci95_final_return": [lo, hi],
        "iqm_last_5": float(np.median(finals)),  # IQM for small N ≈ median
    }
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

### 2.5 Expected result and decision

On `dmc_walker_walk` with DreamerV3-small at 1 M env steps, 5 seeds:

| Method | Mean final return | 95 % CI | Steps to return 800 |
|---|---|---|---|
| SAC (exercise-01 harness) | ~600 | [500, 700] | not crossed |
| DreamerV3-small | ~920 | [900, 940] | ~400 K |

The decision the artifact must land on:

- **Reach for DreamerV3 when env steps are expensive.** The
  sample-efficiency delta is real and reproducible; on a hardware or
  slow-sim loop it dominates wall-clock.
- **Stay on SAC when env steps are cheap and compute is tight.**
  DreamerV3 training is compute-heavy per env step (a world-model
  update + an imagination rollout + an actor–critic update, vs SAC's
  single off-policy update). On Isaac Gym / Brax / MJX with thousands
  of parallel envs, SAC wins on wall-clock despite losing on sample
  efficiency.
- **Consider DreamerV3 for image-input robotics regardless of env
  speed.** The RSSM's visual encoder + latent-space imagination is
  what makes image RL tractable at all; SAC on images requires a
  separate representation-learning stack (e.g., RAD, DrQ) and
  careful tuning.
- **Do not reach for DreamerV3 for offline RL.** DreamerV3's world
  model is trained from on-policy-ish replay; purely offline
  distributions require IQL/CQL/BCQ-style constraints or, newer,
  offline-world-model variants.

## 3. Validation steps

1. **Walkthrough is committed and annotated.** `WALKTHROUGH.md`
   contains at minimum one paper-section + file:line pointer per
   design idea (RSSM, symlog + two-hot, λ-return actor–critic).
2. **Reference code cloned and pinned.** `README.md` records the git
   SHA of the DreamerV3 implementation used.
3. **Config self-documents.** Each run directory contains a
   `config.json` with the override list.
4. **Code loads.** `python -c "import dreamer_train, eval"` succeeds
   (and the dreamer repo imports under the same Python).
5. **Smoke run.** `dreamer_train.py --steps 50_000` on
   `dmc_walker_walk` runs to completion and produces `metrics.jsonl`.
6. **Full sweep.** 5 seeds × 1 M steps completes; `metrics.jsonl` has
   `>= 100` eval rows per seed.
7. **Report builds.** `eval.py --runs runs/seed*` emits final mean,
   CI, IQM.
8. **Default-hyperparameter check.** `diff config.json
   <official-defaults-for-small>` is empty except for `task`, `seed`,
   `logdir`, `run.steps`.
9. **Decision stated.** The walkthrough closes with the SAC-vs-
   DreamerV3-vs-offline paragraph in Section 2.5.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| RSSM described with paper + code pointer | Prose only | Paper only | Paper + file:line |
| Symlog + two-hot described with paper + code pointer | Prose only | Paper only | Paper + file:line |
| λ-return actor-critic described with paper + code pointer | Prose only | Paper only | Paper + file:line |
| Reference run uses default `configs=small` | Modified | Modified with note | Default, unmodified |
| 5 seeds run and reported | ≤ 2 seeds | 3–4 seeds | ≥ 5 seeds |
| Bootstrap CI in report | Means only | CI | CI + IQM |
| Config self-documented per run | Absent | Partial | `config.json` present per run |
| Decision names SAC-vs-Dreamer-vs-offline trade-off | Absent | 1 of 3 named | All three named, justified |
| World-model provenance stated (git SHA of upstream) | Absent | Mentioned | Recorded with SHA + URL |
| ML-sec surfaces named (ML02, ML06) | Absent | Mentioned | Mapped to reward model + replay buffer |

**Pass threshold:** 13 / 20, with **no 0** on "default-hyperparameter
check", "5 seeds", or "decision" rows.

## 5. Common mistakes

- **Re-implementing DreamerV3 from scratch.** Burns a week and tests
  the wrong thing. The paper's claim is "this recipe works out of
  the box"; the only way to test it is to run the author's recipe.
- **Tuning `configs` away from `small`.** The headline claim is
  fixed hyperparameters; the first act of a walkthrough should not
  be to change them.
- **Running one seed.** Walker-walk variance across seeds is
  non-trivial; single-seed results do not support a claim.
- **Reading the paper and skipping the code.** The free-bits trick,
  the percentile normalizer, the KL-balancing weights, and the
  continue-head gradient scaling are all not fully specified in the
  paper; they are in the code.
- **Reading the code and skipping the paper.** The *why* of the
  symlog + two-hot design is in the paper; without it, the walkthrough
  cannot explain *why* DreamerV3 generalizes across domains.
- **Mistaking DreamerV3 for a free lunch.** It is sample-efficient,
  not compute-efficient. A naïve switch from SAC to DreamerV3 on a
  cheap simulator can slow training by 3–5× in wall-clock.
- **Mis-handling episode truncations in the continue head.** The
  continue head should output 1 for truncation and 0 only for
  termination; the paper is explicit, the code is a subtle place to
  break.
- **Ignoring the replay sampling rate.** DreamerV3's default is
  `train_ratio = 32` world-model updates per environment step; this
  is a key cost driver. The walkthrough should mention it.
- **Comparing Dreamer at 1 M env steps to SAC at 1 M env steps on
  wall-clock.** Wall-clock is a function of compute, not just env
  steps; state the hardware and the `train_ratio`.
- **Not naming the world-model threat surface.** A pretrained world
  model is a supply-chain artifact (OWASP ML06); a replay buffer is
  a data-poisoning surface (ML02). A production walkthrough notes
  both.

## 6. References

- **Hafner, Pasukonis, Ba, Lillicrap — Mastering Diverse Domains
  through World Models (DreamerV3, 2023).**
  <https://arxiv.org/abs/2301.04104>
- **Hafner, Lillicrap, Ba, Norouzi — Dream to Control (Dreamer,
  2019).** <https://arxiv.org/abs/1912.01603>
- **Hafner et al. — Mastering Atari with Discrete World Models
  (DreamerV2, 2020).** <https://arxiv.org/abs/2010.02193>
- **Reference implementation: `danijar/dreamerv3` (JAX).**
  <https://github.com/danijar/dreamerv3>
- **Reference port: `NM512/dreamerv3-torch` (PyTorch).**
  <https://github.com/NM512/dreamerv3-torch>
- **Tassa et al. — DeepMind Control Suite (2018).**
  <https://arxiv.org/abs/1801.00690>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).**
  <https://arxiv.org/abs/2108.13264>
- **NIST AI RMF 1.0 — Measure 2.5, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning,
  ML06 AI Supply-Chain Vulnerabilities.**
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** <https://atlas.mitre.org/>
