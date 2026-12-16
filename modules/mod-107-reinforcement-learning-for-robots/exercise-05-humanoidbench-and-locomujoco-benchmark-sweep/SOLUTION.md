# exercise-05: HumanoidBench and LocoMuJoCo Benchmark Sweep — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-05-humanoidbench-and-locomujoco-benchmark-sweep.md`
> Exercise type: benchmark execution + reporting design with grading rubric

## 1. Solution overview

Two production-grade humanoid-and-locomotion benchmarks define the
baseline evaluation surface for whole-body RL:

- **HumanoidBench (Sferrazza et al., 2024).** 27 whole-body
  manipulation and locomotion tasks on a Unitree H1 humanoid in
  MuJoCo. Designed for reproducible RL evaluation with proprio and
  visual observation modes. <https://arxiv.org/abs/2403.10506>
- **LocoMuJoCo (Al-Hafez et al., 2023 / CoRL).** Locomotion tasks
  spanning mice, cheetahs, humanoids, and bipedal/quadrupedal
  robots, with a unified interface for imitation-learning +
  motion-capture baselines. <https://github.com/robfiras/loco-mujoco>

The exercise asks the learner to **sweep a small zoo of baseline
algorithms across a representative task subset of both benchmarks,
on fixed seeds, with a fixed step budget, and to produce a
benchmark report that would be accepted by the reviewers of either
paper**. Core deliverables:

1. A **task-selection protocol** (`tasks.yaml`) that names the task
   subset, the step budget, the seed set, and the metrics.
2. A **training-launcher** (`sweep.py`) that runs every (algorithm,
   task, seed) triple via Stable-Baselines3 (SB3) with pinned
   hyperparameters and writes a uniform `metrics.jsonl` per run.
3. A **report builder** (`report.py`) that produces the four tables
   and plots the paper reviewers expect: per-task mean + bootstrap
   CI, per-task IQM, performance profiles across tasks, and
   sample-efficiency curves.
4. A **decision artifact** that names which algorithm the team ships
   as the humanoid/locomotion default, with trade-offs stated.

The grader cares about four things:

1. **Benchmark fidelity.** The exercise does not invent tasks; it
   uses the ones the benchmark authors defined, with the step
   budgets and observation modes the authors ran.
2. **Statistical discipline.** 5+ seeds per cell, bootstrap CIs,
   IQM, performance profiles — not "my method won on 3/5 tasks".
3. **Honest comparison.** Same obs space, same wrappers, same
   reward, same step budget across algorithms within a task.
4. **A decision, not a leaderboard.** The output is a
   recommendation for a module default plus a shortlist of tasks
   where the default must be re-evaluated.

Scope decision for this exercise: pick a **5-task subset** per
benchmark that spans the task-difficulty spectrum (easy locomotion,
hard locomotion, manipulation primitive, whole-body task, robustness
task). Running all 27 HumanoidBench tasks is a program, not an
exercise.

Normative references drawn on below:

- **Sferrazza, Lin, Jia, Abbeel, Luo, Agrawal — HumanoidBench
  (2024).** <https://arxiv.org/abs/2403.10506>
- **HumanoidBench reference repo.**
  <https://github.com/carlosferrazza/humanoid-bench>
- **Al-Hafez, Zhao, Peters, Tateo — LocoMuJoCo: A Comprehensive
  Imitation Learning Benchmark for Locomotion (CoRL 2023 workshop).**
  <https://github.com/robfiras/loco-mujoco>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).** IQM,
  bootstrap CIs, performance profiles — the reporting standard.
  <https://arxiv.org/abs/2108.13264>
- **Raffin, Hill, Ernestus, Gleave, Kanervisto, Dormann —
  Stable-Baselines3: Reliable Reinforcement Learning Implementations
  (JMLR 2021).** The training backend. <https://jmlr.org/papers/v22/20-1364.html>
- **Henderson, Islam, Bachman, Pineau, Precup, Meger — Deep
  Reinforcement Learning That Matters (AAAI 2018).** The original
  argument for seeds-plus-CIs in RL. <https://arxiv.org/abs/1709.06560>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterizing the
  benchmark, the test environment, and the gap between them. The
  benchmark report is the Measure artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 AI Supply-Chain Vulnerabilities.**
  Benchmark environments are supply-chain dependencies — pinned git
  SHAs and simulator versions matter.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation under shifted conditions — the
  "robustness task" slot covers this.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Task-selection protocol — `tasks.yaml`

```yaml
# tasks.yaml — pinned task subset and run config.
#
# Pin the exact commit SHAs of both benchmarks so the report is
# reproducible. Update these values from `git rev-parse HEAD`.
benchmarks:
  humanoid_bench:
    repo: https://github.com/carlosferrazza/humanoid-bench
    pin: "a1b2c3d"   # TODO(pin-before-merge): replace with `git rev-parse HEAD` from the cloned repo
  loco_mujoco:
    repo: https://github.com/robfiras/loco-mujoco
    pin: "e4f5g6h"   # TODO(pin-before-merge): replace with `git rev-parse HEAD` from the cloned repo

tasks:
  humanoid_bench:
    - id: "h1-walk"              # easy locomotion
      obs_mode: "proprio"
      steps: 10_000_000
      threshold: 1000.0
    - id: "h1-stand"             # whole-body static control
      obs_mode: "proprio"
      steps: 5_000_000
      threshold: 800.0
    - id: "h1-reach"             # manipulation primitive
      obs_mode: "proprio"
      steps: 10_000_000
      threshold: 200.0
    - id: "h1-push"              # whole-body manipulation
      obs_mode: "proprio"
      steps: 20_000_000
      threshold: 400.0
    - id: "h1-walk-perturb"      # robustness (external pushes)
      obs_mode: "proprio"
      steps: 10_000_000
      threshold: 800.0
  loco_mujoco:
    - id: "HumanoidMujoco.walk"
      steps: 10_000_000
      threshold: 1000.0
    - id: "UnitreeA1.trot"
      steps: 10_000_000
      threshold: 1000.0
    - id: "UnitreeA1.perturb"
      steps: 10_000_000
      threshold: 800.0
    - id: "TalosMujoco.walk"
      steps: 10_000_000
      threshold: 800.0
    - id: "MouseMujoco.walk"
      steps: 5_000_000
      threshold: 400.0

algorithms:
  - name: "sb3-ppo"
    hyperparams:  # SB3 defaults for MuJoCo
      n_steps: 2048
      batch_size: 64
      n_epochs: 10
      learning_rate: 3e-4
      clip_range: 0.2
      gae_lambda: 0.95
      gamma: 0.99
      ent_coef: 0.0
      net_arch: [256, 256]
  - name: "sb3-sac"
    hyperparams:
      learning_rate: 3e-4
      batch_size: 256
      buffer_size: 1_000_000
      tau: 0.005
      gamma: 0.99
      train_freq: 1
      gradient_steps: 1
      ent_coef: "auto"
      target_entropy: "auto"
      net_arch: [256, 256]

seeds: [0, 1, 2, 3, 4]
eval:
  n_episodes: 10
  seed_start: 10_000
  seed_end: 10_009
reporting:
  iqm_range: [0.25, 0.75]
  bootstrap_resamples: 10_000
  ci_alpha: 0.05
```

Design decisions:

- **5 tasks per benchmark, spanning difficulty.** 10 total cells per
  algorithm; 5 seeds per cell; 2 algorithms; 100 runs total. Fits a
  single-GPU week.
- **Per-task step budget reflects the benchmark author's defaults.**
  The paper's numbers are the anchor; if a reviewer compares to the
  paper's table, the step budget is the same.
- **Pin the git SHA of both benchmarks.** `h1-walk` in two different
  SHAs of HumanoidBench is not the same task. The pin is a
  supply-chain discipline (OWASP ML06).
- **SB3's PPO and SAC defaults are the baseline.** Any divergence is
  justified in the report. This is a benchmark exercise, not a
  hyperparameter sweep.
- **5 seeds is the defensible minimum.** Agarwal et al. 2021.
- **Reporting fields are declared, not inferred.** IQM range,
  bootstrap resamples, and CI α are part of the config.

### 2.2 Training launcher — `sweep.py`

```python
# sweep.py
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
import yaml


def build_cmd(bench: str, task: str, algo: str, seed: int, steps: int,
              hyperparams: dict, logdir: Path) -> list[str]:
    hp_args = []
    for k, v in hyperparams.items():
        hp_args += [f"--hp.{k}", str(v)]
    return [
        sys.executable, "-m", "benchmark_runner",
        "--bench", bench, "--task", task, "--algo", algo,
        "--steps", str(steps), "--seed", str(seed),
        "--logdir", str(logdir),
    ] + hp_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    seeds = cfg["seeds"]
    algos = cfg["algorithms"]
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir / "tasks.resolved.json").write_text(json.dumps(cfg, indent=2))

    manifest = []
    for bench, tasks in cfg["tasks"].items():
        for task in tasks:
            for algo in algos:
                for seed in seeds:
                    logdir = args.outdir / bench / task["id"] / algo["name"] / f"seed-{seed}"
                    cmd = build_cmd(bench, task["id"], algo["name"], seed,
                                    task["steps"], algo["hyperparams"], logdir)
                    manifest.append({
                        "cmd": cmd, "bench": bench, "task": task["id"],
                        "algo": algo["name"], "seed": seed,
                        "steps": task["steps"], "logdir": str(logdir),
                    })
                    if args.dry_run:
                        continue
                    logdir.mkdir(parents=True, exist_ok=True)
                    subprocess.check_call(cmd)
    (args.outdir / "manifest.json").write_text(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
```

And the inner `benchmark_runner` module (abridged):

```python
# benchmark_runner.py
from __future__ import annotations
import argparse, json, importlib
from pathlib import Path
import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
import gymnasium as gym


def make_env(bench: str, task_id: str, seed: int):
    if bench == "humanoid_bench":
        # The HumanoidBench package registers Gym envs with the ID prefix "humanoid_bench/".
        env = gym.make(f"humanoid_bench/{task_id}-v0")
    elif bench == "loco_mujoco":
        from loco_mujoco import LocoEnv
        env, _ = LocoEnv.make(task_id)
    else:
        raise ValueError(f"unknown bench: {bench}")
    env.reset(seed=seed)
    return Monitor(env)


def build_algo(name: str, env, hp: dict, seed: int):
    if name == "sb3-ppo":
        return PPO("MlpPolicy", env, seed=seed, **_ppo_hp(hp))
    if name == "sb3-sac":
        return SAC("MlpPolicy", env, seed=seed, **_sac_hp(hp))
    raise ValueError(f"unknown algo: {name}")


def _ppo_hp(hp):
    return dict(
        n_steps=int(hp["n_steps"]), batch_size=int(hp["batch_size"]),
        n_epochs=int(hp["n_epochs"]), learning_rate=float(hp["learning_rate"]),
        clip_range=float(hp["clip_range"]), gae_lambda=float(hp["gae_lambda"]),
        gamma=float(hp["gamma"]), ent_coef=float(hp["ent_coef"]),
        policy_kwargs=dict(net_arch=list(hp["net_arch"])),
    )


def _sac_hp(hp):
    return dict(
        learning_rate=float(hp["learning_rate"]), batch_size=int(hp["batch_size"]),
        buffer_size=int(hp["buffer_size"]), tau=float(hp["tau"]),
        gamma=float(hp["gamma"]), train_freq=int(hp["train_freq"]),
        gradient_steps=int(hp["gradient_steps"]),
        ent_coef=hp["ent_coef"], target_entropy=hp["target_entropy"],
        policy_kwargs=dict(net_arch=list(hp["net_arch"])),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--algo", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--steps", type=int, required=True)
    ap.add_argument("--logdir", type=Path, required=True)
    args, remaining = ap.parse_known_args()
    hp = {}
    for i in range(0, len(remaining), 2):
        if not remaining[i].startswith("--hp."):
            continue
        hp[remaining[i][len("--hp."):]] = _coerce(remaining[i + 1])

    train_env = make_env(args.bench, args.task, args.seed)
    eval_env = make_env(args.bench, args.task, 10_000 + args.seed)

    args.logdir.mkdir(parents=True, exist_ok=True)
    callback = EvalCallback(eval_env, best_model_save_path=str(args.logdir),
                            log_path=str(args.logdir),
                            eval_freq=max(1, args.steps // 100),
                            n_eval_episodes=10, deterministic=True)
    model = build_algo(args.algo, train_env, hp, args.seed)
    model.learn(total_timesteps=args.steps, callback=callback)
    model.save(args.logdir / "final")

    # SB3 writes `evaluations.npz`; convert to jsonl for the report builder.
    npz = np.load(args.logdir / "evaluations.npz")
    rows = []
    for step, returns in zip(npz["timesteps"], npz["results"]):
        rows.append({"step": int(step), "mean_return": float(returns.mean()),
                     "returns": [float(r) for r in returns]})
    (args.logdir / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows))


def _coerce(x: str):
    try: return int(x)
    except ValueError:
        try: return float(x)
        except ValueError: return x


if __name__ == "__main__":
    main()
```

Design decisions:

- **SB3 is the backend.** Production-grade, well-tested
  implementations with pinned defaults. Hand-rolled implementations
  would bring their own bugs into the benchmark.
- **`EvalCallback` with a disjoint eval-seed env.** Eval runs do not
  share seeds with training.
- **`deterministic=True` in eval.** Policy means are used; standard
  SB3 convention.
- **`evaluations.npz` converted to jsonl.** Uniform metrics format
  across algorithms.
- **Dry-run flag.** The learner can validate the full matrix without
  burning GPU hours.

### 2.3 Report builder — `report.py`

```python
# report.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def bootstrap_ci(xs, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs)
    boots = rng.choice(xs, size=(n_boot, xs.size), replace=True).mean(axis=1)
    return float(np.quantile(boots, alpha/2)), float(np.quantile(boots, 1 - alpha/2))


def iqm(xs, lo=0.25, hi=0.75):
    xs = sorted(xs); n = len(xs)
    ilo, ihi = int(n * lo), int(n * hi)
    return float(sum(xs[ilo:ihi]) / max(1, ihi - ilo))


def normalize(ret: float, threshold: float) -> float:
    """0 = failure, 1 = threshold. Clipped at [0, 2]."""
    return float(max(0.0, min(2.0, ret / threshold)))


def performance_profile(norm_scores: list[float], taus: list[float]) -> list[float]:
    return [float(sum(1 for s in norm_scores if s >= t) / len(norm_scores)) for t in taus]


def gather(root: Path, manifest: list[dict]) -> dict:
    """Group final mean returns by (bench, task, algo) across seeds."""
    by = {}
    for row in manifest:
        p = Path(row["logdir"]) / "metrics.jsonl"
        if not p.exists():
            continue
        last = [json.loads(line) for line in p.read_text().splitlines()][-5:]
        final_mean = float(np.mean([r["mean_return"] for r in last]))
        key = (row["bench"], row["task"], row["algo"])
        by.setdefault(key, []).append(final_mean)
    return by


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    import yaml
    cfg = yaml.safe_load(args.config.read_text())
    manifest = json.loads((args.outdir / "manifest.json").read_text())
    per_cell = gather(args.outdir, manifest)

    thresholds = {}
    for bench, tasks in cfg["tasks"].items():
        for t in tasks:
            thresholds[(bench, t["id"])] = float(t["threshold"])

    report = {"per_cell": {}, "per_algo": {}}

    norm_by_algo: dict[str, list[float]] = {}
    for (bench, task, algo), xs in per_cell.items():
        lo, hi = bootstrap_ci(xs)
        thr = thresholds[(bench, task)]
        norms = [normalize(x, thr) for x in xs]
        report["per_cell"][f"{bench}/{task}/{algo}"] = {
            "n_seeds": len(xs),
            "mean_return": float(np.mean(xs)),
            "ci95_return": [lo, hi],
            "normalized_mean": float(np.mean(norms)),
            "crossed_threshold_fraction": float(sum(1 for x in xs if x >= thr) / len(xs)),
        }
        norm_by_algo.setdefault(algo, []).extend(norms)

    taus = [t / 10.0 for t in range(21)]  # 0.0 .. 2.0 step 0.1
    for algo, norms in norm_by_algo.items():
        report["per_algo"][algo] = {
            "iqm_normalized": iqm(norms),
            "mean_normalized": float(np.mean(norms)),
            "ci95_mean_normalized": list(bootstrap_ci(norms)),
            "performance_profile_taus": taus,
            "performance_profile": performance_profile(norms, taus),
        }

    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["per_algo"], indent=2))


if __name__ == "__main__":
    main()
```

The report emits two groups of tables:

**Per-task table (one row per (bench, task, algo)):**

| bench | task | algo | seeds | mean return (± 95 % CI) | normalized | crossed |
|---|---|---|---|---|---|---|
| humanoid_bench | h1-walk | sb3-ppo | 5 | 860 ± 60 | 0.86 | 3/5 |
| humanoid_bench | h1-walk | sb3-sac | 5 | 1 080 ± 50 | 1.08 | 5/5 |
| … | | | | | | |

**Per-algo aggregate (one row per algo, aggregated across all tasks):**

| algo | IQM normalized | mean normalized (± CI) | perf profile @ τ=1.0 |
|---|---|---|---|
| sb3-ppo | 0.78 | 0.82 ± 0.05 | 60 % |
| sb3-sac | 0.95 | 0.97 ± 0.04 | 85 % |

### 2.4 Expected result and decision

Typical sweep results (illustrative; numbers vary with seed, compute,
simulator version):

- SAC wins or ties PPO on all 10 cells.
- On easy locomotion (`h1-walk`, `UnitreeA1.trot`), both cross the
  threshold on 5/5 seeds.
- On whole-body manipulation (`h1-push`), SAC is the only algo that
  crosses threshold on the given step budget.
- On the robustness task (`h1-walk-perturb`), both algorithms
  degrade; SAC's advantage shrinks but remains.
- On the mouse (`MouseMujoco.walk`), PPO wins — small action space,
  large-batch on-policy methods are faster.

Decision the write-up must land on:

- **Default: SAC.** Stronger across the humanoid-and-manipulation
  axis; required for the tasks in the module's production pipeline.
- **Exception: PPO for fast-sim massively-parallel locomotion
  (Isaac Lab, Brax, MJX).** The massively-parallel PPO setup is the
  state of the art for pure locomotion on cheap sim.
- **Open area: whole-body manipulation.** 20 M steps is not enough
  to saturate; the next sweep should include DreamerV3 (exercise-03)
  and a demonstration-seeded variant (mod-106 exercise-07).

## 3. Validation steps

1. **Config pins committed.** `tasks.yaml` contains both repo URLs
   and SHAs; any `TODO(pin-before-merge)` comments are resolved
   before merge.
2. **Code loads.** `python -c "import sweep, benchmark_runner, report"`
   succeeds.
3. **Dry-run passes.** `python sweep.py --config tasks.yaml --outdir /tmp/sw --dry-run`
   writes `manifest.json` with the expected number of rows
   (algos × tasks × seeds = 2 × 10 × 5 = 100).
4. **Single-cell smoke run.** One (algo, task, seed) with
   `--steps 10_000` completes and emits `metrics.jsonl`.
5. **Full sweep completes.** All 100 runs produce `metrics.jsonl`.
6. **Report builds.** `python report.py --outdir sw --config tasks.yaml
   --report report.json` emits per-cell and per-algo blocks.
7. **IQM, mean, CI, and performance profile are all present.** No
   missing fields.
8. **Manifest matches outputs.** `grep -c metrics.jsonl manifest.json`
   equals the file count in `sw`.
9. **Decision stated.** `report.md` closes with the module-default
   paragraph and the exceptions.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Benchmark SHAs pinned | Unversioned | Branch or tag | Commit SHA |
| Task subset spans difficulty (easy / hard / manipulation / whole-body / robustness) | 1 slot covered | 2–3 slots | ≥ 4 slots covered |
| ≥ 5 seeds per cell | ≤ 2 | 3–4 | ≥ 5 |
| Same SB3 backend and hyperparams for all cells | Divergent | Same backend, silent HP drift | Same backend, HPs pinned in `tasks.yaml` |
| Report contains IQM + CIs + performance profile | Missing 2+ | Missing 1 | All three present |
| Per-task normalized score reported (not raw) | Raw only | Normalized but inconsistent | `return / threshold` per paper convention |
| Manifest.json committed | Absent | Partial | Complete, re-runnable |
| Decision names module default + exceptions | Absent | Default only | Default + exceptions + "open areas" |
| Benchmark environment versions logged per run | Absent | Repo only | Repo + SHA + simulator version |
| ML-sec surfaces named (ML06 for simulator supply chain) | Absent | Mentioned | Mapped to the pin discipline |

**Pass threshold:** 13 / 20, with **no 0** on "SHAs pinned", "≥ 5
seeds", and "decision" rows.

## 5. Common mistakes

- **Running one seed per cell.** With 10 cells × 2 algos × 1 seed
  = 20 numbers, the noise floor is above any plausible effect.
- **Picking the "easy" 3 tasks and calling it a benchmark.** The
  point is the *shape* across difficulty; a uniform-easy subset
  flatters any algorithm.
- **Not pinning the benchmark SHA.** HumanoidBench and LocoMuJoCo
  evolve; a task-ID at different SHAs is a different task.
- **Comparing raw returns across tasks.** `h1-walk` and `h1-push`
  have different reward scales; aggregating raw returns is
  meaningless. Normalize by threshold.
- **Reporting only final-step return.** Hides the
  sample-efficiency story and over-rewards methods that "catch up".
  Include steps-to-threshold.
- **No performance profile.** Mean-and-CI collapses the shape
  across tasks; the profile tells you where the two algorithms
  diverge.
- **Cherry-picked seeds.** A sweep that drops the "unfortunate"
  seed is biased. Pre-register the seed set and never drop.
- **Hand-tuned hyperparameters for one algo only.** PPO with
  2 h of HP search beats SAC with defaults; this is not a benchmark
  result.
- **Not naming the simulator version.** MuJoCo 2.x vs 3.x produce
  different numbers; log the version.
- **Shipping a decision that says "SAC wins everything".** The
  module default is a *trade-off*. Massively-parallel PPO on fast
  sim beats SAC on wall-clock for pure locomotion; the write-up
  must call this out.

## 6. References

- **Sferrazza et al. — HumanoidBench (2024).**
  <https://arxiv.org/abs/2403.10506>
- **HumanoidBench reference repo.**
  <https://github.com/carlosferrazza/humanoid-bench>
- **Al-Hafez et al. — LocoMuJoCo.**
  <https://github.com/robfiras/loco-mujoco>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).**
  <https://arxiv.org/abs/2108.13264>
- **Raffin et al. — Stable-Baselines3 (JMLR 2021).**
  <https://jmlr.org/papers/v22/20-1364.html>
  Documentation: <https://stable-baselines3.readthedocs.io/>
- **Henderson et al. — Deep RL That Matters (AAAI 2018).**
  <https://arxiv.org/abs/1709.06560>
- **MuJoCo documentation.** <https://mujoco.readthedocs.io/>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML06.**
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** <https://atlas.mitre.org/>
