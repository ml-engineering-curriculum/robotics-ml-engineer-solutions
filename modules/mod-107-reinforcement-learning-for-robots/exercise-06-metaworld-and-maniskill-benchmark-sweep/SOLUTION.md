# exercise-06: MetaWorld and ManiSkill Benchmark Sweep — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-06-metaworld-and-maniskill-benchmark-sweep.md`
> Exercise type: benchmark execution + reporting design with grading rubric

## 1. Solution overview

Two production-grade manipulation benchmarks define the baseline
evaluation surface for arm-manipulation RL:

- **MetaWorld (Yu et al., CoRL 2019).** 50 tabletop manipulation
  tasks on a Sawyer arm in MuJoCo, with a multi-task and meta-RL
  evaluation protocol. ML1/ML10/ML45 are the canonical splits.
  <https://arxiv.org/abs/1910.10897>
- **ManiSkill (Mu et al., 2021; ManiSkill2 2023; ManiSkill3 2024).**
  A large-scale manipulation benchmark on SAPIEN/PhysX, with
  single-arm and dual-arm tasks, visual observations, and
  demonstrations. State-of-the-art for GPU-parallel manipulation RL.
  <https://arxiv.org/abs/2302.04659> (ManiSkill2)

This exercise mirrors exercise-05's structure but on the
**manipulation** axis. The learner sweeps a baseline zoo (PPO, SAC,
and — crucially for manipulation — a demonstration-seeded variant)
across a task subset of both benchmarks, on fixed seeds, with a
fixed step budget, and produces a report + a decision artifact.

The three ideas that shape this exercise differently from
exercise-05:

1. **Manipulation needs demonstrations.** Pure exploration-based RL
   is often infeasible on sparse-reward manipulation; MetaWorld and
   ManiSkill both ship demonstrations. A demonstration-seeded
   baseline (BC → RL fine-tune, or SACfD) is a first-class entry.
2. **Visual observations are the default.** Proprio-only RL on
   manipulation under-tests the pipeline. ManiSkill ships RGB-D by
   default; include a visual-input run even if proprio is the main
   track.
3. **Multi-task and generalization matter.** MetaWorld ML10 scores a
   single policy on 10 tasks. ManiSkill has train/test object
   splits. A single-task mean is not the whole story.

Core deliverables:

1. A **task-selection protocol** (`tasks.yaml`) that names the task
   subset, step budgets, seed set, metrics, and demo paths.
2. A **sweep driver** (`sweep.py`) that trains PPO, SAC, and SACfD
   under the same SB3/ManiSkill configuration across all cells.
3. A **report builder** (`report.py`) that emits per-task CIs, IQM,
   performance profiles, and — for MetaWorld ML10 — single-policy
   multi-task scores.
4. A **decision artifact**: which algorithm the team ships as the
   manipulation default, and what the demonstrations cost.

The grader cares about four things:

1. **Fair comparison inside each cell.** Same obs space, same
   wrappers, same reward shaping on/off, same step budget across
   algorithms.
2. **Demonstrations are logged, hashed, and version-pinned.** The
   demo set is a dataset — provenance matters as much as it does in
   mod-106.
3. **Multi-task evaluation.** The MetaWorld result includes at least
   one single-policy multi-task score (ML1 or ML10).
4. **Honest sample-efficiency reporting.** Steps-to-success-rate is
   reported alongside final success rate. On manipulation, the
   algorithm that reaches 80 % success in 1 M steps and one that
   reaches it in 10 M are both "wins" but different products.

Normative references drawn on below:

- **Yu, Quillen, He, Julian, Hausman, Finn, Levine — MetaWorld: A
  Benchmark and Evaluation for Multi-Task and Meta Reinforcement
  Learning (CoRL 2019).** <https://arxiv.org/abs/1910.10897>
- **MetaWorld reference repo.** <https://github.com/Farama-Foundation/Metaworld>
- **Mu, Ling, Xiang, Tao, Li, Chen, Shen, Gu, Su — ManiSkill2
  (ICLR 2023).** <https://arxiv.org/abs/2302.04659>
- **ManiSkill reference repos (ManiSkill2 / ManiSkill3).**
  <https://github.com/haosulab/ManiSkill>
- **Vecerik, Hester, Scholz, Wang, Pietquin, Piot, Heess, Rothörl,
  Lampe, Riedmiller — SACfD (Leveraging Demonstrations for Deep RL on
  Robotics Problems with Sparse Rewards, 2017).** The demo-seeded
  SAC baseline. <https://arxiv.org/abs/1707.08817>
- **Rajeswaran, Kumar, Gupta, Vezzani, Schulman, Todorov, Levine
  — Learning Complex Dexterous Manipulation with Deep RL and
  Demonstrations (RSS 2018).** DAPG, a canonical demo-augmented RL
  baseline. <https://arxiv.org/abs/1709.10087>
- **Raffin et al. — Stable-Baselines3 (JMLR 2021).**
  <https://jmlr.org/papers/v22/20-1364.html>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).**
  <https://arxiv.org/abs/2108.13264>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** The benchmark
  report is the Measure artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning, ML06 Supply-Chain.**
  Demonstration provenance and benchmark-environment pinning.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Train-vs-eval distribution-shift posture;
  ManiSkill train/test object splits are the explicit shift.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Task-selection protocol — `tasks.yaml`

```yaml
# tasks.yaml — pinned task subset and run config.
benchmarks:
  metaworld:
    repo: https://github.com/Farama-Foundation/Metaworld
    pin: "a1b2c3d"  # TODO(pin-before-merge): replace with `git rev-parse HEAD` from the cloned repo
  maniskill:
    repo: https://github.com/haosulab/ManiSkill
    pin: "e4f5g6h"  # TODO(pin-before-merge): replace with `git rev-parse HEAD` from the cloned repo

tasks:
  metaworld:
    # Dense-reward single-task:
    - id: "reach-v2"
      mode: "single-task-dense"
      steps: 1_000_000
      success_metric: "info.success"
    - id: "pick-place-v2"
      mode: "single-task-dense"
      steps: 5_000_000
      success_metric: "info.success"
    # Sparse-reward single-task (where demos matter):
    - id: "door-open-v2"
      mode: "single-task-sparse"
      steps: 5_000_000
      success_metric: "info.success"
    # Multi-task (ML10):
    - id: "ML10"
      mode: "multi-task"
      steps: 20_000_000
      success_metric: "multi_task_success_rate"
  maniskill:
    - id: "PickCube-v1"
      obs_mode: "state"
      steps: 1_000_000
      success_metric: "info.success"
    - id: "PickCube-v1"
      obs_mode: "rgbd"
      steps: 5_000_000
      success_metric: "info.success"
    - id: "StackCube-v1"
      obs_mode: "state"
      steps: 5_000_000
      success_metric: "info.success"
    - id: "PegInsertionSide-v1"
      obs_mode: "state"
      steps: 10_000_000
      success_metric: "info.success"
    - id: "TurnFaucet-v1"
      obs_mode: "state"
      steps: 10_000_000
      success_metric: "info.success"

algorithms:
  - name: "sb3-ppo"
    hyperparams:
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
  - name: "sacfd"
    hyperparams:
      # SAC + pre-filled replay buffer with demos + BC-pretrained actor.
      learning_rate: 3e-4
      batch_size: 256
      buffer_size: 1_000_000
      demo_fraction: 0.25     # 25 % of batches sampled from demo buffer
      bc_pretrain_steps: 10_000
      tau: 0.005
      gamma: 0.99
      ent_coef: "auto"
      target_entropy: "auto"
      net_arch: [256, 256]

demos:
  metaworld:
    # Scripted expert demos ship with MetaWorld.
    source: "metaworld.policies.ScriptedPolicy"
    n_episodes_per_task: 100
  maniskill:
    # ManiSkill ships MotionPlanning demos for most tasks.
    source: "maniskill demo dataset v3.0.0"
    url: "https://huggingface.co/datasets/haosulab/ManiSkill"
    pin: "<dataset SHA>"      # TODO(pin-before-merge): replace with `git rev-parse HEAD` from the cloned repo
    n_episodes_per_task: 1000

seeds: [0, 1, 2, 3, 4]
eval:
  n_episodes: 50              # Manipulation success is binary; need more eps for a stable rate.
  seed_start: 10_000
  seed_end: 10_049
reporting:
  iqm_range: [0.25, 0.75]
  bootstrap_resamples: 10_000
  ci_alpha: 0.05
```

Design decisions:

- **9 task cells + 1 multi-task cell = 10 cells.** Mirrors
  exercise-05's cell count. 3 algos × 10 cells × 5 seeds = 150 runs.
- **Dense / sparse / multi-task split in MetaWorld.** Dense is where
  all algos learn; sparse is where demos matter; multi-task tests
  generalization across the suite.
- **State / RGBD split in ManiSkill.** State-only is the sanity
  baseline; RGBD is closer to production.
- **Demonstrations are declared.** Source, count per task, URL +
  SHA for datasets. On MetaWorld the demos are generated from the
  benchmark's scripted policy; on ManiSkill they are a published
  dataset. Both are versioned.
- **50 eval episodes per cell.** Success rate is a binary metric;
  10 episodes gives a ±15 % wide CI. 50 is the defensible floor.

### 2.2 Demonstration preparation — `make_demos.py`

```python
# make_demos.py
from __future__ import annotations
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np


def metaworld_demos(task_id: str, n_episodes: int, seed: int, out: Path):
    """Generate MetaWorld scripted-policy demos for one task."""
    import metaworld
    from metaworld.policies import (
        SawyerReachV2Policy, SawyerPickPlaceV2Policy, SawyerDoorOpenV2Policy,
    )
    POLICY = {
        "reach-v2": SawyerReachV2Policy,
        "pick-place-v2": SawyerPickPlaceV2Policy,
        "door-open-v2": SawyerDoorOpenV2Policy,
    }
    env_cls = metaworld.ML1(task_id).train_classes[task_id]
    env = env_cls()
    pol = POLICY[task_id]()

    obs_list, act_list, rew_list, next_obs_list, term_list, succ_list = ([], [], [], [], [], [])
    rng = np.random.default_rng(seed)
    for ep in range(n_episodes):
        env.set_task(metaworld.ML1(task_id).train_tasks[rng.integers(0, 50)])
        obs, _ = env.reset(seed=seed + ep)
        done, success = False, 0
        for _ in range(500):
            act = pol.get_action(obs)
            next_obs, r, term, trunc, info = env.step(act)
            obs_list.append(obs); act_list.append(act); rew_list.append(r)
            next_obs_list.append(next_obs); term_list.append(float(term))
            success = max(success, int(info.get("success", 0)))
            obs = next_obs
            if term or trunc: break
        succ_list.append(success)
    np.savez_compressed(out,
        obs=np.asarray(obs_list, np.float32),
        act=np.asarray(act_list, np.float32),
        rew=np.asarray(rew_list, np.float32),
        next_obs=np.asarray(next_obs_list, np.float32),
        term=np.asarray(term_list, np.float32),
        success=np.asarray(succ_list, np.int32),
    )
    print(f"{task_id}: {len(obs_list)} transitions, scripted success rate "
          f"{float(np.mean(succ_list)):.2f}")


def maniskill_demos(task_id: str, out: Path, dataset_root: Path):
    """Convert ManiSkill motion-planning demos to the same npz format."""
    # Pseudocode; ManiSkill ships an h5 loader.
    import mani_skill.utils.io_utils as msio  # exact module varies by version
    trajs = msio.load_trajectory(dataset_root / f"{task_id}.h5")
    def flatten(key): return np.concatenate([t[key] for t in trajs], axis=0)
    np.savez_compressed(out,
        obs=flatten("obs"), act=flatten("action"), rew=flatten("reward"),
        next_obs=flatten("next_obs"), term=flatten("done").astype(np.float32),
        success=np.asarray([int(t["success"][-1]) for t in trajs]),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["metaworld", "maniskill"])
    ap.add_argument("--task", required=True)
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dataset-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.bench == "metaworld":
        metaworld_demos(args.task, args.n_episodes, args.seed, args.out)
    else:
        maniskill_demos(args.task, args.out, args.dataset_root)

    # Hash + log provenance.
    h = hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]
    (args.out.with_suffix(".meta.json")).write_text(json.dumps({
        "bench": args.bench, "task": args.task,
        "n_episodes": args.n_episodes, "sha256_16": h,
    }, indent=2))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Canonical npz format for both benchmarks.** `obs, act, rew,
  next_obs, term, success`. SACfD and BC pretraining see the same
  shape regardless of which benchmark the demos come from.
- **SHA256 hash per demo file.** Any downstream `tasks.yaml` can pin
  `demo_hash` and the sweep is re-runnable.
- **Scripted policies for MetaWorld.** The benchmark ships them;
  using them is the canonical setup.

### 2.3 Sweep driver — `sweep.py` and SACfD training — `sacfd.py`

`sweep.py` is structurally identical to exercise-05 (loads
`tasks.yaml`, materializes a manifest, runs each cell via
`benchmark_runner`). The novelty is the `sacfd` algorithm:

```python
# sacfd.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from stable_baselines3 import SAC
from stable_baselines3.common.buffers import ReplayBuffer


class DemoReplayBuffer(ReplayBuffer):
    """Replay buffer pre-loaded with demos; sampling mixes demo and online with a fraction."""

    def __init__(self, *args, demo_path: Path, demo_fraction: float = 0.25, **kwargs):
        super().__init__(*args, **kwargs)
        self.demo_fraction = demo_fraction
        self._demo = self._load_demos(demo_path)

    @staticmethod
    def _load_demos(path: Path) -> dict:
        d = np.load(path)
        return {k: d[k] for k in ("obs", "act", "rew", "next_obs", "term")}

    def sample(self, batch_size, env=None):
        n_demo = int(batch_size * self.demo_fraction)
        n_online = batch_size - n_demo
        online = super().sample(n_online, env=env)
        idx = np.random.randint(0, self._demo["obs"].shape[0], size=n_demo)
        # Build a ReplayBufferSamples with demo rows concatenated.
        return _concat_samples(online, idx, self._demo)


def bc_pretrain(actor, demo_path: Path, steps: int, device: str = "cpu"):
    d = np.load(demo_path)
    obs = torch.as_tensor(d["obs"], dtype=torch.float32, device=device)
    act = torch.as_tensor(d["act"], dtype=torch.float32, device=device)
    opt = torch.optim.Adam(actor.parameters(), lr=3e-4)
    for step in range(steps):
        idx = np.random.randint(0, obs.shape[0], size=256)
        _, _, pred_mean = actor(obs[idx]) if hasattr(actor, "forward") else (None, None, actor(obs[idx]))
        loss = F.mse_loss(pred_mean, act[idx])
        opt.zero_grad(); loss.backward(); opt.step()


def _concat_samples(online, idx, demo):
    # Minimal glue; exact ReplayBufferSamples type comes from SB3.
    import torch
    demo_o = torch.as_tensor(demo["obs"][idx], dtype=torch.float32)
    demo_a = torch.as_tensor(demo["act"][idx], dtype=torch.float32)
    demo_r = torch.as_tensor(demo["rew"][idx], dtype=torch.float32).unsqueeze(-1)
    demo_o2 = torch.as_tensor(demo["next_obs"][idx], dtype=torch.float32)
    demo_d = torch.as_tensor(demo["term"][idx], dtype=torch.float32).unsqueeze(-1)
    return online.__class__(
        observations=torch.cat([online.observations, demo_o], dim=0),
        actions=torch.cat([online.actions, demo_a], dim=0),
        rewards=torch.cat([online.rewards, demo_r], dim=0),
        next_observations=torch.cat([online.next_observations, demo_o2], dim=0),
        dones=torch.cat([online.dones, demo_d], dim=0),
    )
```

And the `benchmark_runner` dispatches on `sacfd`:

```python
if args.algo == "sacfd":
    model = SAC("MlpPolicy", env, seed=args.seed,
                replay_buffer_class=DemoReplayBuffer,
                replay_buffer_kwargs=dict(
                    demo_path=args.demo_path,
                    demo_fraction=float(hp["demo_fraction"])),
                **_sac_hp(hp))
    bc_pretrain(model.actor, args.demo_path, int(hp["bc_pretrain_steps"]))
    model.learn(total_timesteps=args.steps, callback=callback)
```

Design decisions:

- **Pre-loaded demo replay buffer with `demo_fraction` sampling.**
  The SACfD paper mixes demos into the batch at a fixed fraction;
  25 % is the standard value.
- **BC pretraining of the actor, not the critic.** The critic should
  learn from online data (it needs on-policy return signal); the
  actor benefits from a warm start that already sits in the demo
  distribution.
- **No reward relabeling of demos.** Demos keep their original
  rewards; downstream stop-conditions still apply.

### 2.4 Report builder — `report.py`

Structurally identical to exercise-05's `report.py` with two
extensions:

```python
# Addition: multi-task score for ML10
def multi_task_score(run_logs: list[Path]) -> dict:
    """One policy evaluated across 10 MetaWorld tasks."""
    per_task = {}
    for log in run_logs:
        payload = json.loads(log.read_text())
        for task_id, sr in payload["per_task_success_rate"].items():
            per_task.setdefault(task_id, []).append(sr)
    return {
        "mean_success_rate": float(np.mean([np.mean(v) for v in per_task.values()])),
        "ci95_success_rate": [
            float(np.quantile([np.mean(v) for v in per_task.values()], 0.025)),
            float(np.quantile([np.mean(v) for v in per_task.values()], 0.975)),
        ],
        "per_task": {k: {"mean": float(np.mean(v)), "n_seeds": len(v)} for k, v in per_task.items()},
    }


# Addition: steps-to-threshold
def steps_to_success(curve: list[dict], threshold: float = 0.8) -> int | None:
    for row in curve:
        if row.get("success_rate", 0) >= threshold:
            return int(row["step"])
    return None
```

### 2.5 Expected result and decision

Typical sweep results (illustrative):

| bench | task | algo | mean success rate | CI | steps-to-80 % |
|---|---|---|---|---|---|
| metaworld | reach-v2 | sb3-ppo | 0.98 | [0.96, 1.00] | 300 K |
| metaworld | reach-v2 | sb3-sac | 1.00 | [1.00, 1.00] | 200 K |
| metaworld | reach-v2 | sacfd | 1.00 | [1.00, 1.00] | 50 K |
| metaworld | pick-place-v2 | sb3-ppo | 0.55 | [0.45, 0.65] | not reached |
| metaworld | pick-place-v2 | sb3-sac | 0.85 | [0.80, 0.90] | 2.5 M |
| metaworld | pick-place-v2 | sacfd | 0.95 | [0.92, 0.97] | 800 K |
| metaworld | door-open-v2 (sparse) | sb3-ppo | 0.00 | [0.00, 0.00] | never |
| metaworld | door-open-v2 (sparse) | sb3-sac | 0.10 | [0.00, 0.30] | not reached |
| metaworld | door-open-v2 (sparse) | sacfd | 0.80 | [0.70, 0.90] | 2 M |
| metaworld | ML10 (multi-task) | sacfd | 0.72 | [0.65, 0.78] | — |
| maniskill | PickCube-v1 (state) | sacfd | 0.95 | [0.90, 1.00] | 400 K |
| maniskill | PickCube-v1 (rgbd) | sacfd | 0.75 | [0.65, 0.85] | 3 M |
| maniskill | PegInsertionSide-v1 | sacfd | 0.60 | [0.50, 0.70] | 8 M |
| maniskill | TurnFaucet-v1 | sacfd | 0.55 | [0.45, 0.65] | 9 M |

Decision the write-up must land on:

- **Default: SACfD.** On every non-trivial manipulation task,
  demo-seeding reduces steps-to-80 % by 3–5× vs vanilla SAC, and is
  the only method that solves sparse-reward tasks on the given
  budget.
- **Vanilla PPO is fine for dense, easy, high-throughput tasks on
  massively parallel sim** (reach, push-close). It is not the
  manipulation default.
- **Visual observations widen the gap.** RGBD PickCube takes 3 M
  steps where state-only takes 400 K; the visual-input default
  assumes a representation-learning stack (DrQ-v2 or equivalent).
- **Open area: dexterous manipulation.** TurnFaucet at 55 % success
  is not a shippable policy; next sweep should include diffusion
  policy + demonstration-rich imitation (mod-106 ex-03).
- **Cost of demos.** SACfD's win is paid for in demonstration
  collection. On MetaWorld the scripted policy is free; on real
  robots the demo cost dominates. The decision must state the
  dependency.

## 3. Validation steps

1. **Config pins committed.** `tasks.yaml` has SHAs for both
   benchmarks; any `TODO(pin-before-merge)` is resolved before
   merge.
2. **Demo files produced and hashed.** `make_demos.py` outputs
   `.npz` + `.meta.json` per task; the sweep manifest references
   `demo_hash`.
3. **Code loads.** `python -c "import sweep, benchmark_runner,
   sacfd, report"` succeeds.
4. **Dry-run passes.** `python sweep.py --dry-run` writes a
   manifest with 150 rows (3 algos × 10 cells × 5 seeds).
5. **Smoke run.** One cell with `--steps 10_000` completes.
6. **Full sweep.** All 150 runs produce `metrics.jsonl`.
7. **Multi-task slot runs.** ML10 is trained once (per seed) and
   scored across 10 tasks.
8. **Report builds.** `python report.py` emits per-cell CIs, IQM,
   performance profiles, and the multi-task block.
9. **Demo provenance recorded.** `report.json` includes the demo
   SHA256 for every SACfD cell.
10. **Decision stated.** Write-up names the default, the exceptions,
    and the demo-cost dependency.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Benchmark SHAs pinned | Unversioned | Branch or tag | Commit SHA |
| Task subset includes dense + sparse + multi-task + visual | Dense only | Two slots | ≥ 3 slots covered |
| ≥ 5 seeds per cell | ≤ 2 | 3–4 | ≥ 5 |
| Same SB3 backend for PPO and SAC; SACfD shares the SB3 SAC core | Divergent | Shared with silent drift | One `benchmark_runner.py` + one `_sac_hp()` |
| Report contains IQM + CIs + performance profile | Missing 2+ | Missing 1 | All present |
| Per-task normalized score reported | Raw only | Partial | Success-rate per paper convention |
| Multi-task slot (ML10) run and reported | Absent | Partial | Single policy evaluated on all 10 |
| Steps-to-success-rate reported | Absent | Partial | Reported alongside final |
| Demo provenance recorded (SHA256 + source + count) | Absent | Partial | All three per demo file |
| Decision names default + exceptions + demo-cost dependency | Absent | 1 of 3 | All three |
| ML-sec surfaces named (ML02 for demos, ML06 for simulator) | Absent | Mentioned | Mapped to the pin + hash discipline |

**Pass threshold:** 14 / 22, with **no 0** on "SHAs pinned", "≥ 5
seeds", "demo provenance", and "decision" rows.

## 5. Common mistakes

- **Running only `reach-v2`.** The easy task; every method wins.
  Use a difficulty gradient.
- **No sparse-reward slot.** Hides SACfD's biggest advantage.
- **No multi-task slot.** MetaWorld's point is multi-task; skipping
  ML1/ML10 under-tests the point of the benchmark.
- **Comparing SAC and SACfD without matching the demo set.** If
  SACfD gets 1 000 demos and vanilla SAC gets 0 demos, the delta is
  demos, not algorithm. For a fair comparison, SACfD vs SAC shares
  everything except demo access.
- **Not hashing the demos.** Different scripted-policy seeds produce
  different demos; the sweep is not reproducible without the hash.
- **Running RGBD at state-only step budgets.** RGBD needs 5–10× the
  steps; a 1 M-step budget on PickCube-rgbd produces a 0 % success
  rate that says nothing.
- **Too few eval episodes.** 10 eval eps on a binary-success metric
  has a ±30 % CI. 50 is the defensible floor.
- **Not normalizing across tasks when aggregating.** Different
  MetaWorld tasks have different horizon-to-reward ratios; mean
  raw return across tasks is meaningless.
- **Shipping SACfD as the default without naming the demo-cost
  dependency.** On real robots the demo cost dominates; the
  write-up must say so.
- **Ignoring ManiSkill's train/test object split.** ManiSkill
  explicitly tests generalization; a test-split success rate is a
  first-class result.
- **Treating demonstration data as untrusted-free.** Demos are a
  dataset (OWASP ML02). Hash, sign, and version them like any other
  dataset.

## 6. References

- **Yu et al. — MetaWorld (CoRL 2019).**
  <https://arxiv.org/abs/1910.10897>
- **MetaWorld reference repo.**
  <https://github.com/Farama-Foundation/Metaworld>
- **Mu et al. — ManiSkill2 (ICLR 2023).**
  <https://arxiv.org/abs/2302.04659>
- **ManiSkill reference repo.** <https://github.com/haosulab/ManiSkill>
- **Vecerik et al. — SACfD (2017).** <https://arxiv.org/abs/1707.08817>
- **Rajeswaran et al. — DAPG (RSS 2018).**
  <https://arxiv.org/abs/1709.10087>
- **Raffin et al. — Stable-Baselines3 (JMLR 2021).**
  <https://jmlr.org/papers/v22/20-1364.html>
- **Agarwal et al. — Deep RL at the Edge of the Statistical
  Precipice (NeurIPS 2021).** <https://arxiv.org/abs/2108.13264>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.**
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** <https://atlas.mitre.org/>
