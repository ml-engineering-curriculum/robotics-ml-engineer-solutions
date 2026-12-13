# exercise-05: ManiSkill / RoboCasa / OmniGibson Benchmark Sweep — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-05-maniskill-robocasa-omnigibson-benchmark-sweep.md`
> Exercise type: design + implementation drill (unified benchmark harness across three simulators) with grading rubric

## 1. Solution overview

No single simulator is best at everything. Any serious robotics ML
program evaluates candidate policies on **at least three benchmark
stacks** so that results are not confounded by one simulator's
quirks. The three asked-for here cover different strengths:

- **ManiSkill (ManiSkill3)**. GPU-parallel manipulation benchmark;
  thousands of parallel envs on a single GPU; rich task suite
  across rigid, articulated, and soft-body; strong baseline
  integration (PPO, SAC, BC, demonstrations).
  <https://maniskill.ai/>
- **RoboCasa**. Household-scale manipulation and mobile-manipulation
  benchmark; large-scale kitchen assets; built on Robosuite
  (MuJoCo). <https://robocasa.ai/>
- **OmniGibson**. Isaac Sim-based benchmark with semantically rich
  home environments (BEHAVIOR-1K); emphasis on long-horizon
  activities with physical and state semantics.
  <https://behavior.stanford.edu/omnigibson/>

The exercise asks the learner to:

1. **Build a unified benchmark sweep** — one driver that runs the
   same policy (or policy-family) on tasks from each simulator and
   emits a comparable results artifact.
2. **Normalize the metrics** — success rate, sample efficiency,
   wall-clock, and robustness-under-DR — into a single schema so
   that per-simulator reports compose.
3. **Report sim-level confounds honestly** — what each simulator
   does differently (contact solver, randomization surface, action
   abstraction, episode length), and which differences bias the
   comparison.
4. **Capture reproducibility artifacts** per run: simulator
   versions, asset SHAs, policy SHA, seed, hardware.

The grader cares about four things:

1. **The harness is a *single driver* with simulator adapters.**
   Three parallel scripts is a rejection; the point is to force
   schema alignment.
2. **Metrics are defined once, not per simulator.** A "success"
   definition is identical across stacks (binary from
   `info["task_success"]` or the simulator's equivalent flag, plus
   an explicit success criterion in the task config).
3. **Sweep is small enough to be feasible, large enough to be
   informative.** 3 simulators × 3 tasks × 3 seeds × 100 episodes
   is the minimum viable sweep; the learner can argue for more.
4. **Results come with a *confounds note*.** A naive "ManiSkill
   says 80 %, RoboCasa says 60 %" without naming the
   action-abstraction difference misleads the next reader.

The example policy used throughout is a **"pick-and-place"
policy-family**: a small behavior-cloning policy (frozen checkpoint)
plus a PPO-trained specialist per task. The exercise does not
require state-of-the-art; the deliverable is the *harness and the
honest report*, not the score.

Normative references drawn on below:

- **ManiSkill / ManiSkill2 / ManiSkill3 papers and docs.**
  <https://maniskill.ai/>, <https://arxiv.org/abs/2302.04659>,
  <https://arxiv.org/abs/2410.00425>
- **RoboCasa paper and docs.** Nasiriany et al., RoboCasa: Large-
  Scale Simulation of Everyday Tasks for Generalist Robots (RSS
  2024). <https://arxiv.org/abs/2406.02523>
- **BEHAVIOR-1K / OmniGibson.** Li et al., BEHAVIOR-1K: A
  Human-Centered, Embodied AI Benchmark with 1,000 Everyday
  Activities and Realistic Simulation (CoRL 2022 / 2023).
  <https://behavior.stanford.edu/>
- **Gymnasium API.** The observation / action / `(obs, reward,
  terminated, truncated, info)` contract used across adapters.
  <https://gymnasium.farama.org/>
- **NIST AI RMF 1.0 — Measure 2.5 and 2.7.** Cross-environment
  comparison and the confounds disclosure are the Measure-function
  artifacts. <https://www.nist.gov/itl/ai-risk-management-framework>

## 2. Implementation (worked answer)

### 2.1 Unified harness architecture

```
bench/
├── harness/
│   ├── __init__.py
│   ├── driver.py                # the sweep loop
│   ├── schema.py                # BenchResult dataclass + JSON schema
│   ├── metrics.py               # success, SPL, wall-clock, DR-robustness
│   └── policy_registry.py       # policy name -> callable
├── adapters/
│   ├── maniskill.py             # ManiSkill -> Gymnasium-shaped env
│   ├── robocasa.py              # RoboCasa  -> Gymnasium-shaped env
│   └── omnigibson.py            # OmniGibson -> Gymnasium-shaped env
├── tasks/
│   ├── maniskill_tasks.yaml     # task ids + success criterion
│   ├── robocasa_tasks.yaml
│   └── omnigibson_tasks.yaml
└── scripts/
    └── run_sweep.py             # CLI entrypoint
```

Design decisions:

- **Adapters are thin.** Each adapter is a class with `make(seed)
  -> gymnasium.Env`, `name`, `version`, and `asset_sha`. All
  heavy lifting lives in the shared harness.
- **Task lists are YAML, not Python.** The sweep configuration is
  a data artifact that can be versioned and diffed; code changes
  per-task should not require code review.
- **No simulator import at harness import time.** ManiSkill,
  RoboCasa, and OmniGibson each need their own heavy Python
  environment; a shared conda env is painful. The driver loads
  the adapter *for the stack it is sweeping* and nothing else.

### 2.2 `schema.py` — the result record

```python
# schema.py
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional
import json


@dataclass
class EpisodeResult:
    episode_idx: int
    seed: int
    steps: int
    task_success: bool            # from info["task_success"] or equivalent
    reward_total: float           # episodic return (shaped; secondary)
    wall_time_s: float
    terminated: bool
    truncated: bool
    failure_mode: Optional[str]   # "timeout", "collision", "object_lost", ...


@dataclass
class TaskResult:
    simulator: str                # "maniskill" | "robocasa" | "omnigibson"
    simulator_version: str
    task_id: str
    task_success_criterion: str   # the exact predicate (from YAML)
    policy_name: str
    policy_sha: str
    asset_sha: str
    seed_range: tuple
    episodes: list[EpisodeResult] = field(default_factory=list)

    @property
    def success_rate(self) -> float:
        if not self.episodes:
            return 0.0
        return sum(e.task_success for e in self.episodes) / len(self.episodes)

    @property
    def mean_steps_success(self) -> Optional[float]:
        s = [e.steps for e in self.episodes if e.task_success]
        return (sum(s) / len(s)) if s else None

    def to_jsonl(self) -> str:
        return json.dumps(asdict(self))


@dataclass
class SweepResult:
    policy_name: str
    policy_sha: str
    hardware: dict                # GPU, driver, host, etc.
    run_id: str
    started_at: str
    tasks: list[TaskResult] = field(default_factory=list)
```

Design decisions:

- **`task_success` is a per-episode boolean, not a float.** Shaped
  reward is kept (secondary) for diagnostics but success rate is
  the headline. Floats hide bimodal distributions.
- **`failure_mode` is explicit.** "The policy fails 40 % of the
  time" is useless; "it fails 40 % of the time on `object_lost`"
  points at a fix.
- **`task_success_criterion`** is a copy of the exact predicate
  (threshold, pose tolerance, state predicate). Without this, a
  simulator's internal change in the criterion looks like a
  policy regression.

### 2.3 Adapter contract

```python
# adapters/base.py
from __future__ import annotations
from abc import ABC, abstractmethod
import gymnasium as gym


class SimAdapter(ABC):
    name: str
    version: str
    asset_sha: str

    @abstractmethod
    def make(self, task_id: str, seed: int) -> gym.Env:
        """Return a Gymnasium-shaped env.

        Contract:
        - obs, _ = env.reset(seed=seed)
        - obs, reward, terminated, truncated, info = env.step(action)
        - info["task_success"] is a bool at every step.
        - action and obs match the declared spaces.
        """

    @abstractmethod
    def action_abstraction(self, task_id: str) -> str:
        """One of: 'ee_pos', 'joint_pos', 'joint_vel', 'joint_torque'.

        This string lands in the confounds note.
        """

    @abstractmethod
    def dof_action(self, task_id: str) -> int:
        """Number of controlled DOFs (incl. gripper if applicable)."""
```

Each concrete adapter wraps its simulator's native API to this
contract. The ManiSkill adapter exposes the GPU-parallel path by
default; the RoboCasa adapter wraps Robosuite's `OSC_POSE` controller;
the OmniGibson adapter wraps the Isaac Sim-side action space.

### 2.4 ManiSkill adapter sketch

```python
# adapters/maniskill.py
from __future__ import annotations
import gymnasium as gym
import mani_skill  # noqa: F401 — registers task ids

from .base import SimAdapter


class ManiSkillAdapter(SimAdapter):
    name = "maniskill"

    def __init__(self):
        import mani_skill
        self.version = mani_skill.__version__
        self.asset_sha = self._hash_assets()

    def make(self, task_id: str, seed: int) -> gym.Env:
        env = gym.make(
            task_id,
            obs_mode="state",         # or "rgbd" if the policy is vision
            control_mode="pd_ee_delta_pose",
            render_mode=None,
            num_envs=1,               # sweep is sequential per simulator for clarity
        )
        env.reset(seed=seed)
        return env

    def action_abstraction(self, task_id: str) -> str:
        return "ee_pos"               # for `pd_ee_delta_pose`

    def dof_action(self, task_id: str) -> int:
        # EE 6-DoF delta + 1 gripper for the picking-family default.
        return 7

    def _hash_assets(self) -> str:
        # Hash the asset tree used by the task; omitted here.
        return "..."
```

### 2.5 RoboCasa adapter sketch

```python
# adapters/robocasa.py
from __future__ import annotations
import gymnasium as gym
import robocasa  # noqa: F401
import robosuite  # noqa: F401

from .base import SimAdapter


class RoboCasaAdapter(SimAdapter):
    name = "robocasa"

    def __init__(self):
        import robocasa, robosuite
        self.version = f"robocasa={robocasa.__version__},robosuite={robosuite.__version__}"
        self.asset_sha = self._hash_assets()

    def make(self, task_id: str, seed: int) -> gym.Env:
        import robosuite as suite
        env = suite.make(
            env_name=task_id,         # e.g. "PnPCounterToCab"
            robots="PandaOmron",
            controller_configs=suite.load_controller_config(default_controller="OSC_POSE"),
            has_renderer=False,
            use_camera_obs=False,
            reward_shaping=False,     # we score success, not shaping
            horizon=1000,
        )
        env = GymnasiumWrapper(env, seed=seed)   # thin wrapper to Gym API
        return env

    def action_abstraction(self, task_id: str) -> str:
        return "ee_pos"
    def dof_action(self, task_id: str) -> int:
        return 7                       # OSC_POSE 6-DoF + gripper
    def _hash_assets(self) -> str: return "..."
```

### 2.6 OmniGibson adapter sketch

```python
# adapters/omnigibson.py
from __future__ import annotations
import gymnasium as gym
import omnigibson as og

from .base import SimAdapter


class OmniGibsonAdapter(SimAdapter):
    name = "omnigibson"
    def __init__(self):
        self.version = og.__version__
        self.asset_sha = self._hash_assets()

    def make(self, task_id: str, seed: int) -> gym.Env:
        cfg = {
            "scene": {"type": "InteractiveTraversableScene", "scene_model": task_id},
            "robots": [{"type": "Fetch"}],
            "task": {"type": "BehaviorTask", "activity_name": task_id, "online_object_sampling": False},
        }
        env = og.Environment(configs=cfg)
        env.reset(seed=seed)
        return GymnasiumWrapper(env)
    def action_abstraction(self, task_id: str) -> str: return "joint_pos"
    def dof_action(self, task_id: str) -> int: return 11   # Fetch
    def _hash_assets(self) -> str: return "..."
```

Note: the specific `activity_name` / `scene_model` strings and
config keys shift across OmniGibson minor versions; pin to the
version declared in `omnigibson_tasks.yaml` and verify against
the version's docs.

### 2.7 Sweep driver

```python
# harness/driver.py
from __future__ import annotations
import importlib
import time
from pathlib import Path

from .schema import EpisodeResult, SweepResult, TaskResult


ADAPTERS = {
    "maniskill": ("adapters.maniskill", "ManiSkillAdapter"),
    "robocasa": ("adapters.robocasa", "RoboCasaAdapter"),
    "omnigibson": ("adapters.omnigibson", "OmniGibsonAdapter"),
}


def _load_adapter(name: str):
    mod_name, cls_name = ADAPTERS[name]
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)()


def _run_episode(env, policy, max_steps: int = 1000) -> EpisodeResult:
    obs, info = env.reset()
    total_reward = 0.0
    start = time.time()
    terminated = truncated = False
    failure_mode = None
    for t in range(max_steps):
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        if terminated or truncated:
            if not info.get("task_success", False):
                failure_mode = info.get("failure_mode", "unknown")
            break
    return EpisodeResult(
        episode_idx=-1, seed=-1, steps=t + 1,
        task_success=bool(info.get("task_success", False)),
        reward_total=total_reward,
        wall_time_s=time.time() - start,
        terminated=bool(terminated), truncated=bool(truncated),
        failure_mode=failure_mode,
    )


def run_sweep(policy_name: str, policy_sha: str, tasks: dict,
              seeds: list[int], episodes_per_seed: int,
              output_jsonl: Path):
    policy = _load_policy(policy_name)
    hardware = _collect_hardware()
    sweep = SweepResult(
        policy_name=policy_name,
        policy_sha=policy_sha,
        hardware=hardware,
        run_id=_uuid(),
        started_at=_utcnow(),
    )
    for sim_name, sim_tasks in tasks.items():
        adapter = _load_adapter(sim_name)
        for task in sim_tasks:
            task_result = TaskResult(
                simulator=adapter.name,
                simulator_version=adapter.version,
                task_id=task["id"],
                task_success_criterion=task["success_criterion"],
                policy_name=policy_name,
                policy_sha=policy_sha,
                asset_sha=adapter.asset_sha,
                seed_range=(min(seeds), max(seeds)),
            )
            for seed in seeds:
                env = adapter.make(task["id"], seed)
                for i in range(episodes_per_seed):
                    res = _run_episode(env, policy)
                    res.episode_idx = i
                    res.seed = seed
                    task_result.episodes.append(res)
                env.close()
            sweep.tasks.append(task_result)
            # Stream each task result to JSONL as it finishes.
            with output_jsonl.open("a") as f:
                f.write(task_result.to_jsonl() + "\n")
    return sweep


def _collect_hardware() -> dict: ...
def _load_policy(name: str): ...
def _uuid() -> str: ...
def _utcnow() -> str: ...
```

Design decisions:

- **Streaming JSONL output.** The sweep can run for hours. If the
  process dies in the middle, finished task results are still on
  disk. The final consolidated `sweep.json` is a reduce step.
- **Per-task env lifecycle.** Each task opens and closes its env.
  OmniGibson in particular leaks memory between scenes; a shared
  env object across scenes is a crash-waiting-to-happen.
- **Sequential per simulator by default.** Parallel is possible
  but requires separate processes per simulator (conflicting
  Python envs) — out of scope for the minimum viable sweep.

### 2.8 Metric normalization

All three simulators report "did the task succeed". The learner
also computes two secondary metrics that **do** normalize cleanly:

- **Steps to success (on success)**. Compare across simulators
  *only* when the policy runs at the same control rate; otherwise
  convert to seconds. Document per task.
- **Wall-clock per 100 episodes.** Headline cost metric, not a
  capability metric. Include GPU model + driver.

Metrics that **do not normalize across simulators without a note**:

- Shaped episodic return — shaping is per-simulator, per-task.
- Action count — action abstractions differ (EE delta vs joint
  position). Report the abstraction next to the number.
- Collision count — RoboCasa's MuJoCo contact model and
  OmniGibson's PhysX contact model don't count the same way.
  Mention in the confounds note; do not aggregate across stacks.

### 2.9 Confounds note (deliverable)

A one-page writeup committed alongside the results, structured as:

1. **Action abstraction per adapter.** List the control mode used
   and the DOF count. Difference matters: an "EE delta pose" policy
   will outperform a "joint position" policy on short-horizon
   manipulation tasks even if the underlying skill is identical.
2. **Observation modality.** State-based (joint pose + object
   pose) vs vision-based (RGB / RGBD). Different simulators have
   different renderer quality; vision policies' success rates are
   not directly comparable across simulators without the same
   DR protocol (Exercise 01).
3. **Contact model.** ManiSkill (PhysX), RoboCasa (MuJoCo), and
   OmniGibson (PhysX, different tuning) have different contact
   stability regimes. Expect slippage rates to differ.
4. **Task time limits.** Horizon in steps × control rate =
   seconds of task time. Different stacks default differently.
5. **Reset randomization.** Each stack has a canonical reset
   distribution; it is **not** the same across stacks.
6. **Known version-specific caveats.** List any feature marked
   "experimental" in the per-stack docs that this sweep relies on.

This note is mandatory. Its absence is the single most common way
benchmark tables mislead.

### 2.10 Reproducibility log per sweep

```yaml
# sweep_run.yaml, committed with the sweep output
sweep_id: <uuid>
started_at: ...
finished_at: ...
hardware:
  gpu: "..."
  driver: "..."
  host: "..."
policy:
  name: ...
  sha: ...
simulators:
  maniskill:
    version: ...
    asset_sha: ...
  robocasa:
    version: ...
    asset_sha: ...
    robosuite_version: ...
  omnigibson:
    version: ...
    asset_sha: ...
seeds: [0, 1, 2]
episodes_per_seed: 100
tasks: ...
```

## 3. Validation steps

1. **Each adapter instantiates in its own conda env.** Run
   `python -c "from adapters.maniskill import ManiSkillAdapter; ManiSkillAdapter()"`
   and equivalents; each passes.
2. **Adapter contract test.** For each adapter, build an env for
   one task, call `reset(seed=0)` then 10 `step(action)` with
   random actions; verify `info["task_success"]` is a bool on
   every step.
3. **Schema round-trip.** Create a `TaskResult`, serialize to
   JSONL, parse back, deep-equal.
4. **Smoke sweep.** 1 task × 1 seed × 5 episodes per adapter.
   Completes without exception; the JSONL file is well-formed.
5. **Full sweep.** 3 simulators × 3 tasks × 3 seeds × 100 episodes.
   Completes; aggregate success rates computed; wall-clock logged.
6. **Confounds note present.** The six sections of Section 2.9 are
   all answered for every simulator in the sweep.
7. **Streaming resume.** Kill the sweep mid-run; re-run with the
   same `sweep_id`; completed tasks are skipped, incomplete tasks
   restarted.
8. **Reproducibility log committed.** `sweep_run.yaml` exists; all
   fields populated.
9. **Metrics do not mix abstractions.** Every per-task row in the
   result table shows action abstraction and observation modality;
   aggregated metrics are gated on same-abstraction-same-modality.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Single driver + adapters pattern, not three parallel scripts | Three scripts | Driver with hand-copy adapters | Driver + abstract adapter contract |
| Result schema defined once (dataclass or protobuf), per-episode and per-task | Free-form | Per-task only | Per-episode + per-task + JSONL serialization |
| Each adapter implements the full contract (make / abstraction / dof / version / asset_sha) | Partial | Some adapters complete | All three complete |
| Task list is YAML with task id + success criterion | Hard-coded | YAML, no criterion | YAML with criterion copied into the result |
| Sweep streams JSONL; crash-resumable | One-shot | Streams but no resume | Streams + resume on `sweep_id` |
| Metrics are normalized where possible and flagged where not | Aggregated regardless | Normalized without flag | Normalized where possible; abstraction / modality next to every row |
| Confounds note covers Section 2.9's six dimensions | Missing | ≤ 3 dimensions | All 6 with per-simulator detail |
| Reproducibility log (`sweep_run.yaml`) complete | Missing | Partial | Complete with hardware, policy SHA, per-simulator version + asset SHA |

**Pass threshold:** 12 / 16, **no 0** on adapter-contract,
confounds-note, or reproducibility-log rows.

## 5. Common mistakes

- **Three parallel scripts.** Rejection. The whole point is to
  force a unified schema.
- **Aggregating success rates across simulators.** Different
  success criteria, different action abstractions, different
  contact models. Do not compute an "average success rate across
  simulators" without the confounds note disclosing exactly what
  is being averaged.
- **Shaping reward reported as the headline metric.** Shaped reward
  is per-simulator, per-task. Success rate is the only
  cross-simulator-comparable metric and even it has caveats.
- **Mixing conda envs.** ManiSkill, RoboCasa, and OmniGibson have
  conflicting dependency trees (JAX vs PyTorch versions, Numpy
  versions, CUDA versions). Keep them in separate envs; the
  harness launches each adapter in its own env.
- **Not hashing assets.** RoboCasa and OmniGibson download their
  asset packs; a silent re-download of a revised pack looks like
  a policy regression. Hash the asset root.
- **Not pinning `task_success_criterion`.** The simulators
  occasionally tighten or loosen the criterion between minor
  versions. Pin by copying the predicate into the result.
- **Vision policy evaluated with different DR per simulator.** The
  "winner" is the simulator whose default DR is closest to
  training. Apply the same DR protocol (Exercise 01) across
  stacks; note any deviations.
- **No streaming output.** The sweep crashes at task 7 of 9 after
  4 hours; all data lost. Always stream to disk.
- **Env not closed between tasks.** OmniGibson in particular leaks
  memory. Close the env; collect objects; move on.
- **Policy not frozen.** The sweep is on a **frozen** policy
  checkpoint. Any policy fine-tune during the sweep invalidates
  cross-task comparisons.
- **Reporting wall-clock without GPU model.** Numbers are useless
  without hardware. Log driver, GPU, host.
- **Ignoring "experimental" features.** Some tasks in each stack
  are marked experimental and change semantics between versions.
  Flag them in the task list; results from them are preliminary.
- **Running on a shared GPU.** Non-deterministic throughput and
  OOM kills. One sweep per GPU.
- **Sweep too small to say anything.** 3 × 1 × 1 × 10 (= 30
  episodes per stack) is noise. 3 × 3 × 3 × 100 is the floor.
- **Using OmniGibson's online object sampling during a reproducible
  sweep.** It changes object placement across runs. Disable for
  benchmarks; enable only for training.
- **Not timestamping each episode.** When a result is surprising
  later, you cannot cross-reference it with a wall-clock event
  (driver crash, OOM, cooling throttle). Log start/end per
  episode.

## 6. References

- **ManiSkill3 — A Unified GPU-Accelerated Robotics Simulator and
  Benchmark (Tao et al., 2024).** Task definitions and the
  GPU-parallel training path used by the ManiSkill adapter.
  <https://arxiv.org/abs/2410.00425>, <https://maniskill.ai/>
- **ManiSkill2 — A Unified Benchmark for Generalizable Manipulation
  Skills (Gu et al., 2023).** Prior benchmark paper; still
  canonical for the task family and success-criterion conventions.
  <https://arxiv.org/abs/2302.04659>
- **RoboCasa — Large-Scale Simulation of Everyday Tasks for
  Generalist Robots (Nasiriany et al., RSS 2024).** Household-
  scale manipulation benchmark; the RoboCasa adapter wraps it.
  <https://arxiv.org/abs/2406.02523>, <https://robocasa.ai/>
- **Robosuite — A Modular Simulation Framework and Benchmark for
  Robot Learning (Zhu et al.).** RoboCasa's underlying simulator;
  the `OSC_POSE` controller and `has_renderer`/`use_camera_obs`
  knobs used in `robocasa.py`.
  <https://github.com/ARISE-Initiative/robosuite>
- **BEHAVIOR-1K: A Human-Centered, Embodied AI Benchmark with
  1,000 Everyday Activities and Realistic Simulation (Li et al.,
  CoRL 2022/2023).** OmniGibson's benchmark context.
  <https://behavior.stanford.edu/>
- **OmniGibson documentation.** Reference for the `BehaviorTask`
  config, scene setup, and robot action space.
  <https://behavior.stanford.edu/omnigibson/>
- **Gymnasium documentation.** The `(obs, reward, terminated,
  truncated, info)` contract the adapters normalize to.
  <https://gymnasium.farama.org/>
- **NVIDIA Isaac Sim documentation.** OmniGibson's simulator;
  contact-model notes referenced in the confounds section.
  <https://docs.isaacsim.omniverse.nvidia.com/>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5
  and Measure 2.7.** Cross-environment comparison and the
  confounds disclosure are Measure-function artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning,
  ML06 AI Supply Chain Attacks.** Asset SHA pins protect against a
  silent asset pack change that would look like a policy regression.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Resource Development and Impact tactics.**
  Pinning simulator + asset versions ties a benchmark result to a
  specific environment for post-incident forensics.
  <https://atlas.mitre.org/>
