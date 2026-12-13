# exercise-04: Isaac Lab Massively-Parallel RL Training — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-04-isaac-lab-massively-parallel-rl-training.md`
> Exercise type: implementation drill (Isaac Lab task + massively-parallel PPO run) with ops and reproducibility checklist

## 1. Solution overview

**Isaac Lab** is NVIDIA's RL environment stack on top of Isaac Sim.
It specializes in **massively-parallel RL on a single GPU** — tens
of thousands of simulated environments stepping in lockstep, with a
tight integration to RSL-RL, SKRL, Stable-Baselines3, and RL-Games.
It is the standard scale-out path for contact-rich manipulation and
legged locomotion where MJX's `mjx.step` is not yet feature-complete
(complex contact, deformables, RGBD rendering).

Exercise 04 sits one notch up from Exercise 05 of mod-104 (wrap a
task) and one notch below Exercise 03 of this module (scale on
MJX). The learner must:

1. Start from a correctly wrapped Isaac Lab task (reuse mod-104's
   Exercise 05 solution as the baseline).
2. **Tune the task for massively-parallel training** — `num_envs`
   scaling curve, physics-stepping budget, decimation, actuator
   model, and DR volume calibrated so the GPU is saturated.
3. **Wire a production-grade RSL-RL PPO config** with explicit
   justification for every hyperparameter.
4. **Run a full training sweep**, measure time-to-threshold vs
   `num_envs`, and report the scaling knee.
5. **Package the run artifact set** — checkpoints, tensorboard, env
   / agent configs, Isaac Lab + Isaac Sim versions, GPU driver
   version, and seed — so the run is reproducible from a clean VM.

The grader cares about four things:

1. **Scaling evidence.** A plot of wall-clock-to-threshold vs
   `num_envs` with at least three points; identify the knee where
   adding envs stops helping.
2. **Decimation and physics `dt` match the task.** A standard
   source of silent failures: 30 Hz policy + 1/60 s physics + stiff
   contact → divergence. Document and justify.
3. **DR declared as `EventTerm`s** (same lesson as Exercise 01)
   with ranges that are still trainable at scale. Wide DR at
   `num_envs=64k` is cheap; narrow DR with the same sample budget
   is strictly weaker.
4. **Reproducibility artifacts.** The run folder contains every
   fact a reviewer needs to regenerate the run.

The example task continues to be the **"planar arm reach"** from
mod-104 Exercise 05, scaled up to the setting that saturates a
single GPU.

Normative references drawn on below:

- **Isaac Lab documentation.** Authoritative reference for the APIs
  and task registration conventions used here.
  <https://isaac-sim.github.io/IsaacLab/>
- **Rudin et al., Learning to Walk in Minutes Using Massively
  Parallel Deep Reinforcement Learning (CoRL 2021).** Motivates
  the "thousands of parallel envs on one GPU" training regime.
  <https://arxiv.org/abs/2109.11978>
- **Schulman et al., Proximal Policy Optimization Algorithms
  (2017).** The PPO hyperparameter conventions.
  <https://arxiv.org/abs/1707.06347>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Scaling and
  reproducibility evidence belongs in the Measure-function artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>

## 2. Implementation (worked answer)

### 2.1 Task baseline

Reuse `mod-104/exercise-05` verbatim as the starting point — the
`ManagerBasedRLEnvCfg` scene / observations / actions / rewards /
terminations / events / commands pattern is already correct and
pass-rubric. This exercise layers on four changes:

1. **Scale `num_envs`** from the dev value (4096) up to the
   training value (16384 – 65536) under a parameterized config.
2. **Tighten physics**: `sim.dt = 1 / 200`, `decimation = 4` →
   policy at 50 Hz. For locomotion variants push to `1 / 500`
   physics.
3. **Add DR volume** (per Exercise 01) so the scale-out is
   *useful*, not just big.
4. **Switch the agent runner from dev to production config**:
   RSL-RL PPO with the hyperparameters of Section 2.3.

### 2.2 Scaling knob config

```python
# planar_arm_reach_env_cfg.py — scale knobs.
from omni.isaac.lab.utils import configclass


@configclass
class PlanarArmReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: PlanarArmSceneCfg = PlanarArmSceneCfg(num_envs=16384, env_spacing=1.2)
    # ... other blocks reused from mod-104 Ex 5 ...

    def __post_init__(self):
        # Physics: 200 Hz for stable contact + 50 Hz policy.
        self.sim.dt = 1.0 / 200.0
        self.decimation = 4

        # Episode length (s) and horizon match.
        self.episode_length_s = 5.0

        # Render only during play, not during training.
        self.sim.render_interval = self.decimation  # irrelevant when headless
        self.viewer.resolution = (1280, 720)

        # Massively-parallel defaults:
        # - reduce substep physics to the minimum stable count;
        # - disable per-env collision pairs that are not needed (gripper vs
        #   other gripper across envs — saved automatically by env_spacing).
        self.sim.physx.solver_type = 1            # TGS, stabler than PGS under contact
        self.sim.physx.max_position_iteration_count = 4
        self.sim.physx.max_velocity_iteration_count = 1
        self.sim.physx.bounce_threshold_velocity = 0.2
        self.sim.physx.gpu_max_rigid_contact_count = 2**23
        self.sim.physx.gpu_max_rigid_patch_count = 2**23
        self.sim.physx.gpu_found_lost_pairs_capacity = 2**22
        self.sim.physx.gpu_total_aggregate_pairs_capacity = 2**22
```

Design decisions:

- **`env_spacing=1.2`** — enough that the arm's workspace does not
  cross the grid boundary, small enough that 16k envs fit in a
  reasonable area. Too large and the camera / rendering overhead
  grows unnecessarily (even headless).
- **`physx.solver_type = 1 (TGS)`** — TGS (Temporal Gauss-Seidel)
  is PhysX's recommended solver for contact-rich scenes; PGS is
  cheaper but less stable under stiff contact.
- **PhysX GPU capacity knobs**. The defaults are tuned for small
  numbers of envs. At 16k envs the contact pair, patch, and
  found/lost pair buffers overflow silently and the sim quietly
  wrong. Raise them with the `num_envs` scale.
- **No render during training.** `--headless` at launch, and the
  viewer resolution only applies to play scripts.
- **Rendering explicitly disabled during training steps.** Vision
  observations are not needed for state-based tasks; even one
  render per policy step at `num_envs=16k` is prohibitive.

### 2.3 PPO runner config

```python
# agents/rsl_rl_cfg.py
from omni.isaac.lab.utils import configclass
from omni.isaac.lab_tasks.utils.wrappers.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class PlanarArmReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    # ---- rollout budget per update ----
    num_steps_per_env = 24           # 24 * 16384 = 393k transitions / update
    max_iterations = 1500            # ~ 590M transitions total
    save_interval = 50
    experiment_name = "planar_arm_reach_scale"
    empirical_normalization = True   # obs/reward running-mean normalization

    # ---- network ----
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[128, 128, 64],
        critic_hidden_dims=[128, 128, 64],
        activation="elu",
    )

    # ---- PPO algorithm ----
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=5e-3,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )
```

Justifications per row:

- **`num_steps_per_env = 24`**. At 50 Hz policy, 24 steps = 0.48 s
  of horizon per rollout. Gamma=0.99 → effective horizon ≈ 100
  steps = 2 s; the rollout should cover a meaningful fraction of
  that. 24 is the smallest value that does not break the advantage
  estimator for this task.
- **`max_iterations = 1500`**. ~590M transitions is 2–3× the
  budget this task actually needs; the overshoot lets the sweep in
  Section 2.5 fit a real time-to-threshold curve.
- **`empirical_normalization = True`**. Running mean/std on obs is
  worth 2–3× convergence speed on this task. Reward normalization
  is RSL-RL's default and stays on.
- **`init_noise_std = 1.0`**. Actions are normalized to `[-1, 1]`,
  so σ=1 is ≈ one full action range. Smaller stds under-explore;
  larger diverge early.
- **`actor_hidden_dims = [128, 128, 64]`**. 10-D observation, 2-D
  action; this network is well inside the overparameterized regime
  and converges reliably. Going larger does not help at this task
  scale.
- **`clip_param = 0.2`**, **`gamma = 0.99`**, **`lam = 0.95`**,
  **`desired_kl = 0.01`**. Standard PPO numbers. The adaptive LR
  schedule tracks `desired_kl` by scaling LR up or down.
- **`entropy_coef = 5e-3`**. Enough to keep exploration alive past
  the shaping plateau; small enough not to stall convergence.
- **`num_mini_batches = 4`, `num_learning_epochs = 5`**.
  Batch = `num_envs * num_steps_per_env / num_mini_batches` =
  `16k * 24 / 4` = 98 304. GPU-friendly. Five epochs is the PPO
  canonical.

### 2.4 Launch and logging

```bash
# Train, headless, with a seed and run folder.
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-PlanarArm-Reach-v0 \
  --num_envs 16384 \
  --seed 42 \
  --headless \
  --max_iterations 1500 \
  --experiment_name planar_arm_reach_scale \
  --run_name "${GIT_SHA}_${DATE}"
```

Deliverable artifacts (per run):

```
logs/rsl_rl/planar_arm_reach_scale/<run_name>/
├── params/
│   ├── agent.yaml                     # PPO runner config
│   └── env.yaml                       # env config snapshot
├── events.out.tfevents.*              # tensorboard
├── model_0.pt, model_50.pt, …, model_1500.pt
├── git_sha.txt
├── isaac_sim_version.txt
├── isaac_lab_version.txt
├── nvidia_driver.txt                  # nvidia-smi --query-gpu=driver_version
├── gpu_info.txt                       # nvidia-smi
└── seed.txt
```

A small `log_run_env.sh` helper that emits these files after
training starts is the clean solution; a manual `cp` is acceptable
for the exercise.

### 2.5 Scaling sweep

The deliverable artifact of the exercise is a **wall-clock-to-
threshold vs `num_envs`** curve. Threshold: "mean episode return
> 70" (task-specific; adjust to the actual task's shaped reward).
Procedure:

```python
# sweep_num_envs.py
import subprocess, time, json, pathlib

NUM_ENVS = [1024, 4096, 16_384, 65_536]
RESULTS = {}


def _time_to_threshold(log_dir: pathlib.Path, threshold: float) -> float:
    """Scan tensorboard for the first iteration where mean reward crosses threshold."""
    # Pseudocode — use tensorboard API or parse TB events.
    ...


for n in NUM_ENVS:
    run_name = f"sweep_{n}"
    t0 = time.time()
    subprocess.run([
        "python", "scripts/reinforcement_learning/rsl_rl/train.py",
        "--task", "Isaac-PlanarArm-Reach-v0",
        "--num_envs", str(n),
        "--seed", "42",
        "--headless",
        "--max_iterations", "1500",
        "--experiment_name", "planar_arm_reach_scale",
        "--run_name", run_name,
    ], check=True)
    wall = time.time() - t0
    log_dir = pathlib.Path(
        f"logs/rsl_rl/planar_arm_reach_scale/{run_name}"
    )
    t_thresh = _time_to_threshold(log_dir, threshold=70.0)
    RESULTS[n] = {"wall_s": wall, "t_threshold_s": t_thresh}


pathlib.Path("sweep_results.json").write_text(json.dumps(RESULTS, indent=2))
```

Report shape (illustrative; the deliverable is the measured table):

```
num_envs    wall-clock to threshold (s)   steps/s     notes
1024        ~X                             ~Y          baseline
4096        ~X / 2                         ~Y * 2      linear
16384       ~X / 4                         ~Y * 4      near-linear
65536       ~X / 4                         ~Y * 4      knee: no further speedup
```

Note: the exact steps/s and wall-clock values are hardware- and
Isaac-Lab-version-specific; the sweep produces them on the training
GPU and the deliverable commits the measured table and the
`nvidia-smi` log.

The **knee** — the `num_envs` past which more envs stop helping —
is the single most important datum. It tells you where the training
loop is bottlenecked (GPU memory, policy forward pass, physics
step, PhysX contact buffers). Knee analysis:

- If knee is **memory-bound**, free memory first: smaller images,
  smaller networks, fewer contact pairs.
- If knee is **policy-forward bound**, try larger policy batches
  per update (fewer bigger gradient steps).
- If knee is **PhysX bound**, raise `gpu_max_rigid_contact_count`
  etc. (Section 2.2) and verify no `PhysX` overflow in the log.

### 2.6 DR volume at scale

With 16k–64k envs, each DR parameter is sampled thousands of times
per iteration. This is where DR is actually cheap enough to be
wide. Reuse Exercise 01's DR table verbatim. Validate:

- **Per-reset DR actually fires.** Log the randomized values and
  confirm the empirical range matches declared bounds.
- **No DR causes NaN.** The scale makes NaN detection free:
  `assert not torch.isnan(obs).any()` inside a callback catches it
  immediately.

### 2.7 Reproducibility log

Every artifact under `params/` must exist; additionally, the run
folder must contain a `run.yaml` with:

```yaml
isaac_lab_version: 1.x.x
isaac_sim_version: 4.x.x
nvidia_driver: "550.xx"
cuda_version: "12.x"
pytorch_version: "2.x.x"
num_envs: 16384
seed: 42
git_sha: "..."
mjcf_or_usd_sha256: "..."
agent_config_sha256: "..."
env_config_sha256: "..."
start_time: "2026-XX-XX ..."
wall_clock_s: ...
final_mean_return: ...
```

## 3. Validation steps

1. **Env still passes mod-104 Exercise 05 rubric.** Nothing in the
   scaling changes breaks the manager structure or termination
   semantics.
2. **Dry run at `num_envs=16`** completes 50 iterations without
   NaN, verifying the full pipeline works at small scale.
3. **Full run at `num_envs=16384`** completes without PhysX
   overflow warnings in stderr.
4. **Scaling sweep executes.** `sweep_num_envs.py` runs end-to-end;
   `sweep_results.json` written.
5. **Scaling knee identified and documented.** The report states
   where linear scaling stops and why.
6. **Reward threshold reached.** Within the committed iteration
   budget, mean episode return crosses the declared threshold on
   the committed seed.
7. **Deterministic rollout.** Re-running `play.py` with the final
   checkpoint and the same seed reproduces returns within an
   acceptable tolerance (floating-point non-determinism in CUDA is
   expected; the policy's deterministic action trace should still
   be close).
8. **Artifact set complete.** Every file in Section 2.4's list is
   present under the run folder.
9. **DR volume realized.** Empirical randomized-parameter ranges
   match declared ranges.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| `num_envs` is parameterized; dev (small) and training (large) runs both exist | Hard-coded | Parameterized, only one run demonstrated | Parameterized; both scales demonstrated in logs |
| Physics `dt` and `decimation` justified in the config comments | Defaults, no justification | Values chosen, no justification | Values + one-line justification per row |
| PhysX GPU capacity knobs raised to match `num_envs` | Defaults → overflow | Raised but not sized | Raised with sizing argument |
| PPO runner hyperparameters each justified | No justification | Some justification | Every row justified against task scale |
| Scaling sweep run and committed with ≥ 3 points | No sweep | One point | ≥ 3 points + knee identified |
| Reproducibility artifacts (versions, SHAs, driver) committed | Missing | Partial | All fields of Section 2.7 present |
| DR declared as `EventTerm`s, not inline randomness | Inline | Some events, some inline | All events |
| Headless training (no renderer during RL) | Renders during training | Headless configured but renders in callbacks | Headless and verified from GPU metrics |

**Pass threshold:** 12 / 16, with **no 0** on the scaling-sweep,
reproducibility, or DR-is-events rows.

## 5. Common mistakes

- **Scaling `num_envs` without raising PhysX capacity.** Contact
  pair / patch / aggregate-pair buffers overflow; sim silently
  wrong; reward collapses. Always size the PhysX caps with
  `num_envs`.
- **Rendering during training.** Easy to leave on from a dev run;
  silently costs 5–10× throughput. `--headless` and a `nvidia-smi
  dmon` check should flag it.
- **`decimation=1` with `sim.dt=1/60`.** Policy at 60 Hz under
  stiff contact → explosions under DR. Use `dt=1/200, decimation=4`
  for arms, `dt=1/500, decimation=4` for feet.
- **Not setting `empirical_normalization=True`.** PPO convergence
  slows 2–3×. Essentially free to turn on.
- **Hidden dims too large for the obs size.** A 1024×1024 MLP on
  10-D obs trains slowly and overfits noise. Start at 128×128 for
  arm-scale tasks.
- **`num_mini_batches` not matched to batch size.** Mini-batches
  smaller than ~4096 are under-utilized on GPU; mini-batches
  larger than `num_envs * num_steps_per_env` fail the slice.
- **No sweep.** "I trained with 16k envs and it worked" is not
  evidence of scale-out. The knee plot is.
- **Sweep varies two things at once (envs and seeds).** Sweep per
  `num_envs` with a fixed seed; separately sweep seeds at the
  chosen `num_envs`. Otherwise the knee is noise.
- **No `isaac_sim_version.txt` / `isaac_lab_version.txt`.** The two
  change frequently and often break backward compatibility. Six
  months later nobody can reproduce the run.
- **Seed not propagated.** RSL-RL uses `--seed`; Isaac Lab plumbs
  it into env resets. Both must be set. `torch.use_deterministic_algorithms`
  cannot be fully on in Isaac Sim, so expect small-scale
  non-determinism — log and accept, don't chase.
- **DR ranges that make the task unlearnable at scale.** Scale is
  an opportunity for more DR, not a license. Verify with Exercise
  01's OAT sweep.
- **Fire-and-forget on a shared GPU.** Multiple runs on the same
  GPU contend for PhysX buffers; both silently misbehave. Pin one
  run per GPU with `--physics_gpu`.
- **Skipping the small-scale dry run.** Full-scale crashes are
  expensive; always dry-run at `num_envs=16` first.
- **Checkpoints too sparse.** `save_interval=200` with a 1500-iter
  run saves 7 checkpoints. If training diverges at iter 1480 you
  lose everything after 1400. 50 is a safer default.
- **Reward threshold measured on the training distribution.** The
  deliverable is also eval-under-fixed-sim (Exercise 06); do not
  conflate.

## 6. References

- **NVIDIA Isaac Lab documentation.** Authoritative reference for
  `ManagerBasedRLEnv`, `EventTerm`, PPO runner integration, and
  the task registration conventions.
  <https://isaac-sim.github.io/IsaacLab/>
- **NVIDIA Isaac Sim documentation.** Underlying simulator;
  references used for the PhysX GPU capacity knobs of Section 2.2.
  <https://docs.isaacsim.omniverse.nvidia.com/>
- **NVIDIA PhysX documentation (TGS solver, GPU buffers).** The
  solver-choice and capacity-sizing rationale.
  <https://developer.nvidia.com/physx-sdk>
- **Rudin et al., Learning to Walk in Minutes Using Massively
  Parallel Deep Reinforcement Learning (CoRL 2021).** Motivates
  the massively-parallel training approach and the scaling-sweep
  discipline. <https://arxiv.org/abs/2109.11978>
- **Makoviychuk et al., Isaac Gym — High Performance GPU-Based
  Physics Simulation For Robot Learning (2021).** Predecessor of
  Isaac Lab; reference for GPU-parallel RL training.
  <https://arxiv.org/abs/2108.10470>
- **Schulman et al., Proximal Policy Optimization Algorithms
  (2017).** PPO algorithm and hyperparameter conventions.
  <https://arxiv.org/abs/1707.06347>
- **RSL-RL.** The PPO runner used in the solution.
  <https://github.com/leggedrobotics/rsl_rl>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5,
  2.7, 2.11.** Scaling evidence, reproducibility pins, and version
  logging are Measure-function artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML06 AI Supply Chain
  Attacks.** The SHA pins and Isaac Lab/Sim version logging are
  the mitigation for a silently-upgraded simulator producing a
  policy with different behavior.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Resource Development: Compromise Compute
  Infrastructure.** Pinning the run to a specific GPU + driver +
  PhysX version ties a trained policy to a specific environment
  for post-incident forensics. <https://atlas.mitre.org/>
