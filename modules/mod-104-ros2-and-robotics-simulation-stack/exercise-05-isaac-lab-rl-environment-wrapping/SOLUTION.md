# exercise-05: Isaac Lab RL Environment Wrapping — Solution

> Module: `mod-104-ros2-and-robotics-simulation-stack`
> Paired learning file: `lessons/mod-104-ros2-and-robotics-simulation-stack/exercises/exercise-05-isaac-lab-rl-environment-wrapping.md`
> Exercise type: implementation drill (runnable Isaac Lab task + RL training config) + review checklist

## 1. Solution overview

**Isaac Lab** (the successor to NVIDIA's Orbit framework) is the GPU-
accelerated RL environment stack that runs on top of Isaac Sim. It
gives you thousands of parallel environments on a single GPU and
ships RL framework bindings for RSL-RL, SKRL, Stable-Baselines3, and
RL-Games. The exercise asks you to **wrap a new task as an Isaac Lab
environment** correctly — not to train a policy, but to put the
scaffolding in place such that a policy *could* be trained safely.

The grader cares about four things:

1. **Correct environment configuration.** A `ManagerBasedRLEnvCfg`
   (or `DirectRLEnvCfg`) with the right scene, observations, actions,
   rewards, terminations, and command generators. Getting any one of
   those wrong silently biases training.
2. **Clean observation/action spaces.** Observations are box or dict
   spaces that match the policy's expectation; actions are bounded
   and scaled; both are *the same shape across every parallel env*.
3. **Reproducible resets.** Every episode starts from a deterministic
   distribution seeded by the env. A failed reset (NaN, nan
   initial state) silently poisons training.
4. **Domain randomisation + termination contracts.** DR is defined
   declaratively in the env config, not sprinkled through the step
   function. Termination has an explicit **time-out** vs **failure**
   distinction so that bootstrapping is correct.

The example task used throughout is **"keep a 2-DoF planar arm's
end-effector within 5 cm of a randomised target point"** — the same
arm as Exercise 04. It is the smallest task that exercises every
piece of Isaac Lab machinery the rubric cares about.

The Isaac Lab API names referenced below (`ManagerBasedRLEnvCfg`,
`SceneEntityCfg`, `mdp.observations.joint_pos`, and the `omni.isaac.lab`
package path) change across minor Isaac Lab versions. Before running
any of this code, verify the imports against the Isaac Lab version
pinned in Exercise 03's install step and adjust the import paths
rather than the structure.

## 2. Implementation (worked answer)

### 2.1 File layout

```
tasks/planar_arm_reach/
├── __init__.py                         # task registration with gymnasium
├── planar_arm_reach_env_cfg.py         # ManagerBasedRLEnvCfg
├── mdp/
│   ├── __init__.py
│   ├── observations.py                 # custom observation terms
│   ├── rewards.py                      # custom reward terms
│   ├── terminations.py                 # custom termination terms
│   └── commands.py                     # target-pose command generator
├── agents/
│   ├── rsl_rl_cfg.py                   # RSL-RL PPO config
│   └── skrl_cfg.yaml                   # SKRL PPO config
└── scripts/
    ├── train_rsl_rl.py
    └── play.py                         # roll out a trained policy
```

Isaac Lab's recommended structure is a **manager-based** environment
plus one YAML/dataclass per agent runner. This keeps the environment
decoupled from any specific RL library.

### 2.2 `planar_arm_reach_env_cfg.py`

```python
"""Isaac Lab environment config for the planar-arm reach task."""

from __future__ import annotations

import math

import omni.isaac.lab.sim as sim_utils
from omni.isaac.lab.assets import ArticulationCfg, AssetBaseCfg
from omni.isaac.lab.envs import ManagerBasedRLEnvCfg
from omni.isaac.lab.managers import (
    EventTermCfg as EventTerm,
    ObservationGroupCfg as ObsGroup,
    ObservationTermCfg as ObsTerm,
    RewardTermCfg as RewTerm,
    SceneEntityCfg,
    TerminationTermCfg as DoneTerm,
    CommandTermCfg as CommandTerm,
)
from omni.isaac.lab.scene import InteractiveSceneCfg
from omni.isaac.lab.utils import configclass
import omni.isaac.lab.envs.mdp as mdp

from .mdp import commands as custom_commands
from .mdp import observations as custom_obs
from .mdp import rewards as custom_rewards
from .mdp import terminations as custom_terminations


# ---------------------------------------------------------------------------
# Scene
# ---------------------------------------------------------------------------

@configclass
class PlanarArmSceneCfg(InteractiveSceneCfg):
    """4096 copies of the planar arm on a 64x64 grid, 1.5 m apart."""
    ground = AssetBaseCfg(
        prim_path="/World/ground",
        spawn=sim_utils.GroundPlaneCfg(),
    )
    light = AssetBaseCfg(
        prim_path="/World/light",
        spawn=sim_utils.DomeLightCfg(intensity=2000.0, color=(1, 1, 1)),
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UsdFileCfg(
            usd_path="/path/to/usd/planar_arm.usd",
            activate_contact_sensors=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 0.0),
            joint_pos={"shoulder_joint": 0.0, "elbow_joint": 0.0},
        ),
        actuators={},     # fill in from the USD drive config
    )


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

@configclass
class ActionsCfg:
    """Normalized joint-position targets."""
    joint_pos = mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=["shoulder_joint", "elbow_joint"],
        scale=math.pi,                  # policy outputs in [-1, 1]
        use_default_offset=True,
    )


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------

@configclass
class ObservationsCfg:
    @configclass
    class PolicyCfg(ObsGroup):
        joint_pos = ObsTerm(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
        joint_vel = ObsTerm(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": SceneEntityCfg("robot")},
            scale=0.1,
        )
        target_pos = ObsTerm(
            func=custom_obs.target_pos_in_robot_frame,
            params={"command_name": "target_pose"},
        )
        last_action = ObsTerm(func=mdp.last_action)

        def __post_init__(self):
            self.enable_corruption = True      # applies noise if configured
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()


# ---------------------------------------------------------------------------
# Commands (randomised target pose per episode)
# ---------------------------------------------------------------------------

@configclass
class CommandsCfg:
    target_pose = CommandTerm(
        class_type=custom_commands.PlanarTargetCommand,
        asset_name="robot",
        resampling_time_range=(5.0, 5.0),   # new target every 5 s
        debug_vis=False,
    )


# ---------------------------------------------------------------------------
# Rewards
# ---------------------------------------------------------------------------

@configclass
class RewardsCfg:
    distance = RewTerm(
        func=custom_rewards.reach_distance_reward,
        weight=1.0,
        params={"std": 0.1},
    )
    action_rate = RewTerm(
        func=mdp.action_rate_l2, weight=-0.001,
    )
    joint_vel = RewTerm(
        func=mdp.joint_vel_l2, weight=-0.0001,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # Alive bonus prevents the common "end the episode early to maximise reward" failure.
    alive = RewTerm(func=mdp.is_alive, weight=0.01)


# ---------------------------------------------------------------------------
# Terminations — explicit time-out vs failure
# ---------------------------------------------------------------------------

@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    joint_limit = DoneTerm(
        func=custom_terminations.joint_limit_violation,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit_margin": 0.05},
    )


# ---------------------------------------------------------------------------
# Events — resets and domain randomisation
# ---------------------------------------------------------------------------

@configclass
class EventsCfg:
    reset_joint_pos = EventTerm(
        func=mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "position_range": (-0.3, 0.3),
            "velocity_range": (-0.1, 0.1),
        },
    )
    randomize_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "static_friction_range": (0.4, 0.8),
            "dynamic_friction_range": (0.3, 0.7),
            "restitution_range": (0.0, 0.1),
            "num_buckets": 64,
        },
    )
    randomize_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*link.*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )


# ---------------------------------------------------------------------------
# Top-level env config
# ---------------------------------------------------------------------------

@configclass
class PlanarArmReachEnvCfg(ManagerBasedRLEnvCfg):
    scene: PlanarArmSceneCfg = PlanarArmSceneCfg(num_envs=4096, env_spacing=1.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventsCfg = EventsCfg()

    def __post_init__(self):
        self.decimation = 4           # policy at 50 Hz, physics at 200 Hz
        self.episode_length_s = 5.0   # matches target resampling time
        self.sim.dt = 1 / 200.0
        self.sim.render_interval = self.decimation
        self.viewer.eye = (3.5, 3.5, 2.0)
```

Design decisions the rubric grades:

- **`ManagerBasedRLEnvCfg`, not a hand-rolled `gym.Env`.** The
  manager-based pattern is Isaac Lab's documented path — scene,
  obs, action, reward, termination, event, command each live in
  their own manager with declarative terms. A monolithic `step()`
  is not the idiomatic answer.
- **Observations as a single `policy` group that is concatenated to a
  flat vector.** Multi-group observations are supported for
  asymmetric actor-critic; use them only when needed. `enable_corruption
  = True` makes noise additions declarative (configured globally
  elsewhere), not inline in each term.
- **Actions are normalised to `[-1, 1]` with `scale=pi`.** The policy
  sees a bounded space; the env de-normalises. Unbounded actions are
  the single most common silent training failure.
- **Explicit `time_out` termination with `time_out=True`.** This is
  the Isaac Lab contract that tells the agent "do not bootstrap past
  this terminal, but do bootstrap past the *failure* terminal". GAE /
  bootstrap correctness depends on this flag.
- **Domain randomisation declared as `EventTerm`s with `mode="startup"`
  or `mode="reset"`**, not sprinkled through the step function.
  Isaac Lab guarantees determinism by reseeding each environment on
  reset; inline randomness breaks that.
- **`decimation=4` with physics `dt = 1/200`.** Policy runs at 50 Hz,
  physics at 200 Hz. Mismatches between these two are a common
  failure: too coarse and the simulator explodes; too fine and the
  policy is slow to train.

### 2.3 Custom MDP terms

#### 2.3.1 `mdp/commands.py` — target pose generator

```python
"""Randomised target pose command for the planar arm."""

from __future__ import annotations
import math

import torch
from omni.isaac.lab.managers import CommandTerm, CommandTermCfg


class PlanarTargetCommand(CommandTerm):
    """Samples a target (x, y) in the arm's reachable annulus."""

    cfg: CommandTermCfg

    def __init__(self, cfg: CommandTermCfg, env):
        super().__init__(cfg, env)
        self.target_pos = torch.zeros(env.num_envs, 2, device=env.device)

    @property
    def command(self) -> torch.Tensor:
        return self.target_pos

    def _update_command(self):
        pass   # static between resamples

    def _resample_command(self, env_ids: torch.Tensor):
        # Reachable annulus: inner r 0.15 m, outer r 0.50 m.
        n = env_ids.numel()
        radius = 0.15 + 0.35 * torch.rand(n, device=self.device)
        theta = (2 * math.pi) * torch.rand(n, device=self.device)
        self.target_pos[env_ids, 0] = radius * torch.cos(theta)
        self.target_pos[env_ids, 1] = radius * torch.sin(theta)
```

The annulus bounds come from the arm's forward-kinematics reach.
Sampling *outside* the reach guarantees the agent never achieves zero
distance and the task is impossible — a frequent source of "my reward
asymptotes well above zero".

#### 2.3.2 `mdp/observations.py`

```python
import torch
from omni.isaac.lab.envs import ManagerBasedRLEnv
from omni.isaac.lab.utils.math import quat_rotate_inverse, subtract_frame_transforms


def target_pos_in_robot_frame(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return the target (dx, dy) in the robot's body frame."""
    command = env.command_manager.get_command(command_name)
    # For a stationary base, "robot frame" is world frame - robot world pos.
    robot = env.scene["robot"]
    base_pos = robot.data.root_pos_w[:, :2]
    return command - base_pos
```

#### 2.3.3 `mdp/rewards.py`

```python
import torch
from omni.isaac.lab.envs import ManagerBasedRLEnv


def reach_distance_reward(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Gaussian-shaped reward on end-effector to target distance."""
    tool_pos = env.scene["robot"].data.body_pos_w[:, env.scene["robot"].find_bodies("tool0")[0][0], :2]
    base_pos = env.scene["robot"].data.root_pos_w[:, :2]
    tool_in_base = tool_pos - base_pos
    target = env.command_manager.get_command("target_pose")
    d2 = torch.sum((tool_in_base - target) ** 2, dim=-1)
    return torch.exp(-d2 / (std * std))
```

#### 2.3.4 `mdp/terminations.py`

```python
import torch
from omni.isaac.lab.envs import ManagerBasedRLEnv
from omni.isaac.lab.managers import SceneEntityCfg


def joint_limit_violation(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg,
                          limit_margin: float = 0.0) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    lower = asset.data.soft_joint_pos_limits[..., 0] + limit_margin
    upper = asset.data.soft_joint_pos_limits[..., 1] - limit_margin
    pos = asset.data.joint_pos
    violated = (pos < lower) | (pos > upper)
    return violated.any(dim=-1)
```

Note: this is a *failure* termination (not `time_out=True`). Isaac
Lab handles the terminal correctly in bootstrapping because of that
flag.

### 2.4 Gymnasium registration (`__init__.py`)

```python
import gymnasium as gym
from .planar_arm_reach_env_cfg import PlanarArmReachEnvCfg

gym.register(
    id="Isaac-PlanarArm-Reach-v0",
    entry_point="omni.isaac.lab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": PlanarArmReachEnvCfg},
)
```

With the task registered, every Isaac Lab–ships-with runner
(`train.py`, `play.py`) can address it by ID — no extra plumbing.

### 2.5 RL agent config (RSL-RL PPO as the canonical example)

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
    num_steps_per_env = 24
    max_iterations = 500
    save_interval = 50
    experiment_name = "planar_arm_reach"
    run_name = ""
    empirical_normalization = False
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_hidden_dims=[64, 64],
        critic_hidden_dims=[64, 64],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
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

The runner is registered through `isaaclab_tasks` so `train.py
--task Isaac-PlanarArm-Reach-v0` picks up the agent config
automatically.

### 2.6 Training / rollout scripts

```bash
# Train (RSL-RL runner; adjust --task for other runners).
python scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-PlanarArm-Reach-v0 \
  --num_envs 4096 \
  --headless

# Deterministic rollout of a saved policy (visualised).
python scripts/reinforcement_learning/rsl_rl/play.py \
  --task Isaac-PlanarArm-Reach-v0 \
  --checkpoint logs/rsl_rl/planar_arm_reach/<run>/model_500.pt \
  --num_envs 16
```

The scripts are provided by Isaac Lab; you do not re-implement them.
If they are missing in the environment, something is wrong with the
Isaac Lab install (see Exercise 03).

### 2.7 Review checklist (deliverable)

**Scene**

- [ ] `scene.num_envs` is parameterised, not hard-coded, so CI can run
  with `num_envs=16`.
- [ ] `env_spacing` is at least 1.5× the robot's reach — otherwise
  parallel envs collide and reward is noisy.
- [ ] Ground plane and lighting present; otherwise RTX rendering
  produces black frames.

**Actions**

- [ ] Normalised to `[-1, 1]` and scaled explicitly in the config.
- [ ] Action rate / action magnitude penalised in the reward (prevents
  policies that learn to spam bang-bang).
- [ ] Action dimension matches the number of controlled joints.

**Observations**

- [ ] All terms vectorised over `num_envs`; no Python loops over envs.
- [ ] Every term returns the same shape for every env.
- [ ] Target position expressed **in the robot frame**, not the world
  frame — otherwise the policy learns env-grid coordinates.
- [ ] Last action is included (common for stabilising learning).
- [ ] Observation noise added via `enable_corruption`, not hand-rolled
  in the term function.

**Rewards**

- [ ] Shaped reward (Gaussian or `-distance`) plus **small negative**
  on action rate and velocity.
- [ ] `alive` bonus if any failure termination exists — otherwise the
  agent learns to trigger the failure to shorten episodes.
- [ ] No reward term that references a quantity that is **not** in the
  observation (makes the task non-Markovian for the policy).

**Terminations**

- [ ] `time_out` term marked `time_out=True`.
- [ ] Failure terminations (joint-limit, collision, etc.) **not**
  marked `time_out=True`.
- [ ] Combined terminations are OR'd; agents observe both via
  `extras`.

**Events / resets**

- [ ] Reset randomises joint positions and velocities inside the
  reachable range.
- [ ] Domain randomisation (mass, friction, start pose) declared as
  `EventTerm`s, not inline in `step`.
- [ ] Startup-mode terms applied once per episode; reset-mode terms
  applied on reset.

**RL runner config**

- [ ] `num_steps_per_env`, `max_iterations`, and `learning_rate`
  documented with a rationale.
- [ ] `gamma`, `lam` match `episode_length_s / (decimation * sim.dt)`
  — effective horizon not shorter than the task.
- [ ] Hidden dims appropriate for obs size (do not use a 1024-wide MLP
  for an 8-dim observation).

**Reproducibility**

- [ ] Env config seeds propagated through RNG (Isaac Lab wires this;
  verify it is not disabled).
- [ ] Logged hyperparameters + Isaac Lab version + Isaac Sim version
  in the run directory.
- [ ] `play.py` with the same seed produces bit-identical rollouts.

## 3. Validation steps

1. **Env registers.** `python -c "import gymnasium as gym; env =
   gym.make('Isaac-PlanarArm-Reach-v0')"` succeeds.
2. **Dry-run with random actions.**
   ```python
   env = gym.make("Isaac-PlanarArm-Reach-v0", num_envs=4)
   obs, _ = env.reset(seed=0)
   for _ in range(10):
       action = env.action_space.sample()
       obs, reward, terminated, truncated, info = env.step(action)
   ```
   No NaN in `obs` or `reward`; shapes stable across steps.
3. **Observation / action shape parity.** `obs["policy"].shape[-1]`
   matches what the actor-critic expects; `env.action_space.shape[-1]`
   matches `len(ActionsCfg.joint_pos.joint_names)`.
4. **Reset determinism.** Reset with `seed=0` twice; initial obs must
   be bit-identical.
5. **Time-out vs failure terminations.** Force the arm into a joint
   limit; `terminated=True`, `truncated=False`, and `info["time_outs"]`
   is False. Let the episode run out; `truncated=True` and
   `info["time_outs"]` is True.
6. **Train for 50 iterations.** Reward trends up monotonically on
   average; no NaN loss. (Full convergence is not expected inside
   the exercise.)
7. **Rollout.** `play.py` with the last checkpoint reaches the target
   within 5 cm for ≥ 80 % of resamples.
8. **Domain randomisation effective.** Log the randomised mass /
   friction per env on reset; distribution matches declared range.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| ManagerBased env config split into scene/obs/action/reward/termination/event | Monolithic env | Split but one manager missing | All six managers + commands |
| Actions normalised to `[-1, 1]` with action-rate penalty | Unbounded actions | Bounded, no action-rate penalty | Bounded + action-rate penalty in reward |
| Observations all in robot frame + last action + concatenated | World-frame obs | Robot frame but missing `last_action` | Robot frame, `last_action`, concatenated, vectorised |
| Rewards shaped + velocity/action penalties + `alive` bonus | Dense reward only | Shaped reward + 1 penalty | Shaped + both penalties + `alive` bonus |
| Terminations distinguish time-out vs failure with `time_out=True` | Single termination, no flag | Flag on time_out only, failure also time-out | Correct split + bootstrap handled by Isaac Lab |
| Domain randomisation declared as `EventTerm`s | Inline randomness in step | Some DR as events, some inline | All DR declared, startup vs reset modes correct |
| Gym registration + agent config (RSL-RL or SKRL) | Not registered | Registered, no agent config | Registered + agent config, `train.py` runs |
| Reproducibility: seeded resets, logged version info | Non-deterministic | Deterministic but no version log | Bit-identical rollouts with same seed + versions logged |

**Pass threshold:** 12 / 16, **no 0** on the termination-flagging,
action-space, or domain-randomisation rows.

## 5. Common mistakes

- **Unbounded actions.** Policy outputs `[-20, 20]` on a joint whose
  effort limit is 20 N·m, drives the integrator into infinity, Isaac
  Sim explodes. Always bound actions and scale in the env.
- **Target in world frame.** The policy learns "env 42 lives at
  world (x=63, y=12)". Transfer to any other grid fails. Keep
  observations in the robot frame.
- **Reward uses a quantity not in the observation.** Technically
  solvable with a recurrent policy but you have broken the Markov
  property for a stateless policy. Audit every reward term against
  the obs group.
- **Failure termination flagged `time_out=True`.** Bootstrapping past
  the terminal when it should truncate — the value function learns to
  include the post-failure return. Reward collapses.
- **No `alive` bonus with a failure termination.** Agent learns to
  trigger the failure to shorten the episode. Always add a small
  positive per-step reward when any failure termination exists.
- **Inline `torch.rand` inside `step`.** Breaks determinism, breaks
  CI parity. Use `EventTerm`.
- **`num_envs` too small during CI.** PPO's advantage estimator needs
  enough batches per iteration; 16 envs on PPO give unstable
  gradients. Use 16 for correctness checks only; scale back up for
  training.
- **`decimation` of 1 with `sim.dt = 1/30`.** Policy runs at 30 Hz
  without physics subsampling; stiff contact explodes. Prefer
  `dt = 1/200` with `decimation = 4`.
- **Different obs/action shape across envs.** A term returns shape
  `(num_envs, 2)` for most envs and `(num_envs, 3)` for the ones
  that see a "bonus" signal. The manager concatenates and silently
  shifts the obs vector. All terms must be shape-stable.
- **Forgetting `enable_corruption`.** The declared observation noise
  does nothing. `enable_corruption=True` on the group activates the
  noise manager.
- **Reusing the global RNG inside custom terms.** Breaks env-local
  determinism. Use `env.device` and torch generators derived from
  `env._seed`.
- **Hidden-dim overkill.** A 512×512 MLP on an 8-D obs trains slowly
  and overfits noise. Start with `[64, 64]` and scale only if
  warranted.

## 6. References

- **NVIDIA Isaac Lab documentation.** Reference for
  `ManagerBasedRLEnv`, `EventTerm`, `CommandTerm`, `ObservationTerm`,
  and the agent runners.
  <https://isaac-sim.github.io/IsaacLab/>
- **NVIDIA Isaac Sim documentation.** Underlying simulator docs
  referenced in Exercise 03.
  <https://docs.isaacsim.omniverse.nvidia.com/>
- **Gymnasium API.** Observation/action-space contracts and
  `terminated` vs `truncated` semantics.
  <https://gymnasium.farama.org/api/env/>
- **Schulman et al., *Proximal Policy Optimization Algorithms*
  (2017).** The RL algorithm defaulted to in `rsl_rl_cfg.py`.
  <https://arxiv.org/abs/1707.06347>
- **Sutton & Barto, *Reinforcement Learning: An Introduction*,
  2nd ed., Chapters 3–4.** Markov-decision-process framing used
  throughout the env.
  <http://incompleteideas.net/book/the-book-2nd.html>
- **RSL-RL.** The PPO runner used in Section 2.5.
  <https://github.com/leggedrobotics/rsl_rl>
- **SKRL.** Alternative RL library Isaac Lab supports.
  <https://skrl.readthedocs.io/>
- **Tobin et al., *Domain Randomization for Transferring Deep Neural
  Networks from Simulation to the Real World* (2017).** Reference for
  the `EventTerm` DR pattern in Section 2.2.
  <https://arxiv.org/abs/1703.06907>
- **NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Govern*,
  *Map*, *Measure* functions.** The review checklist in Section 2.7
  is the Govern/Map/Measure discipline applied to RL environments:
  every risk-bearing field is named, inspected, and measured before
  training.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning / ML05 Model Theft.**
  Environment specification is a data-layer artefact; incorrect
  reward or observation terms poison policy training as effectively
  as a bad dataset. The checklist is the mitigation.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Reconnaissance: Gather Victim Technology
  Information.** Env configs frequently contain proprietary task
  definitions; checklist row "log versions + hyperparameters" ties
  into the ATLAS requirement to catalogue what gets exfiltrated.
  <https://atlas.mitre.org/>
