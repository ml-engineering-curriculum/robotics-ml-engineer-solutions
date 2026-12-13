# exercise-01: Visual and Dynamics Domain Randomization — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-01-visual-and-dynamics-domain-randomization.md`
> Exercise type: design + implementation drill (DR config + rollout harness) with review checklist

## 1. Solution overview

**Domain randomization (DR)** is the practice of sampling nuisance
parameters of a simulator at reset time so that a policy trained in
simulation sees a *distribution* of worlds rather than one specific
world. The point is not photorealism, it is coverage: if the real-world
dynamics or visual appearance falls inside the training distribution,
the policy transfers; if it falls in a tail the policy never saw, it
does not.

The exercise asks the learner to **author and justify a DR schedule for
one target task**, split cleanly into two layers:

1. **Visual DR** — textures, lighting, camera pose/intrinsics, backgrounds,
   distractors, post-processing. Targets the perception stack.
2. **Dynamics DR** — mass, inertia, friction, damping, actuator gains,
   latency, sensor noise, external forces. Targets the control stack.

The grader cares about four things:

1. **Each randomized parameter is justified** — what real-world
   variation is it a proxy for, and what evidence sets the bounds
   (measurement, spec sheet, or deliberate over-coverage)?
2. **Ranges are stated with distribution + bounds + unit** — not just
   "±20%". A one-line distribution spec is the artifact that reviewers
   can replay.
3. **A sensitivity sweep is wired up** — one-at-a-time (OAT) ablations
   plus a held-out "real-like" validation setting. DR without a sweep
   is a wish, not a program.
4. **Automatic Domain Randomization (ADR) is at least considered** —
   the learner knows when to graduate from fixed ranges to curriculum
   expansion, and the hazards of ADR (reward hacking, instability).

The example task used throughout is **"grasp a 5-cm cube from a planar
table with a 2-finger parallel-jaw gripper, RGB-only observations"**.
It is the smallest task that forces both visual and dynamics DR to be
non-trivial.

Normative references drawn on below:

- **Tobin et al., Domain Randomization for Transferring Deep Neural
  Networks from Simulation to the Real World (2017)** — seminal visual
  DR paper. <https://arxiv.org/abs/1703.06907>
- **Peng et al., Sim-to-Real Transfer of Robotic Control with Dynamics
  Randomization (2018)** — dynamics DR for control transfer.
  <https://arxiv.org/abs/1710.06537>
- **OpenAI, Solving Rubik's Cube with a Robot Hand (2019)** —
  Automatic Domain Randomization (ADR). <https://arxiv.org/abs/1910.07113>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11** — the discipline of
  characterizing a training distribution, the test environment, and
  the gap between them. <https://www.nist.gov/itl/ai-risk-management-framework>

## 2. Worked answer

### 2.1 Design artifact — the DR table

The deliverable is a single table that a future engineer can read and
reproduce. Every row names a parameter, its nominal value, its sampling
distribution, the real-world variation it models, and the data that set
the bounds.

| Layer | Parameter | Unit | Distribution | Bounds | Real-world proxy | Evidence source |
|---|---|---|---|---|---|---|
| Visual | Cube albedo | RGB (sRGB) | Uniform over HSV: H ∈ [0, 360), S ∈ [0.3, 1.0], V ∈ [0.3, 1.0] | — | Painted/plastic cubes in varied lighting | Camera captures of 8 real cubes |
| Visual | Table texture | file | Uniform over 200 textures (wood, metal, laminate, fabric) | — | Robotics lab + warehouse tables | Open image corpus, inspected |
| Visual | Background (walls, floor) | file | Uniform over 1000 textures | — | Any indoor scene | Open image corpus |
| Visual | Distractor count | int | Uniform-int | [0, 6] | Clutter on the real table | Photos of cell at 10 shifts |
| Visual | Light color temperature | K | Uniform | [3000, 7000] | Warm tungsten → cool fluorescent → daylight | Spec of lab fixtures |
| Visual | Light intensity (lux at table) | lux | Log-uniform | [100, 2000] | Dim office → bright warehouse | Lux meter at 6 sites |
| Visual | Light direction | deg from zenith | Uniform | [0, 60] | Overhead to oblique | Lab surveys |
| Visual | Ambient / HDRI | file | Uniform over 50 HDRIs | — | Indoor reflectance | Open HDRI library |
| Visual | Camera FOV | deg | Normal, truncated | 55 ± 2, clipped [50, 60] | Lens tolerance on RealSense D435 | RealSense D435 datasheet |
| Visual | Camera pose jitter (xyz) | cm | Normal, zero-mean | σ = 1 cm per axis, clipped at 3σ | Mount play + calibration drift | Measured on 5 recalibrations |
| Visual | Camera pose jitter (rpy) | deg | Normal, zero-mean | σ = 1° per axis, clipped at 3σ | Same | Same |
| Visual | Exposure gain | dB | Uniform | [-3, +3] | Auto-exposure range | Real camera exposure logs |
| Visual | Motion blur px | px | Uniform | [0, 4] | Hand/camera motion | Measured on fast trajectories |
| Visual | Gaussian pixel noise σ | 8-bit | Uniform | [0, 8] | Sensor noise at nominal gain | RealSense noise floor |
| Dynamics | Cube mass | kg | Log-uniform | [0.02, 0.25] | Plastic → aluminum cube of same size | Spec sheets |
| Dynamics | Cube static friction μ_s | — | Uniform | [0.3, 1.1] | Smooth plastic → rubberized | Tribology refs; measured on 4 cubes |
| Dynamics | Cube dynamic friction μ_d | — | Uniform (≤ μ_s) | [0.2, 0.9] | Same | Same |
| Dynamics | Cube restitution | — | Uniform | [0.0, 0.3] | Plastic → rubber | Drop tests |
| Dynamics | Cube COM offset | mm | Normal | σ = 2 mm per axis, clipped at 5 mm | Manufacturing asymmetry | Spec tolerances |
| Dynamics | Table friction | — | Uniform | [0.5, 1.2] | Varnished wood → anti-slip mat | Datasheets |
| Dynamics | Gripper tip pad friction | — | Uniform | [0.6, 1.4] | Worn rubber → new rubber | Replace-cycle logs |
| Dynamics | Robot joint damping | N·m·s/rad | Uniform, per-joint | ± 30 % of nominal | Transmission wear | Manufacturer spec band |
| Dynamics | Robot joint stiffness (Kp) | — | Uniform | ± 15 % of nominal | Controller gain scheduling | Controller docs |
| Dynamics | Robot link mass | kg | Uniform scale | ± 5 % per link | URDF inertial tolerance | CAD |
| Dynamics | Actuator latency | ms | Uniform | [8, 24] | Network + control bus | Measured round-trip |
| Dynamics | Observation (joint) noise σ | rad | Uniform | [0, 0.005] | Encoder quantization + ripple | Encoder spec |
| Dynamics | Observation latency | ms | Uniform | [4, 20] | Camera pipeline | Measured on target host |
| Dynamics | External wrench on EE | N / N·m | Uniform at random onset | F ∈ [0, 2] N, T ∈ [0, 0.1] N·m | Cable drag, bumps | Test-cell measurements |
| Dynamics | Gravity | m/s² | Uniform | [9.78, 9.82] | Latitude variation (negligible but trains robustness) | WGS84 |
| Dynamics | Simulation dt | s | Fixed, not randomized | 1/200 s | Keep physics stable | Isaac Lab defaults |

Design decisions the rubric grades:

- **Every row has a real-world proxy.** DR that cannot be tied back to
  a physical source of variation is noise, not training signal, and
  erodes effective sample complexity.
- **Bounds are physically plausible, not symmetric about nominal.**
  Friction is not symmetric; mass is not symmetric; log-uniform is
  the right default for scale quantities.
- **A unit is on every row.** DR configs without units are the single
  most common source of silent 1000× errors ("I randomized mass by
  ±0.1 — kilograms? grams?").
- **Visual and dynamics are separately stated.** They train different
  parts of the policy and have different failure modes; mixing them
  in one block hides which layer caused a regression.
- **A few things are deliberately *not* randomized.** `sim.dt` is
  fixed because randomizing it causes integration instability;
  gravity is barely randomized because real variation is tiny; the
  gripper DOF count is not randomized because it is a morphological
  invariant.

### 2.2 Isaac Lab implementation — dynamics DR as `EventTerm`s

Dynamics DR is applied as Isaac Lab `EventTerm`s so that reset
determinism is preserved. Material and mass DR fire at `mode="startup"`
so they persist per episode; external disturbances fire at
`mode="interval"` during the episode.

```python
# planar_grasp_env_cfg.py — the EventsCfg section only.

from omni.isaac.lab.managers import (
    EventTermCfg as EventTerm,
    SceneEntityCfg,
)
from omni.isaac.lab.utils import configclass
import omni.isaac.lab.envs.mdp as mdp


@configclass
class EventsCfg:
    # ---------- Dynamics DR, applied at startup (persists per episode). ----------
    randomize_cube_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            # Log-uniform in [0.02, 0.25] kg; here as a scale over 0.1 kg nominal.
            "mass_distribution_params": (0.2, 2.5),
            "operation": "scale",
            "distribution": "log_uniform",
        },
    )
    randomize_cube_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "static_friction_range": (0.3, 1.1),
            "dynamic_friction_range": (0.2, 0.9),
            "restitution_range": (0.0, 0.3),
            "num_buckets": 128,
        },
    )
    randomize_table_friction = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("table"),
            "static_friction_range": (0.5, 1.2),
            "dynamic_friction_range": (0.4, 1.0),
            "restitution_range": (0.0, 0.2),
            "num_buckets": 64,
        },
    )
    randomize_robot_joint_dynamics = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "stiffness_distribution_params": (0.85, 1.15),  # ± 15%
            "damping_distribution_params": (0.7, 1.3),      # ± 30%
            "operation": "scale",
            "distribution": "uniform",
        },
    )
    randomize_robot_link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*link.*"),
            "mass_distribution_params": (0.95, 1.05),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    # ---------- Dynamics DR, applied during the episode. ----------
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(5.0, 10.0),
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "velocity_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
        },
    )

    # ---------- Per-reset (position jitter). ----------
    reset_cube_pose = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("cube"),
            "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-3.14, 3.14)},
            "velocity_range": {},
        },
    )
```

Design decisions:

- **`mode="startup"` for mass / friction / gains.** Persists for the
  whole episode and does not change between steps. If these flickered
  step-to-step the policy could not integrate them.
- **`mode="interval"` for external pushes.** Simulates bumps and
  unmodeled contact; forces the policy to recover.
- **`distribution="log_uniform"` for mass.** Mass spans an order of
  magnitude, so log-uniform gives even coverage.
- **`num_buckets` cap on material randomization.** Material properties
  are shared across many contact pairs in PhysX, so Isaac Lab bucketizes
  them. Too few buckets and the policy sees duplicates; too many and
  memory bloats. 64–128 is a safe default.

### 2.3 Visual DR — texture, light, and camera randomization

Visual DR runs on the renderer side. In Isaac Sim / Isaac Lab, random
textures and materials are registered as replicator writers; camera
pose jitter is an Isaac Lab `EventTerm` using the `randomize_camera_pose`
helper or a custom term. The pattern is identical in MuJoCo (set `tex`
and `material` attributes per reset) and ManiSkill (`RandomizeAppearance`).

```python
# visual_dr.py — platform-agnostic; stubs for Isaac Sim / MuJoCo / ManiSkill.
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import random


@dataclass
class VisualDRConfig:
    cube_hsv_ranges: tuple = ((0, 360), (0.3, 1.0), (0.3, 1.0))
    table_texture_pool: Sequence[str] = ()
    background_texture_pool: Sequence[str] = ()
    hdri_pool: Sequence[str] = ()
    light_color_temp_k: tuple = (3000, 7000)
    light_lux_log_range: tuple = (100.0, 2000.0)
    light_zenith_deg_range: tuple = (0.0, 60.0)
    camera_fov_mean_deg: float = 55.0
    camera_fov_sigma_deg: float = 2.0
    camera_xyz_jitter_cm: float = 1.0
    camera_rpy_jitter_deg: float = 1.0
    exposure_gain_db_range: tuple = (-3.0, 3.0)
    motion_blur_px_range: tuple = (0.0, 4.0)
    pixel_noise_sigma_range: tuple = (0.0, 8.0)
    distractor_count_range: tuple = (0, 6)


def sample_visual_dr(cfg: VisualDRConfig, rng: random.Random) -> dict:
    """Return a dict a renderer-specific adapter can apply."""
    import math
    h = rng.uniform(*cfg.cube_hsv_ranges[0])
    s = rng.uniform(*cfg.cube_hsv_ranges[1])
    v = rng.uniform(*cfg.cube_hsv_ranges[2])
    lux_lo, lux_hi = cfg.light_lux_log_range
    log_lux = rng.uniform(math.log(lux_lo), math.log(lux_hi))
    return {
        "cube_color_hsv": (h, s, v),
        "table_texture": rng.choice(cfg.table_texture_pool) if cfg.table_texture_pool else None,
        "background_texture": rng.choice(cfg.background_texture_pool) if cfg.background_texture_pool else None,
        "hdri": rng.choice(cfg.hdri_pool) if cfg.hdri_pool else None,
        "light_color_temp_k": rng.uniform(*cfg.light_color_temp_k),
        "light_lux": math.exp(log_lux),
        "light_zenith_deg": rng.uniform(*cfg.light_zenith_deg_range),
        "camera_fov_deg": _trunc_normal(cfg.camera_fov_mean_deg, cfg.camera_fov_sigma_deg,
                                        cfg.camera_fov_mean_deg - 3 * cfg.camera_fov_sigma_deg,
                                        cfg.camera_fov_mean_deg + 3 * cfg.camera_fov_sigma_deg, rng),
        "camera_xyz_m": tuple(_trunc_normal(0, cfg.camera_xyz_jitter_cm / 100.0,
                                            -3 * cfg.camera_xyz_jitter_cm / 100.0,
                                            3 * cfg.camera_xyz_jitter_cm / 100.0, rng)
                              for _ in range(3)),
        "camera_rpy_deg": tuple(_trunc_normal(0, cfg.camera_rpy_jitter_deg,
                                              -3 * cfg.camera_rpy_jitter_deg,
                                              3 * cfg.camera_rpy_jitter_deg, rng)
                                for _ in range(3)),
        "exposure_gain_db": rng.uniform(*cfg.exposure_gain_db_range),
        "motion_blur_px": rng.uniform(*cfg.motion_blur_px_range),
        "pixel_noise_sigma": rng.uniform(*cfg.pixel_noise_sigma_range),
        "distractor_count": rng.randint(*cfg.distractor_count_range),
    }


def _trunc_normal(mu, sigma, lo, hi, rng):
    for _ in range(16):
        x = rng.gauss(mu, sigma)
        if lo <= x <= hi:
            return x
    return max(lo, min(hi, mu))
```

Design decisions:

- **A plain dataclass, not a framework type.** The same config is used
  by the Isaac Sim adapter, a MuJoCo adapter, and the offline data
  generator. Framework-locked DR configs cannot be replayed
  cross-platform.
- **Textures/HDRIs are *pools*, not procedural.** You can version a
  pool. You cannot version a procedural texture without pinning the
  generator.
- **Camera pose jitter is Gaussian with 3σ truncation.** The real
  distribution of calibration error is approximately Gaussian; a flat
  uniform would over-weight the extremes.

### 2.4 Automatic Domain Randomization (ADR), optional stage

ADR (OpenAI 2019) replaces fixed ranges with a per-parameter bound that
expands when the policy is succeeding and contracts when it is failing.
It is powerful but comes with hazards: (a) a mis-shaped success
criterion can cause an unbounded expansion into infeasible physics,
(b) the entropy of the training distribution can collapse onto
"easy" settings.

Rule of thumb for when to graduate from fixed DR to ADR:

- Fixed DR is sufficient if a validation sweep (Section 2.5) shows the
  policy is robust across the declared ranges and the real-world run
  succeeds.
- ADR is worth the complexity cost when the fixed DR either (a) must
  be set so wide that the task becomes unlearnable, or (b) shows a
  sharp cliff — the policy succeeds up to some parameter value and
  then collapses.

ADR configuration sketch:

```python
@dataclass
class ADRParam:
    name: str
    lo: float
    hi: float
    lo_bound: float      # absolute lower cap
    hi_bound: float      # absolute upper cap
    step: float          # expansion / contraction increment
    high_perf_threshold: float  # task success rate above which to expand
    low_perf_threshold: float   # below which to contract


def adr_update(param: ADRParam, success_rate: float):
    if success_rate >= param.high_perf_threshold:
        param.lo = max(param.lo_bound, param.lo - param.step)
        param.hi = min(param.hi_bound, param.hi + param.step)
    elif success_rate <= param.low_perf_threshold:
        param.lo = min(param.hi, param.lo + param.step)
        param.hi = max(param.lo, param.hi - param.step)
```

Hazards to watch for and declare in the runbook:

- **Reward hacking under ADR.** If "success" rewards the agent for
  surviving rather than completing, ADR will expand until the task is
  unachievable but the agent survives. Tie the threshold to a
  *task completion* metric, not step count.
- **Hard caps.** Always set `lo_bound` and `hi_bound` to physically
  plausible limits (e.g., friction cannot be negative, mass cannot be
  negative, FOV cannot exceed the lens). ADR with uncapped bounds
  will eventually produce nonsense physics.
- **Logging.** The per-parameter `(lo, hi)` trajectory over training is
  the single most informative diagnostic. Never run ADR without it.

### 2.5 Rollout harness — OAT sensitivity sweep

The DR table is only a hypothesis. The sweep is how you test it.
Procedure:

1. Train policy under full DR.
2. Freeze the policy.
3. For each row of the DR table, roll out *N* episodes in a validation
   env that holds every other parameter at its nominal value and
   sweeps that one row over a grid.
4. Record success rate per grid point.
5. Flag every parameter whose success rate drops below a configured
   threshold anywhere inside its *declared training range*.

```python
# oat_sweep.py
import itertools
from dataclasses import dataclass
from typing import Callable, Sequence


@dataclass
class SweepRow:
    name: str
    grid: Sequence[float]
    setter: Callable[[object, float], None]


def oat_sweep(
    make_env: Callable[[], object],
    policy: Callable,
    rows: Sequence[SweepRow],
    n_episodes: int = 50,
    success_threshold: float = 0.8,
) -> dict:
    results = {}
    for row in rows:
        row_results = []
        for val in row.grid:
            env = make_env()
            row.setter(env, val)
            successes = 0
            for _ in range(n_episodes):
                obs, _ = env.reset()
                done = False
                while not done:
                    act = policy(obs)
                    obs, _, term, trunc, info = env.step(act)
                    done = term or trunc
                successes += int(info.get("task_success", False))
            rate = successes / n_episodes
            row_results.append((val, rate))
        results[row.name] = {
            "grid": row_results,
            "flag_below_threshold": any(r < success_threshold for _, r in row_results),
        }
    return results
```

Design decisions:

- **OAT, not full-factorial.** Full-factorial over 29 parameters is
  infeasible. OAT is the right first pass; follow with pairwise
  interactions only on flagged parameters.
- **Grid in the *declared training range*, not the full physical
  range.** A policy that fails *outside* its training distribution is
  by design — the DR table is the training distribution contract.
- **`task_success` from `info`, not reward.** Reward is shaped and can
  stay high while task success falls.

### 2.6 Documentation artifact — the DR runbook

The deliverable is a short runbook (markdown; kept in-repo alongside
the env config) that answers:

1. What task does this DR schedule target? (One sentence.)
2. What is the DR table (Section 2.1)? Committed and versioned.
3. Which parameters are frozen and why? (`sim.dt`, morphology, …)
4. How was each range derived? (Measurement, datasheet, "deliberate
   over-coverage with evidence source X".)
5. What is the OAT sweep script and where are the latest results?
6. What is the "real-like" validation setting that is *not* in the
   training distribution, and what is the policy's score on it?
7. If ADR is enabled: what are the caps, the triggers, and the log
   location?
8. Who is responsible for retraining when a physical parameter drifts
   out of range? (Owner + Slack channel + ticket queue.)

The runbook is the artifact the AI RMF *Map* and *Measure* functions
hang off of. Without it, the DR table rots.

## 3. Validation steps

1. **Static validation — table completeness.** Every row has layer,
   parameter, unit, distribution, bounds, real-world proxy, and
   evidence source. `grep` the table for `TODO` or empty cells; none
   should remain.
2. **Config loads.** Isaac Lab (or MuJoCo / ManiSkill) env imports
   with the full DR config without exceptions. For Isaac Lab:
   `python -c "from tasks.planar_grasp.env_cfg import PlanarGraspEnvCfg; PlanarGraspEnvCfg()"`.
3. **DR actually fires.** Log per-reset randomized values for 100
   episodes and assert empirical ranges match the declared ranges to
   within sampling tolerance.
4. **Visual DR coherence.** Render 32 reset frames to disk and
   eyeball-verify (a) textures change, (b) lighting changes,
   (c) camera pose changes, (d) no NaN frames, (e) no all-black frames
   (common failure: HDRI misload).
5. **Shape stability.** Observation and action tensor shapes are
   identical across 100 reset/step cycles with DR enabled. Rendering
   DR does not change the camera resolution.
6. **Train 50 iterations with DR on vs DR off.** DR-on training should
   be slower (higher variance) but not catastrophically — if reward
   does not move at all, the DR is wrong.
7. **Run OAT sweep (Section 2.5).** Produce a per-row success-rate
   curve; flag anything below threshold inside the training range.
8. **Real-like validation setting.** Pick a parameter combination
   *just outside* the training distribution for 1–2 parameters (e.g.,
   friction = 1.3 when training range maxed at 1.2). Policy success
   should be within an acceptable margin of in-distribution score, or
   you need to widen those ranges.
9. **Seeded reproducibility.** Running the same seed twice produces
   bit-identical rollouts (CPU) or deterministic-within-tolerance
   rollouts (GPU with non-deterministic kernels).

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| DR table includes unit, distribution, bounds, proxy, evidence for every parameter | Any column missing | All present but some proxies hand-waved | All present and every proxy traced to a measurement or spec |
| Visual and dynamics DR are cleanly separated | Mixed | Separated but overlap confusion | Separated with explicit rationale per layer |
| Dynamics DR declared as `EventTerm`s / renderer passes, not inline randomness | Inline `torch.rand` in step | Some declarative, some inline | All declarative |
| At least one parameter is deliberately *not* randomized, with justification | Everything randomized | A frozen set is listed but not justified | Frozen set with per-parameter justification |
| OAT sensitivity sweep implemented and run | No sweep | Sweep implemented, not run | Sweep implemented + results committed + flagged parameters addressed |
| "Real-like" validation setting defined and scored | Not defined | Defined, not scored | Defined and scored; delta from in-distribution reported |
| ADR considered: either (a) chosen with caps + triggers + logs, or (b) explicitly declined with reason | Not considered | Mentioned but no decision | Decision documented with evidence |
| DR runbook committed and discoverable | No runbook | Runbook exists but incomplete | Runbook answers all 8 questions in Section 2.6 |

**Pass threshold:** 12 / 16, with **no 0** on the DR-table-completeness,
OAT-sweep, or real-like-validation rows.

## 5. Common mistakes

- **Symmetric ± ranges by default.** Friction is not symmetric; mass is
  not symmetric about its nominal; FOV tolerance is not symmetric.
  Default to log-uniform for scale quantities and asymmetric bounds
  where physics demands it.
- **Missing units.** "Mass ± 0.1" with no unit is the easiest 1000×
  error in the stack. Always state kg/g/N·m·s/rad/deg.
- **Randomizing `sim.dt`.** Breaks physics stability and makes the
  policy latency distribution meaningless. Fix the integrator and
  randomize *latency* separately.
- **Inline `torch.rand` inside `step`.** Breaks determinism and
  reset-seeded reproducibility. Use `EventTerm`.
- **Visual DR with procedural textures and no versioning.** Pool the
  textures and version the pool. Procedural without a seed is
  unreproducible.
- **No OAT sweep.** The DR table becomes a wish list. The sweep is
  the only way to know whether a declared range is actually learned
  from.
- **Full-factorial sweep instead of OAT.** Infeasible for 20+
  parameters and will burn weeks of compute.
- **ADR without caps.** The expansion will walk into negative mass or
  friction > 10 and silently train nonsense. Cap every parameter with
  a physical limit.
- **ADR with a reward-shaped success metric.** The agent games the
  shaping; ADR expands indefinitely. Use *task completion* as the
  threshold metric.
- **Photorealism as a goal.** Visual DR is not about realism, it is
  about coverage. A photoreal single scene transfers worse than a
  non-photoreal randomized scene distribution.
- **Not logging the random seed per reset.** When the sweep fails,
  you cannot replay the failing episode. Log the seed.
- **Over-randomizing morphology.** Robot link length and DOF count
  are morphological invariants, not DR knobs. Randomize them only
  when you are training a morphology-conditioned policy.
- **DR-off baseline missing.** Without a non-DR baseline you cannot
  claim DR helped. Train both and compare.
- **Textures that look alike all come from the same source.** Pool
  size of 1000 helps only if the pool is diverse. Audit the pool.
- **"Narrow DR plus real-world fine-tuning" is deferred to Exercise
  02.** This exercise is sim-only. Do not conflate it with system
  identification.

## 6. References

- **Tobin et al., Domain Randomization for Transferring Deep Neural
  Networks from Simulation to the Real World (2017).** The original
  visual DR paper; references the "train on a distribution of
  rendered worlds" argument used in Section 2.1.
  <https://arxiv.org/abs/1703.06907>
- **Peng et al., Sim-to-Real Transfer of Robotic Control with
  Dynamics Randomization (2018).** The canonical dynamics DR
  reference; motivates the dynamics rows of the DR table.
  <https://arxiv.org/abs/1710.06537>
- **OpenAI, Solving Rubik's Cube with a Robot Hand (2019).** The
  Automatic Domain Randomization (ADR) algorithm and the hazards
  discussed in Section 2.4.
  <https://arxiv.org/abs/1910.07113>
- **NVIDIA Isaac Lab documentation — Events / Managers.** Reference
  for `EventTerm` modes and the randomization helpers used in
  Section 2.2. <https://isaac-sim.github.io/IsaacLab/>
- **NVIDIA Omniverse Replicator documentation.** Visual DR primitives
  (texture, HDRI, camera pose, materials). <https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator.html>
- **MuJoCo XML reference.** Equivalent DR primitives (`<material>`,
  `<texture>`, `<light>`) for the MuJoCo-side implementation referenced
  in Section 2.3. <https://mujoco.readthedocs.io/en/stable/XMLreference.html>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5,
  2.7, 2.11.** Characterizing the training distribution, the test
  environment, and the gap between them; the DR runbook in Section
  2.6 is the Measure-function artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  An unversioned or unaudited texture / HDRI pool is a data-layer
  attack surface. The runbook's "pool versioned + audited" clause is
  the mitigation. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Discover ML Model Family / Evade ML Model.** Visual
  DR without an out-of-distribution evaluation does not characterize
  the attack surface. The "real-like" validation row in the rubric
  ties to ATLAS evaluation discipline. <https://atlas.mitre.org/>
