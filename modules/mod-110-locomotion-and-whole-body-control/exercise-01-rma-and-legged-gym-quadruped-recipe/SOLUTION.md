# exercise-01: RMA and legged-gym Quadruped Recipe — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-01-rma-and-legged-gym-quadruped-recipe.md`
> Exercise type: training-recipe walkthrough + design artifact + grading rubric

## 1. Solution overview

Two papers define the modern production recipe for blind-quadruped
locomotion:

- **RMA — Rapid Motor Adaptation for Legged Robots (Kumar, Fu,
  Pathak, Malik, RSS 2021).** A two-phase teacher–student scheme.
  Phase 1 trains a teacher policy that reads *privileged* simulator
  state (ground friction, payload mass, motor strength, height-field
  under each foot) through an environment encoder. Phase 2 trains a
  small *adaptation module* that maps the policy's own recent
  observation–action history to the same latent, so the deployed
  policy can proprioceptively infer the physics it is standing on.
  <https://arxiv.org/abs/2107.04034>
- **Learning to Walk in Minutes Using Massively Parallel Deep RL
  (Rudin, Hoeller, Reist, Hutter, CoRL 2022).** The `legged_gym`
  stack: thousands of parallel ANYmal / Unitree A1 environments in
  NVIDIA Isaac Gym, PPO with an asymmetric actor–critic, fixed
  reward shaping, and the domain-randomization and curriculum
  machinery that make 20-minute wall-clock training on one GPU a
  reproducible result. <https://arxiv.org/abs/2109.11978>

The two combine into the recipe that OSS controllers for Unitree A1
/ Go1 / Go2, Anybotics ANYmal, and most quadruped research platforms
inherit: **asymmetric PPO in massively parallel Isaac Gym, with a
privileged teacher and a proprioceptive student (RMA) that is the
thing deployed on-robot.** This exercise asks the learner to
reproduce that recipe end-to-end on Unitree Go1 or A1, and to
produce a reference training document that an on-call engineer can
hand to a new teammate.

Deliverables the learner commits:

1. A **recipe specification** (`recipe.md`) that lists observation
   space, action space, reward composition, termination, domain
   randomization, and the two-phase training loop in enough detail
   that a reviewer can re-implement the policy without reading the
   papers again.
2. A **training-config file** (`cfg/go1_rma.yaml`) in the
   `legged_gym` schema that locks all the choices in `recipe.md`
   to numeric values. Config is the single source of truth.
3. An **ablation matrix** (`ablations.md`) that reports the headline
   number (velocity-tracking error on a slippery terrain curriculum)
   with (a) teacher only, (b) teacher + student with RMA, (c) no
   domain randomization, (d) no privileged info, (e) small vs large
   parallel-env count. One row per ablation, with a tight set of
   seeds and a citation to the paper claim the ablation echoes.
4. A **sim-to-real readout** (`sim2real.md`) that lists the five
   hardware-deployment risks the learner must sign off on before
   putting the policy on real metal: motor torque limits, control
   latency, foot slip, payload tolerance, and emergency-stop
   behaviour.
5. A **decision artifact** (`decision.md`): is RMA worth the
   second-phase complexity for this team's product, or should they
   ship the teacher-only policy with heavier DR?

The grader cares about five things:

1. **Faithful two-phase structure.** The adaptation module is a
   *student* that imitates the teacher's latent `z`, not a policy
   retrained end-to-end. Blurring this line is the first rubric fail.
2. **Asymmetric actor–critic in Phase 1.** The teacher's *critic*
   gets the privileged state; the *actor* does not need to at
   deployment. This is what makes Phase 2 work. Missing this is the
   second rubric fail.
3. **Named reward terms with coefficients.** Not "we used the
   `legged_gym` rewards." The recipe spells out the tracking terms,
   the regularization terms, and which terms are curriculum-scaled.
4. **DR is not decoration.** The learner names the parameter, the
   range, the sampling distribution, and whether it is randomized
   per-step, per-episode, or per-reset.
5. **An on-robot decision.** The sim2real readout and decision are
   written for a Unitree Go1 standing in a test pen, not for a
   benchmark table.

Normative references drawn on below:

- **Kumar, Fu, Pathak, Malik — RMA: Rapid Motor Adaptation for
  Legged Robots (RSS 2021).** The RMA teacher–student recipe,
  Figure 1 architecture, ablation tables.
  <https://arxiv.org/abs/2107.04034>
- **Rudin, Hoeller, Reist, Hutter — Learning to Walk in Minutes
  Using Massively Parallel Deep RL (CoRL 2022).** The
  `legged_gym` stack, PPO defaults, terrain curriculum, GPU
  wall-clock claims. <https://arxiv.org/abs/2109.11978>
- **Hwangbo et al. — Learning Agile and Dynamic Motor Skills for
  Legged Robots (Science Robotics 2019).** The actuator-network
  concept: learn a residual model of the motor so sim torques
  match real torques. Cited in sim2real. <https://arxiv.org/abs/1901.08652>
- **Lee, Hwangbo, Wellhausen, Koltun, Hutter — Learning Quadrupedal
  Locomotion over Challenging Terrain (Science Robotics 2020).**
  The teacher–student structure that RMA extends; introduces the
  "privileged learning" idea for legged robots.
  <https://arxiv.org/abs/2010.11251>
- **NVIDIA Isaac Gym / Isaac Lab documentation.** The GPU-parallel
  simulator `legged_gym` runs on.
  <https://developer.nvidia.com/isaac-gym>
  <https://isaac-sim.github.io/IsaacLab/>
- **ETH `legged_gym` repository.** Canonical implementation.
  <https://github.com/leggedrobotics/legged_gym>
- **NIST AI RMF 1.0 — Measure 2.5 (test env validity), Measure
  2.7 (deployment env), Measure 2.11 (bias in conditions).** Used
  in the sim2real readout to frame "is our DR envelope the right
  envelope." <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 (data poisoning), ML06 (AI supply
  chain).** Applied to the pre-trained teacher checkpoint and the
  simulator asset supply chain.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Threat modelling for the deployed controller:
  physical-world input manipulation (textured flooring, pushes).
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Recipe specification — `recipe.md`

The recipe is one page. It is deliberately dense. Reviewers should
be able to go from this page to a diff on `legged_gym` without
re-reading either paper.

```markdown
# Unitree Go1 RMA + legged_gym — recipe

## Robot and sim
- Robot: Unitree Go1 (12 actuated joints, 3 per leg: hip-roll,
  hip-pitch, knee-pitch).
- Simulator: NVIDIA Isaac Gym Preview 4 (or Isaac Lab ≥ 1.0 with
  the RL Games PPO backend). Physics step 0.005 s; policy step
  0.02 s (4 substeps).
- Parallel envs: 4096 (Rudin et al. §3; reduce to 1024 on
  consumer GPUs — the training-time curve changes, not the
  final policy).

## Observation space (policy = actor)
- Body linear velocity (3) — base frame.
- Body angular velocity (3) — base frame.
- Projected gravity (3) — base frame.
- Commanded (vx, vy, yaw-rate) (3).
- Joint positions (12) — scaled relative to nominal.
- Joint velocities (12).
- Previous action (12).
- Adaptation latent z (8) — from the adaptation module at deploy.

Total: 56-D. Phase-1 teacher sees the same 56-D + privileged
tail below; phase-2 student sees only 56-D, with z predicted by
the adaptation module.

## Privileged observation (teacher only)
- Static-friction coefficient of each foot (4).
- Payload mass offset (1).
- COM offset (3).
- Motor-strength multiplier per joint (12).
- Height-field samples under each foot (4 × 9 = 36).

Total: 56-D privileged tail. Lives in the environment encoder's
input; is NOT fed to the actor at deploy time.

## Action space
- 12-D target joint positions, sent to a per-joint PD controller
  (Kp = 20, Kd = 0.5 for Go1). Action scale = 0.25 × nominal
  joint range. The policy outputs a *delta*, added to nominal
  joint targets; this is the `legged_gym` default and matters
  for stability.

## Reward composition (per-step)
Base terms (sign = +1 unless noted):
- `tracking_lin_vel` = 1.0 * exp(-|v_xy_cmd - v_xy| / 0.25)
- `tracking_ang_vel` = 0.5 * exp(-|yaw_cmd - yaw_rate| / 0.25)
Regularization terms (sign = -1):
- `lin_vel_z` = 2.0 * v_z²
- `ang_vel_xy` = 0.05 * ||ω_xy||²
- `orientation` = 0.2 * ||gravity_xy||²
- `torques` = 1e-5 * Σ τ²
- `joint_acc` = 2.5e-7 * Σ q̈²
- `action_rate` = 0.01 * ||a_t - a_{t-1}||²
- `collision` = 1.0 per unexpected contact (thigh/calf)
- `feet_air_time` = 1.0 * (air_time - 0.5) when foot touches
- `base_height` = 1.0 * (h - h_target)²   (curriculum-scaled)

All coefficients from `legged_gym` go1_flat_config.py + Rudin §3.
Deviations MUST be justified line-by-line in the training PR.

## Termination
- Base roll > 0.5 rad or base pitch > 0.5 rad.
- Base z < 0.2 m.
- Any non-foot contact on the floor for more than 0.1 s.
- Max episode length 20 s (1000 steps at 0.02 s).

## Domain randomization (all per-reset unless marked)
- Static friction: U[0.5, 1.25].
- Restitution: U[0.0, 1.0].
- Payload mass (kg): U[-1.0, 3.0] (added to trunk COM).
- COM offset (m): U[-0.05, 0.05] per axis.
- Motor-strength multiplier: U[0.9, 1.1] per joint.
- Push robot every 10 s: Δv_xy ~ N(0, 0.5 m/s) (per-step).
- Observation noise (per-step): gyro ±0.2 rad/s; joint q ±0.01 rad;
  joint q̇ ±1.5 rad/s; projected-gravity ±0.05.

Commands curriculum: vx ∈ [−1, 1] → [−1.5, 2.0] m/s; vy ∈ [−1, 1];
yaw-rate ∈ [−1, 1] rad/s. Scaled up when success rate > 80 % on
the current band (the `legged_gym` built-in command curriculum).

## Terrain curriculum
- 10 levels, 20 types. Flat → rough → slopes → stairs → gaps.
- Level advances on episode success (survived 20 s without
  termination); drops on failure. Follows `legged_gym`
  `terrains.py` defaults.

## Phase 1 — teacher training
- Algorithm: PPO (RL Games backend).
- Actor: 3-layer MLP [512, 256, 128], ELU, outputs 12 means +
  12 learned log-stds.
- Environment encoder (teacher only): 3-layer MLP from the
  56-D privileged tail into z ∈ R^8.
- Critic: 3-layer MLP [512, 256, 128] with the FULL (56-D obs +
  privileged tail + z) as input — *asymmetric actor–critic*.
- PPO defaults (Rudin §3): γ = 0.99, λ = 0.95, clip = 0.2,
  entropy coef = 0.01, learning rate = 1e-3 adaptive-KL,
  rollouts per env = 24, minibatches = 4, epochs = 5.
- Steps: 1500 PPO updates ≈ 150 M env steps ≈ 20–40 min on an
  RTX 4090.
- Output: teacher policy πᵀ(a | o, z), environment encoder
  Eᵀ(privileged → z).

## Phase 2 — student (adaptation module) training
- Fix πᵀ and Eᵀ.
- Add student encoder Eˢ: a temporal CNN or GRU that reads the
  last H = 50 steps of (o_{t-k}, a_{t-k}) and predicts ẑ ≈ Eᵀ(…).
- Loss: `MSE(ẑ, z)` computed on-policy under πᵀ, with the same
  parallel-env rollouts. No gradient flows into πᵀ.
- Steps: 500 adaptation updates ≈ 50 M env steps ≈ 10 min.
- Deployed policy = πᵀ(a | o, ẑ). The teacher encoder Eᵀ is
  *not* shipped.

## Deployment policy (what runs on-robot)
- Actor: πᵀ (unchanged).
- Encoder: Eˢ (student). Reads only proprioception the robot can
  measure (joint q, q̇, IMU, previous action, command).
- Nothing in the deployed loop reads friction, payload, or
  height-field.
```

Design decisions that are easy to get wrong:

- **Environment encoder is in the teacher's *critic path*, not
  the actor path.** Many first drafts feed z to both actor and
  critic during phase 1 — the paper does too — but what makes
  phase 2 possible is that the *actor's only link to privileged
  state is z itself*, and z is a bottleneck the student can
  reproduce. If the actor ingests the raw privileged tail
  anywhere, the student cannot catch up.
- **Action is a *delta* over nominal joint positions, scaled by
  0.25.** Not a raw joint target. This bounds exploration and
  keeps PD gains sane. `legged_gym`'s default; the paper does
  not foreground it, but every open-source replication does.
- **The adaptation module predicts z, not an action.** It is a
  *regressor* on the teacher's latent, not a behaviour-cloning
  student. BC students drift; latent students stay anchored.

### 2.2 Training config — `cfg/go1_rma.yaml`

The schema below is the `legged_gym` / RL Games layout, trimmed
to the values the recipe pins. Any value not listed falls back to
`legged_gym`'s `LeggedRobotCfg` defaults.

```yaml
# cfg/go1_rma.yaml — Unitree Go1, RMA two-phase
seed: 1
env:
  num_envs: 4096
  num_observations: 56           # actor obs; teacher critic adds privileged tail
  num_privileged_obs: 56
  num_actions: 12
  episode_length_s: 20

control:
  control_type: P                # joint-position PD
  stiffness:
    joint: 20.0
  damping:
    joint: 0.5
  action_scale: 0.25
  decimation: 4                  # physics 500 Hz, policy 100 Hz / 5 = 20 Hz policy step
                                 # (physics 200 Hz, policy 50 Hz in Rudin §3; pick one and stick)
init_state:
  pos: [0.0, 0.0, 0.34]
  default_joint_angles:
    FL_hip_joint: 0.1
    FL_thigh_joint: 0.8
    FL_calf_joint: -1.5
    FR_hip_joint: -0.1
    FR_thigh_joint: 0.8
    FR_calf_joint: -1.5
    RL_hip_joint: 0.1
    RL_thigh_joint: 1.0
    RL_calf_joint: -1.5
    RR_hip_joint: -0.1
    RR_thigh_joint: 1.0
    RR_calf_joint: -1.5

terrain:
  mesh_type: trimesh
  curriculum: true
  num_rows: 10
  num_cols: 20
  terrain_proportions: [0.1, 0.1, 0.35, 0.25, 0.2]   # flat, rough, slope, stair, discrete

commands:
  curriculum: true
  max_curriculum: 2.0
  resampling_time: 10.0
  ranges:
    lin_vel_x: [-1.0, 1.0]
    lin_vel_y: [-1.0, 1.0]
    ang_vel_yaw: [-1.0, 1.0]
    heading: [-3.14, 3.14]

domain_rand:
  randomize_friction: true
  friction_range: [0.5, 1.25]
  randomize_base_mass: true
  added_mass_range: [-1.0, 3.0]
  randomize_com: true
  com_displacement_range: [-0.05, 0.05]
  randomize_motor_strength: true
  motor_strength_range: [0.9, 1.1]
  push_robots: true
  push_interval_s: 10.0
  max_push_vel_xy: 0.5

rewards:
  tracking_sigma: 0.25
  scales:
    tracking_lin_vel: 1.0
    tracking_ang_vel: 0.5
    lin_vel_z: -2.0
    ang_vel_xy: -0.05
    orientation: -0.2
    torques: -1.0e-5
    dof_acc: -2.5e-7
    action_rate: -0.01
    collision: -1.0
    feet_air_time: 1.0
    base_height: -1.0

noise:
  add_noise: true
  noise_scales:
    lin_vel: 0.1
    ang_vel: 0.2
    gravity: 0.05
    dof_pos: 0.01
    dof_vel: 1.5

# RMA extensions (not in stock legged_gym; see rma_runner.py)
rma:
  teacher:
    env_encoder: {hidden: [256, 128], out_dim: 8}
    actor_hidden: [512, 256, 128]
    critic_hidden: [512, 256, 128]
  student:
    encoder:
      type: temporal_conv        # or "gru"
      history_len: 50
      hidden: [32, 32]
      out_dim: 8
    loss: mse
    training_steps: 500

runner:
  algorithm: PPO
  policy_class: ActorCriticAsymmetric
  num_steps_per_env: 24
  max_iterations: 1500           # phase 1
  save_interval: 100
  experiment_name: go1_rma
```

### 2.3 Ablation matrix — `ablations.md`

Each row is a 5-seed run, 1500 PPO iterations, same terrain
curriculum. The metric is **average linear-velocity tracking
error (m/s)** on the "slippery terrain" evaluation block (friction
U[0.3, 0.6], payload +2 kg, motor-strength 0.9×) — the three DR
dimensions that most often break a stock policy.

| Run | Teacher? | Student / RMA? | DR | Privileged z | Envs | Expected vₓ err (m/s) | Which paper claim this echoes |
|---|---|---|---|---|---|---|---|
| A — baseline (recipe) | ✅ | ✅ | ✅ | ✅ | 4096 | ≈ 0.10 | RMA Table 1 (slippery) |
| B — teacher only, no student | ✅ | ❌ (deploy teacher with z=0) | ✅ | ✅ | 4096 | ≈ 0.25 | RMA Fig. 4 (without adaptation) |
| C — no DR | ✅ | ✅ | ❌ | ✅ | 4096 | fails to deploy (resets) | Rudin §4.2 (DR removal) |
| D — no privileged info | ✅ | ✅ | ✅ | ❌ | 4096 | ≈ 0.18 | RMA Fig. 5 (no privileged encoder) |
| E — small-env count | ✅ | ✅ | ✅ | ✅ | 256 | ≈ 0.14 but 6× slower | Rudin §3 (env count vs wall-clock) |
| F — blind MLP, no history | ✅ | GRU → MLP(1-step) | ✅ | ✅ | 4096 | ≈ 0.22 | RMA Fig. 5 (history length H=1) |

The point of the matrix is not that A is best (it is). The point
is to teach the learner that each column *buys* something named:

- **Student + RMA** (row A vs B) buys the ≈ 2.5× reduction in
  tracking error under slippery contact — the entire motivation
  for the second phase.
- **DR** (row A vs C) buys deployability; a no-DR policy cannot
  be run on hardware at all.
- **Privileged z** (row A vs D) buys ≈ 2× tighter tracking; it is
  the *information channel* the student replicates.
- **Parallel envs** (row A vs E) buys wall-clock; the final
  policy is comparable but the training loop is 6× slower.
- **History length** (row A vs F) buys the student's ability to
  reproduce z. H=1 is a dead-adaptation module.

The expected numbers above come from RMA and `legged_gym`
figures — the grader does not require a replica of the exact
numbers (hardware and hyperparameters vary), only that each row's
sign and rough magnitude match.

### 2.4 Sim-to-real readout — `sim2real.md`

```markdown
# Go1 sim-to-real readout

Before running the policy on hardware, the five signs below must
all be green.

1. **Motor torque envelope.** Measure the simulated policy's
   `torque_out` over a 60-s rough-terrain rollout. Report the
   p99 per joint. All p99 ≤ 80 % of the Unitree Go1 hardware
   limit (23.7 N·m for hip/thigh, 35.5 N·m for knee). Any joint
   above 80 % is a reject.
2. **Control latency.** Measure end-to-end (sensor → policy →
   actuator) latency on the robot's on-board compute. Must be
   ≤ one policy step (20 ms at 50 Hz). Train with a 10–30 ms
   delay in sim; deploy with the measured number.
3. **Foot slip.** On a smooth-surface rollout, log foot
   horizontal velocity at contact. If median |v_foot_xy| on
   contact > 0.3 m/s, raise friction DR lower bound; retrain.
4. **Payload tolerance.** With a +2 kg payload on the trunk, the
   policy must still track v_x = 0.5 m/s with p95 error < 0.3
   m/s. If not, widen `added_mass_range` upper bound.
5. **Emergency stop.** When commanded velocity goes to zero, the
   policy must settle into a stance (feet contact, |ω| < 0.3
   rad/s) within 1.0 s. Not a reward term per se — a product
   test.

NIST AI RMF Measure 2.7 (deployment-env validity) is the
governing control here: the DR envelope *is* the claimed
deployment envelope. Any hardware test that lands outside the DR
envelope invalidates the policy sign-off.
```

### 2.5 Decision artifact — `decision.md`

```markdown
# Go1 locomotion — do we ship RMA or teacher-only?

## Context
- Robot: Unitree Go1 (indoor inspection, 20-minute rounds).
- Compute on-robot: NVIDIA Jetson Orin NX.
- Latency budget: 20 ms per step.
- Expected environments: office floors (tile, carpet), elevator,
  mild ramps, no stairs beyond 7 cm.
- Training compute: one RTX 4090.

## Two options

### Option A — Teacher-only with aggressive DR
Train Phase 1 only; deploy πᵀ with z pinned to zero (or the mean
over the training distribution). Rely on a *wider* DR envelope
to force πᵀ into a conservative-but-robust policy.

Pros:
- One fewer training phase, one fewer encoder to maintain.
- No history buffer in the deployed policy.

Cons:
- RMA Fig. 4 and our ablation row B show 2–3× higher
  tracking error under slippery-floor / payload conditions.
- Policy is less sample-efficient at exploiting each terrain
  class because it hedges across all of them.

### Option B — Full RMA (recipe as written)
Phase 1 teacher + Phase 2 student. Student encoder runs on
Jetson at every step.

Pros:
- Headline tracking error ≈ 2.5× tighter under contact
  mismatch (ablation row A vs B).
- Student encoder is a small temporal CNN; ≤ 0.5 ms on Jetson.

Cons:
- Second training phase; another checkpoint to version.
- Student can be confused by sudden mass/friction changes
  (e.g. picking up a tool). Needs a longer history_len.

## Recommendation
Ship **Option B (full RMA)**. The ≈ 2.5× tracking improvement
on slippery and payload conditions is the whole point of a mobile
inspection robot; we cannot concede it. The Jetson latency
budget absorbs the student encoder trivially.

Named risks:
- **OWASP ML06 (AI supply chain).** The teacher is trained
  against a specific URDF + mesh set from `legged_gym/resources`.
  A URDF change (new hardware revision) invalidates the policy.
- **NIST AI RMF Measure 2.7.** Our DR envelope is the policy's
  claimed deployment envelope; the sim2real readout is the
  approving control.
- **MITRE ATLAS — physical input manipulation.** Textured
  carpet samples and pushes-from-humans are both inside the DR
  envelope; wet surfaces are *not*. Product must label this.

## Open questions
- Do we backport the trained teacher to Go2 without re-training
  the student? (Answer: no — the Go2 URDF has different inertia.)
- Who owns the terrain curriculum and reward coefficients, long
  term?
```

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `recipe.md`, `cfg/go1_rma.yaml`, `ablations.md`, `sim2real.md`,
   `decision.md`. Missing file = automatic fail.
2. **Observation-space check.** The `num_observations` in the YAML
   equals the sum of the components in `recipe.md`. The privileged
   tail is listed separately and does not appear in the actor
   observation.
3. **Asymmetric check.** The runner is `ActorCriticAsymmetric`
   (or equivalent); the critic reads the privileged tail; the
   actor does not.
4. **Student-is-regressor check.** The `rma.student.loss` field
   is `mse` (on z), not a PPO objective. If a reviewer sees a
   PPO-style RL loss in Phase 2, that is a failure of
   understanding.
5. **DR named-and-ranged check.** Every DR field in the YAML has
   a *range* (not just `true`). Any `true` without a range is a
   silent bug — `legged_gym` defaults may or may not match the
   recipe.
6. **Ablation sign check.** Rows B / C / D must be *worse* than
   row A. If any row shows a lower error, the ablation was
   mis-run or the baseline is broken.
7. **Latency check in sim2real.md.** The sim2real readout names
   a measured number (not "fast enough"), compares to the 20 ms
   budget, and references the simulated delay used during
   training.
8. **No-privileged-leak check.** Grep the deployed inference
   script for `friction`, `payload`, `height_field`, `com_offset`.
   Any hit is a leak of privileged info into the deployed policy
   and fails the review.
9. **Reward-sign check.** All regularization rewards have
   negative scales; all tracking rewards have positive scales.
10. **Seed / env count sanity.** The config pins `seed`; the
    runner accepts a `--seed` override. Ablation runs report 5
    seeds.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts present | ≤ 3 | 4 | All 5 |
| Two-phase structure explicit | One phase or BC student | Phases named but student uses RL | Phase 2 trains an encoder by regression on z |
| Asymmetric actor–critic in Phase 1 | Actor sees privileged | Critic uses privileged inconsistently | Actor is 56-D only; critic reads privileged |
| Reward coefficients named and signed | Named without signs | Some signed, some missing | All named, signed, and tied to a `legged_gym` or RMA citation |
| Domain randomization listed with ranges | DR mentioned, no ranges | Some ranges | All DR fields: name + range + sampling cadence |
| Ablation matrix | Missing | ≤ 3 rows | ≥ 5 rows with signed, paper-linked claims |
| Sim-to-real readout covers 5 signs | 0–2 | 3–4 | All 5 (torque, latency, slip, payload, e-stop) |
| Decision artifact names one option with trade-off | No decision | Decision without trade-off | Decision + ≥ 2 named risks (OWASP / NIST / ATLAS) + team context |
| No privileged-info leak in deployed script | Leak | Ambiguous | Deployed observation vector is proprioception + command only |
| Only primary-source citations | Blog posts | Mixed | Only papers + official docs + repo |

**Pass threshold:** 14 / 20, with **no 0** on the "two-phase
structure," "asymmetric actor–critic," and "no privileged-info
leak" rows.

## 5. Common mistakes

- **Treating RMA as "one-phase training with a GRU."** The two
  phases are load-bearing. Phase 1 solves the policy; Phase 2
  solves the deployment problem. A one-phase GRU policy can
  work but is *not* RMA and should not be called that.
- **Feeding the actor the privileged tail.** The actor's *only*
  link to privileged info is z. Any direct read from the
  privileged tail into the actor's MLP defeats the recipe.
- **Using the student to replace the teacher's policy, not its
  encoder.** The student *is* the encoder. The policy stays the
  teacher. New learners often rebuild the whole actor and lose
  the paper's structure.
- **Skipping the command curriculum.** The policy without a
  command curriculum (Rudin §3) oscillates between extremes and
  never converges on sharp tracking. This is one of the two most
  common first-training-run failures.
- **No action-scale.** `legged_gym`'s `action_scale = 0.25` is
  *not* a stylistic choice. Removing it or raising it above 0.5
  almost always breaks phase 1.
- **Push-robots at fixed intervals with no randomization.**
  Pushes are a per-step disturbance; both direction and magnitude
  should be sampled. A deterministic push is not DR.
- **Using mean z in deployment instead of the student.** This is
  "Option A" above. It is a legitimate product choice *if the
  decision artifact says so*; shipping mean-z while *calling* it
  RMA is a fail.
- **Running fewer than 3 seeds in the ablation.** PPO is noisy;
  single-seed ablations are not results.
- **Confusing "domain randomization" with "observation noise."**
  Both are present in the recipe; they cover different shifts.
  DR covers the *physics* mismatch; observation noise covers the
  *sensor* mismatch.
- **Ignoring the URDF in the supply-chain discussion.** The
  simulator's rigid-body and mesh definitions are part of the
  training data; a URDF revision is a dataset shift under OWASP
  ML06.
- **Reporting only the headline metric in sim2real.** Torque p99,
  foot slip, and e-stop settle time are all pass/fail signs; the
  headline tracking number is useful but not sufficient.

## 6. References

- Kumar, Fu, Pathak, Malik — RMA: Rapid Motor Adaptation for
  Legged Robots (RSS 2021). <https://arxiv.org/abs/2107.04034>
- Rudin, Hoeller, Reist, Hutter — Learning to Walk in Minutes
  Using Massively Parallel Deep RL (CoRL 2022).
  <https://arxiv.org/abs/2109.11978>
- Lee, Hwangbo, Wellhausen, Koltun, Hutter — Learning Quadrupedal
  Locomotion over Challenging Terrain (Science Robotics 2020).
  <https://arxiv.org/abs/2010.11251>
- Hwangbo et al. — Learning Agile and Dynamic Motor Skills for
  Legged Robots (Science Robotics 2019).
  <https://arxiv.org/abs/1901.08652>
- Schulman et al. — Proximal Policy Optimization Algorithms (2017).
  <https://arxiv.org/abs/1707.06347>
- NVIDIA Isaac Gym Preview 4.
  <https://developer.nvidia.com/isaac-gym>
- NVIDIA Isaac Lab.
  <https://isaac-sim.github.io/IsaacLab/>
- ETH `legged_gym` repository.
  <https://github.com/leggedrobotics/legged_gym>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
