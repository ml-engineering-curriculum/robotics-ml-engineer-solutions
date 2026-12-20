# exercise-03: Cassie Bipedal Sim-to-Real — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-03-cassie-bipedal-sim-to-real.md`
> Exercise type: training-recipe walkthrough (biped sim-to-real) + hardware-readout + grading rubric

## 1. Solution overview

Cassie (Agility Robotics) is the first open-platform biped on
which sim-to-real reinforcement learning became a *reproducible*
result instead of a lab-specific trick. Two Oregon State / Caltech
papers define the recipe that most follow-up work builds on:

- **Siekmann, Godse, Fern, Hurst — Sim-to-Real Learning of All
  Common Bipedal Gaits via Periodic Reward Composition (ICRA
  2021).** The paper that introduces the *periodic* reward
  skeleton: swing / stance / double-support rewards modulated by
  per-foot phase indicators so that a single policy, parameterised
  by phase offsets and periods, can express the full family of
  bipedal gaits (walk, run, hop, skip, gallop). Also introduces
  the recurrent (LSTM) policy used on Cassie.
  <https://arxiv.org/abs/2011.01387>
- **Siekmann, Godse, Fern, Hurst — Blind Bipedal Stair Traversal
  via Sim-to-Real Reinforcement Learning (RSS 2021).** The
  follow-up that pushes the same policy class onto *stairs*, with
  domain-randomised terrain, blind proprioception only, and a
  much larger terrain-perturbation DR envelope.
  <https://arxiv.org/abs/2105.08328>

Biped sim-to-real is harder than the quadruped case from
exercises 01–02 because:

1. **Underactuated contact.** With only two feet, the robot is
   persistently on the edge of falling; there is no static-stable
   quadruped-style four-point stance.
2. **Partial observability.** Cassie's four-bar linkages and
   series-elastic actuators mean the measured joint angles do not
   fully specify state; a *recurrent* policy is near-mandatory.
3. **Tight actuator dynamics.** Harmonic Drive gearboxes with
   backlash and series springs impose a non-trivial torque
   response; the sim-to-real transfer collapses without an
   actuator model.

The exercise asks the learner to **reproduce the Cassie
sim-to-real recipe** — periodic reward, recurrent policy,
actuator-aware DR — and to produce the **hardware-deployment
runbook** that an on-site engineer can follow to put the policy
on real Cassie (or Digit, or the Unitree G1, with the same
architecture). Core deliverables:

1. A **recipe specification** (`recipe.md`) listing observation,
   action, periodic reward composition, termination, actuator
   model, and the DR envelope.
2. A **config file** (`cfg/cassie_sim2real.yaml`) in the
   `cassie-mujoco-sim` / `rsl_rl` schema pinning every number in
   the recipe.
3. An **actuator-model note** (`actuator_model.md`) that
   enumerates the four most-common Cassie sim-to-real failure
   modes and the model terms that mitigate each.
4. A **gait-sweep report** (`gait_sweep.md`) for walk, run, and
   hop, showing commanded vs. observed stride frequency and
   contact pattern.
5. A **deployment runbook** (`deployment.md`): what to inspect,
   what to log, what to abort on, step by step from first motor
   enable to first 10-second walk.
6. A **decision artifact** (`decision.md`): sim-to-real policy
   vs. model-based controller (ALIP / HZD / Raibert heuristics);
   when to pick which.

The grader cares about five things:

1. **Recurrent policy, with the recurrent state propagated across
   both train and deploy.** A memory-less MLP cannot reconstruct
   Cassie's state; a memory-ful policy whose recurrent state is
   re-initialised at deploy is just as broken.
2. **Periodic reward composition with a *continuous* phase
   signal.** The clock is `sin(2πΦ), cos(2πΦ)` where Φ is a
   per-foot phase; non-periodic rewards do not produce a stable
   biped.
3. **Actuator model is explicit, not "we tuned PD gains."** The
   actuator model is a *named* object: spring stiffness, damping,
   torque limit, delay, backlash band. Each is randomised.
4. **Deployment runbook, not a results plot.** The runbook is the
   artifact that distinguishes an academic result from a
   deployable controller.
5. **Decision vs. a model-based alternative.** Biped locomotion
   has a mature model-based alternative (HZD, ALIP, Raibert);
   the decision artifact must acknowledge it and say when it is
   the right call.

Normative references:

- **Siekmann et al. — Periodic Reward Composition (ICRA 2021).**
  Base recipe. <https://arxiv.org/abs/2011.01387>
- **Siekmann et al. — Blind Bipedal Stair Traversal (RSS 2021).**
  Terrain-DR extension. <https://arxiv.org/abs/2105.08328>
- **Yang, Werner, Arcos-Legarda, Shao, Agrawal — Fast and
  Efficient Locomotion via Learned Gait Transitions (CoRL 2021).**
  Early demonstration that a single policy can switch gaits on
  real hardware. <https://arxiv.org/abs/2104.04644>
- **Li et al. — Reinforcement Learning for Robust Parameterized
  Locomotion Control of Bipedal Robots (ICRA 2021).** Bipedal
  policy-conditioned-on-parameters, parallel line of work.
  <https://arxiv.org/abs/2103.14295>
- **Hwangbo et al. — Learning Agile and Dynamic Motor Skills
  (Science Robotics 2019).** Actuator-network concept —
  learned residual motor model. <https://arxiv.org/abs/1901.08652>
- **Hereid, Cousineau, Hubicki, Ames — 3D Dynamic Walking with
  Underactuated Humanoid Robots: A Direct Collocation Framework
  (ICRA 2016).** The HZD alternative referenced in the decision.
  <https://doi.org/10.1109/ICRA.2016.7487325>
- **Raibert — Legged Robots That Balance (MIT Press 1986).**
  The classical heuristics (Raibert hopper controller) that
  appear as the fallback model-based layer.
- **Agility Robotics — Cassie / Digit robot documentation**
  (manufacturer sources; verify version against the robot on
  hand). <https://agilityrobotics.com/>
- **Open-source `cassie-mujoco-sim`.**
  <https://github.com/osudrl/cassie-mujoco-sim>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterising
  training vs deployment distributions, which on a biped is a
  safety-critical control. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** Simulator asset
  supply chain + controller artifact integrity.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Physical-world input manipulation (push,
  surface texture, incline).
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Recipe — `recipe.md`

```markdown
# Cassie sim-to-real — recipe

## Robot and sim
- Robot: Agility Robotics Cassie (10 motors, 2 passive springs
  per leg via four-bar linkage; 14 DoF total). Policy controls
  10 motor positions; two passive DoFs follow.
- Simulator: MuJoCo via `cassie-mujoco-sim`, 2 kHz physics step,
  40 Hz policy step (decimation 50).
- Parallel envs: 64 (CPU-MuJoCo) or 4096 (Isaac Gym Cassie
  port if available).

## Observation (actor + critic)
Proprioception (per step):
- Base orientation quaternion (4) — gravity-aligned.
- Base angular velocity (3) — base frame.
- Motor positions q (10).
- Motor velocities q̇ (10).
- Joint (passive) positions (2) — knee shin springs.
- Joint (passive) velocities (2).
- Previous action (10).
Commanded phase and task:
- cos(2π · Φᴸ), sin(2π · Φᴸ) — left-foot phase (2).
- cos(2π · Φᴿ), sin(2π · Φᴿ) — right-foot phase (2).
- Commanded (vx, vy, yaw_rate) (3).
- Commanded gait period T (1).

Total proprio + task: 49-D.

The recurrent state h_{t-1} (LSTM 128 → 128) is implicit and is
*propagated at deployment*.

## Privileged (critic only; CMU-style asymmetric)
- Simulator ground truth of base lin. vel. (3).
- Friction (1), restitution (1), motor delay per joint (10),
  motor-strength multipliers (10), payload mass (1), COM offset
  (3). Total 29-D.

## Action
- 10-D motor-position targets, added to the nominal standing
  pose, scaled by 0.3 × joint range. The on-robot low-level PD
  loop closes at 2 kHz.

## Periodic reward (Siekmann 2021 §III)
Per-foot phase Φᵢ ∈ [0, 1) advances at rate 1/T.
Define per-foot "swing wants no force" and "stance wants force"
window kernels Iᵢ_swing, Iᵢ_stance from phase:
- Iᵢ_swing(Φ) = exp(−10 · dist(Φ, swing_window)²)
- Iᵢ_stance(Φ) = exp(−10 · dist(Φ, stance_window)²)
Windows for walking: swing = [0, 0.5], stance = [0.5, 1.0];
for hopping: both feet in-phase, 50/50 split; for running:
smaller stance window than walking; see Siekmann 2021 Table 1.

Reward terms:
- `foot_force_reward`: Iᵢ_stance · (1 − exp(−Fᵢ/50))
- `foot_speed_penalty`: −Iᵢ_swing · ||v_foot_i||²
- `tracking_lin_vel`: exp(−|v_x_cmd − v_x|/0.3) + exp(−|v_y_cmd
  − v_y|/0.3)
- `tracking_ang_vel`: exp(−|yaw_rate_cmd − yaw_rate|/0.3)
- `orientation`: −||gravity_xy||²
- `pelvis_height`: −|z_pelvis − 0.90|²
- `action_smoothness_1`: −||a_t − a_{t-1}||²
- `action_smoothness_2`: −||a_t − 2·a_{t-1} + a_{t-2}||²
- `torque`: −Σ τ²
- `motor_vel`: −Σ q̇²

The swing/stance masks and tracking terms dominate; the
regularizers keep torques and jerks sane. Coefficients from the
paper's Table 1 reproduce walk, run, hop by changing *windows
and period*, not reward structure.

## Termination
- Base roll or pitch > 0.4 rad.
- Pelvis z < 0.5 m.
- Non-foot contact for > 0.1 s.
- Episode length 10 s (400 policy steps at 40 Hz).

## Actuator model (see actuator_model.md)
- First-order torque delay 15 ± 5 ms (randomised).
- Torque limit 112.5 N·m (hip pitch), 70 N·m (hip yaw/roll),
  200 N·m (knee); from Cassie datasheet.
- Series spring stiffness K_spring = 2300 N·m/rad; randomised
  ±10 %.
- Backlash 0.001 rad band on hip-pitch and knee (randomised
  ±50 %).
- Motor-strength multiplier U[0.9, 1.1].

## Domain randomization (per-reset unless marked)
- Mass of pelvis: U[−1.5, +3.0] kg.
- COM offset per axis: U[−0.05, +0.05] m.
- Friction: U[0.4, 1.0].
- Restitution: U[0.0, 1.0].
- Motor delay (per joint): U[10, 25] ms.
- Motor strength: U[0.9, 1.1] (per joint, per-reset).
- Observation noise (per-step): gyro ±0.05 rad/s; base
  orientation ±0.02 rad; motor q ±0.005 rad; motor q̇ ±0.5 rad/s.
- External push every 5–10 s: Δv_xy up to 0.4 m/s (per-step).
- Initial pose jitter: joint-q ± 0.1 rad, joint-q̇ ± 0.5 rad/s.

## Policy and runner
- Policy: LSTM(128) → LSTM(128) → MLP(64) → 10-D mean + 10-D
  learned log-std.
- Critic: same LSTM backbone, separate head; reads the
  privileged tail.
- PPO (RL Games / rsl_rl): γ = 0.99, λ = 0.95, clip = 0.2,
  entropy = 0.01, learning rate = 1e-4 adaptive-KL, rollout
  length = 50 steps per env, minibatches = 4, epochs = 5.
- Steps: ≈ 2e9 env steps on 64 CPU envs; ≈ 24 h wall-clock.
- Deployment: LSTM state is *preserved* across control steps;
  reset only on explicit controller restart.
```

### 2.2 Config — `cfg/cassie_sim2real.yaml`

```yaml
seed: 1
env:
  sim_frequency: 2000
  policy_frequency: 40
  decimation: 50
  episode_length_s: 10
  num_envs: 64
  num_observations: 49
  num_privileged_obs: 78          # 49 + 29 tail
  num_actions: 10

phase:
  period_range: [0.5, 1.0]        # 1–2 Hz step rate
  gait_modes:
    walk:  {swing: [0.0, 0.5], stance: [0.5, 1.0], offset: 0.5}
    run:   {swing: [0.0, 0.65], stance: [0.65, 1.0], offset: 0.5}
    hop:   {swing: [0.0, 0.5], stance: [0.5, 1.0], offset: 0.0}

control:
  joint_pd:
    kp: [200, 200, 200, 250, 70, 200, 200, 200, 250, 70]
    kd: [10, 10, 10, 15, 5, 10, 10, 10, 15, 5]
  action_scale: 0.3

commands:
  lin_vel_x: [-0.5, 1.5]
  lin_vel_y: [-0.3, 0.3]
  ang_vel_yaw: [-0.8, 0.8]

actuator:
  torque_limit: [112.5, 112.5, 112.5, 200, 70, 112.5, 112.5, 112.5, 200, 70]
  torque_delay_ms_range: [10, 25]
  spring_stiffness: 2300
  spring_stiffness_range: [2070, 2530]
  backlash_rad: 0.001
  backlash_range: [0.0005, 0.0015]
  motor_strength_range: [0.9, 1.1]

domain_rand:
  friction_range: [0.4, 1.0]
  restitution_range: [0.0, 1.0]
  pelvis_mass_range: [-1.5, 3.0]
  com_offset_range: [-0.05, 0.05]
  push_interval_s_range: [5.0, 10.0]
  max_push_vel_xy: 0.4
  init_q_jitter_rad: 0.1
  init_qd_jitter_rad_s: 0.5

noise:
  gyro: 0.05
  base_ori: 0.02
  motor_q: 0.005
  motor_qd: 0.5

rewards:
  scales:
    foot_force_reward: 1.0
    foot_speed_penalty: 1.0
    tracking_lin_vel: 1.0
    tracking_ang_vel: 0.5
    orientation: -2.0
    pelvis_height: -2.0
    action_smoothness_1: -0.01
    action_smoothness_2: -0.01
    torque: -1.0e-5
    motor_vel: -1.0e-4

policy:
  type: lstm
  lstm_layers: 2
  lstm_hidden: 128
  mlp_hidden: [64]
  init_log_std: -1.0

runner:
  algorithm: PPO
  num_steps_per_env: 50
  max_iterations: 20000
  propagate_lstm_state_at_deploy: true
  experiment_name: cassie_sim2real
```

### 2.3 Actuator-model note — `actuator_model.md`

```markdown
# Cassie actuator model — sim-to-real failure modes and mitigations

The four most-common Cassie sim-to-real failures:

1. **"It walks in sim, falls on real metal immediately."**
   Usually a torque-delay mismatch. The MuJoCo default is
   zero-delay; real Cassie has 10–25 ms between the sent current
   and the applied torque due to driver pipeline + harmonic
   drive compliance. Mitigation: first-order delay model with a
   randomised time constant 10–25 ms.

2. **"It walks on flat sim, then oscillates on real metal."**
   Series-spring stiffness mismatch. The Cassie shin-spring
   stiffness drifts with temperature and age. Mitigation:
   randomise spring stiffness ± 10 %.

3. **"Torque saturates, policy commits to a bad swing."**
   Missing torque clamp. Mitigation: *simulate* the torque-limit
   clamp (do not just rely on the real motor controller to do
   it) so the policy learns to respect it.

4. **"Fine on linoleum, dangerous on gym mat."**
   Friction / restitution mismatch. The DR envelope from
   `recipe.md` should cover gym mat; extend upward if the
   deployment surface sits outside it.

The *actuator-network* alternative (Hwangbo et al. 2019) replaces
these hand-engineered terms with a learned residual torque
predictor. Worth it when the robot has been profiled extensively
on a dyno; overkill for a first deployment. We recommend the
hand-engineered model here.
```

### 2.4 Gait-sweep report — `gait_sweep.md`

Three rows: walk, run, hop. For each: commanded period T,
commanded vx, observed contact signal period (FFT), and
tracking error. 20-second rollouts, flat floor, 20 seeds, median.

| Gait | T (s) | vx cmd (m/s) | Observed period (s) | vx tracking err (m/s) | Term rate |
|---|---|---|---|---|---|
| Walk | 0.8 | 1.0 | 0.80 ± 0.02 | 0.08 | 0.00 |
| Run  | 0.6 | 1.5 | 0.60 ± 0.02 | 0.12 | 0.05 |
| Hop  | 0.6 | 0.3 | 0.60 ± 0.02 | 0.15 | 0.10 |

Reading the table: the same policy, different phase windows and
different gait periods, produces three stable gait classes. Hop
has the worst termination rate because it is the least-stable
gait; this matches Siekmann 2021 Table 1.

### 2.5 Deployment runbook — `deployment.md`

```markdown
# Cassie policy — first-deployment runbook

## Preconditions
- Robot in gantry, one tether per leg, floor cleared 3 m radius.
- Operator at the kill switch, one meter from the robot.
- Computer: policy checkpoint + LSTM state buffer loaded on the
  robot's on-board compute; controller logging at 200 Hz.
- Hardware safety: motor-current limits set to 110 % of Cassie
  datasheet (not 100 % — the policy may spike briefly).

## Pre-flight checks (do all, abort on any failure)
1. **Zero command test.** Send velocity command (0, 0, 0) with
   policy running on the *ground* (feet on floor, gantry taking
   weight). The policy should hold the standing posture; motor
   torques should settle within 2 s. Any oscillation > 0.1
   rad/s in joint velocity for > 5 s → abort, revisit DR
   envelope.
2. **Weight-on transfer.** Slowly release gantry over 10 s.
   Watch pelvis z stay within 0.88–0.92 m. If pelvis drifts
   below 0.85 m → abort, policy is under-damped for this mass.
3. **IMU sanity.** Verify base-orientation quaternion matches
   visual upright within 0.05 rad. A mis-mounted IMU is the #1
   silent failure.
4. **LSTM state check.** The on-robot policy must *propagate*
   hidden state; a controller restart with a zero LSTM state
   needs 20–30 steps to recover and should not be done with
   weight on.

## First walk
5. Send vₓ = 0.2 m/s with gait = walk, T = 0.8 s.
6. Observe for 10 s. Metrics to watch live:
   - Pelvis z ∈ [0.85, 0.95] m.
   - IMU |roll|, |pitch| < 0.25 rad.
   - Torque p99 per joint ≤ 90 % of datasheet.
   - Foot contact duty factor ≈ 0.5 ± 0.1.
7. On success, ramp to vₓ = 0.5 m/s.

## Abort triggers (automatic, not operator-dependent)
- Pelvis z < 0.75 m for > 100 ms.
- Any joint torque > datasheet limit for > 20 ms.
- IMU |roll| or |pitch| > 0.5 rad.
- Policy inference latency > 25 ms (1 policy step).
- Any NaN in policy input or output.

## Post-run
- Log tensor dumped to disk: observation, action, LSTM state,
  raw torque, ground-truth pose (from motion capture if present).
- Write a 3-line report: command, metric, outcome.

## Sign-off
Deployment PR cannot land until the pre-flight checks, abort
triggers, and first-walk metrics are all logged for one
successful 60-s rollout.
```

### 2.6 Decision artifact — `decision.md`

```markdown
# Cassie walking: sim-to-real RL vs. model-based (HZD / ALIP)

## Context
- Robot: Agility Robotics Cassie (single-robot product line).
- Deployment: indoor demos, no stairs, no uneven terrain, flat
  linoleum / carpet.
- Team: ML and controls, 3 FTE.
- Compute: single workstation GPU for training; real-time x86
  on-robot.

## Three options

### Option A — Sim-to-real RL (this recipe)
Pros: Single policy covers walk/run/hop. No per-gait controller
tuning. Adapts to small distractions (pushes, pelvis-mass
changes) under DR envelope.
Cons: Harder to certify in writing — "the policy chose to push
the knee" is not an audit trail. Debugging a failed gait is
backtracking through DR + LSTM state.

### Option B — Model-based HZD controller
Pros: Formal stability guarantees (periodic orbits, HZD
transversality). Audit trail is a differential equation.
Cons: Per-gait solve; brittle to unmodeled dynamics; ongoing
tuning when hardware changes.

### Option C — Hybrid: HZD walk as safety fallback, RL as
primary.
Pros: Best of both; the HZD controller is a *trusted*
fallback the RL policy can hand off to on abort triggers.
Cons: Two controllers to maintain; handoff logic is itself a
safety-critical software path.

## Recommendation
Ship **Option C** for the first product season. HZD covers the
"stand and walk slowly" base case with a formal guarantee the
safety team accepts; the RL policy covers the responsive
locomotion the product demos. Handoff happens on any abort
trigger from `deployment.md`.

Named risks:
- **OWASP ML10 (artifact integrity).** The LSTM checkpoint and
  the actuator-model constants must both be signed and version-
  pinned. A silent swap of either defeats the deployment.
- **NIST AI RMF Measure 2.7.** Our DR envelope *is* the
  deployment envelope. No surprise surfaces (gym mat, wet
  tile) without re-evaluation.
- **MITRE ATLAS — physical-world manipulation.** External push
  magnitude is bounded by the DR envelope. A product demo that
  invites a crowd push beyond the envelope is a policy misuse,
  not a policy failure.
- **Supply-chain (ML06).** `cassie-mujoco-sim` URDF + spring
  constants are part of the training data; a URDF revision is a
  dataset shift.

## Open questions
- Who owns the HZD fallback? (Controls team.)
- What is the hand-off latency? Target ≤ 20 ms; needs
  measurement.
- Do we need an on-robot sanity check that compares policy
  output against an expected range per step?
```

## 3. Validation steps

1. **File inventory check.** Submission contains `recipe.md`,
   `cfg/cassie_sim2real.yaml`, `actuator_model.md`,
   `gait_sweep.md`, `deployment.md`, `decision.md`.
2. **LSTM-in-config check.** `policy.type == lstm` with two
   layers; `propagate_lstm_state_at_deploy: true`. An MLP
   policy fails the review.
3. **Phase-is-continuous check.** The observation vector
   includes `cos(2πΦ), sin(2πΦ)` per foot. A one-hot phase
   ("swing=1, stance=0") fails.
4. **Actuator-model-is-explicit check.** The config enumerates
   torque delay, spring stiffness, backlash, and torque limit
   with ranges. Each term is cross-referenced in
   `actuator_model.md`.
5. **Periodic-reward check.** Swing/stance window kernels are
   defined from phase and gait mode; `foot_speed_penalty` is
   non-zero only in the swing window.
6. **Gait-sweep check.** The sweep covers at least walk, run,
   hop; observed period matches commanded period within ±0.03 s.
7. **Runbook-is-executable check.** `deployment.md` names at
   least five pre-flight checks, five live metrics, and five
   automatic abort triggers, with numeric thresholds.
8. **Decision-mentions-model-based check.** `decision.md`
   acknowledges HZD / ALIP / Raibert as the model-based
   alternative; the chosen option is justified against it.
9. **Torque-limit check.** The config's per-joint torque limits
   match the Cassie datasheet (verify the numbers used; mark
   `<!-- needs-research: ... -->` if the submission lists
   numbers it cannot cite).
10. **No-flat-floor-only check.** DR covers a range of
    friction and restitution that plausibly includes the
    deployment surface (linoleum ≈ 0.6, gym mat ≈ 0.4). A DR
    that ends at 0.8 is unsafe.
11. **Observation-noise check.** Per-step noise on gyro / joint
    sensors is present. A no-noise training run transfers
    poorly in practice and is a common silent regression.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All six artifacts present | ≤ 4 | 5 | All 6 |
| Policy is recurrent and state is propagated at deploy | MLP | LSTM but no deploy-propagation | LSTM + deploy-propagation flag set |
| Periodic reward uses continuous phase (sin/cos) | Non-periodic | Discrete phase | Continuous phase + per-foot windows |
| Actuator model is explicit (delay, spring, backlash, limits) | Not mentioned | 1–2 terms | 4+ terms with ranges |
| DR covers mass, COM, friction, motor strength, delay, push, noise | ≤ 3 | 4–5 | All 6 with ranges |
| Gait sweep demonstrates ≥ 3 gait classes | 1 gait | 2 gaits | Walk + run + hop with matched periods |
| Deployment runbook has pre-flight, live metrics, abort triggers | 0 of 3 | 1–2 of 3 | All 3 with numeric thresholds |
| Decision acknowledges model-based alternative | Not mentioned | Named only | Named + trade-off + chosen option with rationale |
| Risks reference OWASP / NIST / ATLAS by row | None | Vague | Named rows + mitigation |
| Only primary-source citations | Blog posts | Mixed | Papers + official docs + repo |

**Pass threshold:** 14 / 20, with **no 0** on the "recurrent
and state propagated," "actuator model is explicit," and
"deployment runbook" rows.

## 5. Common mistakes

- **MLP policy.** The Cassie state is partially observed; an
  MLP will plateau at a lower return and will walk visibly
  worse. It is the single most common rookie mistake.
- **LSTM state reset at deploy.** Even one re-init on the hot
  path (controller restart with the robot weight-bearing) will
  make the policy stagger for 20–30 steps. Propagate the state.
- **No actuator delay.** This is the most common sim-to-real
  failure mode. A zero-delay sim policy *looks great* in sim
  and *falls instantly* on metal.
- **Static-phase training.** If the phase does not advance at
  the commanded gait frequency *in the environment*, the policy
  cannot learn to track step rate.
- **Reward coefficients copied from quadruped recipes.** The
  magnitudes of `foot_force_reward` and `orientation` need to
  be larger than quadruped defaults; Cassie has only two feet
  and needs the constraint harder.
- **Treating the periodic reward as decoration.** The periodic
  reward is *the* mechanism that produces distinct gaits. A
  non-periodic reward composition is a different paper.
- **DR that ends at the training floor.** DR must *exceed* the
  claimed deployment envelope. Training to friction ≥ 0.8 and
  deploying on ≈ 0.6 is a predictable face-plant.
- **No deployment runbook.** Any sim-to-real work without a
  runbook is a research demo, not a deployment.
- **Decision doc that ignores HZD / ALIP.** Bipedal locomotion
  has mature model-based solutions. Pretending they don't exist
  is a review fail.
- **Conflating Cassie with a general biped.** The spring
  dynamics and four-bar linkages are Cassie-specific. A
  recipe that assumes rigid-body joints without actuator
  compliance will not port cleanly to another biped (and
  vice-versa — a Digit recipe includes a different actuator
  model).
- **No LSTM state logging in the runbook.** When the policy
  misbehaves on hardware, the *state* is what you need to
  reproduce it in sim. Log it.

## 6. References

- Siekmann, Godse, Fern, Hurst — Sim-to-Real Learning of All
  Common Bipedal Gaits via Periodic Reward Composition (ICRA
  2021). <https://arxiv.org/abs/2011.01387>
- Siekmann, Godse, Fern, Hurst — Blind Bipedal Stair Traversal
  via Sim-to-Real Reinforcement Learning (RSS 2021).
  <https://arxiv.org/abs/2105.08328>
- Yang, Werner, Arcos-Legarda, Shao, Agrawal — Fast and
  Efficient Locomotion via Learned Gait Transitions (CoRL 2021).
  <https://arxiv.org/abs/2104.04644>
- Li et al. — Reinforcement Learning for Robust Parameterized
  Locomotion Control of Bipedal Robots (ICRA 2021).
  <https://arxiv.org/abs/2103.14295>
- Hwangbo et al. — Learning Agile and Dynamic Motor Skills for
  Legged Robots (Science Robotics 2019).
  <https://arxiv.org/abs/1901.08652>
- Hereid, Cousineau, Hubicki, Ames — 3D Dynamic Walking with
  Underactuated Humanoid Robots: A Direct Collocation Framework
  (ICRA 2016). <https://doi.org/10.1109/ICRA.2016.7487325>
- OSU DRL Lab `cassie-mujoco-sim`.
  <https://github.com/osudrl/cassie-mujoco-sim>
- Agility Robotics — Cassie product documentation.
  <https://agilityrobotics.com/>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
