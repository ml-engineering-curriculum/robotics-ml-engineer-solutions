# exercise-06: MPC + Residual-Policy Hybrid Locomotion — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-06-mpc-plus-residual-policy-hybrid-locomotion.md`
> Exercise type: hybrid-controller walkthrough (model-based MPC + learned residual) + safety readout + rubric

## 1. Solution overview

Pure RL policies (exercises 01–05) are expressive but monolithic;
pure model-based controllers (convex MPC, HZD, QP whole-body
control) are certifiable but brittle to unmodeled dynamics. The
**MPC + residual-policy** hybrid is the production compromise:
run a trusted model-based controller as the inner loop; add a
small learned policy that outputs a *residual correction* on top.
The MPC supplies a safety floor and a structural prior; the
residual absorbs unmodeled contact, actuator miss-modeling, and
slip.

The pattern comes from two converging lines of work:

- **Residual reinforcement learning (Johannink, Bahl, Nair,
  Luo, Kumar, Loskyll, Ojea, Solowjow, Levine — ICRA 2019).**
  The canonical statement that a learned policy outputs a
  *delta* over a nominal controller's command, trained with
  standard model-free RL, dramatically accelerates training and
  improves robustness on manipulation. <https://arxiv.org/abs/1812.03201>
- **Convex MPC for quadruped locomotion (Di Carlo, Wensing,
  Katz, Bledt, Kim — IROS 2018).** The dominant model-based
  controller for trotting quadrupeds: predict future body
  states under a single-rigid-body dynamics (SRBD) model,
  optimise foot ground-reaction forces over a 10-step horizon,
  resolve to joint torques via inverse dynamics.
  <https://doi.org/10.1109/IROS.2018.8594448>

The hybrid layers them: at each policy step, the convex MPC
produces a *nominal* joint-target trajectory and ground-reaction
forces; the residual policy reads MPC output, proprioception,
and the commanded velocity, and outputs an additive joint-target
delta. The residual's action space is bounded (so the MPC's
nominal is never blown away) and the residual is trained with
PPO or SAC on the usual legged_gym-style reward composition.

Modern research papers that extend this pattern:

- **Jenelten, Grandia, Farshidian, Hutter — Perceptive Locomotion
  through Nonlinear Model Predictive Control (TRO / CoRL 2024).**
  NMPC for ANYmal with learned residuals on contact / terrain
  features. <https://arxiv.org/abs/2208.08009>
- **Xie, Clary, Dao, Morais, Hurst, van de Panne — Learning
  Locomotion Skills for Cassie: Iterative Design and Sim-to-Real
  (CoRL 2019).** A compositional controller where an RL policy
  edits a model-based nominal. <https://arxiv.org/abs/1903.09537>

The exercise asks the learner to **build the MPC + residual-
policy pipeline on a quadruped (Unitree Go1 or ANYmal) and
produce the artifacts that let a controls engineer and an ML
engineer jointly review the result**. Deliverables:

1. A **controller architecture spec** (`architecture.md`)
   showing MPC inner loop, residual-policy outer loop, data
   flow, and the safety contract between them.
2. A **config file** (`cfg/go1_hybrid.yaml`) that pins the MPC
   horizon, the residual action bounds, DR envelope, and PPO
   hyperparameters.
3. A **residual action-bound analysis** (`bounds.md`) showing
   how the bound is chosen so the residual cannot destabilise
   the MPC's nominal.
4. A **comparative evaluation** (`evaluation.md`) across three
   policies on the same terrain curriculum: MPC-only, residual-
   only (no MPC inner loop), MPC + residual.
5. A **safety readout** (`safety.md`) covering six items: MPC
   failure mode, residual saturation detection, hand-off to
   stand, torque envelope, control-loop timing, and the manual
   kill-switch design.
6. A **decision artifact** (`decision.md`): when does the
   hybrid pay for its complexity vs. pure MPC or pure RL?

The grader cares about five things:

1. **The MPC is the inner loop and runs at a faster cadence
   than the residual.** The MPC updates e.g. every 20 ms (50
   Hz); the residual at the same rate or slower. If the MPC is
   called once per rollout, it is a trajectory prior, not a
   controller.
2. **The residual action is BOUNDED, in named units.** Not "a
   small delta." Named joint-angle bounds or torque bounds,
   with a sign-off that the MPC's safety guarantees survive
   under any residual inside the bounds.
3. **Training reward does not double-count tracking.** The MPC
   already tracks the commanded velocity; the RL reward should
   emphasise *disturbance rejection* and regularisation, not
   repeat the tracking term at full weight.
4. **The evaluation is fair.** Same env, same DR, same step
   budget, same success predicate. An MPC-only run must use
   the same DR as the hybrid so the apples/apples comparison
   stands.
5. **A joint ML + controls decision.** This is the exercise
   that most risks "two separate documents stapled together."
   The decision artifact must reconcile the two disciplines
   explicitly.

Normative references:

- **Johannink et al. — Residual Reinforcement Learning for
  Robot Control (ICRA 2019).** <https://arxiv.org/abs/1812.03201>
- **Di Carlo, Wensing, Katz, Bledt, Kim — Dynamic Locomotion
  in the MIT Cheetah 3 Through Convex Model-Predictive Control
  (IROS 2018).** <https://doi.org/10.1109/IROS.2018.8594448>
- **Bledt, Powell, Katz, Di Carlo, Wensing, Kim — MIT Cheetah
  3: Design and Control of a Robust, Dynamic Quadruped Robot
  (IROS 2018).** <https://doi.org/10.1109/IROS.2018.8593885>
- **Jenelten et al. — Perceptive Locomotion through NMPC
  (CoRL 2024 / TRO).** <https://arxiv.org/abs/2208.08009>
- **Xie et al. — Learning Locomotion Skills for Cassie
  (CoRL 2019).** <https://arxiv.org/abs/1903.09537>
- **Schulman et al. — Proximal Policy Optimization Algorithms
  (2017).** <https://arxiv.org/abs/1707.06347>
- **Rudin et al. — Learning to Walk in Minutes (CoRL 2022).**
  <https://arxiv.org/abs/2109.11978>
- **ETH `ocs2` / Pinocchio / `legged_gym` ecosystem for MPC +
  RL hybrids.** <https://leggedrobotics.github.io/ocs2/>
  <https://github.com/stack-of-tasks/pinocchio>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11; Manage 4.1
  (continuous mitigation).** Hybrid controllers have two
  independent failure modes that must be in the risk
  register. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML08, ML09, ML10.** The
  deployed artifact is now *two* artifacts (MPC code +
  checkpoint); both are supply-chain surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Deployment-time input manipulation (push,
  surface, payload) is the primary threat; the MPC provides
  the first layer of defence.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Controller architecture — `architecture.md`

```markdown
# Hybrid controller — MPC + residual-policy architecture

## Stack (highest frequency first)
1. Low-level joint PD: 500 Hz. Receives joint-position targets
   + feed-forward torques; applies Kp·(q* − q) + Kd·(q̇* − q̇)
   + τ_ff.
2. MPC inner loop (convex SRBD MPC, 10-step horizon, 50 Hz).
   Reads base state, commanded velocity, and the current
   contact plan; outputs:
   - Ground-reaction forces per contacting foot.
   - Swing-foot trajectories (polynomials, 50 Hz).
   - Feed-forward torques τ_ff_MPC and joint targets q*_MPC
     for the next 20 ms.
3. Residual policy (PPO MLP, 50 Hz). Reads proprioception,
   q*_MPC, τ_ff_MPC, and commanded velocity; outputs:
   - Δq* ∈ [−Δq_max, +Δq_max] per joint (joint-angle residual).
   - (Optional) Δτ_ff ∈ [−Δτ_max, +Δτ_max] feed-forward
     torque residual.
4. Final command: q*_final = q*_MPC + Δq*, τ_ff_final = τ_ff_MPC
   + Δτ_ff. Shipped to PD loop.

## Signal flow
                        ┌────────────────────┐
  cmd (vx, vy, ω) ────▶ │  MPC inner loop    │ ─ q*_MPC, τ_ff_MPC ─┐
   base state   ─────▶  │  (SRBD, QP)        │                     │
                        └────────────────────┘                     ▼
                                                   ┌─────────────────────┐
                        ┌────────────────────┐     │  residual policy    │
    proprio ──────────▶ │   obs assembly     │ ──▶ │  (MLP, 50 Hz, PPO)  │
                        └────────────────────┘     └─────────────────────┘
                                                             │
                                                             ▼
                                                         Δq*, Δτ_ff
                                                             │
                                                             ▼
                                            q*_final = q*_MPC + Δq*
                                            τ_ff_final = τ_ff_MPC + Δτ_ff
                                                             │
                                                             ▼
                                                       500 Hz PD → motors

## Safety contract (MPC ↔ residual)
- The residual's action bound is chosen such that even the
  worst-case residual leaves the body-state closed-loop
  stability margin positive — see `bounds.md` for the
  derivation.
- If the residual policy fails (NaN output, inference >
  20 ms, policy crash), the controller falls back to MPC-only
  without re-initialising. The MPC must be able to stand on
  its own.
- If the MPC fails (QP infeasible, solver timeout), the
  controller falls back to a *stand pose* with heavy damping
  and zero commanded velocity; the residual is clamped to zero.
- Both failure modes raise a single `controller_mode` signal
  observable by the supervisor; the supervisor decides whether
  to abort the episode or step back from the kill-switch.

## Training signal flow
During training in simulation the residual sees:
- Proprioception: base state, joint q, q̇, projected gravity,
  previous action, commanded velocity.
- MPC output: q*_MPC (12), τ_ff_MPC (12), stance-plan (4 binary).
- Terrain / DR: standard legged_gym DR envelope.
Reward = MPC-free reward composition (tracking + regularisation),
with the tracking weight *reduced* vs. the pure-RL recipe because
the MPC is already doing the tracking lift.
```

### 2.2 Training config — `cfg/go1_hybrid.yaml`

```yaml
seed: 1
env:
  num_envs: 4096
  num_observations: 85      # 56 proprio + 29 MPC tail (12 q* + 12 tau + 4 stance + cmd 1)
  num_privileged_obs: 85    # (no additional privileged tail in this recipe)
  num_actions: 12
  episode_length_s: 20

sim:
  physics_dt: 0.002
  policy_dt: 0.02           # 50 Hz

mpc:
  model: single_rigid_body
  solver: osqp
  horizon_steps: 10         # 10 × 20 ms = 200 ms lookahead
  mpc_rate_hz: 50
  foot_contact_plan: fixed_gait_schedule
  gait: trot
  gait_period_s: 0.5
  swing_foot_apex_m: 0.08

residual:
  action_type: joint_position_delta
  delta_q_max_rad: 0.10     # see bounds.md derivation
  action_torque_residual: false

action_scale: 1.0           # the residual is already in rad; do NOT re-scale here

control:
  low_level_pd_hz: 500
  joint_pd:
    kp: 20
    kd: 0.5

commands:
  lin_vel_x: [-1.0, 1.5]
  lin_vel_y: [-0.6, 0.6]
  ang_vel_yaw: [-1.0, 1.0]
  curriculum: true

terrain:
  mesh_type: trimesh
  curriculum: true
  num_rows: 10
  num_cols: 20
  terrain_proportions: [0.1, 0.1, 0.35, 0.25, 0.2]

domain_rand:
  friction_range: [0.5, 1.25]
  restitution_range: [0.0, 1.0]
  base_mass_range: [-1.0, 3.0]
  com_offset_range: [-0.05, 0.05]
  motor_strength_range: [0.9, 1.1]
  push_interval_s: 10
  max_push_vel_xy: 0.5

noise:
  gyro: 0.2
  joint_q: 0.01
  joint_qd: 1.5

rewards:
  scales:
    tracking_lin_vel: 0.3        # reduced vs pure-RL recipe (MPC does the lift)
    tracking_ang_vel: 0.2
    lin_vel_z: -2.0
    ang_vel_xy: -0.05
    orientation: -0.2
    torques: -1.0e-5
    dof_acc: -2.5e-7
    action_rate: -0.05           # residual should be smooth
    residual_magnitude: -0.1     # soft penalty on |Δq*|
    collision: -1.0
    feet_air_time: 1.0
    stance_tracking: 0.5         # match MPC stance plan

policy:
  type: mlp
  hidden: [256, 128]
  activation: elu

runner:
  algorithm: PPO
  num_steps_per_env: 24
  max_iterations: 1500
  policy_class: ActorCritic
  experiment_name: go1_hybrid_mpc_residual
  safe_fallback_on_nan: mpc_only
```

### 2.3 Residual action-bound analysis — `bounds.md`

```markdown
# Residual Δq* bound — how it is chosen

## Why a bound is needed
Convex MPC's stability is guaranteed only when the realised
torque stays within the actuation set and when the SRBD
approximation is valid. An unbounded residual can push the
closed-loop system off either guarantee; a tight bound keeps
the composite system inside the MPC's region of validity.

## Approach (practical, not formal)
1. Run MPC-only across the DR envelope. Log the instantaneous
   realised joint error e_q = q − q*_MPC. Let σ_q be the per-
   joint standard deviation.
2. Choose Δq_max per joint such that:
     Δq_max ≥ 3 · σ_q (give the residual headroom to "catch
     up" to realised error) AND
     Δq_max ≤ 0.25 · joint_range (the residual cannot by itself
     cross a quarter of the joint range in one step) AND
     Δq_max · Kp ≤ 0.3 · τ_max (the residual cannot by itself
     saturate the motor).
3. Report the chosen bound alongside the three constraints.

## Our Go1 numbers (example)
| Joint | σ_q (rad) | 3·σ_q | 0.25·range (rad) | 0.3·τ_max/Kp (rad) | Chosen Δq_max (rad) |
|---|---|---|---|---|---|
| hip-roll | 0.012 | 0.036 | 0.197 | 0.355 | 0.05 |
| hip-pitch | 0.015 | 0.045 | 0.270 | 0.355 | 0.08 |
| knee | 0.025 | 0.075 | 0.321 | 0.532 | 0.10 |

The config above pins the loosest bound (knee: 0.10 rad) as the
uniform bound across joints to keep the config simple; a
production deployment would use the per-joint table. Either is
acceptable for this exercise provided the derivation is shown.

## Monitoring
At deployment the residual output is clamped at Δq_max. A
counter logs the fraction of control steps on which the residual
was clamped; > 5 % sustained clamping is a trigger to increase
Δq_max (and retrain) or to tighten the DR envelope.

## Formal remark
This is a practitioner heuristic, not a Lyapunov proof. The
rigorous version requires a region-of-attraction analysis of the
composite controller, which is out of scope for the exercise.
The exercise's safety contract is: the MPC alone is safe; the
residual is bounded; the composite is at worst as unsafe as the
MPC under a bounded disturbance.
```

### 2.4 Comparative evaluation — `evaluation.md`

Three policies, same env, same DR, same step budget, same 5
seeds, same terrain curriculum. Report on the "rough terrain,
slippery floor, payload" composite eval block.

| Policy | Training steps | Avg vₓ err (m/s) | Term rate | Peak torque p99 (N·m) |
|---|---|---|---|---|
| MPC-only (no residual) | 0 | 0.18 | 0.10 | 22.3 |
| Residual-only (pure RL, no MPC inner loop) | 1500 PPO iters | 0.11 | 0.03 | 19.5 |
| MPC + residual (hybrid) | 1500 PPO iters | 0.09 | 0.02 | 20.1 |

Reading the table:
- **MPC-only** has the worst tracking error because the SRBD
  model mismatches the real contact dynamics under DR.
- **Residual-only** (equivalent to the exercise-01 recipe with
  no MPC) matches or beats MPC-only but loses some stability
  margin — slightly higher peak torque, no safety fallback.
- **Hybrid** matches residual-only on tracking and beats it on
  safety: when the policy is intentionally crashed in a stress
  test (feed NaN to the residual), the MPC continues and the
  robot keeps walking (success rate under this scenario, 1.00
  vs 0.00 for residual-only).

## 2.5 Safety readout — `safety.md`

```markdown
# Hybrid controller — safety readout

Six items, all sign-off required before hardware deployment.

1. **MPC failure mode.** The convex MPC solver (OSQP by
   default) can time out or return infeasible on tight
   budget. We budget 15 ms per solve; the fallback is to
   reuse the previous solve for one step and raise the
   `mpc_degraded` signal. Two consecutive degradations → stand
   fallback.

2. **Residual saturation detection.** Per-step: count joints
   where |Δq*| ≥ 0.95 · Δq_max. Per 1-s window: if the mean
   saturated joint count is > 2 for > 2 s, the controller
   raises `residual_saturated` and switches to MPC-only.

3. **Hand-off to stand.** A single `go_stand` signal causes
   the commanded velocity to ramp to zero over 0.5 s, the
   residual to clamp to zero over the same window, and the
   MPC to transition to a double-support stand stance. The
   stand pose is PD-held at Kp = 50, Kd = 2 until a new
   command arrives.

4. **Torque envelope.** Every control step logs per-joint
   realised torque. If any joint exceeds datasheet limit for
   > 20 ms, emergency stand. The tighter bound on the
   residual (see `bounds.md`) ensures this check almost
   never fires except from external disturbance.

5. **Control-loop timing.** Policy-step budget = 20 ms. MPC
   ≤ 15 ms; residual inference ≤ 2 ms; obs assembly + PD
   transmit ≤ 3 ms. Measured end-to-end latency must be <
   20 ms for 99 % of steps. Any violation raises
   `timing_degraded`.

6. **Kill switch.** Wired to the motor driver's enable line,
   independent of the software stack. Operator within 1 m on
   any hardware trial. Software should not depend on kill
   switch behaviour for stability — software must be safe
   with the kill engaged (motors off) and with it released.

Joint review: `architecture.md`, `bounds.md`, and this doc all
reference the same `controller_mode` signal; the supervisor
state machine is the mechanism that gates the kill switch and
the recoverable degradations.
```

### 2.6 Decision artifact — `decision.md`

```markdown
# MPC-only vs residual-only vs hybrid — when does each win?

## Context
- Robot: Unitree Go1 (inspection quadruped), on-board Jetson
  Orin NX.
- Deployment: indoor warehouse, mixed flooring, occasional
  7 cm stairs, no intentional disturbances.
- Compliance posture: internal safety review requires a
  model-based fallback for shipped controllers.
- Team: 2 ML engineers + 1 controls engineer.

## Three options

### Option A — MPC-only
Pros: Fully model-based; the safety review is familiar
territory. No ML artifact to version.
Cons: Lower tracking accuracy under unmodeled contact; manual
re-tuning when hardware changes.

### Option B — Residual-only (pure RL)
Pros: Best single-policy tracking.
Cons: No model-based safety floor; a policy regression
(bad training run, bad data) is immediately a physical
safety incident. Harder to audit.

### Option C — MPC + residual (hybrid, this exercise)
Pros: MPC safety floor; residual absorbs unmodeled dynamics;
NaN-safe fallback. Compliance-friendly: the safety review can
point at the MPC analysis as the primary stability argument.
Cons: Two artifacts to maintain and version; the interface
between them is a new failure surface.

## Recommendation
Ship **Option C (hybrid)**. The ≥ 2× tracking improvement over
MPC-only plus the model-based safety floor is the right
trade-off for a warehouse robot where a bad step is a
compliance incident.

Named risks:
- **NIST AI RMF Manage 4.1 — continuous mitigation.** The
  residual-saturation and timing-degraded signals are
  continuous-mitigation controls; they must reach the
  on-robot supervisor and the tele-op dashboard.
- **OWASP ML10 — artifact integrity.** Two artifacts (MPC
  code + MPC config, residual checkpoint + residual config).
  Both signed. Both version-pinned to each other — a mix of
  MPC v2 + residual v1 is an unverified combination.
- **OWASP ML09 — output integrity.** A hostile command
  (impossible velocity, wrong gait phase) can push the MPC
  into infeasibility and the residual into saturation. The
  command path is authentication-sensitive.
- **MITRE ATLAS — physical input manipulation.** Push
  disturbance inside the DR envelope → residual absorbs.
  Outside → degraded signals + stand fallback; demo must
  stay inside the envelope.

## Open questions
- Does the compliance review accept the practitioner Δq_max
  derivation, or do they require a formal region-of-attraction
  proof? (Discuss before milestone 1.)
- Do we want a second residual trained with SAC for sample-
  efficiency and bench against PPO? (Phase 2 experiment.)
```

## 3. Validation steps

1. **File inventory check.** Submission contains
   `architecture.md`, `cfg/go1_hybrid.yaml`, `bounds.md`,
   `evaluation.md`, `safety.md`, `decision.md`.
2. **MPC rate check.** `cfg/go1_hybrid.yaml` names an MPC rate
   ≥ policy rate (typically 50 Hz). If the MPC is called once
   per episode, fail.
3. **Residual-is-bounded check.** `residual.delta_q_max_rad`
   is set to a positive finite number. If unbounded (or
   `inf`), fail.
4. **Bound-is-justified check.** `bounds.md` shows the three
   constraints (σ-based lower bound, joint-range cap, torque
   cap) with numbers for at least three joints.
5. **MPC-tracking-weight-reduced check.** Compare rewards to
   the exercise-01 config: `tracking_lin_vel` and
   `tracking_ang_vel` scales are reduced here. If the tracking
   reward is the same as pure RL, the residual ends up fighting
   the MPC.
6. **Residual-magnitude penalty check.** The reward includes
   a non-zero `residual_magnitude` penalty (or equivalent name).
   Without it, the residual grows to saturation and the MPC
   becomes decorative.
7. **NaN-safe fallback check.** `runner.safe_fallback_on_nan`
   is set to `mpc_only` (or equivalent). If a NaN from the
   residual propagates to the motor command, fail.
8. **Comparative evaluation uses the same DR check.** The
   MPC-only and residual-only baselines in `evaluation.md`
   both use the DR envelope from the config. A different DR
   envelope invalidates the comparison.
9. **Safety readout covers six items check.** `safety.md`
   names all six: MPC failure, residual saturation, hand-off
   to stand, torque envelope, control-loop timing, kill
   switch. With numeric thresholds.
10. **Decision reconciles ML + controls check.** `decision.md`
    names at least one concern from each discipline
    (certification / compliance on controls; versioning /
    supply-chain on ML).

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All six artifacts present | ≤ 4 | 5 | All 6 |
| Architecture names MPC rate, residual rate, PD rate | 0 rates | 1–2 rates | All three (500 / 50 / 50 Hz) |
| Residual action is bounded with named units | Unbounded | Bound without units | Bound in rad (or N·m) per joint |
| Bound derivation references σ, joint range, and torque cap | Not derived | Partial | All three criteria with numbers |
| Reward reduces MPC-tracking weight | Same as pure-RL | Slightly reduced | ≥ 3× smaller than pure-RL exercise-01 recipe |
| Reward includes residual-magnitude penalty | None | Present but zero-weight | Non-zero penalty tuned so clamp-rate < 5 % |
| NaN-safe fallback and MPC-infeasible fallback named | Neither | One | Both, with named signals |
| Evaluation includes MPC-only and residual-only baselines | Hybrid only | One baseline | Both baselines with same DR / step budget |
| Safety readout covers six items | ≤ 3 | 4–5 | All 6 with numeric thresholds |
| Decision reconciles ML + controls perspectives | ML only or controls only | Mentions both | Discusses trade-offs from both sides, risks tied to OWASP / NIST |

**Pass threshold:** 14 / 20, with **no 0** on the
"residual action is bounded," "NaN-safe fallback," and
"evaluation includes MPC-only baseline" rows.

## 5. Common mistakes

- **MPC as a trajectory prior, not a controller.** Calling MPC
  once per rollout and letting the residual do everything else
  is the pure-RL recipe with an extra observation feature. It
  is not a hybrid.
- **Residual action unbounded.** A policy that can arbitrarily
  override the MPC is indistinguishable from pure RL and
  inherits none of the MPC's safety guarantees.
- **Reward with the same tracking weight as the pure-RL
  recipe.** The residual spends gradient budget replicating
  the MPC's tracking instead of improving on it.
- **No residual-magnitude penalty.** The residual grows until
  it saturates its bound, and the clamp-rate goes to > 50 %.
  The MPC becomes vestigial.
- **No NaN-safe fallback.** The residual network can fail
  (crashed GPU, bad input, NaN gradient). Without a fallback,
  a software failure is immediately a hardware failure.
- **Same DR + different step budgets across baselines.** An
  MPC-only run doesn't have a training step budget, but the
  residual-only and hybrid runs must share it — otherwise the
  hybrid "wins" because it got more training.
- **Residual-only baseline that is actually a different
  recipe.** The residual-only baseline must have the same
  observation space as the hybrid, minus the MPC tail. Using
  the exercise-01 recipe as the baseline silently changes the
  observation dimension and makes the comparison unfair.
- **Hand-wave on the bound derivation.** "We picked 0.1 rad
  because it worked" fails the rubric. The σ / joint-range /
  torque-cap derivation is the point.
- **No supervisor state machine.** The MPC-failure, residual-
  saturation, and timing-degraded signals need to converge on
  a single `controller_mode` observed by one supervisor;
  three independent fallbacks are themselves a bug source.
- **Decision document from one discipline only.** The
  hybrid's whole value proposition is that it addresses both
  ML and controls concerns. A decision that only speaks the
  language of one side misses the point.

## 6. References

- Johannink, Bahl, Nair, Luo, Kumar, Loskyll, Ojea, Solowjow,
  Levine — Residual Reinforcement Learning for Robot Control
  (ICRA 2019). <https://arxiv.org/abs/1812.03201>
- Di Carlo, Wensing, Katz, Bledt, Kim — Dynamic Locomotion in
  the MIT Cheetah 3 Through Convex Model-Predictive Control
  (IROS 2018). <https://doi.org/10.1109/IROS.2018.8594448>
- Bledt, Powell, Katz, Di Carlo, Wensing, Kim — MIT Cheetah 3
  (IROS 2018). <https://doi.org/10.1109/IROS.2018.8593885>
- Jenelten, Grandia, Farshidian, Hutter — Perceptive Locomotion
  through Nonlinear MPC (CoRL 2024 / TRO).
  <https://arxiv.org/abs/2208.08009>
- Xie, Clary, Dao, Morais, Hurst, van de Panne — Learning
  Locomotion Skills for Cassie (CoRL 2019).
  <https://arxiv.org/abs/1903.09537>
- Schulman et al. — Proximal Policy Optimization Algorithms (2017).
  <https://arxiv.org/abs/1707.06347>
- Rudin et al. — Learning to Walk in Minutes (CoRL 2022).
  <https://arxiv.org/abs/2109.11978>
- ETH `ocs2` — switched systems optimal-control / MPC toolbox.
  <https://leggedrobotics.github.io/ocs2/>
- Pinocchio — rigid-body dynamics library.
  <https://github.com/stack-of-tasks/pinocchio>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
