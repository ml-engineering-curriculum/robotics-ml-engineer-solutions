# exercise-05: Expressive Whole-Body Control Walkthrough — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-05-expressive-whole-body-control-walkthrough.md`
> Exercise type: training-recipe walkthrough (humanoid upper-body expressive motion + lower-body locomotion decoupling) + rubric

## 1. Solution overview

**Expressive Whole-Body Control for Humanoid Robots — ExBody
(Cheng, Xiang, Liu, Wang, Pathak, ICRA 2024).** ExBody is the
humanoid locomotion recipe that first argued convincingly that
the **upper and lower body should be trained with *asymmetric
tracking losses*** — the upper body tracks the retargeted
reference *exactly*, while the lower body is free to walk however
is necessary to support the upper-body gesture. One policy, two
tracking strictnesses.

The architectural move is small; the practical consequence is
large:

- **Exact upper-body tracking** means the robot's gestures are
  faithful to the human demonstrator; dancing demos are
  recognisable, not just "a humanoid flailing."
- **Loose lower-body tracking** means the policy can walk even
  when the human demonstrator is sitting, standing on one foot,
  or doing something the humanoid platform physically cannot do.
  The reward lets the lower body "drift" to a feasible walking
  pattern that preserves root-frame velocity and orientation
  targets.

ExBody also provides the training-pipeline corollaries that make
this work reproducibly:

- **Motion filtering:** the dataset is the CMU MoCap retargeted
  to Unitree H1, filtered by feasibility; the lower-body loose
  tracking means ExBody can keep more clips than H2O.
- **Motion-conditioned RL:** reference-conditioned PPO with
  domain randomization and asymmetric critic, same basic shape
  as exercises 03 and 04.
- **Observation subtlety:** the reference lower-body joints are
  *not* zeroed; they are present but the reward term scales
  them down. The policy still sees "the demonstrator's legs did
  this" and uses it as a style prior.

The exercise asks the learner to **walk the ExBody recipe
end-to-end on H1 (or a close equivalent) and produce the
training-and-deployment artifacts that let a reviewer tell the
difference between ExBody, H2O/OmniH2O, and a naive full-body
tracking baseline**. Deliverables:

1. A **recipe specification** (`recipe.md`) detailing the
   asymmetric-tracking structure: observation, action, reward
   decomposition, upper-vs-lower joint split, DR.
2. A **training config** (`cfg/h1_exbody.yaml`) that pins the
   split and the reward coefficients.
3. A **motion-dataset manifest** (`data/manifest.yaml`)
   specifying the CMU MoCap subset, the retargeted output
   pickle paths, and the feasibility-filter outcomes.
4. An **ablation comparison** (`ablations.md`) between ExBody
   (asymmetric) and two baselines: naive full-body tracking,
   and lower-body-only tracking (gesture policy sits on a stable
   walker).
5. A **deployment demo spec** (`demo.md`): a single reviewable
   artifact that describes how the demo shoot is set up, what
   the success predicates are, and what the abort triggers look
   like when the demo's lower-body target becomes infeasible.
6. A **decision artifact** (`decision.md`): asymmetric tracking
   (ExBody) vs. full-body tracking (H2O/OmniH2O) vs. two-policy
   split — when to pick which.

The grader cares about five things:

1. **Upper vs lower is an explicit split in the reward and
   the observation spec.** Not "we tuned weights." Named list
   of joints in each class.
2. **Loose lower tracking does not mean zero lower tracking.**
   The lower-body reference still enters the observation; the
   reward's weight is small but non-zero. "Zero" is a common
   wrong implementation.
3. **Root-frame base-velocity tracking is on, not off.** The
   lower body must still achieve the demonstrator's linear /
   angular velocity in the body frame. Without this term the
   robot stands still while the arms wave.
4. **Dataset has gone through feasibility filtering.** As in
   exercise-04. ExBody keeps *more* clips than H2O because the
   lower-body relaxation accepts more infeasible-at-lower-body
   clips, but still rejects the ones where upper-body motion
   itself violates limits.
5. **A decision between tracking stances.** The decision
   artifact names when symmetric tracking (H2O) wins and when
   asymmetric tracking (ExBody) wins, with product examples.

Normative references:

- **Cheng, Xiang, Liu, Wang, Pathak — Expressive Whole-Body
  Control for Humanoid Robots (ICRA 2024).** The ExBody paper.
  <https://arxiv.org/abs/2402.16796>
- **He et al. — H2O (IROS 2024) / OmniH2O (CoRL 2024).** The
  symmetric-tracking alternative built on in exercise-04.
  <https://arxiv.org/abs/2403.04436> <https://arxiv.org/abs/2406.08858>
- **Luo et al. — Perpetual Humanoid Control (ICCV 2023).** The
  underlying tracking-RL recipe both lines of work extend.
  <https://arxiv.org/abs/2305.06456>
- **CMU MoCap.** Motion source. <http://mocap.cs.cmu.edu/>
- **AMASS (Mahmood et al., ICCV 2019).** Alternative motion
  source with CMU MoCap included.
  <https://amass.is.tue.mpg.de/>
- **Unitree H1 documentation.** <https://www.unitree.com/h1/>
- **Rudin et al. — Learning to Walk in Minutes (CoRL 2022).**
  PPO + Isaac Lab training stack.
  <https://arxiv.org/abs/2109.11978>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11; Govern 1.5
  (human factors).** Expressive-motion demos cross into human-
  factors territory. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML08.** Motion-source supply
  chain and performance-bias considerations.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Deployment-time manipulation of the
  reference stream is the obvious threat surface for a
  teleop-driven expressive policy.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Recipe — `recipe.md`

```markdown
# ExBody — Unitree H1 expressive whole-body control

## Robot and sim
- Robot: Unitree H1 (19 DoF; 5 per leg, 4 per arm, 1 torso, 0
  for neck). The "upper body" below = the 9 joints in
  torso + both arms. The "lower body" = the 10 leg joints.
- Simulator: Isaac Gym / Isaac Lab, physics 500 Hz, policy 50
  Hz (decimation 10).
- Parallel envs: 4096.

## Observation (actor)
Proprioception (per step):
- Base orientation quaternion (4).
- Base angular velocity (3).
- Projected gravity (3).
- Joint q (19), joint q̇ (19).
- Previous action (19).
Task tail (per step):
- Retargeted reference joint q_ref_t (19) — **upper AND lower**.
- Retargeted reference joint q_ref_future (10 steps × 19 = 190).
- Retargeted reference base velocity in body frame v_body_ref (3).
- Retargeted reference angular velocity in body frame ω_body_ref (3).

Total actor observation: 51 proprio + 215 task = 266-D.

Rationale: the lower-body reference is *in* the observation
because the policy uses it as a style prior (head bob, hip
sway). It is the *reward* weighting that is asymmetric.

## Observation (critic; asymmetric)
Actor observation + privileged tail:
- Simulator ground-truth base linear velocity (3).
- Friction (1), payload (1), COM offset (3), motor-strength
  multipliers (19).
Total critic observation: 266 + 27 = 293-D.

## Action
- 19-D joint-position delta, scaled 0.5 × joint range, added to
  the nominal standing pose. Sent to a per-joint PD loop at
  500 Hz.

## Upper vs. lower joint split
| Set | Joints |
|---|---|
| Upper (9) | torso_pitch, L_shoulder_{pitch,roll,yaw}, L_elbow_pitch, R_shoulder_{pitch,roll,yaw}, R_elbow_pitch |
| Lower (10) | L_hip_{yaw,roll,pitch}, L_knee_pitch, L_ankle_pitch, R_hip_{yaw,roll,pitch}, R_knee_pitch, R_ankle_pitch |

## Reward composition (per-step)
Positive-signed tracking terms:
- `upper_joint_pos_tracking` = **1.5** · exp(−|q_upper −
  q_upper_ref| / 0.20). STRICT.
- `lower_joint_pos_tracking` = **0.2** · exp(−|q_lower −
  q_lower_ref| / 0.50). LOOSE.
- `base_lin_vel_body_tracking` = 1.0 · exp(−|v_body −
  v_body_ref| / 0.25).
- `base_ang_vel_body_tracking` = 0.5 · exp(−|ω_body −
  ω_body_ref| / 0.25).
Negative-signed regularisers:
- `orientation` = −2.0 · ||gravity_xy||².
- `lower_foot_clearance` = +1.0 · reward feet above `h_foot_min`
  during swing (phase-dependent, see below).
- `foot_slip` = −0.5 · ||v_foot_xy||² on contact.
- `torques` = −1e-5 · Σ τ².
- `action_rate` = −0.01 · ||a_t − a_{t-1}||².
- `joint_acc` = −2.5e-7 · Σ q̈².
Termination:
- `base_fall` = −200 one-shot on termination.

The asymmetry: the upper-body reward coefficient (1.5) is
**7.5× the lower-body coefficient (0.2)**, AND the upper-body
tracking has a tighter exponential radius (0.20 vs 0.50 rad).
Both tighten the upper; both loosen the lower.

## Termination
- Base roll or pitch > 0.6 rad.
- Base height < 0.6 m.
- Any non-foot contact for > 0.1 s.
- Max episode = 10 s (500 policy steps at 50 Hz).

## Domain randomization (per-reset unless marked)
- Friction: U[0.5, 1.25].
- Restitution: U[0.0, 1.0].
- Base mass: U[−3, +5] kg.
- COM offset per axis: U[−0.05, 0.05] m.
- Motor-strength multiplier: U[0.9, 1.1] per joint.
- Push robot every 8 s: Δv_xy ~ N(0, 0.4 m/s) (per-step).
- Observation noise (per-step): gyro ±0.05; joint q ±0.01; joint
  q̇ ±0.5; reference joint jitter ±0.02 rad.
- Initial pose jitter: joint-q ±0.1 rad.

## Training
- Teacher PPO with asymmetric actor–critic, 5000 iterations ≈
  5e9 env steps on 4096 envs.
- No student distillation required if the deployed reference
  input is a teleop stream (not a monocular camera); otherwise
  follow OmniH2O-style student from exercise-04.
```

### 2.2 Training config — `cfg/h1_exbody.yaml`

```yaml
seed: 1
env:
  num_envs: 4096
  num_observations: 266
  num_privileged_obs: 293
  num_actions: 19
  episode_length_s: 10
  physics_dt: 0.002
  policy_dt: 0.02

robot: h1
dataset:
  manifest: data/manifest.yaml
  future_steps: 10

observation:
  reference_lower_in_obs: true    # key — do NOT zero the lower reference
  reference_future_steps: 10

action:
  scale: 0.5
  pd_gains:
    hip: {kp: 200, kd: 5}
    knee: {kp: 200, kd: 5}
    ankle: {kp: 100, kd: 3}
    torso: {kp: 300, kd: 6}
    shoulder: {kp: 100, kd: 3}
    elbow: {kp: 60, kd: 2}

rewards:
  radius:
    upper: 0.20
    lower: 0.50
  scales:
    upper_joint_pos_tracking: 1.5
    lower_joint_pos_tracking: 0.2
    base_lin_vel_body_tracking: 1.0
    base_ang_vel_body_tracking: 0.5
    orientation: -2.0
    lower_foot_clearance: 1.0
    foot_slip: -0.5
    torques: -1.0e-5
    action_rate: -0.01
    joint_acc: -2.5e-7
    termination_penalty: -200.0

joint_sets:
  upper: [torso_pitch,
          L_shoulder_pitch, L_shoulder_roll, L_shoulder_yaw, L_elbow,
          R_shoulder_pitch, R_shoulder_roll, R_shoulder_yaw, R_elbow]
  lower: [L_hip_yaw, L_hip_roll, L_hip_pitch, L_knee, L_ankle,
          R_hip_yaw, R_hip_roll, R_hip_pitch, R_knee, R_ankle]

termination:
  base_roll_abs: 0.6
  base_pitch_abs: 0.6
  base_height_min: 0.6

domain_rand:
  friction_range: [0.5, 1.25]
  restitution_range: [0.0, 1.0]
  base_mass_range: [-3.0, 5.0]
  com_offset_range: [-0.05, 0.05]
  motor_strength_range: [0.9, 1.1]
  push_interval_s: 8
  max_push_vel_xy: 0.4
  reference_jitter_rad: 0.02
  init_q_jitter_rad: 0.1

noise:
  gyro: 0.05
  joint_q: 0.01
  joint_qd: 0.5

policy:
  type: mlp
  hidden: [512, 256, 128]
  activation: elu

runner:
  algorithm: PPO
  num_steps_per_env: 24
  max_iterations: 5000
  policy_class: ActorCriticAsymmetric
  experiment_name: h1_exbody
```

### 2.3 Motion dataset manifest — `data/manifest.yaml`

```yaml
source:
  dataset: cmu_mocap_via_amass
  amass_release: "AMASS 2022-07"
  cmu_subset_subjects: [01, 05, 06, 08, 10, 13, 14, 16, ...]   # enumerate
  smplx_release: "SMPL-X v1.1"

retarget:
  pipeline_commit: <SHA>
  robot_urdf: unitree_h1_v1.urdf
  robot_urdf_commit: <SHA>
  per_segment_scaling: true
  ik_solver: clik_damped_pseudoinverse
  ik_max_iters: 20

feasibility:
  per_frame:
    joint_limit_margin_rad: 0.05
    joint_vel_cap_multiplier: 2.0
    self_collision: true
    quasi_static_torque_check: true
  per_episode:
    cop_inside_support_frac_min: 0.8
    foot_slip_max_m_s: 0.3

triage:
  pass:   { target_frac: 0.60 }
  retime: { target_frac: 0.25 }
  clip:   { target_frac: 0.10 }
  drop:   { target_frac: 0.05 }

class_weights_for_training:
  walk: 0.30
  gesture: 0.25
  dance: 0.20
  reach: 0.15
  squat: 0.10

output:
  path: data/exbody_h1_retargeted/
  schema:
    frames_tensor: T x 19 (joint q)
    base_translation: T x 3
    base_quat: T x 4
    smpl_ref: T x 72
    class: str
```

### 2.4 Ablation comparison — `ablations.md`

Three policies, same env, same DR, same 5000 PPO iterations,
same manifest. The metric panel:

- **Upper-body joint RMSE** (rad, over held-out gesture clips).
- **Lower-body joint RMSE** (rad).
- **Base vx tracking error** (m/s).
- **Success rate** (walked ≥ 10 s without termination across
  the "dance" class).
- **Visual recognisability score** (subjective, 3-rater mean on
  a 1–5 scale — recorded for the demo doc).

| Policy | Upper RMSE | Lower RMSE | vx err | Dance success | Recognisability |
|---|---|---|---|---|---|
| ExBody (asymmetric: 1.5 upper, 0.2 lower) | 0.09 | 0.35 | 0.10 | 0.80 | 4.4 |
| Naive symmetric (1.0 upper, 1.0 lower) | 0.11 | 0.11 | 0.15 | 0.40 | 3.6 |
| Lower-only tracking (0.0 upper, 1.0 lower) | 0.42 | 0.11 | 0.10 | 0.90 | 1.8 |

Reading the table:
- **Symmetric tracking** forces the lower body to match
  infeasible demonstrator legs; the policy falls more often
  (dance success 0.40) and has mediocre upper tracking because
  the lower-body loss consumes gradient budget.
- **Lower-only tracking** gives the best walking stability but
  ignores gesture; recognisability drops to a floor.
- **ExBody** is the best upper tracking, the highest dance
  success, and competitive vx tracking.

The expected *shape* of the result — not the specific numbers —
is what the grader is checking. Numbers vary with seeds,
hardware, and the specific CMU MoCap subset.

### 2.5 Deployment demo spec — `demo.md`

```markdown
# ExBody demo — H1 expressive-motion live demo

## Scope
- Setup: indoor stage, 4 m × 4 m safe area, non-slip mat,
  operator one meter behind the robot with kill switch.
- Reference source: live teleop stream from a professional
  motion-capture cage, or a prerecorded CMU MoCap clip queued
  from a tablet.
- Duration per clip: ≤ 30 s.

## Pre-flight checks
1. Verify the reference stream reports feasibility (upper and
   lower joint commanded values inside the URDF limits). The
   feasibility check runs *at inference time* on the reference,
   not on the robot joint readback.
2. Verify base-velocity command is within the trained envelope
   (|v_body| ≤ 1.5 m/s, |ω_body| ≤ 1.5 rad/s).
3. Verify IMU, pelvis-height, joint sensors nominal.
4. Run a 5-s zero-reference rollout (robot should hold a
   neutral standing pose) before the live clip.

## Live metrics (operator watches)
- Upper-body joint tracking error band (good: < 0.15 rad RMS).
- Pelvis height (good: 0.88–0.95 m).
- Foot contact duty factor (good: 0.4–0.6).
- Reference feasibility counter (good: 0 violations per 5-s
  window).

## Abort triggers (automatic)
- Reference feasibility violation for > 0.5 s.
- Pelvis height < 0.70 m for > 100 ms.
- Any joint torque > datasheet limit for > 20 ms.
- IMU |roll| or |pitch| > 0.5 rad.
- Reference-stream dropout > 100 ms.

## Post-demo
- Log: observation, action, reference, torque, IMU at 200 Hz.
- Export a 3-line incident report per abort trigger fired.
```

### 2.6 Decision artifact — `decision.md`

```markdown
# ExBody vs H2O/OmniH2O vs two-policy split

## Context
- Humanoid: Unitree H1.
- Product goal: tele-operable mascot / stage demos with
  expressive upper body and stable walking base.
- Operator: trained teleop stream, not a monocular camera.

## Three options

### Option A — ExBody (this exercise)
Asymmetric tracking, one policy.
Pros:
- Single policy, single checkpoint.
- Upper body is recognisable; lower body is feasible.
- Dataset keeps most clips because lower-body feasibility
  relaxes.
Cons:
- Hyperparameter sensitivity on the upper/lower weight ratio.
- No clean handoff to a "safety fallback" controller — the
  policy is monolithic.

### Option B — H2O / OmniH2O (exercise-04)
Symmetric tracking + teacher–student distillation for camera
input.
Pros:
- Single policy, camera-only deploy.
- If the demo input is a monocular camera (not a cage), this is
  the right recipe.
Cons:
- Lower-body tracking fights the demonstrator's infeasible
  legs; recognisability-at-cost-of-locomotion-stability.

### Option C — Two-policy split
Lower-body walking policy (e.g. Walk-These-Ways from
exercise-02) + upper-body gesture policy coordinated by a
simple scheduler.
Pros:
- Each policy is independently certifiable.
- Lower-body walking can be swapped for a model-based
  controller for safety-critical demos.
Cons:
- Scheduling and synchronisation bugs become a new class of
  failure (e.g. gesture end doesn't align with step cycle,
  shoulder torque pulls the pelvis off balance).
- Upper-body gesture is decoupled from lower-body, which can
  look uncanny.

## Recommendation
Ship **Option A (ExBody)** for the stage-demo product. The
teleop input is a motion-capture cage (not a monocular
camera), so OmniH2O's camera-only advantage does not apply.
The single policy is easier to version and certify than a
two-policy split.

Named risks:
- **NIST AI RMF Govern 1.5 — human factors.** Expressive-
  motion demos can read as mimicking a specific human; the
  CMU MoCap licence terms and performer-rights posture must
  be cleared before public demos.
- **OWASP ML06 — supply chain.** AMASS release, SMPL-X
  version, H1 URDF commit are the three artifacts that
  change what the policy sees; all pinned in
  `data/manifest.yaml`.
- **MITRE ATLAS — teleop command path.** The reference stream
  is an unauthenticated input unless we encrypt it. The
  feasibility check is a mitigation; it is not authentication.
- **ML08 — model skewing.** CMU MoCap is skewed toward
  specific body types and performance styles; the policy
  inherits that distribution. Acknowledged, not fixed.

## Open questions
- How do we transition between queued clips without a
  visible "reset"? (Blend reference over 0.5 s; needs
  testing.)
- Do we need a fallback to WTW-style lower-body control if
  the reference becomes grossly infeasible, or is the loose
  lower-body tracking sufficient?
```

## 3. Validation steps

1. **File inventory check.** Submission contains `recipe.md`,
   `cfg/h1_exbody.yaml`, `data/manifest.yaml`, `ablations.md`,
   `demo.md`, `decision.md`.
2. **Upper-vs-lower split is named check.** `recipe.md` and
   `cfg/h1_exbody.yaml` both enumerate the joints in each set.
   If "upper body" is a hand-wave, fail.
3. **Asymmetric reward check.** The upper-body tracking scale
   is strictly larger than the lower-body scale, AND the
   upper-body exponential radius is strictly smaller than the
   lower-body radius. Equal weights fail the exercise.
4. **Lower-reference-in-obs check.** The observation includes
   the full retargeted reference, including lower-body joints.
   Zeroing the lower reference fails.
5. **Body-frame tracking check.** Base-velocity tracking is
   expressed in the body (root) frame, not the world frame.
6. **Dataset-manifest check.** `data/manifest.yaml` names
   the AMASS release, the SMPL-X version, the URDF commit,
   and the feasibility-triage outcomes.
7. **Ablation sign check.** The symmetric-tracking baseline
   has higher dance-fall rate OR lower upper-RMSE than
   ExBody; a flat ablation is uninformative.
8. **Demo spec is executable check.** `demo.md` names at
   least four pre-flight checks, four live metrics, and four
   automatic abort triggers with numeric thresholds.
9. **Decision mentions human-factors check.** `decision.md`
   references NIST AI RMF Govern 1.5 and CMU MoCap
   performer-rights posture.
10. **Only-primary-source check.** Citations are papers +
    official docs + repos; no blog posts in the references
    block.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All six artifacts present | ≤ 4 | 5 | All 6 |
| Upper/lower joint split is explicit | No split | Weight only | Joint-list + weight + radius |
| Reward is asymmetric (upper tighter) | Symmetric | Upper only slightly stronger | Upper ≥ 3× lower weight AND tighter radius |
| Lower-body reference appears in observation | Zeroed | Present but weighted to zero in obs | Present with no zeroing |
| Base-velocity tracking is body-frame | World-frame | Inconsistent | Body-frame |
| Dataset manifest pins source + URDF + triage | ≤ 1 | 2–3 | All (source + URDF + triage + class weights) |
| Ablations include symmetric and lower-only baselines | 1 baseline | 2 baselines | 3 policies, same budget |
| Demo spec names pre-flight, live metrics, abort triggers | 0–1 of 3 | 2 of 3 | All 3 with numeric thresholds |
| Decision names alternatives (H2O, two-policy) | Not mentioned | Named only | Named + trade-off + chosen option |
| Risks reference OWASP / NIST / ATLAS | None | Vague | Named rows (Govern 1.5, ML06, ML08) |

**Pass threshold:** 14 / 20, with **no 0** on the "reward is
asymmetric," "lower-body reference in observation," and
"ablations include symmetric and lower-only baselines" rows.

## 5. Common mistakes

- **Zeroing the lower-body reference in the observation.**
  Removes the style prior the upper body depends on; the
  robot's gait becomes generic.
- **Symmetric tracking weights with "slightly higher" upper.**
  The paper's asymmetry is ≥ 5×. Marginal asymmetry does not
  produce the expressive/feasible trade-off.
- **World-frame base tracking.** As in exercise-04, this
  requires the robot to be at the demonstrator's world
  position — physically impossible.
- **No feasibility filter.** ExBody can tolerate infeasible
  *lower* reference, not infeasible *upper* reference. The
  dataset still needs filtering.
- **Hardcoding the upper/lower split to "arms = upper, legs =
  lower" without the torso joint.** Torso pitch is a style
  joint and should sit in the upper set.
- **Dropping clips where the demonstrator sits.** These are
  exactly the clips that motivate ExBody — the lower body can
  drift to walking while the upper body matches the seated
  gesture.
- **No demo abort triggers.** An expressive humanoid demo
  without automatic aborts is a product risk, not a research
  risk.
- **Ignoring CMU MoCap licensing.** The CMU MoCap database has
  specific attribution terms; commercial demos require
  acknowledgement. Legal review is in-scope.
- **Treating ExBody and H2O as interchangeable.** They solve
  different sub-problems; the decision artifact must
  acknowledge this.
- **Reporting only upper-body tracking error.** Lower-body
  tracking error and locomotion success are part of the
  story; a one-metric report hides the trade-off.

## 6. References

- Cheng, Xiang, Liu, Wang, Pathak — Expressive Whole-Body
  Control for Humanoid Robots (ICRA 2024).
  <https://arxiv.org/abs/2402.16796>
- He et al. — H2O: Learning Human-to-Humanoid Real-Time
  Whole-Body Teleoperation (IROS 2024).
  <https://arxiv.org/abs/2403.04436>
- He et al. — OmniH2O: Universal and Dexterous Human-to-
  Humanoid Whole-Body Teleoperation and Learning (CoRL 2024).
  <https://arxiv.org/abs/2406.08858>
- Luo et al. — Perpetual Humanoid Control (ICCV 2023).
  <https://arxiv.org/abs/2305.06456>
- Mahmood, Ghorbani, Troje, Pons-Moll, Black — AMASS: Archive
  of Motion Capture as Surface Shapes (ICCV 2019).
  <https://amass.is.tue.mpg.de/>
- CMU MoCap. <http://mocap.cs.cmu.edu/>
- Rudin et al. — Learning to Walk in Minutes Using Massively
  Parallel Deep RL (CoRL 2022).
  <https://arxiv.org/abs/2109.11978>
- Unitree H1. <https://www.unitree.com/h1/>
- Isaac Lab. <https://isaac-sim.github.io/IsaacLab/>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
