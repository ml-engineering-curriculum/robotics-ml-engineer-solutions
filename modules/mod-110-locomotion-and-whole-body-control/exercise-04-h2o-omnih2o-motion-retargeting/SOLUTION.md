# exercise-04: H2O / OmniH2O Motion Retargeting — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-04-h2o-omnih2o-motion-retargeting.md`
> Exercise type: pipeline walkthrough (human-motion retargeting + RL tracking) + decision artifact + rubric

## 1. Solution overview

**H2O: Learning Human-to-Humanoid Real-Time Whole-Body
Teleoperation (He et al., IROS 2024)** and **OmniH2O: Universal
and Dexterous Human-to-Humanoid Whole-Body Teleoperation and
Learning (He et al., CoRL 2024)** define the "retarget-then-RL"
pipeline that modern humanoid policies use to turn human motion
capture into feasible on-robot motions. The recipe has three
stages:

1. **Retargeting.** Map a human SMPL / SMPL-X skeleton frame
   (AMASS pose) onto the humanoid URDF (Unitree H1 in the H2O
   paper) by scaling bone segments, aligning joint axes, and
   solving IK on a shape-regressed version of the robot.
2. **Feasibility filtering.** Reject or clip frames that
   violate joint limits, exceed torque envelopes, or produce
   infeasible contact patterns.
3. **RL tracking.** Train a goal-conditioned RL policy that
   takes the retargeted reference pose as observation and
   outputs joint-position commands; reward = tracking of the
   reference trajectory + the standard regularizers.

H2O ships a privileged teacher; OmniH2O adds the student
distillation that lets the deployed policy run off
*monocular-camera-plus-IMU* teleop inputs, and expands the motion
dataset substantially.

The exercise asks the learner to **walk the full pipeline from
AMASS mocap to a trained tracking policy on Unitree H1**, produce
a retargeting-pipeline spec a reviewer can re-run, and produce the
feasibility-filter and failure-analysis artifacts that turn a
"look, it moves" demo into a reviewable deployment. Deliverables:

1. A **retargeting spec** (`retarget.md`) that pins the human
   skeleton source, the joint mapping, the bone-length scaling,
   the IK solver, and the handedness/axis conventions.
2. A **feasibility filter spec** (`feasibility.md`) that lists
   the per-frame checks (joint limits, joint velocity, approx.
   centre-of-mass support, self-collision) and the per-episode
   checks (foot slip, aerial-time cap, toppling COP).
3. A **training config** (`cfg/h1_h2o.yaml`) that extends the
   `legged_gym` / Isaac Lab schema with the reference-tracking
   observation and reward terms.
4. A **replay + tracking-error report**
   (`tracking_report.md`) that covers four clip classes: walking,
   waving, squatting, dancing. Each class reports joint-angle
   tracking error, base-translation error, and success rate.
5. A **teacher-student distillation note**
   (`distillation.md`) that follows OmniH2O: the teacher sees
   full SMPL-X pose + privileged sim state; the student sees
   only the 3 camera-estimated keypoints (head, two hands) + IMU.
6. A **decision artifact** (`decision.md`): when is retarget-
   then-RL the right tool, and when does the team reach for
   motion primitives or direct imitation of robot teleop demos
   instead?

The grader cares about five things:

1. **Retargeting is a pipeline, not a ratio.** "Scale by 0.8"
   is not a recipe. The retargeter names joint mapping, axis
   conventions, root-frame alignment, and IK solver.
2. **Feasibility filter runs *before* the policy.** The policy
   should not have to clean up infeasible references at
   training time — those reference frames should be removed,
   re-timed, or clipped in the dataset stage.
3. **Tracking reward is on the right reference.** The reward
   tracks joint positions and *root-frame-relative* body
   velocity, not world-frame velocity (which would require the
   robot to be at the same world position as the demonstrator).
4. **The student sees only what is deployable.** OmniH2O's
   point is that the deployed policy consumes three keypoints,
   not full SMPL-X. A student that trains on full pose is an
   OmniH2O-in-name-only.
5. **A decision between approaches.** The alternative is
   motion-primitive / BC on robot demos; the decision artifact
   names both and picks one.

Normative references:

- **He, Luo, Xiao, Zhao, Yao, Kitani, Hao, Yang, Liu — H2O:
  Learning Human-to-Humanoid Real-Time Whole-Body Teleoperation
  (IROS 2024).** The base retarget-then-RL recipe.
  <https://arxiv.org/abs/2403.04436>
- **He, Luo, Zhao, Fan, Yao, Xiao, Hao, Yang, Liu — OmniH2O:
  Universal and Dexterous Human-to-Humanoid Whole-Body
  Teleoperation and Learning (CoRL 2024).** The
  teacher–student + dexterous extension.
  <https://arxiv.org/abs/2406.08858>
- **AMASS dataset (Mahmood et al., ICCV 2019).** Human-motion
  source. <https://amass.is.tue.mpg.de/>
- **SMPL / SMPL-X (Pavlakos et al., CVPR 2019).** Parametric
  human-body model. <https://smpl-x.is.tue.mpg.de/>
- **CMU MoCap.** The other common mocap source (retargeted via
  AMASS). <http://mocap.cs.cmu.edu/>
- **PHC — Perpetual Humanoid Control (Luo et al., ICCV 2023).**
  The underlying tracking-RL recipe both H2O and OmniH2O build
  on. <https://arxiv.org/abs/2305.06456>
- **Unitree H1 product documentation.**
  <https://www.unitree.com/h1/>
- **NIST AI RMF 1.0 — Measure 2.7, 2.11, Govern 1.5 (impact on
  human factors).** Human-motion sources carry performer-rights
  considerations. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 (data poisoning), ML06 (supply
  chain), ML08 (model skewing).** Mocap datasets are
  cross-institution; license / provenance review is required.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Teleop command path is an attack surface;
  the student policy's camera input is a sensor-side surface.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Retargeting spec — `retarget.md`

```markdown
# Human-to-H1 retargeting pipeline

## Source and target
- Source: SMPL-X body model (24 body joints, 10 shape
  coefficients; AMASS frame rate 60 Hz, some 120 Hz).
- Target: Unitree H1 URDF (19 DoF — 5 per leg, 4 per arm, 1
  torso, 0 for neck in the stock H1; add 2 for neck if H1-with-
  head variant).

## Shape and bone-length scaling
1. Compute H1 segment lengths from the URDF (`l_robot`).
2. For each AMASS frame's SMPL-X pose, regress segment lengths
   `l_human` from the subject's shape parameters.
3. Per-segment rescale `l_human → l_robot` by adjusting SMPL-X
   bone lengths so human and robot kinematic chains have the
   same proportions; keep joint angles intact.

This step is the *shape regression* OmniH2O §III.B describes.
A single "scale by 0.9" is not sufficient: H1's arm-to-torso
ratio differs materially from the median human, and the
distribution's tail (basketball players, children) produces
infeasible frames without per-segment scaling.

## Joint mapping
| SMPL-X joint | H1 joint | Axis alignment notes |
|---|---|---|
| L_hip | left_hip_yaw + pitch + roll | SMPL uses roll-pitch-yaw; H1 uses yaw-roll-pitch — compose rotations before splitting |
| L_knee | left_knee_pitch | Single DoF; discard the small off-axis rotation |
| L_ankle | left_ankle_pitch + roll | Discard yaw |
| R_hip, R_knee, R_ankle | mirrored | |
| Spine1, Spine2, Spine3 | torso_pitch (+ roll if available) | Collapse three SMPL spine joints into one H1 torso joint; store residual as "residual_spine" for the feasibility filter to see |
| Neck | fixed | H1 has no neck; drop |
| Head | fixed | |
| L_shoulder | left_shoulder_pitch + roll + yaw | Full 3-DoF mapping |
| L_elbow | left_elbow_pitch | |
| L_wrist | not controlled (H1 base; use L21 if H1-with-hands) | |
| R_shoulder, R_elbow, R_wrist | mirrored | |

## Root-frame alignment
- SMPL-X root is at the pelvis; H1 root is at the base link.
- Align root translation: subtract the human pelvis world
  position so the retargeted trajectory starts at origin.
- Align root rotation: human x-axis forward, H1 x-axis forward.
  If mocap conventions differ (many AMASS subsets use z-up),
  apply the fixed rotation at ingestion.

## IK solver
- Per-frame **CLIK** (closed-loop inverse kinematics) with
  damped-least-squares pseudoinverse; 20 iterations max.
- Objective: track per-joint SMPL-X angles with weights (1.0
  for leg joints, 0.5 for arms, 0.2 for residual spine); regularize
  distance to the prior H1 frame.
- Regularization keeps the IK solution smooth under noisy mocap.

## Output format
- Per-clip pickle `{frames, dt, joint_positions (T × 19),
  base_translation (T × 3), base_quat (T × 4), smpl_pose_ref (T × 72)}`.
- `joint_positions` is what the policy tracks.
- `base_translation` is retained for base-velocity tracking
  (differentiated, then transformed into the retargeted root
  frame).
- Original SMPL pose is retained for the teacher's privileged
  observation and for debugging.

## Dataset version pin
- AMASS release version, SMPL-X version, H1 URDF commit are
  pinned in a `data/manifest.yaml` that the retargeter reads.
  Any of the three changing is a dataset revision.
```

### 2.2 Feasibility filter spec — `feasibility.md`

```markdown
# Feasibility filter

Each retargeted clip passes four per-frame checks and three
per-episode checks before entering the training set.

## Per-frame
1. **Joint-angle limits.** For each H1 joint, |q| ≤ URDF limit
   minus 5 % margin. Violation → clip the angle; log fraction
   clipped. Clips with > 5 % frames clipped are dropped.
2. **Joint velocity.** |q̇| ≤ 2× the URDF `max_vel`. Violation
   → clip and log; > 2 % violation → drop clip.
3. **Self-collision.** URDF-side collision mesh evaluation
   (via `pinocchio` or MuJoCo's built-in contact check);
   self-contacting frames are dropped, not clipped.
4. **Torque envelope (approximate).** For a quasi-static
   estimate τ ≈ M(q)q̈ + C(q,q̇) − g, require |τ| ≤ URDF torque
   limit. This is approximate — the full forward-dynamics
   check is unnecessary at retarget time — but catches the
   pathological frames (e.g. jump-split).

## Per-episode
5. **Foot support.** At least one foot's COP projects inside
   its support polygon for ≥ 80 % of frames, OR the clip is
   explicitly a jump (> 0.1 s both feet off ground).
6. **Toppling COM.** Projected COM distance from the support
   polygon ≤ 0.15 m for ≥ 95 % of frames. Toppling clips are
   either dropped or re-timed (slow by 1.5× and re-check).
7. **Foot slip.** Expected foot world-velocity at contact
   (from differentiated retarget) ≤ 0.3 m/s. Violation → clip
   velocity; log fraction.

## Clip triage outcomes
- `pass`: added to training manifest at original timestep.
- `retime`: added with dt → 1.5·dt (slowed).
- `clip`: added with per-frame angle clip.
- `drop`: excluded.

Feasibility pass fraction per class (expected on AMASS +
CMU MoCap retargeted to H1):
- Walking: ≈ 70 % pass, ≈ 20 % retime, ≈ 10 % drop.
- Waving / gestures: ≈ 90 % pass.
- Squatting / reaching floor: ≈ 50 % pass, ≈ 40 % retime
  (knee velocity limit).
- Dancing (cartwheels, jumps): ≈ 20 % pass, 80 % drop.
```

### 2.3 Training config — `cfg/h1_h2o.yaml`

```yaml
seed: 1
env:
  num_envs: 4096
  num_observations: 108       # 56 proprio (approx) + 52 ref tail
  num_privileged_obs: 180     # + 72 SMPL ref + extras
  num_actions: 19
  episode_length_s: 10

robot: h1
sim:
  physics_dt: 0.005
  policy_dt: 0.02

reference:
  dataset: amass_cmu_retargeted_h1
  clip_sampling: weighted           # by class
  class_weights:
    walk: 0.4
    gesture: 0.2
    squat: 0.2
    dance: 0.2
  future_window_s: 1.0              # reference lookahead
  future_steps: 10                  # at 0.02 s

observation:
  proprio:
    base_quat: true
    base_ang_vel: true
    projected_gravity: true
    joint_pos: true
    joint_vel: true
    prev_action: true
  reference:
    target_joint_pos_at_t: true      # (19,)
    target_joint_pos_future: true    # (10, 19) flattened
    target_base_vel_body: true       # (3,)
    target_base_ang_vel_body: true   # (3,)

privileged:                          # critic only
  smpl_pose_full: true
  simulator_ground_truth_base_vel: true
  friction: true
  payload: true

action:
  type: joint_position_delta
  scale: 0.5
  pd_gains:
    hip: {kp: 200, kd: 5}
    knee: {kp: 200, kd: 5}
    ankle: {kp: 100, kd: 3}
    torso: {kp: 300, kd: 6}
    shoulder: {kp: 100, kd: 3}
    elbow: {kp: 60, kd: 2}

domain_rand:
  friction_range: [0.5, 1.25]
  restitution_range: [0.0, 1.0]
  base_mass_range: [-3.0, 5.0]
  com_offset_range: [-0.05, 0.05]
  motor_strength_range: [0.9, 1.1]
  push_interval_s: 8
  max_push_vel_xy: 0.5
  observation_noise:
    gyro: 0.05
    joint_q: 0.01
    joint_qd: 0.5
    reference_jitter_rad: 0.02       # ← key for sim-to-real

rewards:
  scales:
    joint_pos_tracking: 1.0           # exp(-|q - q_ref| / 0.2)
    joint_vel_tracking: 0.2
    base_lin_vel_tracking: 1.0        # body-frame
    base_ang_vel_tracking: 0.5
    orientation: -2.0
    torques: -1.0e-5
    joint_acc: -2.5e-7
    action_rate: -0.01
    termination_penalty: -200.0

termination:
  base_roll_abs: 0.7
  base_pitch_abs: 0.7
  base_height_min: 0.6
  joint_contact_except_feet: true

policy:
  type: mlp                           # teacher; student is distilled
  hidden: [512, 256, 128]
  activation: elu

runner:
  algorithm: PPO
  num_steps_per_env: 24
  max_iterations: 5000
  experiment_name: h1_h2o_teacher
```

### 2.4 Tracking report — `tracking_report.md`

Table: for each clip class, report the median across 50 held-out
clips (train / val split 90 / 10). Joint-angle error is
root-mean-square across joints and time.

| Clip class | #train clips | #val clips | Joint q RMSE (rad) | Body vx tracking err (m/s) | Episode success rate |
|---|---|---|---|---|---|
| Walk | 3000 | 300 | 0.08 | 0.09 | 0.92 |
| Gesture | 1500 | 150 | 0.12 | — (static base) | 0.95 |
| Squat / reach | 1500 | 150 | 0.11 | — | 0.85 |
| Dance / jump | 500 | 50 | 0.22 | 0.25 | 0.55 |

What the reader should infer:

- **Walk** is the easy class: short-horizon, periodic, lots of
  data.
- **Gesture** is easy for upper-body tracking but the lower body
  must still produce a stable stance; the error metric should
  include arm joints to reflect that.
- **Dance / jump** is where retarget-then-RL struggles. The
  feasibility filter drops a large fraction of these clips;
  the ones that survive are the ones closest to within-envelope
  motion, and the policy still struggles.
- Success rate drops with clip difficulty, not with joint
  error — this is the shape the grader expects to see.

### 2.5 Distillation note — `distillation.md`

```markdown
# OmniH2O teacher → student distillation

Teacher (above): trained on full retargeted reference, sees SMPL
pose in the critic, 108-D observation in the actor.

Student (deployed): sees only the three *estimated* keypoints
that a monocular camera plus IMU can plausibly supply —
- Head position (3), relative to pelvis.
- Left hand position (3), relative to pelvis.
- Right hand position (3), relative to pelvis.
Plus the robot's own proprioception (joint q, q̇, base angular
velocity, projected gravity).

Student actor observation: 9 keypoint dims + 56 proprio ≈ 65-D.

## Distillation objective
- Collect teacher rollouts on the training dataset.
- Student trains with DAgger-style imitation: student rolls out,
  queries teacher on each visited observation, trains against
  the teacher's action.
- Loss: MSE on action + optional KL from teacher's policy
  distribution if the teacher is stochastic.
- Training steps: 500 DAgger iterations ≈ 20 M env steps.

## Keypoint-noise model
To survive deployment on a real camera stream, the student
training observation adds:
- Keypoint translation noise ± 2 cm per axis, per step.
- Keypoint dropout 2 % probability per keypoint per step
  (replaced by last-valid value).
- Keypoint latency 50 ± 20 ms (simulate camera + inference
  pipeline).

Without these, the student collapses on real metal because the
mocap keypoints it trained on are too clean.

## Deployed inference loop
1. Monocular camera frame → 3D keypoint estimate (off-the-shelf
   model; version-pinned).
2. Keypoint vector + IMU + joint readings → student actor.
3. 20 ms policy step; joint-position targets to 500 Hz PD loop.

The teacher checkpoint is NOT deployed; it is a training-time
tool only. The student + keypoint model are the deployed
artifacts.
```

### 2.6 Decision artifact — `decision.md`

```markdown
# Retarget-then-RL (H2O / OmniH2O) vs motion primitives vs BC on robot demos

## Context
- Humanoid platform: Unitree H1 (19 DoF).
- Product goal: tele-operable upper-body manipulation + walking
  base.
- Data assets: AMASS + CMU MoCap (public), no in-house robot
  teleop corpus yet.

## Three options

### Option A — Retarget-then-RL (this exercise)
Pros:
- Starts from a large public human-motion corpus.
- Trains one policy class that covers walk + gesture + reach.
- Student distillation hits a deployable camera-only input.
Cons:
- Dance / aerial motion is largely out of envelope; product
  claims should match the policy envelope.
- Mocap datasets carry licensing and performer-rights review.
- Retargeting is a non-trivial pipeline to own.

### Option B — Motion primitives + Raibert-style walking
Pros:
- Predictable; each primitive is a certifiable controller.
- No reliance on mocap licensing.
Cons:
- No expressive upper-body behaviours.
- Each new motion requires a new primitive.

### Option C — BC on in-house robot teleop demos
Pros:
- Data from the deployment distribution; no retargeting.
- Fewer legal risks than mocap datasets.
Cons:
- Very expensive to collect (expert teleop operator + tens of
  hours per task).
- Covers only what we demonstrate; no "universal" behaviour
  library.

## Recommendation
Ship **Option A** for v1 (the exercise's recipe), reserving the
right to layer Option C on top once the deployment data pipeline
is in place.

Named risks:
- **NIST AI RMF Govern 1.5 — human factors.** Performer-rights
  review on AMASS / CMU MoCap is a prerequisite. Our deployed
  motions resemble the mocap subjects' movements by design; the
  governance group must confirm the licensing posture.
- **OWASP ML06 (supply chain).** AMASS, SMPL-X, CMU MoCap, and
  the H1 URDF are all upstream artifacts; all must be
  version-pinned in `data/manifest.yaml`.
- **OWASP ML08 (model skewing).** Mocap is skewed toward
  specific body types; retargeting mitigates but does not
  eliminate the bias.
- **MITRE ATLAS — sensor input manipulation.** The student's
  deployed input is a keypoint estimate; a hostile environment
  (occlusion, adversarial clothing patterns) can degrade the
  keypoint model and the student downstream. Keypoint-model
  robustness is in-scope for the deployment review.

## Open questions
- Who owns performer-rights review of AMASS? (Legal.)
- Do we need a keypoint-quality monitor at deployment that
  gates handoff to a safety fallback?
- What is the acceptance test for "a new clip class" — is a 50-
  clip val set enough?
```

## 3. Validation steps

1. **File inventory check.** Submission contains `retarget.md`,
   `feasibility.md`, `cfg/h1_h2o.yaml`, `tracking_report.md`,
   `distillation.md`, `decision.md`.
2. **Retargeting-is-a-pipeline check.** `retarget.md` names
   source, joint mapping, root-frame alignment, bone-length
   scaling, and IK solver with parameters. A one-paragraph
   "we scale by 0.9" fails.
3. **Feasibility-before-policy check.** `feasibility.md` lists
   per-frame and per-episode checks. The training manifest has
   a `pass/retime/clip/drop` triage column; the policy never
   sees dropped frames.
4. **Reference-in-obs-and-reward check.** `cfg/h1_h2o.yaml`
   feeds reference joint positions into both observation and
   reward. Reward tracks *body-frame* base velocity, not world
   velocity.
5. **Teacher is NOT deployed check.** `distillation.md` makes
   it explicit: teacher trains, student deploys. Any artifact
   shipping the SMPL-pose-reading model to hardware fails.
6. **Student-sees-keypoints-only check.** Student observation
   is keypoints + proprio, not full retargeted pose.
7. **Keypoint-noise model check.** Student training observation
   adds position noise, dropout, and latency. A "clean"
   distillation is a predictable sim-to-real fail.
8. **Clip classes covered check.** `tracking_report.md`
   enumerates at least walk, gesture, squat, dance (or similar
   diversity). A single-clip report fails the "universality"
   claim.
9. **Licensing-mentioned check.** `decision.md` explicitly
   names mocap licensing / performer rights as a risk tied to
   NIST AI RMF Govern 1.5.
10. **Dataset-manifest pin check.** `retarget.md` references a
    `data/manifest.yaml` that pins AMASS release, SMPL-X
    version, and H1 URDF commit.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All six artifacts present | ≤ 4 | 5 | All 6 |
| Retargeting pipeline is enumerated (source, mapping, scaling, IK) | ≤ 1 term | 2–3 terms | All 4 terms with parameters |
| Feasibility filter runs before training | Not applied | Mentioned, not used | Applied at dataset stage with triage |
| Tracking reward is body-frame | World-frame | Mixed | Body-frame base velocity + joint q |
| Teacher is privileged; student is deployed | One model only | Two but ambiguous | Teacher sees SMPL + privileged; student sees keypoints + proprio |
| Student training adds keypoint-noise model | None | Noise only | Noise + dropout + latency |
| Tracking report covers ≥ 3 clip classes | 1 class | 2 classes | ≥ 3 classes with distinct error profiles |
| Decision names alternatives (primitives, BC) | Not mentioned | Named only | Named + trade-off + chosen option |
| Risks reference OWASP / NIST / ATLAS | None | Vague | Named rows (Govern 1.5, ML06, ML08) |
| Only primary-source citations | Blog posts | Mixed | Papers + official docs + repo |

**Pass threshold:** 14 / 20, with **no 0** on the "feasibility
filter runs before training," "teacher is privileged, student is
deployed," and "student training adds keypoint-noise model" rows.

## 5. Common mistakes

- **One-ratio retargeting.** Scaling the whole SMPL-X skeleton
  by a single number produces infeasible knee / elbow angles
  in non-median body types. Per-segment regression is the
  working approach.
- **Treating the feasibility filter as optional.** Training on
  infeasible references teaches the policy that violations are
  OK. Drop or clip the bad frames at dataset time.
- **World-frame base-velocity tracking.** The robot cannot
  start at the demonstrator's world pose. Base velocity must
  be expressed in the robot's body frame.
- **Tracking SMPL joints directly in the reward.** The reward
  tracks *retargeted* H1 joint angles, not SMPL joints. SMPL
  only appears (optionally) in the critic for the teacher.
- **Deploying the teacher.** The teacher reads the full SMPL
  reference; the deployed input is a camera-estimated keypoint
  set. The distillation step is non-optional.
- **Clean keypoint distillation.** A student trained on
  ground-truth keypoints will collapse on the first noisy
  camera frame. Training-time keypoint noise is mandatory.
- **One class of motion.** "We trained on walking" is not an
  H2O recipe. The point of the retarget stack is that it
  covers *many* motion classes.
- **Ignoring performer rights.** AMASS and CMU MoCap carry
  licensing terms; some restrict derivative-work distribution.
  A deployment that reproduces a recognisable individual's
  movement without clearance is a product-side risk, not a
  model-side one.
- **No manifest pin.** The retargeter's output changes with the
  URDF, the SMPL-X version, and the AMASS release. Any one of
  these drifting silently is a reproducibility failure.
- **Confusing H2O with OmniH2O.** H2O ships the base recipe;
  OmniH2O adds the student / camera-keypoint pipeline and
  dexterity. The exercise covers both because the student
  stage is where retarget-then-RL becomes deployable.

## 6. References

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
- Pavlakos, Choutas, Ghorbani, Bolkart, Osman, Tzionas, Black —
  Expressive Body Capture: 3D Hands, Face, and Body from a
  Single Image (CVPR 2019). SMPL-X.
  <https://smpl-x.is.tue.mpg.de/>
- CMU MoCap. <http://mocap.cs.cmu.edu/>
- Unitree H1 product page. <https://www.unitree.com/h1/>
- Isaac Lab documentation. <https://isaac-sim.github.io/IsaacLab/>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
