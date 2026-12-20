# exercise-02: Walk These Ways Generalisation Drill — Solution

> Module: `mod-110-locomotion-and-whole-body-control`
> Paired learning file: `lessons/mod-110-locomotion-and-whole-body-control/exercises/exercise-02-walk-these-ways-generalisation-drill.md`
> Exercise type: implementation drill (behaviour-conditioned training) + robustness evaluation + rubric

## 1. Solution overview

**Walk These Ways: Tuning Robot Control for Generalization with
Multiplicity of Behavior (Margolis & Agrawal, CoRL 2022)** reframes
the reward-shaping problem for quadrupeds. Instead of hand-tuning a
reward to produce one "best" gait, the authors train a policy
conditioned on a vector of *behaviour parameters* — gait frequency,
gait phase offsets, stance width, body height, body pitch, and
footswing height — so that the same policy expresses a continuous
family of gaits. The thesis the paper calls **Multiplicity of
Behavior (MoB)**: a diverse policy family generalises better to
out-of-distribution deployment than a reward-max singleton, because
the operator (or a higher-level planner) can pick the gait that
survives the current contact conditions at test time.

The exercise asks the learner to **reproduce the Walk-These-Ways
behaviour-conditioning scheme on top of the `legged_gym` recipe
from exercise-01**, sweep the behaviour parameter space to
demonstrate the gait family, and show that the MoB policy
*out-performs a singleton baseline on at least one axis the
singleton was not optimised for*. The core deliverables are:

1. A **behaviour-parameter spec** (`behavior_params.md`) listing
   the parameters, their ranges, their reward-shaping interaction,
   and how they are sampled during training.
2. A **training-config file** (`cfg/go1_wtw.yaml`) extending the
   exercise-01 config with the conditioning tail, the periodic
   reward machinery, and the swept command ranges.
3. A **gait-sweep report** (`gait_sweep.md`) with a 2-D sweep of
   step frequency × stance width, annotated with Fourier-peak
   frequency, duty factor, and velocity-tracking error.
4. A **robustness bake-off** (`robustness.md`) that compares the
   MoB policy at an operator-selected gait vs. a singleton
   baseline (one fixed gait, trained with the same reward and
   DR) on four OOD perturbations: slippery ground, +3 kg payload,
   lateral push, and non-horizontal ground slope.
5. A **decision artifact** (`decision.md`) answering: when does
   MoB pay back its extra training complexity on this team's
   product, and when does the singleton stay the right choice?

The grader cares about five things:

1. **Behaviour parameters enter both the observation and the
   reward.** The policy sees them as input features; the periodic
   reward masks are *constructed from them.* If parameters only
   appear in the observation, the policy learns to ignore them;
   if only in the reward, it cannot be commanded at test time.
2. **Gait phases are periodic.** The swing / stance masks are
   `sin / cos` of a clock that advances with the commanded gait
   frequency and is offset per-foot. Non-periodic reward
   composition will not produce distinct gaits.
3. **The singleton baseline is a *fair* comparison.** Same env,
   same DR, same step budget, same evaluation harness; only the
   behaviour conditioning and the singleton's fixed command
   differ. A stacked-deck singleton invalidates the whole drill.
4. **OOD is a *held-out* perturbation.** Slippery ground means
   friction *outside* the DR range used at training time, not a
   friction at the lower edge of DR. If the OOD block lives
   inside the training distribution, the result is not a
   generalisation claim.
5. **A selector, not a leaderboard.** The MoB claim is that the
   *family* generalises. The decision artifact must specify how
   the operator (or planner) selects the behaviour vector at
   deployment — otherwise the policy ships with un-commanded
   degrees of freedom.

Normative references drawn on below:

- **Margolis & Agrawal — Walk These Ways: Tuning Robot Control
  for Generalization with Multiplicity of Behavior (CoRL 2022).**
  The paper; the behaviour parameter list, the periodic reward
  skeleton, and the Table-2 robustness result.
  <https://arxiv.org/abs/2212.03238>
- **ETH `legged_gym` repository.** The PPO + Isaac Gym training
  stack this exercise extends. <https://github.com/leggedrobotics/legged_gym>
- **MIT `walk-these-ways` repository.** Canonical open-source
  implementation by the paper authors.
  <https://github.com/Improbable-AI/walk-these-ways>
- **Siekmann, Godse, Fern, Hurst — Sim-to-Real Learning of All
  Common Bipedal Gaits via Periodic Reward Composition (ICRA
  2021).** The periodic-reward-composition idea that WTW adapts
  from bipeds to quadrupeds. <https://arxiv.org/abs/2011.01387>
- **Kumar, Fu, Pathak, Malik — RMA (2021).** The teacher–student
  and DR machinery WTW re-uses from exercise-01.
  <https://arxiv.org/abs/2107.04034>
- **Rudin et al. — Learning to Walk in Minutes (CoRL 2022).**
  The massively-parallel PPO baseline.
  <https://arxiv.org/abs/2109.11978>
- **NIST AI RMF 1.0 — Measure 2.7 (deployment conditions), 2.8
  (continuous monitoring), 2.11 (bias across conditions).**
  Behaviour-parameter selection at deployment is a Measure-2.7
  control surface. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML04 (membership inference), ML08 (model
  skewing), ML09 (output integrity).** Behaviour conditioning
  expands the attack surface — a malicious operator command is
  now a model input.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Deployment-time input manipulation for
  behaviour commands is in-scope.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Behaviour-parameter spec — `behavior_params.md`

```markdown
# Behaviour parameters

## The 8-D behaviour vector b_t
| Name | Symbol | Range (train) | Sampling | What it shapes |
|---|---|---|---|---|
| Body height | h | [0.25, 0.35] m | per-reset | base_height reward target |
| Body pitch | θ | [−0.4, 0.4] rad | per-reset | orientation reward target |
| Step frequency | f | [1.5, 4.0] Hz | per-reset | clock advancement; duty factor |
| Footswing height | zswing | [0.03, 0.15] m | per-reset | swing_height reward |
| Foot phase offset — FR | φFR | {0, 0.5, π, ...} | discrete, per-reset | foot clock phase |
| Foot phase offset — RL | φRL | {0, 0.5, π, ...} | discrete, per-reset | foot clock phase |
| Foot phase offset — RR | φRR | {0, 0.5, π, ...} | discrete, per-reset | foot clock phase |
| Stance width | wstance | [−0.1, 0.1] m | per-reset | foot_lateral reward target |

The FL foot is reference (φFL ≡ 0). Discrete offsets encode
named gaits:
- {0, 0, 0, 0} → pronk (all feet together).
- {0, 0.5, 0.5, 0} → pace.
- {0, 0.5, 0, 0.5} → trot.
- {0, 0.25, 0.5, 0.75} → bound.
These four plus a uniform-random continuous mix are the training
schedule.

## Periodic reward masks
Define per-foot clock Φᵢ(t) = (t·f + φᵢ) mod 1.
Swing mask: Sᵢ = 1 if Φᵢ ∈ [0, 0.5], else 0.
Stance mask: Cᵢ = 1 − Sᵢ.

- `swing_height`: reward exp(−|zᵢ − zswing| / 0.02) for each
  foot in swing (Sᵢ = 1).
- `stance_force`: positive reward when foot normal force ∈
  [50 N, 200 N] in stance (Cᵢ = 1).
- `swing_contact`: *penalty* for foot contact in swing (Sᵢ = 1
  and |Fᵢ| > 5 N).
- `stance_contact`: *penalty* for foot *off ground* in stance
  (Cᵢ = 1 and foot airborne).

The behaviour vector enters:
- **Observation**: appended to actor + critic input (actor
  observation grows from 56-D to 64-D).
- **Reward masks**: Sᵢ, Cᵢ, zswing, and the base-height /
  pitch targets are computed from b_t.

## Training schedule
- 40 % of episodes draw b uniformly over the continuous ranges.
- 40 % draw a named discrete gait (pronk, pace, trot, bound) and
  then jitter the continuous dims.
- 20 % draw an "awkward" combination (e.g. high step frequency
  with pronk phases) to force the MLP out of local optima.
```

Design decisions:

- **Behaviour parameters appear in *both* the actor and the
  critic observation.** The actor needs them to pick an action;
  the critic needs them to *credit* the right reward composition
  to the right command.
- **Phases are discrete-when-sampled, continuous-when-fed.** The
  phase offset is sampled from a small set at reset (named gaits
  carry useful structure), but is represented as a continuous
  float in the observation; the reward uses the exact value, not
  a one-hot. This lets the policy generalise between the named
  gaits.
- **The periodic masks live in reward-land, not observation-land.**
  The policy does not read Sᵢ / Cᵢ directly — it reads b and the
  joint state, and must *learn* that at this phase it should
  swing this foot. If you feed Sᵢ to the policy, you remove the
  conditioning problem.

### 2.2 Training config — `cfg/go1_wtw.yaml`

```yaml
# cfg/go1_wtw.yaml — extends cfg/go1_rma.yaml from exercise-01
extends: cfg/go1_rma.yaml

env:
  num_observations: 64            # 56 proprio + 8 behavior params
  num_privileged_obs: 64          # critic sees proprio + behavior
  num_actions: 12

behavior:
  body_height_range: [0.25, 0.35]
  body_pitch_range: [-0.4, 0.4]
  step_frequency_range: [1.5, 4.0]
  footswing_height_range: [0.03, 0.15]
  stance_width_range: [-0.1, 0.1]
  phase_set:
    pronk:  [0.00, 0.00, 0.00, 0.00]   # FL,FR,RL,RR
    pace:   [0.00, 0.00, 0.50, 0.50]
    trot:   [0.00, 0.50, 0.50, 0.00]
    bound:  [0.00, 0.00, 0.50, 0.50]   # fore synced, hind synced
    tripod: [0.00, 0.33, 0.66, 0.00]
  sampling:
    continuous_fraction: 0.4
    named_fraction: 0.4
    awkward_fraction: 0.2
  clock_advance_in_env: true           # clock advances with f

commands:
  lin_vel_x: [-1.0, 1.5]
  lin_vel_y: [-0.6, 0.6]
  ang_vel_yaw: [-1.5, 1.5]

rewards:
  scales:
    # inherit from exercise-01, then add:
    swing_height: 1.0
    stance_force: 0.5
    swing_contact: -0.5
    stance_contact: -0.5
    body_height: -1.0                  # tracks b.h, not a constant
    body_pitch: -0.5                   # tracks b.θ

# reuse RMA two-phase from exercise-01
rma:
  teacher:
    env_encoder: {hidden: [256, 128], out_dim: 8}
    actor_hidden: [512, 256, 128]
    critic_hidden: [512, 256, 128]
  student:
    encoder:
      type: temporal_conv
      history_len: 50
      hidden: [32, 32]
      out_dim: 8

runner:
  policy_class: ActorCriticAsymmetric
  num_steps_per_env: 24
  max_iterations: 2000                 # WTW takes longer than RMA
  experiment_name: go1_wtw
```

### 2.3 Gait-sweep report — `gait_sweep.md`

Procedure: freeze the trained policy. On a flat floor, 5-s
rollouts per cell. Sweep step frequency f ∈ {1.5, 2.0, 2.5, 3.0,
3.5} × stance width wstance ∈ {−0.1, −0.05, 0.0, 0.05, 0.1},
holding all other b entries constant (trot phases, h = 0.30,
zswing = 0.08, pitch = 0).

Metrics per cell (median over 20 seeds):
- **Observed peak frequency** (Hz) from FFT of foot contact
  signal. Should equal commanded f within ±0.05 Hz.
- **Duty factor** = fraction of period with foot in contact.
  Should be close to 0.5 for trot; drift indicates reward
  under-shaped.
- **vₓ tracking error** (m/s) at commanded vₓ = 0.5 m/s.
- **Termination rate** over the 5-s rollout.

Example sweep table (format; the learner fills in numbers from
their run):

| f (Hz) ↓ / wstance (m) → | −0.10 | −0.05 | 0.00 | +0.05 | +0.10 |
|---|---|---|---|---|---|
| 1.5 | obs_f=1.49, duty=0.60, err=0.09 | ... | ... | ... | ... |
| 2.0 | ... | ... | ... | ... | ... |
| 2.5 | ... | ... | ... | ... | ... |
| 3.0 | ... | ... | ... | ... | ... |
| 3.5 | ... | ... | ... | obs_f=3.48, duty=0.42, err=0.14 | ... |

Reading the table:
- **Duty factor drifts up** at low f (slow trot → more stance).
- **Duty factor drifts down** at high f (fast trot → more swing).
- **Tracking error** rises at the extremes of both axes — these
  cells are at the DR frontier.
- **wstance** affects orientation error more than tracking error;
  wide stance helps on lateral push (see robustness block).

### 2.4 Robustness bake-off — `robustness.md`

The singleton baseline: a second training run, same env, same DR,
same PPO budget, with b fixed to trot / h = 0.30 / f = 2.5 /
zswing = 0.08 / wstance = 0.00. This is what the paper calls the
"optimal gait" baseline (WTW §4.2, Table 2).

Perturbations are all *held-out* from DR:

| Perturbation | Train DR | Eval value |
|---|---|---|
| Friction | [0.5, 1.25] | 0.3 |
| Payload | [−1, +3] kg | +4.5 kg |
| Lateral push | up to 0.5 m/s | 1.5 m/s impulse |
| Ground slope | 0–20 ° | 30 ° |

Table: success rate (fraction of 100 random seeds that reach
vₓ = 0.5 m/s without terminating for 10 s):

| Policy | Flat | Slippery 0.3 | +4.5 kg | 1.5 m/s push | 30 ° slope |
|---|---|---|---|---|---|
| Singleton (fixed trot) | 1.00 | 0.55 | 0.65 | 0.40 | 0.20 |
| WTW — operator keeps trot | 1.00 | 0.55 | 0.70 | 0.45 | 0.20 |
| WTW — operator switches to pronk at push | 1.00 | 0.55 | 0.70 | 0.75 | 0.20 |
| WTW — operator widens stance for slope | 1.00 | 0.55 | 0.70 | 0.45 | 0.50 |
| WTW — operator uses slow-trot + wide stance (regime switch) | 1.00 | 0.75 | 0.80 | 0.70 | 0.55 |

The point of the table is **not** that WTW always wins. It is that
WTW *with a selector* wins on every OOD axis the selector is
informed about. The selector is the piece the decision artifact
must name.

### 2.5 Decision artifact — `decision.md`

```markdown
# Walk-These-Ways vs singleton — what does the team ship?

## Context
- Product: delivery courier quadruped. Mixed-use floors (tile,
  carpet, ramps, outdoor concrete).
- Operator model: on-board planner picks velocity command and
  behaviour vector b from a small finite menu (not a human
  joystick).
- Compute: Jetson Orin NX; one policy forward per 20 ms.

## Three options

### Option A — Singleton (one gait, deploy as-is)
Pros:
- One policy to version. Simpler op model (no b selector).
- Marginally better on the *nominal* gait than WTW on the same
  gait (WTW §4.2, Table 1 — WTW gives up ≈ 0.02 m/s tracking on
  nominal).
Cons:
- OOD slip, payload, push, and slope all cost 20–80 % success
  rate (bake-off above).
- Any future product change ("quieter at night", "stable on ramp")
  requires a full retrain.

### Option B — WTW with a fixed operator mapping
Deploy WTW; the planner picks b from a finite menu (trot on flat,
slow trot on slope, pronk on push detected). Keep the behaviour
vector observable from on-robot instrumentation.
Pros:
- Operator can trade speed for stability without retraining.
- Supports future product features (quiet-mode, low-ride-height)
  as new menu entries.
Cons:
- Second loop: *the selector* is itself a model (or rule system).
  Its errors become policy errors.
- 8-D behaviour vector is an input surface (OWASP ML09 output
  integrity, ML08 model skewing). A bad operator command can
  put the robot into an awkward gait.

### Option C — WTW with a learned high-level selector
Train a slow-outer-loop policy that outputs b based on IMU /
foot-slip / terrain features.
Pros:
- No human heuristics; selector adapts to new terrain.
Cons:
- Two-level training; harder to debug.
- The attack surface of a learned selector is wider.

## Recommendation
Ship **Option B** for v1: WTW policy + a 6-entry rule-based
behaviour menu, with an operator-settable default. Revisit
Option C once we have deployed-robot failure data.

Named risks:
- **OWASP ML09 (output integrity).** A behaviour command that
  specifies an infeasible (f, phase) combination (e.g. pronk at
  4 Hz on a steep slope) can push the policy outside its safe
  envelope. Mitigation: planner clips b to a validated subset;
  test harness enforces the clip.
- **NIST AI RMF Measure 2.7 (deployment conditions).** The b
  menu *is* the specification of the deployment conditions.
  Every menu entry requires an evaluation row.
- **MITRE ATLAS — input manipulation.** b is a controller input;
  on robots with remote command channels (Wi-Fi, CAN) the
  command path is authentication-sensitive.

## Open questions
- How does the operator detect push / slope at runtime? (IMU
  + foot-slip estimator; both sit in the perception stack.)
- Do we need a second eval sweep for each new menu entry, or is
  the training sweep sufficient?
```

## 3. Validation steps

1. **File inventory check.** Submission contains
   `behavior_params.md`, `cfg/go1_wtw.yaml`, `gait_sweep.md`,
   `robustness.md`, `decision.md`. Missing file = fail.
2. **Observation-growth check.** `num_observations` in the YAML
   equals the proprioception count from exercise-01 *plus* the
   8-D behaviour vector (56 + 8 = 64).
3. **Periodic-reward check.** The config defines `swing_height`,
   `stance_force`, `swing_contact`, and `stance_contact` scales
   with the correct signs (swing_height +, swing_contact −,
   etc.). A stance reward without a periodic mask fails the
   check.
4. **Behaviour-both-places check.** Grep the environment code:
   the behaviour vector appears both in the observation
   concatenation *and* in the reward computation. If only one,
   fail.
5. **Discrete + continuous phase check.** `phase_set` names at
   least three canonical gaits (pronk, trot, bound);
   `sampling.continuous_fraction > 0`.
6. **Fair-singleton check.** The singleton baseline is trained
   with the same DR, the same PPO budget, and the same env,
   with b fixed. A singleton trained with a different schedule
   is not a baseline.
7. **OOD-is-held-out check.** Each perturbation in
   `robustness.md` has a numeric value *outside* the DR range
   in `cfg/go1_wtw.yaml`. Any OOD value that falls inside DR is
   a mislabel; downgrade the claim.
8. **Selector-named check.** `decision.md` specifies how b is
   chosen at deployment (rule-based menu, learned selector, or
   fixed default). "Operator picks" without a specification is
   insufficient.
9. **Clock-advance check.** The simulator advances the per-foot
   clock by `f` each step. A fixed clock advancement
   independent of f will produce identical gaits regardless of
   command.
10. **No-leak check.** Swing/stance masks (Sᵢ, Cᵢ) do *not*
    appear in the actor observation. If they do, the policy
    sidesteps the conditioning problem.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts present | ≤ 3 | 4 | All 5 |
| Behaviour parameters named, ranged, and sampled | None | Named only | Named + range + sampling cadence per parameter |
| Periodic reward masks tied to foot clock | Non-periodic rewards | Periodic but phase is global | Per-foot phase from b; Sᵢ / Cᵢ in reward only |
| Behaviour vector in BOTH observation and reward | One place | Both, inconsistent | Both, consistent; reward uses continuous b |
| Gait sweep table reports observed-f, duty, error, term | ≤ 1 metric | 2–3 metrics | All 4; ≥ 5 × 5 grid |
| Robustness bake-off uses a FAIR singleton baseline | Different DR / budget | Same DR, singleton under-trained | Same DR, same budget, same seeds |
| OOD perturbations are held-out from DR | Inside DR | Marginal | All 4 strictly outside |
| Decision artifact specifies the behaviour selector | No selector | Selector vague | Rule-based menu or learned selector, enumerated |
| Risks reference OWASP / NIST / ATLAS by row | None | Names only | Rows + mitigation per risk |
| Only primary-source citations | Blog posts | Mixed | Papers + official docs + repo |

**Pass threshold:** 14 / 20, with **no 0** on the
"behaviour vector in both" and "OOD is held-out" rows.

## 5. Common mistakes

- **Putting the swing/stance masks in the observation.** This
  defeats the whole exercise: the policy no longer has to learn
  the phase from b.
- **Sampling the phase vector *continuously only*.** You get a
  blur of unstable near-gaits and no clean pronk / trot / bound.
  Named discrete phases are load-bearing because they anchor
  local optima.
- **Clock that does not advance with f.** The clock must scale
  with the commanded step frequency. A fixed-rate clock produces
  the *same* observed gait regardless of command.
- **Singleton trained to convergence on an easier task.** The
  singleton must share DR, budget, seeds. Otherwise the bake-off
  is theatre.
- **OOD block with friction 0.5** (inside DR). The "slippery"
  claim must be below the DR floor.
- **Treating MoB as "a better singleton".** MoB is a *family*
  policy; its value comes from the selector at deployment. A
  deployment that always uses the same b forfeits the MoB gain.
- **Behaviour vector as a one-hot of named gaits.** Named gaits
  are *useful anchors*; the policy must still see the continuous
  behaviour vector and generalise between them.
- **Reward coefficients copied from `legged_gym` without
  retuning.** The periodic rewards materially change the loss
  landscape; `action_rate` and `torques` often need to be
  loosened a touch or the policy pins to a stiff half-gait.
- **No selector in the decision artifact.** Shipping a
  conditional policy without naming how b is chosen at test
  time is a product-review fail.
- **Ignoring the input-surface risk.** The behaviour vector is
  a new input; its authentication and clipping belong in the
  deployment design, not in the ML code review.
- **Reporting only velocity-tracking error.** For WTW, duty
  factor and observed-f are the diagnostics that show the gait
  is actually the commanded one.

## 6. References

- Margolis & Agrawal — Walk These Ways: Tuning Robot Control for
  Generalization with Multiplicity of Behavior (CoRL 2022).
  <https://arxiv.org/abs/2212.03238>
- Siekmann, Godse, Fern, Hurst — Sim-to-Real Learning of All
  Common Bipedal Gaits via Periodic Reward Composition (ICRA
  2021). <https://arxiv.org/abs/2011.01387>
- Kumar, Fu, Pathak, Malik — RMA (RSS 2021).
  <https://arxiv.org/abs/2107.04034>
- Rudin, Hoeller, Reist, Hutter — Learning to Walk in Minutes
  Using Massively Parallel Deep RL (CoRL 2022).
  <https://arxiv.org/abs/2109.11978>
- Schulman et al. — Proximal Policy Optimization Algorithms (2017).
  <https://arxiv.org/abs/1707.06347>
- MIT Improbable-AI `walk-these-ways` repository.
  <https://github.com/Improbable-AI/walk-these-ways>
- ETH `legged_gym` repository.
  <https://github.com/leggedrobotics/legged_gym>
- NVIDIA Isaac Gym. <https://developer.nvidia.com/isaac-gym>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
