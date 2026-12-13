# exercise-06: Sim-to-Real Transfer-Eval Contract — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-06-sim-to-real-transfer-eval-contract.md`
> Exercise type: design exercise (contract template + worked example) with grading rubric

## 1. Solution overview

Every sim-to-real deployment eventually produces a disagreement:
engineering says "the sim says 85 % success"; operations says "I
watched it drop the box three times in a row". Without a **written
transfer-eval contract**, both sides are right and the team cannot
make a decision. The contract is the artifact that says, up front:

- What tasks and success predicates are being evaluated.
- How many episodes, under what environmental conditions, counted
  by whom.
- What the sim side predicts, and what gap from that prediction
  is acceptable.
- What happens when the real result falls inside, near, or
  outside the acceptance band.
- Who owns each column and who signs off.

This exercise asks the learner to produce **the contract template,
a worked example, and the review workflow**. It is a design
exercise — the artifact is a document, not code — but the
rubric grades whether the contract is testable and whether the
procedure it mandates is executable.

The grader cares about four things:

1. **Pre-commitment.** Every target, threshold, and acceptance band
   is signed before any real eval runs. Post-hoc thresholds are
   the single biggest source of "we moved the goalposts" disputes.
2. **Protocol discipline.** The eval protocol specifies episodes,
   seeds, reset procedure, cell state, operator training,
   stop-work conditions, and the counting method. "100 trials"
   without a protocol is noise.
3. **Honest sim→real gap decomposition.** When the real result
   misses, the contract names *which* gap caused it — DR coverage,
   sysID bias, hardware wear, perception delta, controller
   mismatch — not "the policy failed".
4. **Decisions are bound to outcomes.** `Pass`, `Probation`, and
   `Fail` each come with an explicit, pre-committed next action,
   not a vibe.

The example used throughout is the same **"pick-and-place of a
5-cm cube"** task carried through Exercises 01–05. The contract
template is task-agnostic; the worked example grounds it.

Normative references drawn on below:

- **NIST AI RMF 1.0.** *Govern*, *Map*, *Measure*, *Manage*
  functions and the discipline of "characterize a system's
  behaviour, bound its blast radius, then measure". The contract
  is the Measure+Manage artifact for a sim-trained policy.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **ISO/IEC 22989:2022** (AI terminology) and **ISO/IEC 23894:2023**
  (AI risk management) — align the vocabulary used in the
  contract. Where a learner cites these, verify the specific
  clause.
- **OWASP ML Top 10 — ML04 (Membership Inference) / ML05 (Model
  Theft) / ML09 (Output Integrity).** The contract's
  reporting-and-logging section is the mitigation surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The contract's decision tree ties naturally to
  ATLAS's evaluation-under-adversarial-conditions discipline.
  <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 The contract template

The contract has nine sections. Each section is required; the
rubric rejects missing sections.

#### Section A — Identity

```yaml
contract_id: sim2real-<task>-<yyyy_mm>
version: 1.0
task_family: "pick-and-place"
task_variant: "5cm cube, planar table, parallel-jaw gripper"
policy:
  name: "pi_pnp_v3.2.1"
  sha: "<sha256>"
  training_sim: "Isaac Lab 1.x.x (narrowed DR from sysID_posterior_2026_11.json)"
  recipe: "mod-105/exercise-02 (sysID + residual)"
hardware:
  robot: "<make/model, serial>"
  camera: "<make/model, serial>"
  cell: "<cell id and photo reference>"
signoff:
  ml_lead: "<name>"
  robotics_lead: "<name>"
  safety_lead: "<name>"
  date_signed: "YYYY-MM-DD"
```

Design decisions:

- **Policy SHA and training sim are pinned.** Any policy
  re-train starts a new contract version.
- **`task_variant` is descriptive, not a tag.** "Pick-and-place"
  is a family; "5 cm cube on a varnished tabletop" is the thing
  actually evaluated.
- **Three signoffs.** ML (policy), Robotics (cell + hardware),
  Safety (stop-work authority). A missing signoff is a contract
  block.

#### Section B — Success predicate

```yaml
success_predicate:
  natural_language: |
    "The cube is placed inside the 10 cm × 10 cm goal square,
    with the gripper fully opened, and the robot has returned
    to its home pose, within 20 seconds of episode start."
  machine_checkable: |
    object_pose_in_goal_bbox(cube) AND gripper_open AND robot_in_home_pose
    AND episode_duration_s < 20.0
  observation_source:
    cube_pose: "overhead ArUco + wrist camera cross-check, per <cell SOP>"
    gripper_state: "gripper driver published state"
    robot_pose: "joint encoders (home-pose tolerance 0.5 deg per joint)"
```

Design decisions:

- **Both natural-language and machine-checkable** forms of the
  predicate. The sim predicate is machine-checkable; the real
  predicate also needs a human description so the operator can
  judge edge cases ("the cube is half out of the bbox but the
  gripper is open").
- **Observation source per field.** "Cube pose from the policy's
  own vision" is self-referential and inadmissible. Measure
  success from an **independent** sensor.

#### Section C — Sim-side baseline

```yaml
sim_baseline:
  executed: true
  run_id: "isaac_lab_run_2026_11_12_abc"
  success_rate: 0.87
  n_episodes: 300
  wilson_95ci: [0.828, 0.902]
  dr_protocol: "mod-105/exercise-01 full DR table v1.4"
  seeds: [0, 1, 2, 3, 4]
  mean_time_to_success_s: 9.2
  failure_mode_breakdown:
    grasp_miss: 0.08
    drop_in_place: 0.03
    timeout: 0.02
```

Design decisions:

- **Confidence interval, not just a point rate.** Wilson 95%
  (preferred over Wald for small or extreme rates). A 0.87 ± a
  nothing-reported interval is marketing.
- **Failure-mode breakdown.** 0.13 of failures are not all the
  same failure; the contract's decision rules differ by failure
  mode.
- **DR protocol pinned by version.** "mod-105/exercise-01 full DR
  table v1.4" is a git-committed artifact.

#### Section D — Real-side evaluation protocol

```yaml
real_protocol:
  n_episodes: 100
  n_sessions: 4            # 25 episodes per session
  session_spacing: "≥ 4 hours between sessions, so operator + cell"
  reset_procedure: |
    1. Operator confirms cell state against checklist S-001 (lighting,
       table clear, robot at home, cube in staging bin).
    2. Automated reset: cube placed by operator at one of 10 fiducial
       positions, cycled in a pre-committed order (contract-D1.csv).
    3. Robot executes policy on operator's go.
  cell_state:
    lighting: "overhead LED, 650 ± 50 lux at table surface"
    temperature_c: "20 ± 3"
    distractors: "none within 40 cm of target"
  stop_work_triggers:
    - "any collision with cell"
    - "any grip force above 20 N"
    - "cube falls off table"
    - "robot deviates from safe workspace envelope"
  counting:
    primary_counter: "<name>"
    cross_check: "video review by <name>"
    adjudication: "<name> if primary and cross-check disagree"
  logging:
    - "overhead camera 30 fps, kept for 90 days"
    - "wrist camera if available"
    - "every joint-state message on /joint_states"
    - "every policy action on /policy_action"
    - "every success flag per step in CSV"
```

Design decisions:

- **Sessions, not one long run.** Human attention and robot
  thermal drift matter. One long run masks both.
- **Reset procedure is explicit.** "Place the cube randomly" is
  not a protocol. A pre-committed CSV of positions is.
- **Stop-work triggers.** The contract names them; the operator
  is authorized to stop without manager approval if any trigger
  fires. This is a Safety-signoff item.
- **Independent counting.** The policy's own vision does not
  count successes. A human counter + a video cross-check does.
- **Logging retention.** 90 days is a defensible default;
  shorter is fine with Safety's signoff; longer is required if
  the policy is covered under a regulated-industry contract.

#### Section E — Acceptance band and decision rule

```yaml
acceptance:
  target_success_rate: 0.80
  wilson_95ci_lower_bound: 0.72
  rules:
    Pass:
      "wilson_95ci_lower_bound >= 0.72 AND no stop-work trigger fired AND no single failure-mode > 0.10"
    Probation:
      "wilson_95ci_lower_bound in [0.60, 0.72) OR exactly one failure-mode in [0.10, 0.15]"
    Fail:
      "wilson_95ci_lower_bound < 0.60 OR any stop-work trigger fired OR any failure-mode > 0.15"
  sim_real_gap_band:
    accepted_gap_percentage_points: 15
    rationale: |
      sim ~0.87 with narrowed DR; expected real drop is 10–15 pp
      due to perception delta and unmodeled friction (sysID
      posterior correlation residual).
```

Design decisions:

- **Threshold is committed *before* real eval runs.** The
  contract date is before the first real episode. The signoff
  field (Section A) enforces this.
- **Lower bound of the CI, not the point rate.** Point rate on
  100 episodes with a true 0.80 rate will exceed 0.80 ~50 % of
  the time; lower-bound is the unbiased test.
- **Three outcomes, not two.** `Probation` is the band where the
  policy works well enough to keep running under extra scrutiny
  but not well enough to ship. Explicitly banding it beats
  "roughly okay".
- **Sim→real gap band stated.** The expected gap (sim 0.87 → real
  0.72) is the contract. A real of 0.70 is within band; 0.55 is
  not. Without this band, every surprise is an argument.

#### Section F — Failure-mode decomposition on miss

If the real eval does not `Pass`, the contract names which gap is
most consistent with the observed failure and what to investigate:

| Observed failure mode | Most consistent gap | First investigation |
|---|---|---|
| `grasp_miss` rate ≫ sim | Perception delta (camera DR too narrow, lighting out of range) | Rerun real eval with sim-matched lighting, compare |
| `drop_in_place` rate ≫ sim | Friction / finger-pad wear not in DR | Measure finger pads; add to DR table; retrain |
| `timeout` rate ≫ sim | Controller / latency mismatch | Measure observation + actuator latency; add to DR / sysID |
| `collision` | Workspace definition drift (cell changed) | Re-run cell geometry audit |
| All modes up, roughly equally | Policy distribution drift or hardware change | Re-check policy SHA, hardware serials; re-run sim baseline |

Design decision: this is a **decomposition table**, not a
flowchart. A single failure can hit multiple gaps; the table
orders them by prior.

#### Section G — Decisions

| Outcome | Shipping gate | Next action | Owner |
|---|---|---|---|
| `Pass` | Cleared | Promote policy to production tag; monitor with Section I metrics | ML lead |
| `Probation` | Blocked | Investigate per Section F; produce a revised contract with corrective action; re-eval under the revised contract | Joint ML + Robotics |
| `Fail` | Blocked | Roll back deployment (if deployed); open incident; freeze training until root cause identified | Safety lead |

- **`Probation` has a budget.** A policy cannot sit on probation
  indefinitely. Default: 2 weeks; after, re-decide.
- **`Fail` opens an incident.** Policy is treated like a service
  outage: comms channel, status page, rollback plan.

#### Section H — Deliverables

```yaml
deliverables:
  - "real_eval_run_<run_id>.csv (per-episode outcomes)"
  - "real_eval_videos/<run_id>/ (full session recordings)"
  - "sim_baseline_<run_id>.json (same schema as mod-105/exercise-05)"
  - "acceptance_report.md (one page, filled contract)"
  - "signed_contract_<version>.pdf"
  - "post_eval_memo.md (if Probation or Fail)"
```

#### Section I — Post-ship monitoring (if Pass)

```yaml
monitoring:
  success_rate_window: "trailing 100 episodes"
  alert_thresholds:
    warning: "trailing success < 0.80"
    page: "trailing success < 0.72 OR any stop-work trigger"
  dashboard: "<link>"
  on_call: "<rotation>"
  weekly_review:
    attendees: ["ML lead", "Robotics lead"]
    agenda:
      - trailing success rate
      - failure-mode breakdown drift
      - hardware wear report
```

Design decisions:

- **The contract does not end at ship.** The monitoring thresholds
  mirror the acceptance thresholds — a trailing 0.72 is the same
  bar as the eval bound.
- **Weekly review has an agenda.** Operations silently catch
  policy drift; weekly cadence catches it before it becomes an
  incident.

### 2.2 Worked example (filled contract)

Below is the contract filled out for the example task. It is the
reference artifact the rubric compares against.

```yaml
contract_id: sim2real-pnp-cube-2026_11
version: 1.0
task_family: "pick-and-place"
task_variant: "5 cm cube on 0.8 m x 0.4 m varnished tabletop, parallel-jaw gripper"
policy:
  name: "pi_pnp_v3.2.1"
  sha: "ab1234..."       # <-- real SHA at commit time
  training_sim: "Isaac Lab 1.x.x; DR narrowed from sysID posterior sysid_2026_11.json"
  recipe: "mod-105/exercise-02 (sysID + residual) + mod-105/exercise-04 (massive parallel)"
hardware:
  robot: "Franka Emika Panda, s/n ..."
  camera: "Intel RealSense D435i, s/n ..."
  cell: "cell-03; see cell-03_photo_2026_11_01.jpg"
signoff:
  ml_lead: "A. Example"
  robotics_lead: "B. Example"
  safety_lead: "C. Example"
  date_signed: "2026-11-15"

success_predicate:
  natural_language: >
    "The cube is placed inside the 10 cm × 10 cm goal square with
    the gripper fully opened and the robot returned to its home
    pose, within 20 seconds of episode start."
  machine_checkable: >
    in_bbox(cube_xy, goal_bbox) AND gripper_open AND joint_angles ~ home
    AND episode_duration_s < 20.0
  observation_source:
    cube_pose: "overhead 4-tag ArUco board; wrist camera is a sanity cross-check only"
    gripper_state: "gripper driver /gripper/state"
    robot_pose: "/joint_states (home tolerance 0.5 deg per joint)"

sim_baseline:
  executed: true
  run_id: "isaac_lab_run_2026_11_12_abc"
  success_rate: 0.87
  wilson_95ci: [0.828, 0.902]
  n_episodes: 300
  dr_protocol: "mod-105/exercise-01 full DR table v1.4"
  seeds: [0, 1, 2, 3, 4]
  mean_time_to_success_s: 9.2
  failure_mode_breakdown:
    grasp_miss: 0.08
    drop_in_place: 0.03
    timeout: 0.02

real_protocol:
  n_episodes: 100
  n_sessions: 4
  reset_procedure: "see contract-D1.csv; 10 fiducial positions, cycled"
  cell_state:
    lighting: "650 ± 50 lux at table surface (overhead LED only; blinds drawn)"
    temperature_c: "20 ± 3"
    distractors: "none within 40 cm of target"
  stop_work_triggers:
    - "any collision with cell"
    - "grip force > 20 N on load cell"
    - "cube off table"
    - "joint trajectory leaves safe workspace envelope"
  counting:
    primary_counter: "D. Example"
    cross_check: "video review by E. Example"
    adjudication: "F. Example if disagreement"
  logging: "90 days"

acceptance:
  target_success_rate: 0.80
  wilson_95ci_lower_bound: 0.72
  sim_real_gap_band:
    accepted_gap_percentage_points: 15
    rationale: >
      Sim point rate 0.87; expected real drop 10–15 pp from
      perception delta (lighting/background outside DR) and
      finger-pad friction drift (not fully captured by sysID).
  rules:
    Pass: "lower CI ≥ 0.72 AND no stop-work triggered AND no failure mode > 0.10"
    Probation: "lower CI in [0.60, 0.72) OR one failure mode in [0.10, 0.15]"
    Fail: "lower CI < 0.60 OR any stop-work triggered OR any failure mode > 0.15"

decisions:
  Pass:
    gate: "clear"
    next_action: "promote policy to production tag"
    owner: "ML lead"
  Probation:
    gate: "block"
    next_action: "investigate per failure-mode table; revised contract within 2 weeks"
    owner: "ML + Robotics"
  Fail:
    gate: "block"
    next_action: "rollback; open incident"
    owner: "Safety lead"

deliverables:
  - "real_eval_pnp_2026_11_15.csv"
  - "real_eval_pnp_2026_11_15_videos/"
  - "sim_baseline_isaac_lab_run_2026_11_12_abc.json"
  - "acceptance_report_pnp_2026_11_15.md"
  - "signed_contract_sim2real_pnp_cube_2026_11_v1.pdf"

monitoring:
  success_rate_window: "trailing 100 episodes"
  alert_thresholds:
    warning: 0.80
    page: 0.72
  dashboard: "grafana.internal/d/pnp-pickup"
  on_call: "<rotation>"
  weekly_review:
    agenda: ["trailing SR", "failure-mode drift", "finger-pad wear"]
```

### 2.3 Post-eval memo template

Produced only if outcome is `Probation` or `Fail`. One page:

```markdown
# Post-Eval Memo — <contract_id>

## Outcome
`Probation` | `Fail`

## Observed vs predicted
- Sim point rate: X (CI [a, b])
- Real point rate: Y (CI [c, d])
- Sim-real gap: Z pp (contract allowed up to K pp)

## Failure-mode decomposition
| Mode | Sim | Real | Delta | Gap most consistent with |
| ...  | ... | ...  | ...   | ...                      |

## Diagnoses pursued
- <ordered by prior from the decomposition table>

## Corrective action
- <narrowed DR / extended sysID / hardware recalibration / ...>

## Next contract version
- <contract_id>-v<N+1>; target eval date <YYYY-MM-DD>
```

### 2.4 Review workflow

1. Draft contract (ML lead) at least **1 week before** the
   intended real eval date. Fill Sections A, B, D, E, G, H, I.
2. Sim baseline run (Section C) finishes **before** signoff;
   results fill the sim_baseline block.
3. Robotics lead reviews Section D for executability; Safety
   lead reviews stop-work triggers; both sign off.
4. ML lead signs off last.
5. Real eval executes under the signed contract; **no edits** to
   the contract during the eval.
6. Deliverables (Section H) committed to the eval repo; acceptance
   report filled; outcome recorded.
7. If `Pass`, policy is promoted; monitoring per Section I begins.
8. If `Probation` or `Fail`, post-eval memo (Section 2.3) and
   next contract version.

## 3. Validation steps

1. **Contract completeness.** Every one of Sections A–I is
   populated for the worked example. A CI script greps for
   `TODO`, `???`, or empty fields; no hits.
2. **Pre-commitment check.** The signoff date is **before** the
   first real episode's timestamp; otherwise the contract is
   invalid.
3. **Independent counting.** The policy's own output does not
   count successes; the predicate's `observation_source` lists
   an independent sensor for each field.
4. **Machine-checkable predicate is executable.** A small Python
   evaluator runs the predicate against a mock trajectory and
   returns the expected boolean.
5. **CI (Wilson) is computed from the numbers.** Reproduce the
   reported `wilson_95ci` from `n` and `k`.
6. **Stop-work triggers cross-checked against the safety SOP.**
   Any trigger in the contract exists in the cell's safety SOP;
   any safety-SOP trigger that applies to this task is in the
   contract.
7. **Thresholds are inside the sim→real gap rationale.** The
   acceptance band is justified against the sim baseline + gap
   rationale, not pulled from thin air.
8. **Failure-mode decomposition applied.** Pick one failure mode;
   the contract's Section F names at least one specific
   investigation action.
9. **Monitoring thresholds match acceptance thresholds.** The
   paging threshold is not stricter than the acceptance lower
   bound; the warning is at the target point rate.
10. **Signoff set includes ML, Robotics, and Safety.**

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All nine sections (A–I) populated for worked example | ≥ 2 missing | 1 missing | All present |
| Success predicate has both natural-language and machine-checkable form, with independent sensor per field | Natural only | Both forms but same sensor as policy | Both + independent sensor per field |
| Sim baseline reported with Wilson 95% CI and per-mode failure breakdown | Point only | CI, no modes | CI + per-mode breakdown |
| Real protocol specifies sessions, reset procedure, cell state, stop-work triggers, counting method, logging retention | Narrative only | Some fields | All six fields |
| Acceptance band is lower-CI, not point rate; threshold committed before any real episode | Point rate | Lower CI, committed after | Lower CI, dated signoff before eval |
| Decision rules are three-tier (Pass / Probation / Fail) with owner and next action per | Two-tier | Three-tier, missing owner | Three-tier, owner + next action per |
| Sim→real gap rationale states expected gap and permissible band | No gap stated | Gap stated, no rationale | Gap + rationale tying to specific sources |
| Monitoring thresholds mirror acceptance thresholds and name on-call + dashboard | No monitoring | Monitoring, no mapping | Monitoring, mirrored, on-call + dashboard |

**Pass threshold:** 12 / 16, with **no 0** on pre-commitment,
independent-sensor, or three-tier-decision rows.

## 5. Common mistakes

- **Threshold set after the results are in.** Inadmissible. The
  contract date must precede the real eval start.
- **Point rate as the acceptance metric.** With 100 episodes, a
  policy at true 0.80 will score below 0.80 about half the time.
  The lower bound of a Wilson 95% CI is the honest test.
- **Policy's own vision counts successes.** Self-referential.
  Measure success with an independent sensor.
- **"Approximately 100 trials." "Lots of resets." "Varied lighting."**
  Reject. The protocol is precise or it is noise.
- **Only two decision outcomes.** `Pass` and `Fail` forces false
  decisions on borderline results. `Probation` is the intellectual
  honesty tier.
- **No sim→real gap rationale.** Any surprise triggers an
  argument. State the expected gap and why; make surprises
  diagnosable.
- **Missing failure-mode decomposition.** "We failed 30 %" is
  not actionable. Decompose by mode so investigation has a
  starting point.
- **No stop-work authority on the operator.** The operator must
  be able to stop the eval without manager approval if a trigger
  fires. Safety-signoff item.
- **No cross-check on counting.** One counter + no video review
  = inadmissible for adversarial reviews.
- **Short logging retention.** 90 days is defensible; 7 days is
  not. If the incident surfaces in week 2, you want the video.
- **Monitoring thresholds laxer than acceptance.** Policy ships
  at 0.72 lower CI but alerts only at 0.50 success. The window
  between "accepted" and "actionable in production" is lost
  cycles. Keep the thresholds mirrored.
- **Contract edits during eval.** Any edit after signoff
  invalidates the contract; start a new version.
- **Policy SHA not pinned.** A silent retrain between signoff
  and eval is a different policy. The SHA column is mandatory.
- **Cell photo not attached.** The cell state drifts; six months
  later the "same cell" is unrecognizable. Photo the cell at
  signoff.
- **Treating the contract as paperwork.** The contract is the
  decision function. If it is written and ignored, the decision
  is made by the loudest voice in the room. Train the team to
  consult it.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** The
  Govern/Map/Measure/Manage decomposition the contract
  implements; the acceptance band + monitoring is the Measure +
  Manage artifact. <https://www.nist.gov/itl/ai-risk-management-framework>
- **ISO/IEC 22989:2022 and ISO/IEC 23894:2023.** AI terminology
  and AI risk management; cited for vocabulary alignment where
  the contract uses "risk", "stakeholder", "evaluation".
  <https://www.iso.org/standard/74296.html>
  <https://www.iso.org/standard/77304.html>
- **OWASP ML Top 10 — ML04, ML05, ML09.** The contract's
  logging-and-reporting discipline is the mitigation surface for
  model-theft, membership-inference, and output-integrity risks
  on deployed robotic policies.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation-under-adversarial-conditions
  discipline; the contract's "stop-work triggers" and
  "independent-sensor counting" tie to ATLAS reconnaissance /
  model-evasion test patterns. <https://atlas.mitre.org/>
- **Wilson, Probable Inference, the Law of Succession, and
  Statistical Inference (JASA 1927).** The Wilson 95% CI used
  for the acceptance lower bound; prefer over Wald for small-n
  or extreme-rate contexts common in robotic evaluation.
  <https://doi.org/10.2307/2276774>
- **IEC 61508 / IEC 62061 / ISO 10218 (industrial robot safety
  standards).** Context for the Safety signoff and the
  stop-work authority structure. (Verify the specific clause
  against the cell's regulatory scope before citing in a shipped
  contract.)
- **Agha et al. and Fan et al., evaluation-protocol literature
  on robot learning.** The "per-episode independent counting
  with video cross-check" convention — practitioners should
  verify the specific protocol choices match their local
  robotics-ML team's norms. (No single canonical evaluation-protocol
  paper dominates robot-learning practice; teams typically ratify a
  local SOP that composes per-episode independent counting with video
  cross-check and a safety-abort policy.)
- **mod-105/exercise-01 (DR table), mod-105/exercise-02 (sysID +
  residual), mod-105/exercise-04 (massive parallel), mod-105/
  exercise-05 (benchmark sweep).** The contract composes outputs
  from the four preceding exercises; its sim_baseline block is
  the direct consumer of the benchmark sweep's schema.
