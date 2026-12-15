# exercise-04: ALOHA Unleashed Scaled-IL Walkthrough — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-04-aloha-unleashed-scaled-il-walkthrough.md`
> Exercise type: design walkthrough (reading + planning a scaled-IL program) with grading rubric

## 1. Solution overview

**ALOHA Unleashed** (Zhao et al., CoRL 2024) is the demonstration that
dexterous bimanual manipulation is unlocked by *scaling* standard
imitation learning — more demos, more operators, a larger Transformer
denoiser with a diffusion head, and a single recipe across many
tasks — rather than by inventing a new algorithm. The paper's
contribution to practitioners is less an architecture and more a
**program design**: how to run a data collection + training +
evaluation loop that keeps per-task success rates rising as you add
operators, hours, and tasks.

The exercise asks the learner to **walk the Unleashed program on
paper** — not to retrain a 26k-episode policy from scratch, which is
out of scope for a classroom — and produce three artifacts:

1. A **scaled-IL program plan** covering tasks, demonstration
   budget, operator roster, data QA gates, training runs, and
   evaluation protocol.
2. A **scaling-curve hypothesis** for the chosen task family: how
   the team expects success rate to rise with episodes per task,
   what the shape of the curve should look like, and what the
   budget trip-wires are.
3. A **failure-mode and governance review** aligned to NIST AI RMF,
   covering operator variance, data contamination, and the
   deployment-time risk surface.

The grader cares about four things:

1. **The plan is executable.** Numbers of episodes, operators, hours,
   GPUs, days are specified; owners are named; gates are concrete.
2. **Scaling is defended with a hypothesis, not a wish.** The
   scaling curve is sketched with an explicit stopping rule ("we
   stop at 1 500 demos/task if success rate has not crossed 70 %").
3. **Operator variance is treated as a first-class signal.** Multiple
   operators per task, operator-ID logged, per-operator rollout
   splits reported.
4. **Governance is present.** AI-RMF-aligned risk register,
   OWASP-ML02 data-poisoning posture, ATLAS-aligned eval-under-shift.

The example task family used throughout is **"deformable food
manipulation on a kitchen counter"** (e.g., scoop-rice, pour-cereal,
pick-sliced-apple) — the task family where the Unleashed paper
reports the largest absolute gains over single-task ACT baselines.
It is also the family where operator variance is highest, so it is
the right vehicle to stress the governance rows of the plan.

Normative references drawn on below:

- **Zhao et al. — ALOHA Unleashed: A Simple Recipe for Robot
  Dexterity (CoRL 2024).** The paper. Defines the recipe:
  Transformer diffusion-policy head, >25 000 teleop episodes
  collected by a team of operators, a shared policy across ~5
  highly dexterous tasks. <https://arxiv.org/abs/2410.13126>
- **Google DeepMind ALOHA Unleashed project page.** Reference for
  the high-level program description used in Section 2.
  <https://aloha-unleashed.github.io/>
- **ACT + ALOHA baseline (Exercise 02 of this module; Zhao et al.
  RSS 2023).** The pre-scaling baseline to which Unleashed is
  compared. <https://arxiv.org/abs/2304.13705>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** The
  program-design framework used in Section 2.5.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning, ML05 Model Theft, ML09
  Output Integrity.** The data-pipeline and deployment risk
  surface. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The failure-mode-and-eval-under-shift framing
  used in Section 2.6. <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 Program plan — the top-of-page document

The deliverable is a committed `program.md`. The top-of-page table
is what a program manager reviews.

| Field | Value |
|---|---|
| Program codename | `unleashed-kitchen-v1` |
| Task family | Deformable-food on a 90×60 cm kitchen counter |
| Target tasks | `scoop-rice`, `pour-cereal`, `slice-apple-pickup` |
| Policy class | Transformer-encoder diffusion-policy head (per Unleashed) |
| Hardware | 2× ALOHA stations (6-DOF bimanual, 4 cameras) |
| Operator roster | 6 operators (4 primary, 2 reserve) |
| Episodes per task (target) | 1 500 (per Unleashed scaling notes; see Section 2.3) |
| Episodes per task (gate) | 400 (first evaluation gate) |
| Total demo budget | 4 500 episodes |
| Episode duration | 10–30 s each; expected ~20 s mean |
| Collection calendar | 10 weeks, Mon–Fri, 2× 2 h sessions/day/station |
| Training compute | 8× H100-80GB, 7 days per full run, 3 runs planned |
| Evaluation cadence | At each gate (400, 800, 1 500 eps/task) |
| Evaluation trials/task | 50, split equally across 5 scenes and 6 operators' demonstration contexts |
| Deployment surface | In-lab only; no customer exposure for v1 |
| Owners | Data: A. Data: B. Training: C. Eval: D. Governance: E. |

### 2.2 Data plan — operator-level discipline

The core differentiator of Unleashed is *operator diversity* and
*data QA*, not more hours per operator. The plan specifies:

- **Operator onboarding.** 2-hour calibration session: each
  operator performs a reference trajectory (`scoop-rice-reference`)
  and is scored on completion time and success. Failures loop back
  to training. The score is logged in the operator profile.
- **Per-session metadata.** Every HDF5 episode carries
  `operator_id`, `station_id`, `session_id`, `lighting_label`,
  `object_set_id`, and `calibration_sha` as attributes.
- **Audio commentary.** Each episode records a 5-second operator
  annotation (success / notable reason for stopping) as a sidecar
  WAV. Accelerates triage.
- **Daily QA gate.** A labeler (rotating among operators) reviews
  20 % of the day's episodes and flags poor-quality ones (frozen
  streams, operator fumble, jerk > threshold). Flagged episodes
  are *quarantined*, not deleted — they feed a separate "robust
  training" dataset and a "what went wrong" post-mortem.
- **Weekly batch sign-off.** The data owner publishes a weekly
  manifest (`MANIFEST.sha256`) and tags the dataset as
  `week-NN-signed`. No weekly batch is used in training until
  signed.
- **Per-task episode counts dashboard.** Daily update. Gates fire
  automatically.

Design decisions:

- **Operator rotation across tasks.** Each operator must complete
  at least 50 episodes of each task before a gate. This prevents
  "one operator dominates one task" bias.
- **Quarantine, don't delete.** Deleted episodes cannot be
  retrospectively re-included if a QA mistake is found; quarantine
  preserves the data lineage.
- **Dataset signing per week.** OWASP ML02 mitigation: a signed
  batch makes silent modification by a compromised operator rig
  detectable at training time.
- **Reference trajectory re-score at month boundaries.** Operator
  drift is real; the monthly re-score catches it.

### 2.3 Scaling-curve hypothesis

The Unleashed paper reports, for the full 26k-episode multitask
run, roughly 80–97 % success on 5 tasks that an earlier single-task
ACT baseline failed on. The classroom-scale hypothesis takes the
same shape but at ~1/10 the budget:

| Episodes/task | Hypothesized success rate | Decision |
|---|---|---|
| 0–200 | < 10 % | Expected noise; no early stop |
| 400 (gate 1) | 30–50 % | If below 20 %, inspect data QA before continuing |
| 800 (gate 2) | 55–70 % | If below 40 %, re-score operators |
| 1 500 (gate 3) | 70–85 % | Target; if below 60 %, re-run with 2× augmentation or extend to 2 500 eps/task |
| 2 500 (stretch) | 80–90 % | Only triggered if gate 3 missed |

Design decisions:

- **Gates, not a single number.** Scaling curves are supposed to
  look like S-curves. Multiple gates let the team catch
  mis-calibration (bad hyperparam, data QA failure) before
  spending the entire budget.
- **Explicit stopping rule.** "Stop at 1 500 if success is above
  70 %" is the pre-committed decision; adding budget past that
  needs a written justification.
- **Expected "early noise" below 200 eps/task.** Prevents the "it's
  not working after 50 demos, let's abandon" failure mode.

### 2.4 Training plan

Unleashed uses one shared Transformer diffusion-policy head across
tasks, conditioned on image and proprioception. For the classroom
scale, the plan is:

- **Policy.** Transformer encoder (per Unleashed), diffusion head
  (per Exercise 03) with DDPM-100 training / DDIM-10 inference.
- **Multi-task conditioning.** Task ID as a learned embedding added
  to the conditioning tokens. Tasks are not language-conditioned in
  v1 (language conditioning is a later program extension).
- **Image encoder.** Shared ResNet-18 across cameras and tasks;
  the Unleashed paper uses a ViT variant, acceptable deviation at
  classroom scale.
- **Horizon / chunk.** `horizon=24`, `n_action_steps=16`,
  `n_obs_steps=2` — longer than PushT because food manipulation
  has longer coordinated-maneuver primitives.
- **Optimizer.** AdamW lr=1e-4, wd=1e-6, 1 000-step warmup, cosine
  schedule.
- **EMA.** 0.9999.
- **Batch size.** 128 across 8 H100s with gradient accumulation if
  memory-limited.
- **Training steps.** 300 000 per run.
- **Three runs.** (a) 400 eps/task, (b) 800 eps/task, (c) 1 500
  eps/task — rerun on each gate's accumulated data; do not
  fine-tune, retrain from scratch. Reason: comparing scaling-curve
  points is only fair if the training recipe is identical.

### 2.5 Evaluation plan

Per task, per gate:

1. **Evaluation set.** 5 scenes × 6 operator-provided
   demonstration contexts × 2 noise seeds = 60 planned trials;
   drop 10 as calibration buffer, report on 50.
2. **Scene definition.** Each scene is a pre-committed physical
   arrangement photographed and labeled; variations between trials
   are the *stochastic* resets, not scene identity.
3. **Operator-provided contexts.** For "scoop-rice", each operator
   picks a rice color/viscosity they trained on; the eval tests
   whether the policy handles each operator's personal
   preference.
4. **Scoring.** Human rater on video with task-specific rubric:
   success (binary), completion time, "would you hand-verify it"
   (3-level).
5. **Report.** Success rate + Wilson 95 % CI per task + per
   operator-context split; the latter is the operator-variance
   proxy.

Design decisions:

- **Per-operator split in the report.** If success varies 90 % →
  40 % across operators' contexts, the policy is over-fitting
  to one operator's distribution. This is the scaling program's
  single most important diagnostic.
- **Human rater, not scripted success predicate.** Food
  manipulation success is a judgement call; scripted predicates
  mis-classify edge cases.
- **Fixed scenes across gates.** Comparing gates is only fair if
  the eval is identical.
- **Wilson CI, not Gaussian.** Success rates near 1 or 0 break
  Gaussian intervals.

### 2.6 Governance / risk register (AI RMF alignment)

| RMF function | Risk | Mitigation | Owner |
|---|---|---|---|
| Govern | Program drifts from paper recipe over 10 weeks | Weekly recipe-vs-plan diff signed by `C` | C |
| Map | Deformable-food tasks are high-stakes food safety if deployed | v1 scoped to in-lab; customer deployment requires separate RMF review | E |
| Map | Operator demographic bias (only right-handed, only 25–35 age) | Operator roster diversified at onboarding; recorded in profile | A |
| Measure | Operator variance hides in aggregate numbers | Per-operator eval split mandatory (Section 2.5) | D |
| Measure | Scaling curve miscalibrated → budget runs out before gate 3 | Pre-committed gates (Section 2.3); budget held in reserve for gate-3 extension | A + C |
| Manage | Data-pipeline compromise (operator rig malware, OWASP ML02) | Weekly signed manifest; station image hashing; no third-party plug-ins on rig | A |
| Manage | Model exfiltration via checkpoint leak (OWASP ML05) | Checkpoints stored in a signed artifact bucket; weights not shipped to operator stations | C |
| Manage | Output integrity in demo rollouts (OWASP ML09) | Policy outputs logged with input hash; deviation from log is a pager alert | D |
| Measure | Eval-under-shift (MITRE ATLAS) — real-world rice differs from lab | At each gate, eval includes 1 "shifted" scene (different lighting, different rice brand) scored separately | D |

This table is the artifact that the program's governance review
expects. It is not a theoretical appendix; it is the operating
plan.

### 2.7 One-page scaling report (per gate)

At each gate, the committed `gate-N.md` carries:

- Gate ID, date, data manifest SHA.
- Trained checkpoint SHA + training command line + wall-clock.
- Per-task, per-operator-context success-rate table with Wilson
  CIs.
- Single scaling-curve plot across gates to date.
- Failure-mode table (classified: policy / data / hardware /
  operator).
- Decision (go / iterate / stop).

## 3. Validation steps

(For the program plan itself; retraining Unleashed is out of scope.)

1. **Numbers in Section 2.1 are internally consistent.** 4 primary
   operators × 2 sessions/day × 10 weeks × 25 % of hours spent
   collecting at ~20-s/episode yields the 4 500-episode budget
   (within ±10 %).
2. **Data-plan artifacts named.** Operator profile schema,
   per-episode metadata schema, weekly manifest format, QA-flag
   schema are each defined (even if only as a one-paragraph spec).
3. **Scaling gates are pre-committed.** Section 2.3 is signed by
   the training and governance owners before the first byte of
   data is collected.
4. **Training command and recipe are pinned.** Section 2.4 lists
   the exact LeRobot / Unleashed-reference commit that will be
   used; weekly recipe audits reference it.
5. **Evaluation protocol defines scenes, rater, scoring, N.**
   Section 2.5 is specific enough that two independent raters
   score the same video within ±1 on the 3-level rubric.
6. **Risk register fully populated.** All 9 rows of the AI-RMF
   table in Section 2.6 have an owner and a mitigation.
7. **Gate report template committed.** `gate-N.md` template lives
   in the program repo so each gate is reported identically.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Program plan names tasks, operators, episode budget, calendar, compute | Any missing | All present but inconsistent | All present and internally consistent |
| Per-episode metadata schema includes operator_id, station_id, session_id, lighting, object set, calibration SHA | Any missing | Most present | All present + weekly manifest hashing |
| Scaling-curve hypothesis with gates and stopping rules | Absent | Target number only | Gates + stopping rules + "expected noise" region |
| Multi-operator diversity (≥ 4 operators, operator rotation) | ≤ 2 operators | 4 operators, no rotation | ≥ 4 operators with rotation rule |
| Per-operator eval split in the report | Aggregate only | Mentioned, no table | Table + Wilson CIs |
| AI-RMF risk register with Govern/Map/Measure/Manage rows | Absent | Partial | All functions have ≥ 1 row with owner |
| OWASP ML02 mitigation (signed dataset manifest, operator rig hygiene) | Absent | Mentioned | Signed manifest + rig hygiene policy |
| Training recipe pinned to a specific commit/version | Not pinned | Pinned but no audit | Pinned + weekly audit |
| Gate reports have a decision bound to the outcome | Absent | "We did a thing" | Go/iterate/stop with evidence |

**Pass threshold:** 12 / 18, with **no 0** on the scaling-gates,
per-operator-split, or AI-RMF-register rows.

## 5. Common mistakes

- **Treating "more data" as the whole plan.** The paper's lesson is
  that *per-operator diversity + QA discipline + a pre-committed
  curve* matters as much as raw volume. A plan with 10k episodes
  from one operator will under-perform a plan with 2k from six.
- **Deleting flagged episodes.** Quarantine, don't delete;
  otherwise you cannot reconstruct the lineage when a gate
  under-performs.
- **No per-operator eval split.** The single most common way for a
  scaling program to lie to itself.
- **Fine-tuning between gates.** The comparison between gates is
  only informative if the recipe is identical; retrain from
  scratch.
- **Gaussian CI on success rates near 1 or 0.** Use Wilson.
- **Un-pinned training recipe.** Program-level reproducibility
  collapses; week-6 "gate 2" numbers are not comparable to week-10
  "gate 3" numbers.
- **No stopping rule.** The team spends the entire budget before
  noticing the curve has plateaued.
- **"Operator diversity" that does not actually diversify.** If all
  6 operators were trained by the same lead on the same day, their
  demos cluster. Diversity requires onboarding variance; log it.
- **No governance review until deployment.** AI RMF is a
  training-time discipline, not a deployment-time checklist.
- **Risk register with no owners.** Unowned risks drift into
  nobody's problem.
- **OWASP-ML02 ignored because "the operators are our own team".**
  Insider mistakes count; a mis-configured rig can silently inject
  garbage. The manifest is cheap.
- **No weekly recipe audit.** Hyperparameters drift.
- **Evaluating with scripted success predicates on food tasks.**
  Food is judgement-call territory; use a human rater with a
  rubric.
- **Reporting "97 % success" from Unleashed as if it is an
  achievable classroom target.** The paper is on 26k episodes with
  a trained operator team; classroom scale realistically targets
  70–85 %.
- **Shifting the eval scenes between gates.** Then the "scaling
  curve" conflates scaling with eval-difficulty change.

## 6. References

- **Zhao et al. — ALOHA Unleashed: A Simple Recipe for Robot
  Dexterity (CoRL 2024).** The reference paper; recipe cited in
  Sections 2.4 and 2.5. <https://arxiv.org/abs/2410.13126>
- **ALOHA Unleashed project page.** High-level program
  description, task list, result summary.
  <https://aloha-unleashed.github.io/>
- **Zhao, Kumar, Levine, Finn — ACT + ALOHA (RSS 2023).** The
  baseline Unleashed is compared against; the recipe-table layout
  in Exercise 02 of this module.
  <https://arxiv.org/abs/2304.13705>
- **LeRobot project.** Practitioner implementations of ACT and
  Diffusion Policy that the program plan's training rows reference.
  <https://github.com/huggingface/lerobot>
- **NIST AI Risk Management Framework (AI RMF 1.0).** Govern, Map,
  Measure, Manage functions anchor the governance table in
  Section 2.6. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02, ML05, ML09.**
  Data poisoning, model theft, output integrity; cited row-by-row
  in Section 2.6. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing used in the Measure
  row of Section 2.6 and the "shifted scene" gate protocol.
  <https://atlas.mitre.org/>
