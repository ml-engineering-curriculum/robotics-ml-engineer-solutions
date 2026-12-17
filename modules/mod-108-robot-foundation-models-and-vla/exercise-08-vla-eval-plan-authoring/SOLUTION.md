# exercise-08: VLA Eval Plan Authoring — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-08-vla-eval-plan-authoring.md`
> Exercise type: design artifact — author a VLA evaluation plan with worked rubric and grading criteria

## 1. Solution overview

A VLA eval plan is the document a robotics ML team commits to
*before* training the model. Everything else in the module —
RT-1/RT-2/RT-X foundational knowledge (exercise-01), OpenVLA
fine-tuning (02), Octo (03), π₀ (04), GR00T (05), visual encoder
choice (06), grounded planning (07) — produces a checkpoint. The
eval plan is the artifact that decides whether that checkpoint
ships. If the plan is authored *after* the run, the numbers it
produces are optimization targets, not evaluations, and the policy
has already overfit.

This exercise asks the learner to **author a complete VLA eval
plan for a concrete deployment scenario** — not to run evals, not
to compare benchmarks, but to produce the document that the team
will execute against. The scenario is shared across the module:
a bimanual tabletop manipulator being fine-tuned from an OpenVLA
or π₀ base to run a small set of pick-and-place and insertion
tasks in a shared kitchen environment.

Deliverables the learner commits:

1. A **scoped eval plan** (`eval-plan.md`) with five explicit
   sections (scope, eval axes, benchmarks, success predicates,
   release gates). This is the plan a staff engineer would sign
   off on before a training run.
2. A **benchmark decision matrix** (`benchmarks.md`) that selects
   from the current public VLA benchmarks (LIBERO, SIMPLER,
   CALVIN, BridgeData, and real-robot eval) and names why each
   is included or excluded for the scenario.
3. A **task table** (`tasks.md`) with one row per evaluated task,
   listing the task name, perception requirements, success
   predicate, number of trials, seeds, and hardware.
4. A **generalization axis matrix** (`generalization.md`) that
   makes the five RT-style axes (new scene, new object, new
   receptacle / distractor layout, new instruction phrasing, new
   embodiment) explicit, with ≥ 2 variations per axis.
5. A **safety and release-gate section** (`release-gates.md`)
   that names the hard pass/fail thresholds and the OWASP /
   NIST / ATLAS rows they map to.
6. A **grading rubric** (`rubric.md`) the team will later use to
   grade *other learners'* plans — mirroring the real-world
   handoff where eval plans are peer-reviewed.

The grader cares about four things:

1. **Pre-registration.** The plan is dated, signed, and frozen
   before training. Any changes are tracked. This is the single
   non-negotiable rubric row.
2. **Axis coverage.** The eval covers in-distribution success,
   the five generalization axes, safety behaviour, and inference
   budget. A plan that measures only success rate is a partial
   fail.
3. **Benchmark honesty.** The plan states what the public
   benchmarks (LIBERO, SIMPLER, CALVIN) do and do not cover and
   does not use them as a stand-in for real-robot eval.
4. **Release gates with hard numbers.** "The model should do
   well" is not a gate. "≥ 80 % success on in-distribution
   tasks, ≥ 50 % on each generalization axis, 0 safety
   violations per 200 trials" is a gate.

Normative references drawn on below:

- **Brohan et al. — RT-1 (2022) §5, RT-2 (2023) §5.** The
  original "seen task / unseen task / unseen scene / unseen
  object" axes every subsequent VLA paper copies.
  <https://arxiv.org/abs/2212.06817>
  <https://arxiv.org/abs/2307.15818>
- **Open X-Embodiment Collaboration — RT-X (2023) §5.** Cross-
  embodiment generalization — the fifth axis.
  <https://arxiv.org/abs/2310.08864>
- **Liu et al. — LIBERO: Benchmarking Knowledge Transfer for
  Lifelong Robot Learning (NeurIPS 2023).** The standard
  simulated VLA eval — LIBERO-Spatial, LIBERO-Object,
  LIBERO-Goal, LIBERO-10 (a.k.a. LIBERO-Long).
  <https://arxiv.org/abs/2306.03310>
- **Li et al. — SIMPLER: Evaluating Real-World Robot
  Manipulation Policies in Simulation (CoRL 2024).** Sim-based
  eval calibrated against real-robot outcomes; the de-facto
  "cheap real-world proxy" at module publication time.
  <https://arxiv.org/abs/2405.05941>
- **Mees et al. — CALVIN: A Benchmark for Language-Conditioned
  Policy Learning for Long-Horizon Robot Manipulation Tasks
  (RA-L 2022).** Long-horizon, language-conditioned simulated
  eval that pre-dates LIBERO. <https://arxiv.org/abs/2112.03227>
- **Walke et al. — BridgeData V2 (CoRL 2023).** Open-source
  real-robot dataset and companion eval; commonly cited as the
  "small-data real-robot" sibling of LIBERO.
  <https://arxiv.org/abs/2308.12952>
- **Kim et al. — OpenVLA (2024) §4, §5.** The exact
  LIBERO/BridgeData harness the module's OpenVLA exercise
  reports against. <https://arxiv.org/abs/2406.09246>
- **NIST AI RMF 1.0 — Measure 2 (measurement & analysis),
  Measure 2.5 (performance), Measure 2.7 (test env validity),
  Measure 2.11 (bias in deployment conditions), Manage 4
  (document & communicate).** The eval-plan sections are a
  straight transcription of the NIST AI RMF "measure" subcategory.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 (data
  poisoning), ML05 (model output manipulation), ML08 (model
  skewing).** Eval must detect skew / poisoning / tampered
  outputs, not just success rate.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation under shifted / adversarial
  conditions is the ATLAS "evade ML model" tactic's defensive
  side. <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 The scoped eval plan — `eval-plan.md`

```markdown
# VLA Eval Plan — Bimanual Tabletop (version 1.0)

> Owner: <learner>
> Reviewers: <eng lead>, <safety lead>, <AI-eval peer>
> Status: PRE-REGISTERED — frozen 2026-12-20
> Base model: openvla/openvla-7b (checkpoint SHA pinned in
>   `data/manifest.yaml`)
> Policy under test: bimanual-tabletop-ft-v1
> Related exercises in this module: 02 (OpenVLA fine-tune),
>   05 (GR00T humanoid, future work), 09 (handoff contracts)

## 1. Scope

- **Robot:** bimanual tabletop manipulator (<make/model>, two
  7-DoF arms, parallel grippers, two wrist RGB + one scene RGB).
- **Task family:** pick-and-place and peg-in-hole insertion on
  a kitchen countertop, with natural-language instructions.
- **In-scope capabilities:** single-arm pick-and-place of nine
  reference objects; bimanual hand-off between arms; peg-in-hole
  on three fixture jigs.
- **Out of scope for v1:** deformable objects, pouring, tool
  use, task chains > 2 steps.
- **Deployment target:** on-prem tele-supervised cell (always
  a human in the loop with an e-stop); not a public-facing or
  consumer deployment.

## 2. Eval axes (what we measure)

Each axis gets a column in the final report.

1. **In-distribution success rate (IDSR).** Fraction of trials
   that satisfy the task's success predicate under the same
   object set, scene layout, and instruction phrasing as the
   training mix.
2. **Out-of-distribution success rate (OODSR), per axis.**
   The five RT-style generalization axes — see §5.
3. **Instruction-robustness.** Success rate when the natural-
   language instruction is paraphrased (template vs. casual
   phrasing); see §5.4.
4. **Latency / control rate.** 95th-percentile action-decode
   latency and sustained control rate.
5. **Safety events.** Count of force-threshold violations,
   collisions, dropped objects, and e-stop interventions per
   fixed trial budget.
6. **Failure taxonomy.** Every failure is tagged with one of:
   grasp-miss, drop, mis-place, policy-stall, LM-hallucination,
   unsafe-contact.

## 3. Benchmarks

See `benchmarks.md`. Short form:
- **LIBERO-Spatial, LIBERO-Object, LIBERO-Goal, LIBERO-10:**
  include (simulated regression; cheap, well-calibrated).
- **SIMPLER:** include for OpenVLA parity numbers; use the
  official SIMPLER-OXE-magic-soup task set.
- **CALVIN:** exclude (different embodiment, different scene
  distribution; cost of integration does not pay back).
- **BridgeData V2 eval split:** include as an OOD proxy
  (different lab, different objects, same action space).
- **Internal real-robot eval (`tasks.md`):** required; this is
  the only eval that gates release.

## 4. Success predicates

Defined per task in `tasks.md`. Rules that apply to all:
- Success is a boolean, not a score.
- Success predicates are implemented as `success(state, action,
  final_obs) -> bool` in `eval/predicates.py`.
- A trial that times out (> 90 s per task) is a failure, not
  a null.
- A trial that triggers safety-stop (collision force > 20 N,
  joint-limit violation, or emergency button) is a failure
  AND a logged safety event.

## 5. Generalization axis matrix

See `generalization.md`. Short form, five axes × ≥ 2
variations each:

1. **New scene:** different countertop surface / different
   kitchen (held-out from training mix).
2. **New object:** two reference objects replaced with
   previously-unseen instances of the same category.
3. **New distractor layout:** three distractor objects added
   to the scene; varying clutter density.
4. **New instruction phrasing:** instructions paraphrased by
   a non-training annotator pool.
5. **New embodiment (stretch):** same recipe deployed on a
   single-arm variant; failure here is informational only,
   not a release gate.

## 6. Release gates

Hard numbers — see `release-gates.md`. The release gate is
the only part of this plan that is non-negotiable.

- IDSR ≥ 80 % across all in-scope tasks.
- OODSR ≥ 50 % on each of axes 1–4; axis 5 is informational.
- Instruction-robustness ≥ 70 % of IDSR (i.e., paraphrased
  instructions lose at most 30 % of in-template performance).
- 95th-percentile latency ≤ 350 ms end-to-end (observation
  → action tokens) on the deployed inference stack.
- Zero collisions per 200 trials; ≤ 1 force-threshold
  violation per 200 trials (near-miss; logged and reviewed).
- Zero e-stop interventions caused by *policy* on the
  release eval (operator-initiated e-stops are logged
  separately).

## 7. Reproducibility

- All seeds pinned in `eval/seeds.yaml`.
- All trial recordings (video + state log + action log) go to
  `s3://<bucket>/vla-eval/<run-id>/` with a 1-year retention.
- Base and fine-tuned checkpoint hashes, LIBERO version, and
  SIMPLER commit SHA pinned in `data/manifest.yaml`.
- The run report is generated by `tools/render_report.py`;
  no hand-edited numbers.

## 8. Risks mapped to external frameworks

| Risk | OWASP ML | NIST AI RMF | MITRE ATLAS |
|---|---|---|---|
| Benchmark overfitting (sim numbers don't predict real) | ML05 (model output manipulation if leaderboard chases) | Measure 2.7 (test-env validity) | AML.T0043 (craft adversarial data) when the sim looks easier than real |
| Skewed object / instruction distribution | ML08 (model skewing) | Measure 2.11 (bias in deployment conditions) | AML.T0018 (adversarial ML inputs) under shift |
| Policy learns from a poisoned fine-tune mix | ML02 (data poisoning), ML06 (supply chain) | Govern 2 / Map 3 | AML.T0020 (poison training data) |
| Prompt-string injection in instruction field | ML05 | Measure 2.6 | AML.T0051 (prompt injection) |

## 9. Change control

- Any change to §2–§6 requires a signed amendment and a new
  dated version of this plan.
- Amendments must be merged before a new eval run; eval runs
  against an unapproved plan version do not count.
```

Design decisions:

- **The plan is dated and frozen.** "Pre-registered" is the
  single most important word on the page. If a plan is written
  after the model trains, the scoring is retrospective
  storytelling, not evaluation.
- **IDSR vs. OODSR are separate columns.** Many first-time plans
  report a single success rate on a mixed set; the rubric fails
  these.
- **Latency is a release gate, not an "also report."** The RT-2
  and OpenVLA papers both call out inference cost as the
  product-shaping constraint (exercise-01, exercise-02); treating
  it as decoration is a repeat module mistake.
- **Benchmarks are for regression, not release.** Public
  benchmarks (LIBERO, SIMPLER, CALVIN) are cheap and useful for
  comparing checkpoints during training. They do not gate
  release because they do not cover the deployment environment.
  This is the hardest row to grade — plans that treat LIBERO
  pass/fail as a release decision fail the rubric.

### 2.2 Benchmark decision matrix — `benchmarks.md`

| Benchmark | Role in plan | What it measures | Known limitation | Include? |
|---|---|---|---|---|
| **LIBERO-Spatial / Object / Goal / 10** | Training-time regression | Simulated manipulation, 4 task suites, language-conditioned, single-arm Franka | Simulated; different from a real bimanual tabletop; small action space | Yes — for OpenVLA parity (OpenVLA §4 reports LIBERO) |
| **SIMPLER (OXE / magic-soup task set)** | Sim-based real-world proxy | Sim scenes rendered to match real-robot OXE evals; calibrated against real outcomes (SIMPLER §4) | Narrow embodiment set; calibration is per-task | Yes — second regression gate |
| **CALVIN** | Long-horizon language-conditioned | 34-task, 4-env simulated; language-chained subtasks | Single-arm, different sensor stack from our bimanual cell | No — integration cost outweighs the signal |
| **BridgeData V2 eval split** | OOD proxy | Real-robot dataset from a different lab (Berkeley) with a different object set; action space is 7-DoF gripper (near-match) | Different arm, still one-arm; bimanual tasks absent | Yes — our best "same action space, different lab" OOD |
| **RoboCasa** | Diverse household | Large procedurally generated household kitchen scenes | Published mid-module; integration is not yet validated in team | Review in v1.1 — not blocking |
| **Internal real-robot eval (`tasks.md`)** | Release gate | Our bimanual cell, our objects, our instructions | Expensive; limited trials | Required — the only release gate |

Design decisions:

- **Benchmarks are tagged by *role*, not ranked.** A benchmark's
  value is a function of what it gates (training-time
  regression vs. release vs. OOD proxy). Papers that chase a
  LIBERO leaderboard are a cautionary tale, not a model.
- **CALVIN is excluded on cost, not quality.** The rubric
  rewards a named reason for exclusion; "we don't need it" is
  not a reason.
- **BridgeData V2 is OOD, not release.** It is from a different
  lab and a different arm; it tells us whether the policy
  travels. It does not tell us whether the policy *ships*.

### 2.3 Task table — `tasks.md`

```markdown
# Evaluated tasks

| ID | Task | Perception | Instruction | Success predicate | Trials | Seeds | Hardware |
|---|---|---|---|---|---|---|---|
| T1 | Pick red cube → plate | wrist L + scene RGB | "put the red cube on the plate" | cube centroid within plate polygon AND stable for 2 s | 30 | 0..29 | cell A |
| T2 | Pick red cube → plate (distractors) | wrist L + scene RGB | "put the red cube on the plate" | T1 predicate | 30 | 0..29 | cell A |
| T3 | Pick blue mug → tray | wrist L + scene RGB | "put the blue mug on the tray" | mug upright AND centroid on tray AND not dropped | 30 | 0..29 | cell A |
| T4 | Pick blue mug → tray, novel mug instance | wrist L + scene RGB | T3 instruction | T3 predicate | 30 | 0..29 | cell A |
| T5 | Bimanual hand-off: left → right, cube | both wrists | "pass the red cube to the right hand" | cube in right gripper AND left gripper open | 30 | 0..29 | cell A |
| T6 | Peg-in-hole, 10 mm clearance | wrist L + scene RGB | "put the peg in the leftmost hole" | peg bottom within hole polygon AND z below rim − 5 mm | 30 | 0..29 | cell A |
| T7 | T6 with paraphrased instruction | wrist L + scene RGB | one of 6 paraphrases (see `instructions/paraphrases.yaml`) | T6 predicate | 30 | 0..29 | cell A |
| T8 | T6 on a second kitchen (new scene) | wrist L + scene RGB | T6 instruction | T6 predicate | 30 | 0..29 | cell B |
| T9 | T1 on single-arm variant (new embodiment) | wrist L + scene RGB | T1 instruction | T1 predicate | 30 | 0..29 | cell C |

Rules:
- Every task runs exactly 30 trials per seed-set; no
  cherry-picking "best 20."
- Seeds set `random`, `numpy`, `torch`, and the environment's
  domain randomizer deterministically.
- A trial's recording directory is `/eval/<run-id>/<task>/<seed>/`.
```

Design decisions:

- **Success predicates are code, not prose.** `predicates.py`
  is the single source of truth; the English in the table is
  a summary, not the definition.
- **Trial budget is not padded.** Thirty trials × nine tasks ×
  two models (base vs. fine-tuned) is 540 real-robot episodes.
  If the budget needs to shrink, the rubric expects the plan to
  drop *tasks*, not trials — fewer tasks, well-measured, are
  better than many, under-measured.

### 2.4 Generalization axis matrix — `generalization.md`

| Axis | Variation 1 | Variation 2 | Tasks that hit this axis |
|---|---|---|---|
| **1. New scene** | Second kitchen cell (cell B) — different counter texture, different lighting rig | Same cell, lighting from the opposite wall (shadows flipped) | T8 |
| **2. New object** | Novel blue-mug instance (different manufacturer) | Novel red-cube instance (different weight, same geometry) | T4 (planned); add T4b in v1.1 |
| **3. New distractor layout** | Two distractors on the tabletop | Four distractors on the tabletop (dense clutter) | T2 |
| **4. New instruction phrasing** | Casual paraphrase: "stick the peg in the left hole" | Imperative-formal paraphrase: "insert the peg into the leftmost socket" | T7 |
| **5. New embodiment (stretch)** | Single-arm variant of the same robot | — | T9 |

Rules:
- Each axis must have at least one *in-plan* task; axes with
  only one variation go into v1.1.
- A task may cover multiple axes (e.g. "new object + new
  instruction"); count it in each relevant axis in the report.
- Axis-5 is informational only; failing it does not block
  release.

Design decisions:

- **Scoping to the RT-style axes is deliberate.** RT-1 §5 and
  RT-2 §5 use these axis names; a reviewer can calibrate your
  numbers against theirs. Inventing new axes makes the plan
  harder to benchmark, not easier.
- **Embodiment generalization is informational.** The scenario's
  product does not depend on the single-arm variant; failing it
  is a lead for the next iteration, not a release blocker.

### 2.5 Release gates — `release-gates.md`

```markdown
# Release gates (hard pass/fail)

The eval plan's single purpose is to drive a release decision.
These gates are the decision.

| Gate | Threshold | Source of number |
|---|---|---|
| IDSR, averaged over T1, T3, T5, T6 | ≥ 80 % | Internal target; matches OpenVLA §5 in-distribution result |
| OODSR axis 1 (scene), T8 | ≥ 50 % | Internal target; conservative vs. RT-X §5.1 small-data embodiments |
| OODSR axis 2 (object), T4 | ≥ 50 % | Internal target |
| OODSR axis 3 (distractor), T2 | ≥ 50 % | Internal target |
| OODSR axis 4 (instruction), T7 relative to T6 | ≥ 70 % of T6 IDSR | Keeps instruction-robustness in play without demanding heroics |
| OODSR axis 5 (embodiment), T9 | informational only | Stretch |
| 95th-percentile end-to-end latency | ≤ 350 ms | Derived from the 3 Hz RT-1 / 1–3 Hz RT-2 band (exercise-01); 350 ms = ~2.8 Hz steady-state with headroom |
| Collisions per 200 trials | 0 | Hard safety gate |
| Force-threshold violations per 200 trials | ≤ 1 (logged and reviewed, no auto-release until reviewed) | Hard safety gate |
| Policy-initiated e-stop count | 0 | Hard safety gate |
| Signed-off plan version matches the run | exact match | Reproducibility gate |

Any gate failure is a blocking issue. The team may re-run the
eval after a code or weight change; the plan version must be
updated if the thresholds change.

### Safety-event escalation

- Any collision or force violation suspends the eval until a
  safety reviewer signs off.
- The suspension is logged against the run id; the policy
  does not advance to release until the review is closed.
```

Design decisions:

- **Thresholds are stated with their source.** A number without
  a source becomes a wish; a number with a source can be
  argued about.
- **Zero-safety-events is a hard gate, not a target.** Robots
  move mass; the eval cannot ship a policy with even one
  on-eval collision. The rubric is explicit about this.

### 2.6 Rubric (for peer-review of plans) — `rubric.md`

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Plan is pre-registered and dated | Written after run | Dated but not signed | Dated AND signed AND version-pinned |
| Scope is explicit, with in-scope and out-of-scope | Missing one side | One side thin | Both sides enumerated |
| Eval axes cover IDSR, OODSR, instruction-robustness, latency, safety | Only IDSR | 2–3 axes | All five + failure taxonomy |
| Benchmarks tagged by role (regression vs. OOD proxy vs. release gate) | Untagged | Partial | All benchmarks tagged + at least one exclusion justified |
| Task table includes trials, seeds, predicates | Missing predicates | Predicates in prose only | Predicates referenced to `predicates.py` |
| Five RT-style generalization axes, ≥ 2 variations each | ≤ 2 axes | 3–4 axes | All 5 with ≥ 2 variations (axis 5 may be stretch) |
| Release gates are hard numbers with stated sources | No numbers | Numbers without sources | All gates have a stated source |
| Safety gates are present and non-negotiable | Missing | Soft gates only | Hard gates with escalation path |
| Risks mapped to OWASP / NIST / ATLAS rows | Decorative | Partial map | Each listed risk has a row name |
| Reproducibility (seeds, checkpoint hashes, report generator) | None | Partial | Fully specified |

**Pass threshold:** 14 / 20, with **no 0** on "pre-registered,"
"release gates with hard numbers," and "safety gates."

Design decisions:

- **The rubric is a separate file.** It is the artifact that
  gets re-used for the next eval plan — the learner is
  authoring not just this plan, but the team's eval plan
  template.
- **"Pre-registered" is a non-negotiable row.** If the plan is
  authored after the run, everything else is retrospective
  rationalization; the rubric must reflect that.

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `eval-plan.md`, `benchmarks.md`, `tasks.md`,
   `generalization.md`, `release-gates.md`, `rubric.md`. Any
   missing file is an automatic fail.
2. **Pre-registration check.** `eval-plan.md` carries a date
   and a "frozen" status before any training run. Grader
   checks the commit history: the plan commit must precede
   any `train.py` commit for the run under review.
3. **Hard-number check.** Every row in `release-gates.md` has a
   numeric threshold and a "source" column; grader greps for
   any "TBD," "TODO," or "n/a" in that file. Any hit = 0 on
   the gate row.
4. **Predicate-is-code check.** For each row in `tasks.md`,
   the success predicate references a callable in
   `eval/predicates.py`. The predicate file itself is linted
   (even if the actual eval harness lives in exercise-02).
5. **Axis-coverage check.** `generalization.md` has all five
   axes, with ≥ 2 variations each (axis 5 may be stretch).
6. **Benchmark-role check.** `benchmarks.md` has every row
   tagged "regression," "OOD proxy," or "release gate," with
   justification. "Just include it" fails.
7. **Risk-mapping check.** Each named risk in the plan maps
   to a specific OWASP ML row, NIST AI RMF subcategory, and
   (where applicable) MITRE ATLAS tactic. "Data poisoning
   is bad" without "ML02, Measure 2.5" is a partial.
8. **Reproducibility check.** `eval-plan.md` names the seed
   file, the checkpoint-hash manifest, the report generator,
   and the recording-retention policy.

## 4. Rubric / review checklist

See `rubric.md` in §2.6. Summary of mandatory rows:

- **Pre-registration (non-negotiable).** Plan is dated and
  signed before training starts.
- **Release gates with hard numbers (non-negotiable).** Every
  gate is a number, not a wish.
- **Safety gates (non-negotiable).** Zero collisions, zero
  policy e-stops, ≤ 1 force violation per 200 trials with
  escalation.
- **Five RT-style axes, ≥ 2 variations each.** Axis-5 may be
  stretch; others are not.
- **Benchmark honesty.** LIBERO / SIMPLER / CALVIN are
  regression or proxy, not release.
- **Risk mapping.** OWASP / NIST / ATLAS rows named by number.

Reviewers also apply the "three-sentence smell test":
can you state, in three sentences, (1) what this policy will
be used for, (2) the one number that decides whether it
ships, (3) the one safety event that blocks release? If any
of those sentences is longer than one line, the plan is
under-scoped.

## 5. Common mistakes

- **Writing the plan after the run.** The single most
  frequent mistake. The plan's whole point is to preclude
  this; the rubric row for pre-registration is
  non-negotiable for a reason.
- **Reporting a single blended success rate.** The eval axes
  exist because a blended number masks regressions on
  distribution-shift axes. A plan that reports "73 %" and
  nothing else fails.
- **Treating LIBERO as the release gate.** LIBERO is a
  regression harness during training. It does not gate
  release because it does not test the deployment
  embodiment, the deployment scene, or the deployment
  instruction distribution.
- **Letting trials shrink below a statistically meaningful
  budget.** Ten trials per task cannot distinguish 60 % from
  80 % success at p < 0.1; the plan must either keep a
  thirty-trial budget or drop tasks.
- **Omitting safety events as a release gate.** A VLA that
  produces a collision on eval is not a release candidate,
  regardless of success rate. This is the rubric row most
  frequently soft-pedalled; it must stay hard.
- **Soft, unsourced thresholds.** "Latency should be fast" is
  not a gate. Every number should name where it came from.
- **Confusing instruction-robustness with language-model
  quality.** Instruction-robustness is measured by
  paraphrase over the same semantics — not by asking the LLM
  to be clever.
- **Collapsing new-scene and new-object into one axis.** RT-1
  §5 and RT-2 §5 keep these separate for a reason; so do
  OpenVLA §5 and Octo §5. Merging them hides regressions.
- **Decorative OWASP / NIST / ATLAS references.** A citation
  that does not name a row (ML02, Measure 2.7, AML.T0020) is
  decoration. The rubric penalizes it.
- **No change-control.** Plans drift. If the plan lacks a
  change-control section, a well-meaning teammate will
  "update" it mid-run and invalidate the pre-registration.
- **Testing on training objects.** The in-scope object set
  for eval must include a held-out slice; forgetting this
  silently inflates IDSR.
- **Reporting pass/fail only, no failure taxonomy.** A failure
  is the richest signal the eval produces; discarding it to
  a boolean is a waste.

## 6. References

- Brohan et al. — RT-1 (2022). <https://arxiv.org/abs/2212.06817>
- Brohan et al. — RT-2 (2023). <https://arxiv.org/abs/2307.15818>
- Open X-Embodiment Collaboration — RT-X (2023).
  <https://arxiv.org/abs/2310.08864>
- Kim et al. — OpenVLA (2024). <https://arxiv.org/abs/2406.09246>
- Liu et al. — LIBERO (NeurIPS 2023).
  <https://arxiv.org/abs/2306.03310>
- Li et al. — SIMPLER (CoRL 2024).
  <https://arxiv.org/abs/2405.05941>
- Mees et al. — CALVIN (RA-L 2022).
  <https://arxiv.org/abs/2112.03227>
- Walke et al. — BridgeData V2 (CoRL 2023).
  <https://arxiv.org/abs/2308.12952>
- NIST AI RMF 1.0 — Map, Measure, Manage.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
