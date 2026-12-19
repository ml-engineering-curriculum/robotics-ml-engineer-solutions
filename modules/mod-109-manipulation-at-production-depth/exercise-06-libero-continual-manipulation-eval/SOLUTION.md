# exercise-06: LIBERO Continual-Manipulation Eval — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-06-libero-continual-manipulation-eval.md`
> Exercise type: implementation drill — pin a baseline, run LIBERO's four splits, report honestly

## 1. Solution overview

LIBERO (Liu et al., NeurIPS 2023) is the canonical open benchmark
for *lifelong* / *continual* robot learning. Its distinctive
contribution is not just a new task set but a protocol: four
suites — Spatial, Object, Goal, 10 — that each isolate one axis
of skill transfer, plus a continual-learning schedule that asks
whether a policy *forgets* previously-learned skills when trained
on new ones. Because LIBERO is the eval set used by OpenVLA, RT-2,
π₀, and Octo in their respective papers, it is the single most
important module-local benchmark; a team that cannot report on
LIBERO cannot credibly compare against the SOTA VLA papers.

The exercise asks the learner to pin a baseline policy (small BC
Transformer, or a diffusion policy, or a fine-tuned OpenVLA) and
produce a full LIBERO eval with the published protocol.

Deliverables the learner commits:

1. A **benchmark configuration** (`config.md`) pinning the
   installed LIBERO release, the policy baseline, the demo
   source (per-suite official demos), and the shared protocol.
2. A **training recipe** (`train.md`) — either one-pass
   multi-task (all four suites trained jointly) or the
   continual-learning schedule (sequentially trained on
   Spatial → Object → Goal → 10). The learner must make this
   choice explicitly and name it.
3. A **results report** (`results.md`) — per-suite task-level
   success rate ± 95 % CI, plus the *forgetting metric* if the
   learner runs the continual schedule.
4. A **gap analysis** (`gap_analysis.md`) — explicit prose
   about which LIBERO suite stresses which kind of generalization
   (spatial vs. object vs. goal vs. long-horizon) and where this
   particular baseline is expected to break.
5. A **decision artifact** (`decision.md`) — how to use LIBERO
   numbers for pre-release gating, with OWASP / NIST risks.

The grader cares about four things:

1. **Suite-level fluency.** The learner can name, in one
   sentence each, what Spatial, Object, Goal, and LIBERO-10
   test for; their explanations must track the paper's
   definitions.
2. **A reproducible run.** Pinned LIBERO release, pinned policy
   code, pinned demo source; the grader can clone the submission
   and get the same numbers within one SD.
3. **Honest continual-learning accounting.** If the learner
   chose the continual schedule, they report both accuracy *and*
   backward transfer / forgetting (the paper's central metric).
4. **Primary-source grounding.** Every claim cites the LIBERO
   paper or its GitHub README.

Normative references drawn on below:

- **Liu et al. — LIBERO: Benchmarking Knowledge Transfer for
  Lifelong Robot Learning (NeurIPS 2023).** The LIBERO paper;
  suite definitions; demos; continual-learning protocol.
  <https://arxiv.org/abs/2306.03310>  <https://libero-project.github.io/>
- **`Lifelong-Robot-Learning/LIBERO` repository.** Reference
  implementation and released demos.
  <https://github.com/Lifelong-Robot-Learning/LIBERO>
- **Kim et al. — OpenVLA (2024).** Uses LIBERO as its primary
  simulated eval; a useful SOTA baseline to compare against.
  <https://arxiv.org/abs/2406.09246>
- **Zhao et al. — ALOHA Unleashed (CoRL 2024).** Not evaluated
  on LIBERO (bimanual), but referenced as the "scaled dexterity"
  reference point in the module.
  <https://arxiv.org/abs/2410.13126>
- **Lopez-Paz & Ranzato — Gradient Episodic Memory for Continual
  Learning (NeurIPS 2017).** Source of the forgetting /
  backward-transfer metric formulation used in continual-
  learning literature. <https://arxiv.org/abs/1706.08840>
- **Chaudhry et al. — On Tiny Episodic Memories in Continual
  Learning (2019).** Another reference for the backward-transfer
  metric; cite if the learner's forgetting metric uses the
  exponential variant.
  <https://arxiv.org/abs/1902.10486>
- **NIST AI RMF 1.0 — Measure 2.5, 2.6, 2.7, 2.11.** Characterize
  the distributional shift across suites and across the
  continual schedule.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** Benchmark demos are a
  poisoning surface; the released checkpoint is a supply-chain
  artifact.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Supply-chain + evaluation-evasion mapping.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Configuration — `config.md`

```markdown
# LIBERO benchmark configuration

## Environment
- Python 3.9+, PyTorch 2.x, MuJoCo per LIBERO's requirements.
- GPU: 1 × A100 80 GB (training); 1 × RTX 4090 (eval).

## Benchmark install (pinned)
- `libero == <pin-latest-at-run-time>` (see release notes on the
  LIBERO repository); checkout commit SHA in `pins.txt`.

## LIBERO suites (all four)
- **LIBERO-Spatial** — 10 tasks; varies the *spatial layout* of
  objects (which shelf a thing is on, which side of the table a
  thing starts). Tests spatial generalization. (LIBERO §3)
- **LIBERO-Object** — 10 tasks; varies the *object identity*
  while keeping the goal verb. Tests object generalization.
  (LIBERO §3)
- **LIBERO-Goal** — 10 tasks; varies the *goal / language
  instruction* while keeping the scene. Tests language-conditioning
  robustness. (LIBERO §3)
- **LIBERO-10 (LIBERO-Long)** — 10 long-horizon tasks each
  composed of multiple sub-tasks. Tests long-horizon chaining.
  (LIBERO §3)

## Demos
- Per-task demos distributed with LIBERO (official HDF5 files).
- Train on the official per-suite demo files; do not mix suites
  at demo collection time (the point of the benchmark is per-
  suite transfer).

## Shared evaluation protocol (from LIBERO §4)
- 50 rollouts per task per seed; task-level success is the
  environment's `task_done` predicate.
- 3 training seeds.
- Per-suite metric: mean task success rate across all tasks in
  the suite, mean across seeds, with 95 % Wilson CI.
- Overall metric: unweighted mean across the four suites.
- For continual schedule: also report
  **Average Accuracy** (AA, acc on all tasks at end of
  schedule) and **Backward Transfer** (BWT, drop in acc on
  earlier tasks after training on later ones). Both metrics as
  defined by Lopez-Paz & Ranzato 2017.
```

### 2.2 Training recipe — `train.md`

```markdown
# Training recipe (the learner picks ONE of the following and
# runs it cleanly)

## Option 1 — Joint multi-task BC (not continual)
- One policy, trained on demos from all four suites
  concurrently.
- Report per-suite accuracy at end of training.
- This is the recipe OpenVLA and most VLA papers use when
  reporting a single LIBERO number.

## Option 2 — Continual schedule (the LIBERO protocol)
- Train sequentially on Spatial → Object → Goal → LIBERO-10.
- After each stage, freeze and evaluate on *all* previous
  suites.
- Report final per-suite accuracy, Average Accuracy, and
  Backward Transfer.

## Shared hyperparameters
- Policy: small Transformer BC (~10 M params), one wrist camera
  + one workspace camera + proprio.
- Chunk length: 8 (LIBERO steps are already at the task's
  native rate).
- Optimizer: AdamW, lr 3e-4, wd 1e-6.
- Batch size: 64.
- Training steps: 50 000 per stage (or 200 000 for single-stage
  multi-task).
- Scheduler: cosine, 1 000 warm-up steps.
- Mixed precision: bf16.

## Reproducibility
- Pin Python / torch / MuJoCo / LIBERO versions in `pins.txt`.
- Record environment seed for each (task, rollout) index.
- Save the trained checkpoint + SHA-256 for each (seed, stage).
```

### 2.3 Results report — `results.md`

```markdown
# LIBERO eval results

## Per-suite success (option chosen: <joint | continual>)

| Suite | mean | 95 % CI | tasks |
|---|---|---|---|
| LIBERO-Spatial | <fill> | <fill> | 10 |
| LIBERO-Object | <fill> | <fill> | 10 |
| LIBERO-Goal | <fill> | <fill> | 10 |
| LIBERO-10 | <fill> | <fill> | 10 |
| Overall (mean of four) | <fill> | <fill> | 40 |

## Continual-learning metrics (only if Option 2)

| Metric | Value |
|---|---|
| Average Accuracy (AA) | <fill> |
| Backward Transfer (BWT) | <fill> |

## Per-task table (long, omitted here; attach as `per_task.csv`)

## Sanity-check: baseline comparison
Compare to a *published* number on the same suite (e.g.,
OpenVLA Table 3 or the LIBERO paper's own baseline). State
explicitly:
- Numeric comparison (ours vs. published): <fill>.
- Known reason for any gap: policy class, training budget,
  demo set version, or benchmark release drift.
```

### 2.4 Gap analysis — `gap_analysis.md`

```markdown
# Which suite tests what, and where this baseline will break

## LIBERO-Spatial
- Tests: generalization across spatial layouts of the same
  scene / objects.
- Expected baseline failure: policies that over-fit on absolute
  object positions (common with naive BC) fail here first.
- What to log: per-task failure typology — did the policy go
  to the wrong shelf, or hit the right shelf but the wrong
  object?

## LIBERO-Object
- Tests: generalization to new object identities.
- Expected baseline failure: policies that encode object
  identity through pixels and no language grounding; a small
  BC will tend to pattern-match pixels.
- What to log: whether failures cluster on specific object
  categories (e.g., transparent containers).

## LIBERO-Goal
- Tests: language-conditioning robustness; same scene, new
  goal.
- Expected baseline failure: policies with weak language
  encoders (frozen pretrained text embedding; no cross-
  attention) will confuse "pick the X" with "move the X."
- What to log: confusion matrix over the goal verbs.

## LIBERO-10 (Long)
- Tests: long-horizon chaining of sub-tasks.
- Expected baseline failure: non-chunking policies will error-
  cascade; chunking helps but is not enough.
- What to log: at which sub-task the rollout fails.

## Cross-suite
- A policy that is spatial-strong but goal-weak is a signature
  of poor language grounding; name it in the report.
- A policy that is object-strong but long-horizon-weak is a
  signature of good single-step BC but poor temporal
  consistency; also name it.
```

### 2.5 Decision artifact — `decision.md`

```markdown
# Can we use LIBERO numbers for pre-release gating?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal

## Context
- Product cell: <define>.
- Compute budget: <GPU-hours per release>.
- Release cadence: <nightly / weekly>.
- Real-rig availability: <hours per week>.

## Three options

### Option A — Use LIBERO joint multi-task as the gate
- Pros: One number; fast to run.
- Cons: Does not expose forgetting; can mask language failure
  behind object strength.

### Option B — Use LIBERO continual as the gate
- Pros: Produces AA + BWT; catches forgetting regressions.
- Cons: Longer to run (sequential training); more operations
  to automate.

### Option C — Use LIBERO as one of several gates
- Pros: LIBERO alone does not cover our embodiment or action
  space; combining it with COLOSSEUM (ex-07) and an on-rig
  acceptance test gives coverage.
- Cons: More compute.

## Recommendation
Pick **Option X** because: <three sentences tying product cell,
compute, and release cadence>.

## Named risks
- NIST AI RMF Measure 2.7: LIBERO is a sim benchmark; passing
  LIBERO does not guarantee on-rig performance. Mitigate with
  an on-rig acceptance test gate.
- NIST AI RMF Measure 2.11: LIBERO's language distribution is
  narrower than real deployment; a policy that scores 100 % on
  LIBERO-Goal can still fail novel phrasing.
- OWASP ML02: demo poisoning is a supply-chain risk if demos
  are extended by a scripted amplifier; verify demo hashes.
- OWASP ML10: pin the LIBERO release hash in the deployment
  manifest; a silent benchmark re-release can shift reported
  numbers.
- MITRE ATLAS — Evaluation Evasion: a policy that over-fits
  benchmark-specific quirks can pass the gate without being
  deployment-ready. Mitigate with cross-benchmark gating
  (ex-05, ex-07).
```

## 3. Validation steps

1. **File inventory.** All five artifacts (`config`, `train`,
   `results`, `gap_analysis`, `decision`) present.
2. **Pin check.** LIBERO release and commit SHA are recorded in
   `pins.txt`.
3. **Option declaration.** The learner states explicitly which
   of Option 1 (joint multi-task) or Option 2 (continual) they
   ran, and runs it cleanly — no mix-and-match.
4. **Suite coverage.** Results table contains per-suite rows
   for Spatial, Object, Goal, and LIBERO-10.
5. **Confidence interval.** Each suite row has a 95 % Wilson
   (Bernoulli) CI.
6. **Continual metric check (if Option 2).** AA and BWT are
   both reported and match the definitions in Lopez-Paz &
   Ranzato 2017.
7. **Baseline comparison.** Report includes a numeric
   comparison against at least one published LIBERO number
   (OpenVLA, Octo, or the LIBERO paper's baseline), with a
   stated reason for any gap.
8. **Gap-analysis check.** Four short paragraphs, one per suite,
   each naming the test axis and the expected failure mode for
   the baseline.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts present | ≤ 3 | 4 | All 5 |
| LIBERO release pinned with a commit SHA | Not pinned | Version only | Version + SHA |
| Clear declaration of Option 1 vs. Option 2 and consistent execution | Unclear / mixed | Declared but partial | Declared and executed cleanly |
| Per-suite results with 95 % CI for all four suites | ≤ 2 suites | 3 suites | All 4 with CI |
| Continual metrics (AA, BWT) reported if Option 2 | Option 2 chosen but metrics missing | One of AA / BWT | Both reported with definitions cited |
| Per-suite gap analysis (4 paragraphs) covers Spatial, Object, Goal, LIBERO-10 | ≤ 2 covered | 3 covered | All 4 covered |
| Baseline comparison against a published LIBERO number | Missing | Mentioned without a number | Numeric comparison + stated reason for gap |
| Decision memo picks one option + ≥ 2 risks mapped to OWASP / NIST / ATLAS | No decision | Decision without risks | Full memo |
| Primary-source citations only | Blog posts present | Mixed | Only papers + repos + project site |

**Pass threshold:** 13 / 18, with **no 0** on the "per-suite
results" and "gap analysis" rows.

## 5. Common mistakes

- **Reporting only an overall LIBERO number.** The point of
  the benchmark is the *per-suite* decomposition. A single
  overall success rate hides every structure the benchmark was
  built to expose.
- **Mixing demos across suites at training time when running
  the continual schedule.** The continual protocol trains on
  one suite at a time; mixing is a violation of the paper's
  protocol.
- **Reporting Average Accuracy without Backward Transfer.** AA
  alone does not catch forgetting; the paper's whole point is
  the (AA, BWT) pair.
- **Comparing to an OpenVLA number without matching the
  OpenVLA eval protocol.** OpenVLA's §5 eval uses specific
  rollout counts and seeds; mismatched protocols mean the
  comparison is apples-to-oranges.
- **Omitting the sanity-check baseline.** Without a comparison
  to a *published* LIBERO number, there is no evidence that the
  learner's run is correctly configured.
- **No `<!-- needs-research: ... -->` for unverified suite
  internals.** The exact task counts, the exact demo counts per
  task, and the specific `task_done` predicates change release
  to release; cite the repo at a SHA or mark the number.
- **Running only one seed.** A single seed is not a measurement.
- **Using Gaussian CI on a Bernoulli metric.** Use Wilson or
  Jeffreys.
- **Attributing LIBERO-10 failures to "the model was too
  small."** The gap analysis must name a specific sub-task where
  the rollout fails, not a generic capacity complaint.
- **Omitting the environment seed per rollout.** Without it,
  the eval is not re-runnable even on the same checkpoint.

## 6. References

- Liu et al. — LIBERO (NeurIPS 2023).
  <https://arxiv.org/abs/2306.03310>
- LIBERO project page. <https://libero-project.github.io/>
- `Lifelong-Robot-Learning/LIBERO`.
  <https://github.com/Lifelong-Robot-Learning/LIBERO>
- Kim et al. — OpenVLA (2024).
  <https://arxiv.org/abs/2406.09246>
- Lopez-Paz & Ranzato — GEM (NeurIPS 2017).
  <https://arxiv.org/abs/1706.08840>
- Chaudhry et al. — Tiny Episodic Memories in CL (2019).
  <https://arxiv.org/abs/1902.10486>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
