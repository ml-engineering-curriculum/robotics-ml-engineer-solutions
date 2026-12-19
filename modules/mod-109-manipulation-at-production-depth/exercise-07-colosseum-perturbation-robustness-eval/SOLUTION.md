# exercise-07: COLOSSEUM Perturbation-Robustness Eval — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-07-colosseum-perturbation-robustness-eval.md`
> Exercise type: implementation drill — perturbation sweep, robustness curve, rubric

## 1. Solution overview

COLOSSEUM (Pumacay et al., RSS 2024) is the open benchmark built
specifically to measure *perturbation robustness* of simulated
manipulation policies: the same tasks from RLBench are rendered
under systematic perturbations across 14 axes (object color /
texture, lighting, camera position, distractors, background,
table material, object size, etc.). A policy that scores high on
the clean benchmark but collapses under a 10 % texture shift is a
policy that will fail the first real-world lighting change in
deployment — and COLOSSEUM is the standard way to catch that
before shipping.

The exercise asks the learner to run a *perturbation sweep*: pin
a baseline policy, evaluate it on COLOSSEUM's clean set and under
each of the perturbation axes at graded intensities, and produce
an honest robustness curve.

Deliverables the learner commits:

1. A **benchmark configuration** (`config.md`) pinning the
   COLOSSEUM release, the baseline policy, the perturbation axes
   selected, and the shared protocol (seeds, rollouts,
   intensities).
2. A **training recipe** (`train.md`) — training the baseline on
   *clean* RLBench / COLOSSEUM tasks (no perturbation
   augmentation), matched to the COLOSSEUM paper's protocol
   where published.
3. A **sweep report** (`results.md`) — per-axis success-vs-
   intensity table and a plot (or an ASCII-rendered table of
   it), plus the aggregate robustness number.
4. A **gap analysis** (`gap_analysis.md`) — which axes the
   baseline is fragile to, why (visual over-fit, action-space
   mismatch, lighting over-fit), and what the on-robot
   deployment implication is.
5. A **decision artifact** (`decision.md`) — how to use the
   robustness curve as a pre-release gate, with OWASP / NIST
   mapping.

The grader cares about four things:

1. **Perturbation-axis fluency.** The learner can name the axes,
   explain what each perturbs physically, and justify which
   subset they included (COLOSSEUM supports 14+ axes; running
   all is expensive).
2. **Graded intensities.** Reporting a single "perturbed vs.
   clean" number is strictly weaker than reporting a curve
   across intensity levels; the submission must include at
   least three intensity levels per axis.
3. **Honest reporting.** The aggregate robustness number is
   reported alongside per-axis curves; there is no hiding behind
   a single aggregate.
4. **Deployment implication.** The gap analysis must map each
   fragile axis to a real-world deployment risk the team cares
   about.

Normative references drawn on below:

- **Pumacay et al. — The COLOSSEUM: A Benchmark for Evaluating
  Generalization for Robotic Manipulation (RSS 2024).** The
  COLOSSEUM paper; perturbation axes; protocol; released
  code / assets. <https://arxiv.org/abs/2402.08191>
  <https://robot-colosseum.github.io/>
- **`robot-colosseum/robot-colosseum` repository.** Reference
  implementation.
  <https://github.com/robot-colosseum/robot-colosseum>
- **James et al. — RLBench: The Robot Learning Benchmark &
  Learning Environment (IEEE RA-L 2020).** COLOSSEUM builds on
  RLBench tasks. <https://arxiv.org/abs/1909.12271>
- **Shridhar et al. — Perceiver-Actor (CoRL 2022).** A
  commonly-used strong baseline on RLBench / COLOSSEUM.
  <https://arxiv.org/abs/2209.05451>
- **Goyal et al. — RVT: Robotic View Transformer (CoRL 2023).**
  Another strong RLBench baseline.
  <https://arxiv.org/abs/2306.14896>
- **Kim et al. — OpenVLA (2024).** A pretrained VLA baseline
  for COLOSSEUM-style eval, if the learner wants a cross-cutting
  comparison. <https://arxiv.org/abs/2406.09246>
- **NIST AI RMF 1.0 — Measure 2.5, 2.6, 2.7, 2.11.**
  Characterization of training distribution, test environment
  validity, and bias under perturbation.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** Benchmark release is
  a supply-chain artifact; adversarial-perturbation surface maps
  to ML05 (output integrity).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Evasion of ML Model.** The perturbation sweep
  is the sanctioned non-adversarial version of this evaluation.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Configuration — `config.md`

```markdown
# COLOSSEUM benchmark configuration

## Environment
- Python 3.9+, PyTorch 2.x, CoppeliaSim / PyRep per RLBench
  requirements.
- GPU: 1 × A100 80 GB (training); 1 × RTX 4090 (eval).

## Benchmark install (pinned)
- `robot-colosseum == <pin-latest-at-run-time>`; commit SHA in
  `pins.txt`.
- `RLBench == <matching-rlbench-pin>`.

## Baseline policy
- Small Transformer BC (same architecture as exercise-06) OR
  the released PerAct / RVT checkpoint. Pin the choice in
  `pins.txt`.

## Tasks
- COLOSSEUM covers an RLBench-derived task set (subset of
  RLBench's 100+ tasks; cite the exact task list used in
  Pumacay et al. §3).
  <!-- needs-research: confirm the exact task list for the
       pinned COLOSSEUM release; paper §3 lists it. --\>
- For this sweep, run the full task list the paper reports;
  if compute-limited, pick a stratified subset of 6 tasks
  (2 simple, 2 medium, 2 long-horizon) and justify.

## Perturbation axes (select at least 7 of 14+)
From COLOSSEUM §3, examples include:
- Object color
- Object texture
- Lighting color
- Lighting intensity / direction
- Camera position / field-of-view
- Distractor objects
- Background texture
- Table material / color
- Object size
- Clutter (number of objects)
- Floor / wall texture
- Camera noise
- Reflections
<!-- needs-research: confirm the exact 14+ axis names for the
     pinned release; the above are illustrative of the paper's
     categories --\>

## Intensity grid
- At least 3 intensity levels per axis: light, medium, heavy.
- The paper defines per-axis intensity scales; follow them
  exactly.

## Shared evaluation protocol
- 25 rollouts per (task, axis, intensity, seed).
- 3 training seeds; the policy is trained once per seed on
  *clean* data and then evaluated under perturbations.
- Success predicate: COLOSSEUM's task-level `success` /
  RLBench's task `check_success()`.
- Per-axis metric: success rate averaged across tasks and
  rollouts, reported with 95 % Wilson CI, at each intensity.
- Aggregate robustness: mean success rate across all
  (axis, intensity) combinations divided by clean success rate
  (i.e., a fractional retention number in [0, 1]).
```

### 2.2 Training recipe — `train.md`

```markdown
# Training recipe — clean data only

## Why "clean only"
The COLOSSEUM protocol *tests* perturbation robustness; it does
not require training under perturbation. Many deployed policies
are trained on clean sim and must survive perturbation — that
is the measurement.

A separate experiment (not in scope here, but documented in the
decision artifact) is to train with perturbation augmentation
and compare the two robustness curves. If the learner has
compute budget, they may run this ablation; otherwise, pin the
clean-only recipe.

## Policy + hyperparameters
- Policy: same architecture as ex-06 (small Transformer BC) OR
  PerAct / RVT (released checkpoints); pin the choice.
- Training data: official RLBench / COLOSSEUM clean demos (100
  demos per task; cite the release manifest).
- Optimizer: AdamW, lr 3e-4, wd 1e-6.
- Batch size: 64.
- Training steps: 100 000 per seed.
- Scheduler: cosine, 1 000 warm-up.
- Precision: bf16.

## Reproducibility
- Pin all versions (COLOSSEUM, RLBench, PyRep, CoppeliaSim,
  Python) in `pins.txt`.
- Record per-rollout environment seed.
- SHA-256 the trained checkpoints and store in the submission.
```

### 2.3 Sweep report — `results.md`

```markdown
# COLOSSEUM robustness sweep

## Clean baseline

| Seed | Clean success (mean across tasks) |
|---|---|
| 0 | <fill> |
| 1 | <fill> |
| 2 | <fill> |
| mean ± 95 % CI | <fill> |

## Per-axis sweep (mean across tasks and seeds, 95 % CI)

| Axis | Light | Medium | Heavy |
|---|---|---|---|
| Object color | <fill> | <fill> | <fill> |
| Object texture | <fill> | <fill> | <fill> |
| Lighting color | <fill> | <fill> | <fill> |
| Lighting intensity | <fill> | <fill> | <fill> |
| Camera position | <fill> | <fill> | <fill> |
| Distractor objects | <fill> | <fill> | <fill> |
| Background | <fill> | <fill> | <fill> |
| <more axes as selected> | <fill> | <fill> | <fill> |

## Robustness curve (ASCII)

```
success
  ^
  |  clean ---- . ---- . ---- .
  |            \      \      \
  |             . object-color (light)
  |              \     \
  |               . object-color (medium)
  |                \
  |                 . object-color (heavy)
  +--------------------------------------->
                     intensity
```

Attach `robustness.png` (or `robustness.csv`) for the full
plot; the ASCII is a sanity check.

## Aggregate robustness (fractional retention)

| Policy | Clean success | Mean perturbed success | Robustness (perturbed / clean) |
|---|---|---|---|
| Baseline BC | <fill> | <fill> | <fill> |

## Sanity-check baseline

Compare to a published COLOSSEUM number for a similar baseline
(e.g., PerAct or RVT numbers in the paper's Table 3). State
numeric comparison and stated reason for any gap.
```

### 2.4 Gap analysis — `gap_analysis.md`

```markdown
# Which axes break this baseline, and why

## Object color / texture
- Typical finding: a BC policy trained on clean demos over-fits
  the specific RGB distribution of the training set. A moderate
  texture perturbation often causes a double-digit success drop.
- Deployment implication: in a real factory, product packaging
  changes seasonally; this is the most likely silent regression.

## Lighting color / intensity
- Typical finding: lighting shifts move the visual encoder's
  feature distribution out of the training manifold; proprio-
  only recovery is rare.
- Deployment implication: overhead-light swaps, daylight / night
  shifts, and shadow configurations are the real-world versions
  of this axis. Mitigate with domain randomization *at training
  time*, not with a post-hoc fix.

## Camera position / FoV
- Typical finding: the 6-DoF policy class (PerAct / RVT)
  tolerates camera shifts because it reasons in 3D; a 2D
  top-down policy (Transporter) does not.
- Deployment implication: the rig vibration budget and the
  nominal camera placement tolerance must be designed against
  this axis.

## Distractor objects
- Typical finding: policies with weak language grounding
  confuse distractors with targets; a clear sign that the goal-
  conditioning is pixel-biased rather than text-grounded.
- Deployment implication: shelf clutter is the real-world
  version of this axis.

## Background / table material
- Typical finding: a policy that has learned "table-is-grey"
  fails on a brown table; closely related to texture over-fit.
- Deployment implication: direct implication for any mobile
  platform or multi-site deployment.

## Object size
- Typical finding: policies that anchor on object bounding-box
  geometry fail when the object scales; those that anchor on
  object-contact points fare better.
- Deployment implication: SKU size variation within a product
  category.

## Where this baseline passes (expected)
- Mild colour perturbations (light intensity).
- Small distractor counts.
- Minor camera translations within training support.

## Where this baseline fails (expected)
- Heavy texture shifts, heavy lighting, large camera moves,
  heavy clutter.

## Takeaway
The robustness curve has a shape, not a number. The decision
gate below reads the shape, not the aggregate.
```

### 2.5 Decision artifact — `decision.md`

```markdown
# How do we use the COLOSSEUM robustness curve as a pre-release gate?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal

## Context
- Product cell: <define>.
- Known deployment conditions: <list — lighting, camera
  placement tolerance, distractor rate, SKU size spread>.
- Compute budget: <GPU-hours per release>.
- Release cadence: <nightly / weekly>.

## Three gating schemes

### Scheme A — Aggregate robustness threshold
- Gate on: perturbed-success / clean-success ≥ T.
- Pros: One number, cheap to monitor.
- Cons: Loses the per-axis shape; a policy that passes T but
  is fragile to the specific deployment axis still regresses.

### Scheme B — Per-axis thresholds against the deployment profile
- Gate on: for each axis that corresponds to a known deployment
  variability, require success ≥ T_axis at intensity ≥ I_axis.
- Pros: Directly maps benchmark metrics to deployment risk.
- Cons: More thresholds to maintain; requires a documented
  deployment profile.

### Scheme C — Robustness curve diff against the previous release
- Gate on: no axis regresses by more than D from the previous
  release at any intensity level.
- Pros: Catches silent regressions even if the aggregate holds.
- Cons: Requires persistent curves; one false alarm per release
  is typical.

## Recommendation
Pick **Scheme X** because: <three sentences tying product cell,
known deployment axes, and release cadence>.

## Named risks
- NIST AI RMF Measure 2.7: COLOSSEUM is sim; the perturbation
  grid may not cover the actual deployment distribution.
  Mitigate by mapping each axis to a named deployment variable.
- NIST AI RMF Measure 2.11: aggregating the sweep hides axis-
  level bias; always report the per-axis curve alongside the
  aggregate.
- OWASP ML05 (output integrity): the perturbation sweep is the
  sanctioned, non-adversarial version of evasion testing; if an
  adversary can control the actual deployment conditions, they
  can target a known fragile axis. Mitigate with environmental
  monitoring on the robot.
- OWASP ML02: training data for a "robustness-hardened" policy
  may include perturbation augmentation; verify augmentation
  code hasn't been edited.
- MITRE ATLAS — Evaluation Evasion: a policy that over-fits the
  COLOSSEUM grid itself (e.g., by augmenting with the paper's
  specific perturbation ranges) will pass COLOSSEUM but fail
  real-world versions of the same perturbation. Mitigate by
  training on broader randomization than the eval grid.
```

## 3. Validation steps

1. **File inventory.** `config`, `train`, `results`,
   `gap_analysis`, `decision` all present.
2. **Pin check.** COLOSSEUM and RLBench versions + commit SHA
   in `pins.txt`.
3. **Axis-coverage check.** At least 7 perturbation axes
   selected; each axis is mapped to the paper's canonical name.
4. **Intensity-grid check.** At least 3 intensity levels per
   axis.
5. **Rollouts-per-cell check.** At least 25 rollouts per
   (task, axis, intensity, seed).
6. **CI check.** 95 % Wilson CI reported per cell.
7. **Aggregate-plus-curve check.** Both the per-axis table and
   the aggregate robustness number are reported; neither is
   omitted.
8. **Gap-analysis check.** At least 5 of the selected axes are
   analysed with (typical finding) + (deployment implication).
9. **Baseline comparison.** Numeric comparison to a published
   COLOSSEUM result for a similar baseline + a stated reason
   for any gap.
10. **Decision check.** One gating scheme selected, tied to
    deployment profile, with ≥ 2 risks mapped to OWASP / NIST /
    ATLAS.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts present | ≤ 3 | 4 | All 5 |
| COLOSSEUM + RLBench pinned with SHA | Not pinned | Version only | Version + SHA |
| ≥ 7 perturbation axes evaluated | ≤ 4 | 5–6 | ≥ 7 |
| ≥ 3 intensity levels per axis | ≤ 1 | 2 | ≥ 3 |
| Per-cell 95 % CI reported | Point estimates | Some CIs | All cells have CI |
| Aggregate robustness number reported *and* per-axis curve reported | One of the two | Both but one is incomplete | Both fully |
| Gap analysis covers ≥ 5 axes with deployment implication | ≤ 2 | 3–4 | ≥ 5 with named deployment variable |
| Baseline comparison to a published COLOSSEUM number | Missing | Mentioned without a number | Numeric + stated reason |
| Decision picks one gating scheme + ≥ 2 risks mapped to OWASP / NIST / ATLAS | No decision | Decision without risks | Full memo |
| Primary-source citations only | Blog posts present | Mixed | Only papers + repo + project site |

**Pass threshold:** 14 / 20, with **no 0** on the "perturbation
axes," "intensity levels," and "per-axis curve" rows.

## 5. Common mistakes

- **Reporting only an aggregate robustness number.** The
  benchmark's whole point is the per-axis structure.
- **Running one intensity per axis.** A single perturbed value
  is a worst-case point; the curve is what matters.
- **Training with perturbation augmentation and then reporting
  COLOSSEUM.** This is fine as an ablation, but it must be
  called out — a policy trained on the exact perturbation grid
  is not a representative "robustness" measurement.
- **Omitting the clean baseline.** Robustness is relative; the
  clean-success number is the denominator.
- **Selecting only "easy" axes.** A submission that only runs
  object-color and object-size is cherry-picking. Include at
  least one visual axis (texture, lighting), one geometric axis
  (camera, object size), and one semantic axis (distractors).
- **Mapping perturbation axes to the wrong physical variable.**
  "Lighting intensity" perturbs the scene's light, not the
  camera gain; conflating them is a common classroom mistake.
- **Using a Gaussian CI on Bernoulli rollouts.** Use Wilson or
  Jeffreys.
- **Not stating which intensity-grid you used.** The paper's
  intensity scales are canonical; cite them.
- **Comparing against a published PerAct / RVT number without
  matching protocol.** Match seeds, rollouts, intensity grid,
  and task list.
- **Omitting the deployment mapping.** The decision memo must
  map benchmark axes to real-world deployment variables, or the
  gate is meaningless.

## 6. References

- Pumacay et al. — COLOSSEUM (RSS 2024).
  <https://arxiv.org/abs/2402.08191>
- COLOSSEUM project page. <https://robot-colosseum.github.io/>
- `robot-colosseum/robot-colosseum`.
  <https://github.com/robot-colosseum/robot-colosseum>
- James et al. — RLBench (IEEE RA-L 2020).
  <https://arxiv.org/abs/1909.12271>
- Shridhar et al. — Perceiver-Actor (CoRL 2022).
  <https://arxiv.org/abs/2209.05451>
- Goyal et al. — RVT (CoRL 2023).
  <https://arxiv.org/abs/2306.14896>
- Kim et al. — OpenVLA (2024).
  <https://arxiv.org/abs/2406.09246>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
