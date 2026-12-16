# exercise-07: RL Reporting-Standard Authoring — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-07-rl-reporting-standard-authoring.md`
> Exercise type: design exercise (standard/template authoring) with grading rubric

## 1. Solution overview

Exercises 01–06 produced a small zoo of RL runs: PPO/SAC/TD3
baselines, offline-RL walkthroughs, DreamerV3 runs, Eureka reward
sweeps, HumanoidBench and MetaWorld/ManiSkill benchmark sweeps.
Each is useful in isolation. A team that runs more than one RL
program at a time needs **a standard** — a single, versioned
document defining how every RL run in the organization is reported,
reviewed, and shipped.

This exercise asks the learner to **author an RL-Reporting Standard
v1**: the template every per-run report in the organization
conforms to. It is a *governance* exercise, not an implementation
one. The deliverables are:

1. A written **RL-Reporting Standard v1** (`standard.md`) that
   specifies the required sections, mandatory metadata, review
   workflow, and change-control process.
2. A **report template** (`templates/rl-report.md`) that is the
   starting point for a new RL report; every required section
   exists and every placeholder is tagged for the author to fill in.
3. A **worked example report** (`examples/sac-cubestack-v1.md`) that
   instantiates the template for a concrete run (the SACfD
   PickCube-v1 result from exercise-06), demonstrating that the
   standard is not merely aspirational.
4. A **review checklist** (`review-checklist.md`) that reviewers
   use to accept or reject an RL-report PR.

The grader cares about four things:

1. **The standard is executable.** A reviewer can pick up the
   checklist, read a candidate report, and decide yes/no without
   calling the author.
2. **Every section has a stated purpose and acceptance criterion.**
   No section is "write stuff here"; each has a prompt plus an
   "accept if …" clause.
3. **The standard is versioned and has a change-control process.**
   v1 is explicit; the path to v1.1 is defined; deprecations are
   handled.
4. **Governance is first-class.** AI RMF Govern/Map/Measure/Manage
   mapping, OWASP ML Top 10 mapping, MITRE ATLAS evaluation-posture
   mapping — woven into the required sections, not an appendix.

The exercise's deliverable is **the standard itself**, not an RL
training run. The worked-example report uses one SACfD run from
exercise-06 so the reader can see every section populated against
work they already recognize.

Normative references drawn on below:

- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).** The
  statistical discipline the Measurement section inherits.
  <https://arxiv.org/abs/2108.13264>
- **Henderson, Islam, Bachman, Pineau, Precup, Meger — Deep RL That
  Matters (AAAI 2018).** The original argument for seeds-plus-CIs
  in RL reporting. <https://arxiv.org/abs/1709.06560>
- **Mitchell et al. — Model Cards for Model Reporting (FAccT 2019).**
  Reference for section structure of ML-artifact reports.
  <https://arxiv.org/abs/1810.03993>
- **Gebru et al. — Datasheets for Datasets (CACM 2021).** Reference
  for dataset-description sections used in the "offline data /
  demonstrations" slot. <https://arxiv.org/abs/1803.09010>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** The
  governance framework the standard embeds.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10.** Risk surface rows each report section maps
  to. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation-under-shift conventions the standard
  mandates in the eval section. <https://atlas.mitre.org/>
- **IEEE/ISO/IEC 29148 (Systems and software engineering —
  requirements engineering).** Reference conventions for
  standards-document structure (numbered requirements, change
  control). <https://www.iso.org/standard/72089.html>

## 2. Worked answer and implementation

### 2.1 Standard structure — top of `standard.md`

```markdown
# RL-Reporting Standard v1

| Field | Value |
|---|---|
| Owner | <team @handle> |
| Status | **Normative** for any RL training run in this organization |
| Version | 1.0 |
| Effective | 2026-12-15 |
| Supersedes | n/a |
| Change control | GitHub PR against this file; two-reviewer rule; reviewers
  listed in `.CODEOWNERS` as the Robotics ML Platform team |

## Scope

Any RL training run that produces a policy checkpoint intended for
(a) deployment on a robot, (b) use as a baseline in another team's
sweep, or (c) publication in an external artifact MUST produce a
report conforming to this standard. "Produce" here means: commit
the report to the project's `rl-reports/` directory with the
correct frontmatter, and announce it in `#rl-reports` within 2
working days of the final checkpoint.

Runs explicitly out of scope: ad-hoc debugging runs that do not
produce a candidate checkpoint; synthetic smoke tests
(`total_steps < 100_000`).

## Required sections

Every RL report MUST contain the following sections in order.
Sections marked **R** are required; sections marked **O** are
optional but recommended. A reviewer MUST reject the report if any
**R** section is missing or does not meet its acceptance criterion.

1. **R — Header metadata.**
2. **R — Task definition.**
3. **R — Algorithm and hyperparameters.**
4. **R — Data (dataset / demonstrations / replay seed).**
5. **R — Training configuration (env, sim, hardware).**
6. **R — Evaluation protocol.**
7. **R — Results (quantitative).**
8. **R — Risk and safety assessment.**
9. **R — Decision and recommendation.**
10. **O — Lessons learned and open questions.**
11. **R — Artifacts and provenance.**

## Change control

- **Patch (v1.x.y):** typos, wording, non-semantic clarifications.
  Single-reviewer rule.
- **Minor (v1.x):** new optional sections, new acceptance criteria
  that do not invalidate existing reports. Two-reviewer rule.
- **Major (v2):** semantic changes that would invalidate existing
  reports. Open an RFC in `docs/rfcs/` first; two-reviewer rule plus
  the Robotics ML Director sign-off.

Deprecated requirements are marked `[Deprecated vX.Y]` with a link to
the superseding section; they remain in the document for one minor
version before removal.
```

Design decisions:

- **One-page header before the sections.** Owner, status, version,
  change control up top. Standard discipline.
- **Scope is bounded.** The standard applies to *shipped* or
  *reusable* runs, not every laptop debug run. Otherwise adoption
  dies on noise.
- **Numbered required sections (R/O).** The reviewer's decision is
  "did sections 1–9 and 11 meet their acceptance criterion?". The
  checklist maps 1-to-1.
- **Change control is explicit.** patch / minor / major with
  reviewer rules; deprecations are versioned.

### 2.2 Section specifications

Each required section has a **purpose**, a **prompt** (what the
author writes), and an **acceptance criterion** (what the reviewer
checks). Below is the specification for each.

#### R-1 — Header metadata

**Purpose.** Make every report identifiable, re-locatable, and
version-bound.

**Prompt.** Fill in the frontmatter block.

```yaml
---
title: "<task> — <algorithm> — <date>"
owner: "<primary author @handle>"
reviewers: ["@person1", "@person2"]
status: "draft | reviewed | approved | deprecated"
version: "v1"
report_date: "2026-12-15"
code_sha: "<git SHA of the training repo at run time>"
checkpoint_uri: "<s3://… or registry://…>"
run_id: "<unique id>"
tags: ["<algorithm>", "<benchmark>", "<task>", …]
rmf_mapping: ["Govern 1.1", "Map 3.3", "Measure 2.5", "Manage 3.1"]
owasp_ml_top10: ["ML02", "ML06"]
atlas_tactics: ["TA0004-evaluation-under-shift", …]
---
```

**Acceptance criterion.** All frontmatter keys populated; `code_sha`
resolvable with `git cat-file -t <sha>`; `checkpoint_uri` resolvable
or marked `pending-upload` with a date; `rmf_mapping`, `owasp_ml_top10`,
and `atlas_tactics` lists each have at least one entry.

#### R-2 — Task definition

**Purpose.** Pin what the agent is being trained to do, in enough
detail that someone outside the team can reproduce evaluation
semantics.

**Prompt.** Write 1–3 paragraphs covering:
- the benchmark or custom environment and its version (git SHA or
  tag);
- observation space, action space, episode horizon, success
  predicate;
- any environmental modifications made for this run (reward
  shaping, randomization, wrappers) with pointers to code.

**Acceptance criterion.** A reader who has never seen the task can
produce an evaluation script from the information in this section
alone. Observation space, action space, and success predicate are
stated numerically (dims + range), not prose-described.

#### R-3 — Algorithm and hyperparameters

**Purpose.** State exactly which algorithm, with which code and
which values, produced the policy.

**Prompt.** Table of (hyperparameter, value, source). Source is one
of {"paper default", "SB3 default", "swept — see §O-1", "org
default"}.

**Acceptance criterion.** Every hyperparameter the training run
actually consumed is in the table (dump the config, do not re-type).
Any value that is not a cited default has a one-line justification.

#### R-4 — Data (dataset / demonstrations / replay seed)

**Purpose.** Characterize every piece of data that touched
training.

**Prompt.** Table with rows:
- training dataset (if offline RL);
- demonstrations (if any);
- replay buffer seed data (if any);
- pretrained encoder checkpoints (if any).
For each: size, source, hash (SHA256 prefix), license, provenance
notes (who collected, when, under what task).

**Acceptance criterion.** Every data input has a hash and a source.
No row is "shared drive" or "local copy". OWASP ML02 and ML06
mappings are populated in the frontmatter if demos or pretrained
artifacts are present.

#### R-5 — Training configuration (env, sim, hardware)

**Purpose.** Pin the physical and virtual stack.

**Prompt.** Bullet list:
- simulator and version (MuJoCo 3.x, SAPIEN x.y, Isaac Sim x.y);
- parallelization (N envs, M GPUs, framework);
- total wall-clock, total env steps, total gradient steps;
- hardware (GPU model, CPU, RAM).

**Acceptance criterion.** Someone with the same hardware and the
same code SHA can reproduce the run to within ≤ 10 % wall-clock.

#### R-6 — Evaluation protocol

**Purpose.** Pin how the policy was scored, before any numbers
appear.

**Prompt.** Bullet list:
- evaluation environment (same as training? held-out task? shifted
  conditions?);
- seed set (list or range);
- number of episodes per seed;
- metrics: primary + secondary;
- success predicate (if different from training).

**Acceptance criterion.** The eval protocol is independent of the
numbers — a reader can predict what the metrics look like from the
protocol alone. The MITRE ATLAS tactic in the frontmatter maps to
the shifted-condition cells, if any.

#### R-7 — Results (quantitative)

**Purpose.** Report what the sweep saw.

**Prompt.** At minimum:
- per-task table of mean metric + 95 % bootstrap CI + N seeds;
- IQM across the last K checkpoints;
- steps-to-threshold (median, if crossed);
- if a baseline is being compared: the baseline runs under the same
  protocol with a clearly stated identity.

**Acceptance criterion.** CIs are present. Means without CIs are a
reject. Single-seed results are a reject. Comparison baselines are
re-run under the same protocol, not quoted from a different
report.

#### R-8 — Risk and safety assessment

**Purpose.** Call out the known failure modes before the policy
ships.

**Prompt.** Numbered list; for each risk:
- risk description;
- which OWASP ML Top 10 row it maps to;
- what evidence (from §R-7 or elsewhere) the report has that the
  risk is below or above tolerable threshold;
- mitigation status: {mitigated, accepted, open}.

**Acceptance criterion.** At minimum four risks are enumerated:
dataset / demo poisoning (ML02), supply chain (ML06), evaluation
drift (MITRE ATLAS evaluation posture), unsafe-reward hacking
(ML09). Each with evidence or an explicit accept-risk decision.

#### R-9 — Decision and recommendation

**Purpose.** Make the report *actionable*.

**Prompt.** One paragraph that answers: should this policy ship?
Should it be a baseline? Should it be re-run? What is the
follow-on?

**Acceptance criterion.** The paragraph states one of: {"ship as
module default", "ship as scoped artifact (named scope)", "do not
ship, open follow-ons X and Y"}. "Interesting result" is not a
decision.

#### O-10 — Lessons learned and open questions

**Purpose.** Capture the diagnostic signal the quantitative tables
cannot. Optional but encouraged.

#### R-11 — Artifacts and provenance

**Purpose.** Make every output locatable.

**Prompt.** Table with rows: `checkpoint_uri`, `training_log_uri`,
`eval_log_uri`, `report_pdf_uri`, `code_sha`, `env_sha`,
`demo_sha256` (if applicable).

**Acceptance criterion.** Every artifact URI resolves. If an
artifact was removed, the row is marked `[deprecated, removed on
<date>]` rather than deleted.

### 2.3 Report template — `templates/rl-report.md`

```markdown
---
title: "TITLE — fill in"
owner: "@you"
reviewers: []
status: "draft"
version: "v1"
report_date: "YYYY-MM-DD"
code_sha: ""
checkpoint_uri: ""
run_id: ""
tags: []
rmf_mapping: []
owasp_ml_top10: []
atlas_tactics: []
---

## 1. Task

<!-- Benchmark or custom env, version, obs/act space, horizon,
success predicate. Numerical where possible. -->

## 2. Algorithm and hyperparameters

| Hyperparameter | Value | Source |
|---|---|---|
| … | … | … |

<!-- `Source` is one of: paper default | SB3 default | swept | org
default. Values that are not cited defaults need a one-line
justification below the table. -->

## 3. Data

| Role | Source | Size | SHA256 (first 16) | License | Notes |
|---|---|---|---|---|---|
| … | … | … | … | … | … |

<!-- At minimum: dataset (if offline), demos (if any), pretrained
encoders (if any), replay seed (if any). -->

## 4. Training configuration

- **Simulator / env:** …
- **Parallelization:** … envs on … GPUs, framework …
- **Wall-clock:** … / **Env steps:** … / **Gradient steps:** …
- **Hardware:** …

## 5. Evaluation protocol

- **Env:** …
- **Seeds:** …
- **Episodes/seed:** …
- **Primary metric:** …
- **Secondary metrics:** …
- **Success predicate:** …

## 6. Results

| Cell | N | Mean ± CI | IQM | Steps-to-threshold |
|---|---|---|---|---|
| … | … | … | … | … |

<!-- Baseline rows under the same protocol go here, clearly
labeled. -->

## 7. Risk and safety assessment

1. **Dataset / demo poisoning (OWASP ML02).** Evidence: …
   Status: mitigated | accepted | open.
2. **Supply chain (OWASP ML06).** Evidence: …
   Status: …
3. **Evaluation drift (MITRE ATLAS evaluation posture).**
   Evidence: …
4. **Reward hacking / unsafe behavior (OWASP ML09).**
   Evidence: …
5. **[Additional risks as needed.]**

## 8. Decision and recommendation

<!-- One paragraph. Must end with one of:
- "Ship as module default."
- "Ship as scoped artifact: <scope>."
- "Do not ship; open follow-ons: 1. …, 2. …"
-->

## 9. (Optional) Lessons learned and open questions

<!-- Free-form. -->

## 10. Artifacts and provenance

| Role | URI | Checksum / SHA |
|---|---|---|
| Checkpoint | | |
| Training log | | |
| Eval log | | |
| Code SHA | | |
| Env SHA | | |
```

### 2.4 Worked example — `examples/sac-cubestack-v1.md`

The worked example instantiates the template against the SACfD
PickCube-v1 run from exercise-06. Abridged:

```markdown
---
title: "ManiSkill PickCube-v1 (state) — SACfD — 2026-12-15"
owner: "@jferguson"
reviewers: ["@rl-reviewer-1", "@rl-reviewer-2"]
status: "approved"
version: "v1"
report_date: "2026-12-15"
code_sha: "7f3c…9a2b"
checkpoint_uri: "s3://rl-artifacts/robotics/sacfd/pickcube-v1/2026-12-15/final.pt"
run_id: "sacfd-pickcube-20261215-7f3c"
tags: ["sacfd", "maniskill", "pickcube-v1", "manipulation", "state-obs"]
rmf_mapping: ["Govern 1.1", "Map 3.3", "Measure 2.5", "Measure 2.11", "Manage 3.1"]
owasp_ml_top10: ["ML02", "ML06"]
atlas_tactics: ["TA0004-evaluation-under-shift (unused: no held-out objects)"]
---

## 1. Task
ManiSkill v3.0 `PickCube-v1` (SHA `e4f5…g6h7`). Obs: 42-D state
(robot proprio + cube pose). Act: 8-D delta pose target. Horizon:
200 steps. Success: `info.success == 1` at terminal step.

## 2. Algorithm and hyperparameters
SACfD on SB3 2.x. Hyperparameters taken verbatim from `tasks.yaml`
in `robotics-ml-engineer-solutions/mod-107/ex-06/`; see §10 for
code SHA.

| Hyperparameter | Value | Source |
|---|---|---|
| lr | 3e-4 | SB3 default |
| batch_size | 256 | SB3 default |
| demo_fraction | 0.25 | SACfD paper default |
| bc_pretrain_steps | 10 000 | SACfD paper default |
| … | … | … |

## 3. Data

| Role | Source | Size | SHA256 (first 16) | License | Notes |
|---|---|---|---|---|---|
| Demonstrations | `haosulab/ManiSkill` dataset v3.0 motionplanning demos | 1 000 eps | `a1b2c3d4e5f6g7h8` | Apache-2.0 | Scripted MP planner; verified success rate 100 % on load |

## 4. Training configuration
MuJoCo 3.x via SAPIEN 3.x. 32 envs on 1× A100 40 GB. Wall-clock
4 h 20 m. 1 000 000 env steps, 1 000 000 gradient steps + 10 000
BC-pretrain steps.

## 5. Evaluation protocol
Same env as training. Seeds `[10 000..10 049]` (disjoint from
training). 50 episodes per seed × 5 seeds. Primary: success rate.
Secondary: mean episode length on success; max contact force.
Success predicate: `info.success == 1`.

## 6. Results

| Cell | N seeds | Success rate ± CI | IQM | Steps-to-80 % |
|---|---|---|---|---|
| SACfD, PickCube-v1, state | 5 | 0.95 [0.90, 1.00] | 0.95 | 400 K |
| SAC, PickCube-v1, state (baseline, same protocol) | 5 | 0.72 [0.60, 0.84] | 0.74 | 950 K |
| PPO, PickCube-v1, state (baseline, same protocol) | 5 | 0.21 [0.10, 0.32] | 0.18 | not crossed |

## 7. Risk and safety assessment
1. **Demo poisoning (ML02).** Demos are from the published dataset,
   SHA-pinned, scripted. Status: mitigated.
2. **Supply chain (ML06).** Simulator is MuJoCo 3.x + SAPIEN 3.x,
   both pinned. Benchmark at SHA `e4f5…`. Status: mitigated.
3. **Evaluation drift (ATLAS).** Eval seeds disjoint from training;
   no object-shift leg. Status: open — add train/test object split
   before shipping to real robot.
4. **Reward hacking (ML09).** Max contact force in eval: 18 N
   (below 50 N limit). Status: mitigated.

## 8. Decision and recommendation
**Ship as scoped artifact: ManiSkill PickCube-v1 single-object
baseline for the manipulation program.** Not yet shippable to a real
robot pending the ATLAS-aligned held-out-object evaluation (see §7.3,
open).

## 10. Artifacts and provenance

| Role | URI | Checksum |
|---|---|---|
| Checkpoint | s3://rl-artifacts/robotics/sacfd/pickcube-v1/2026-12-15/final.pt | SHA `b2c3…` |
| Training log | s3://rl-artifacts/.../training.jsonl | SHA `c3d4…` |
| Eval log | s3://rl-artifacts/.../eval.jsonl | SHA `d4e5…` |
| Code SHA | `7f3c…9a2b` in `robotics-ml-engineer-solutions` | — |
| Env SHA | `e4f5…g6h7` in `haosulab/ManiSkill` | — |
| Demo SHA | `a1b2c3d4e5f6g7h8` | — |
```

### 2.5 Review checklist — `review-checklist.md`

```markdown
# RL-Reporting Standard v1 — Review Checklist

Open the candidate report and tick each box. Any **[R]** box
unchecked is a rejection. **[O]** boxes are advisory.

### Header
- [R] All frontmatter keys populated.
- [R] `code_sha` resolves (`git cat-file -t <sha>`).
- [R] `checkpoint_uri` resolves OR marked `pending-upload` with a date.

### §1 Task
- [R] Benchmark name and SHA/tag present.
- [R] Obs dim, act dim, horizon, success predicate stated numerically.

### §2 Algorithm + HPs
- [R] All HPs the run consumed are in the table.
- [R] Every non-default HP has a one-line justification.

### §3 Data
- [R] Every data input has a SHA256 (first 16+ chars) and a source.
- [R] Licenses stated.

### §4 Training config
- [R] Simulator + version, parallelization, wall-clock, env steps,
      grad steps, hardware all present.

### §5 Eval protocol
- [R] Seeds listed or ranged.
- [R] Episodes/seed ≥ 10 for continuous-metric evaluation,
      ≥ 50 for binary-success evaluation.
- [R] Eval seeds disjoint from training seeds.

### §6 Results
- [R] Mean + 95 % CI present (bootstrap CI preferred).
- [R] ≥ 5 seeds per reported cell.
- [R] Baseline rows under the same protocol, not quoted externally.
- [O] IQM and steps-to-threshold present.

### §7 Risk and safety
- [R] At least four risks enumerated.
- [R] Each risk has evidence or an explicit accept-risk.

### §8 Decision
- [R] Paragraph ends with one of: "Ship as module default", "Ship
      as scoped artifact: <scope>", "Do not ship; open follow-ons".

### §10 Artifacts
- [R] Every artifact URI resolves or is marked `pending-upload`.
- [R] Demo SHA + Code SHA + Env SHA all recorded.

### Governance mappings
- [R] `rmf_mapping`, `owasp_ml_top10`, `atlas_tactics` lists in
      frontmatter each have ≥ 1 entry.
```

### 2.6 Governance mapping — AI RMF / OWASP / ATLAS

Each required section maps to the governance framework as follows.
This mapping is **informative** in the standard but reviewers check
that each report's frontmatter populates at least the rows below:

| Section | NIST AI RMF | OWASP ML Top 10 | MITRE ATLAS |
|---|---|---|---|
| R-2 Task | Map 3.3, Govern 1.4 | — | — |
| R-3 Algorithm + HPs | Measure 2.5 | ML06 (if pretrained) | — |
| R-4 Data | Map 3.1, Measure 2.11 | ML02, ML06 | — |
| R-5 Training config | Measure 2.5 | ML06 | — |
| R-6 Evaluation | Measure 2.7, 2.11 | — | Evaluation posture |
| R-7 Results | Measure 2.11 | — | Evaluation posture |
| R-8 Risk + safety | Manage 3.1, 3.2 | ML02, ML06, ML09 | Goal misgeneralization |
| R-9 Decision | Govern 1.1, Manage 1.1 | — | — |
| R-11 Artifacts | Govern 1.5, Measure 2.5 | ML06 | — |

## 3. Validation steps

1. **Standard file exists and parses.** `standard.md` opens; all
   section headers in the order declared in §2.
2. **Template file matches standard.** Every **R** section in the
   standard has a slot in `templates/rl-report.md`.
3. **Worked example conforms.** `examples/sac-cubestack-v1.md`
   passes the `review-checklist.md` with no **R** box unchecked.
4. **Change-control process is actionable.** `standard.md` names
   the file to open (`docs/rfcs/`), the reviewers (`.CODEOWNERS`),
   and the versioning rule.
5. **Governance mappings are populated.** The worked example's
   frontmatter has non-empty `rmf_mapping`, `owasp_ml_top10`, and
   `atlas_tactics` lists.
6. **Checklist is executable.** A second reviewer, independently,
   reaches the same accept/reject decision as the first on the
   worked example.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Standard file with version, owner, change control | Absent | Present, no change-control | Present + patch/minor/major rules |
| Required sections listed with R/O markers | Absent | Present, no R/O | R/O + acceptance criterion per section |
| Report template file matches standard | Absent | Partial | 1-to-1 with required sections |
| Worked example instantiates every required section | Absent | Partial | Every section populated |
| Worked example passes the checklist | Fails | Passes with warnings | Clean pass |
| AI RMF / OWASP / ATLAS mapping present | Absent | One of three | All three, section-by-section |
| Review checklist is executable without the author in the room | Narrative | Checklist, R/O not marked | R/O-marked, maps to standard sections |
| Change-control rules named (patch / minor / major) | Absent | One tier | All three with reviewer rules |
| Scope bounds stated (what reports does this apply to?) | Absent | Mentioned | Stated with explicit exclusions |
| Deprecation handling named | Absent | Mentioned | Versioned deprecation markers |

**Pass threshold:** 13 / 20, with **no 0** on "standard exists",
"template matches", "worked example", or "checklist is executable"
rows.

## 5. Common mistakes

- **Writing the standard as prose, not as a template + checklist.**
  Standards that cannot be mechanically checked are not used.
- **One huge section called "Methodology".** Breaks the review
  workflow — reviewers cannot point at "section N is missing".
  Split into R-2 through R-6.
- **No change-control process.** v1 becomes obsolete the day after
  it ships; without a versioning rule, it dies.
- **Governance as appendix, not required fields.** AI RMF / OWASP /
  ATLAS mappings should be mandatory frontmatter, not optional
  closing paragraphs.
- **No decision slot.** The report answers "what are the numbers?"
  and not "should we ship?". Decision-less reports are discarded.
- **No scope definition.** Every laptop smoke test gets dragged
  through the standard and the review bandwidth collapses. Bound
  scope early.
- **Review checklist that is a summary of the standard, not a
  binary decision tool.** The checklist must be *faster* to execute
  than reading the standard.
- **Treating the standard itself as un-versioned.** The standard is
  a shared artifact; it needs its own `version:` + `supersedes:`
  lines or two teams will diverge on what "the standard" means.
- **Not pinning "baseline runs under the same protocol" as a
  rubric item.** Quoting a baseline from a paper with a different
  seed set and different HP is an obvious cheat.
- **Making all sections required.** A reviewer who routinely
  rejects on "O-10 is missing" trains authors to pad. Keep O-10
  optional.
- **No worked example.** Standards without a worked example are
  routinely interpreted differently by every team.

## 6. References

- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).** Section
  R-7 (Results) inherits its statistical discipline.
  <https://arxiv.org/abs/2108.13264>
- **Henderson et al. — Deep RL That Matters (AAAI 2018).**
  <https://arxiv.org/abs/1709.06560>
- **Mitchell et al. — Model Cards (FAccT 2019).** Reference
  structure for ML-artifact reports.
  <https://arxiv.org/abs/1810.03993>
- **Gebru et al. — Datasheets for Datasets (CACM 2021).** Reference
  for the Data section. <https://arxiv.org/abs/1803.09010>
- **NIST AI Risk Management Framework (AI RMF 1.0).**
  Govern / Map / Measure / Manage used as the frontmatter mapping.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** Risk surface rows
  mapped to report sections.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation-under-shift posture referenced in §R-6
  and §R-8. <https://atlas.mitre.org/>
- **ISO/IEC/IEEE 29148 — Systems and software engineering —
  Requirements engineering.** Standards-document conventions;
  verify the clause before citing.
  <https://www.iso.org/standard/72089.html>
