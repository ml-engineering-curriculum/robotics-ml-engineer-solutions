# exercise-08: IL-Recipe Standard Authoring — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-08-il-recipe-standard-authoring.md`
> Exercise type: design exercise (standard/template authoring) with grading rubric

## 1. Solution overview

The output of Exercises 02–07 is a small zoo: an ACT recipe, a
Diffusion-Policy recipe, a scaled-IL program plan, two rig
collection protocols, a dataset-ingest spec, and a LeRobot-publish
playbook. Each is useful in isolation, but a team that runs more
than one IL program at a time needs **a standard** — a single,
versioned document that defines how every IL recipe in the
organization is written, reviewed, and shipped.

This exercise asks the learner to **author an IL-Recipe Standard**:
the template every per-task recipe in the organization conforms to.
It is a *governance* exercise, not an implementation one. The
deliverables are:

1. A written **IL-Recipe Standard v1** (`standard.md`) that
   specifies the required sections, mandatory metadata, review
   workflow, and change-control process for any team producing
   an IL recipe in this organization.
2. A **recipe template** (`templates/recipe.md`) that is the
   starting point for a new recipe; every required section exists
   and every placeholder is tagged for the author to fill in.
3. A **worked example recipe** (`examples/shelf-tidy-v1.md`) that
   instantiates the template for a concrete task, demonstrating
   that the standard is not merely aspirational.
4. A **review checklist** (`review-checklist.md`) that reviewers
   use to accept or reject a recipe PR.

The grader cares about four things:

1. **The standard is executable.** A reviewer can pick up the
   checklist, read a candidate recipe, and decide yes/no without
   calling the author.
2. **Every section has a stated purpose.** No section is "write
   stuff here"; each has a prompt plus an acceptance criterion.
3. **The standard is versioned and has a change-control process.**
   v1 is explicit; the path to v1.1 is defined.
4. **Governance is first-class.** AI RMF Govern/Map/Measure/Manage
   mapping, OWASP ML Top 10 mapping, MITRE ATLAS mapping — not an
   appendix but woven into the required sections.

The example recipe used in the worked artifact is the **shelf tidy
Mobile ALOHA program** from Exercises 05 and 07, so the reader can
see every section of the template populated against a task they
already recognize.

Normative references drawn on below:

- **ACT + ALOHA recipe (Zhao et al., RSS 2023).** Reference IL
  recipe #1. <https://arxiv.org/abs/2304.13705>
- **Diffusion Policy recipe (Chi et al., RSS 2023 / IJRR 2024).**
  Reference IL recipe #2. <https://arxiv.org/abs/2303.04137>
- **ALOHA Unleashed (Zhao et al., CoRL 2024).** Reference for
  scaled-IL program conventions. <https://arxiv.org/abs/2410.13126>
- **LeRobot project.** Reference implementation and dataset format
  the standard aligns to. <https://github.com/huggingface/lerobot>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** The
  governance framework the standard embeds.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10.** Risk surface rows the standard maps each
  recipe section to.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation-under-shift conventions the standard
  mandates in the eval section. <https://atlas.mitre.org/>
- **IEEE 830-1998 (SRS) / ISO/IEC/IEEE 29148.** Reference
  conventions for standards-document structure (sections,
  numbered requirements, change control). Where cited, verify
  the clause. <https://standards.ieee.org/ieee/830/1222/>

## 2. Implementation (worked answer)

### 2.1 Standard structure — top of `standard.md`

```markdown
# IL-Recipe Standard v1

Status: Accepted.
Scope: Any imitation-learning recipe produced by this organization
       for training a policy that will be deployed to a physical or
       simulated robot owned or operated by this organization.
Effective date: <YYYY-MM-DD>.
Supersedes: none.

## 1. Purpose

Every per-task IL recipe in the organization conforms to this
standard. The standard exists so that (a) any team member can
pick up a recipe and reproduce a result, (b) reviewers can decide
yes/no without a conversation, (c) governance can trace every
recipe to the AI RMF function, OWASP ML risk row, and MITRE ATLAS
evaluation posture it addresses, and (d) when a problem is found,
the change-control process is unambiguous.

## 2. Normative references

- NIST AI RMF 1.0 — <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 —
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — <https://atlas.mitre.org/>
- LeRobot Dataset format reference —
  <https://github.com/huggingface/lerobot>

## 3. Required sections of a recipe

Every recipe document MUST contain Sections A–L as defined in
Section 4. A missing section is a review-blocking defect.

## 4. Section definitions

See the per-section prompts and acceptance criteria below.
```

The first-page structure deliberately mirrors the **IEEE/ISO
standards layout** (Status / Scope / Purpose / Normative
references / Requirements), because reviewers are faster on
familiar structure.

### 2.2 The required sections — A through L

Each section has a *name*, a *purpose*, a *prompt* (what the
author writes), and an *acceptance criterion* (what the reviewer
checks).

| Section | Name | Purpose | Prompt | Acceptance |
|---|---|---|---|---|
| A | Identity | Who, what, when | Recipe ID, task name, program codename, owner, revision, effective date | All fields present and non-empty |
| B | Scope and intended use | Define the task and the deployment envelope | Task description, success predicate, horizon, deployment surface (lab / in-house / customer), "not intended for" | Deployment surface explicit; "not intended for" is non-empty |
| C | Policy class | Which IL algorithm | Named algorithm (BC / DAgger / ACT / Diffusion Policy / VQ-BeT / Pi0 adapter / custom), with citation | Named + citation present |
| D | Data plan | Dataset lineage | Source datasets (local collection OR LeRobot Hub ID + revision); episode counts; operator roster; collection protocol reference; manifest hash | All six items present; manifest hash is a real SHA |
| E | Hyperparameters | Full training spec | Network, optimizer, batch size, LR schedule, training steps, EMA, chunk/horizon, image encoder | Every value present; "same as paper" is accepted with the exact citation |
| F | Deviations from the reference | Honest divergences | Row per divergence: component, paper value, local value, reason | Every divergence has a reason tied to a measurement or constraint |
| G | Training pipeline | Execution recipe | Command line, container / lock file, training compute, wall-clock budget | Command line reproducible on target hardware |
| H | Inference recipe | Execution at deployment | Control rate, scheduler (if diffusion), temporal ensembling (if ACT), warm-up, latency budget | Latency budget in ms at target hardware; p50 + p95 |
| I | Evaluation protocol | How success is measured | N episodes, seeds, scenes, raters, success predicate, per-operator / per-scene splits, CI method | N ≥ 50; Wilson CI or equivalent; splits explicit |
| J | Governance mapping | AI RMF / OWASP / ATLAS | Table mapping sections D, G, H, I to AI RMF functions and OWASP ML rows | ≥ 1 row per AI RMF function; ≥ 1 OWASP row; ATLAS posture stated |
| K | Change control | How to amend | Who approves a minor change; what triggers a major version bump | Owner list non-empty; version rules explicit |
| L | References | Full citations | Papers, docs, companion recipes | ≥ 3 external references |

Design decisions:

- **A table, not a form.** Reviewers scan tables. A form hides the
  acceptance criteria next to the prompt, which is the single
  biggest predictor of "accurate review in under an hour".
- **"Not intended for" in Section B.** Explicit negative scope is
  how you keep a research recipe from being lifted into a
  customer deployment.
- **Deviations table (Section F) is mandatory even if empty.**
  "No deviations" is itself a claim the reviewer should verify.
- **Section J governance mapping is a *cross-section* table, not
  a dump.** It forces the author to map each previous section to
  a framework row; absent rows surface fast.
- **Section K defines version rules.** Without it, "we updated
  the recipe" is ambiguous.

### 2.3 The template — `templates/recipe.md`

The template is what authors copy. Each section carries the
acceptance criterion inline so the author self-checks before
submitting.

```markdown
# Recipe: <TASK_NAME> v<MAJOR.MINOR>

<!-- Section A: Identity. ACCEPTANCE: all fields non-empty. -->
- Recipe ID: <recipe-task-vX.Y>
- Task: <one-line>
- Program codename: <program>
- Owner: <name + handle>
- Effective date: <YYYY-MM-DD>
- Revision: <vX.Y>
- Status: <draft | accepted | superseded>

## B. Scope and intended use
<!-- ACCEPTANCE: deployment surface explicit; "not intended for" non-empty. -->
- Task: <description>
- Success predicate: <bool rule>
- Horizon: <seconds>
- Deployment surface: <lab / in-house / customer / none>
- Not intended for: <explicit scope-out>

## C. Policy class
<!-- ACCEPTANCE: named algorithm + citation present. -->
- Algorithm: <BC | DAgger | ACT | Diffusion Policy | VQ-BeT | Pi0 adapter | custom>
- Reference: <citation URL>
- Variant / head: <UNet | Transformer | ... >

## D. Data plan
<!-- ACCEPTANCE: all six items present; manifest hash is a real SHA. -->
- Source datasets: <local-id or HF-hub-id@revision>
- Episodes (train/val): <N / M>
- Operators: <list of UUIDs or codes>
- Collection protocol reference: <URL or path>
- Manifest SHA-256: <value>
- Known issues: <bulleted list; empty list is OK but must be literal>

## E. Hyperparameters
<!-- ACCEPTANCE: every value present; "same as paper" accepted only with a cited reference. -->
- Network: <description>
- Optimizer: <name, lr, wd, betas, warmup>
- LR schedule: <const | cosine | linear-with-warmup>
- Batch size: <N>
- Training steps: <N>
- EMA: <decay>
- Chunk / horizon: <k, n_action_steps, n_obs_steps>
- Image encoder: <name + pretraining source>
- Normalization: <min-max | z-score + per-stat location>

## F. Deviations from the reference
<!-- ACCEPTANCE: table of divergences, each with a reason. Empty is acceptable but must be stated. -->
| Component | Paper default | Local value | Reason |
|---|---|---|---|
| (none) | — | — | — |

## G. Training pipeline
<!-- ACCEPTANCE: command line reproducible on target hardware. -->
- Command: `<full command>`
- Container / lock file: <link>
- Training compute: <GPU type + count>
- Wall-clock budget: <hours>
- Seeds: <list>

## H. Inference recipe
<!-- ACCEPTANCE: latency budget in ms at target hardware; p50 + p95. -->
- Control rate: <Hz>
- Scheduler (if applicable): <DDIM | DDPM | ...>
- Temporal ensembling (if applicable): <m value>
- Observation warm-up: <describe>
- Latency budget: p50 <ms>, p95 <ms> on <hardware>

## I. Evaluation protocol
<!-- ACCEPTANCE: N ≥ 50; Wilson CI or equivalent; splits explicit. -->
- N episodes: <N ≥ 50>
- Seeds: <range>
- Scenes: <list or reference>
- Rater: <human | scripted predicate>
- Per-operator split: <yes / no + how>
- Per-scene split: <yes / no + how>
- Confidence interval method: <Wilson | bootstrap>
- Success predicate: <rule>

## J. Governance mapping
<!-- ACCEPTANCE: ≥ 1 row per AI RMF function; ≥ 1 OWASP row; ATLAS posture stated. -->
| Section | AI RMF function | OWASP ML row | ATLAS posture | Mitigation |
|---|---|---|---|---|
| D | Map, Manage | ML02, ML06 | eval-under-shift includes shifted scene |  … |
| G | Govern | — | — | pinned container, logged seeds |
| H | Measure, Manage | ML09 | — | latency SLO + alert |
| I | Measure | — | eval-under-shift | per-operator split + Wilson CI |

## K. Change control
<!-- ACCEPTANCE: owner list non-empty; version rules explicit. -->
- Owner: <name>
- Reviewers: <at least two>
- Minor bump (vX.Y → vX.(Y+1)): any change not affecting training
  data, eval protocol, or deployment envelope
- Major bump (vX.Y → v(X+1).0): training data change, eval protocol
  change, policy class change
- Deprecation: superseded recipes are tagged `Status: superseded` with
  a pointer to the successor; files are not deleted

## L. References
<!-- ACCEPTANCE: ≥ 3 external references. -->
- <citation>
- <citation>
- <citation>
```

### 2.4 Worked example — `examples/shelf-tidy-v1.md`

The worked example is Section-by-Section mapped to the Mobile
ALOHA shelf-tidy task from Exercises 05 and 07. Snippets:

```markdown
# Recipe: shelf-tidy-mobile-aloha v1.0

- Recipe ID: shelf-tidy-mobile-aloha-v1.0
- Task: Pick items from a back-room shelf and place them in a labeled bin.
- Program codename: unleashed-kitchen-v1 (related: Exercise 04 program)
- Owner: A. Example <@aex>
- Effective date: 2026-12-01
- Revision: v1.0
- Status: accepted

## B. Scope and intended use
- Task: As above.
- Success predicate: all items in bin after ≤ 60 s wall-clock, human rater.
- Horizon: 60 s.
- Deployment surface: lab-only. Not shipped to customer sites.
- Not intended for: front-of-house customer-facing operation; outdoor
  environments; untrained operators.

## C. Policy class
- Algorithm: Diffusion Policy (Transformer denoiser).
- Reference: Chi et al., RSS 2023.
- Variant / head: Transformer denoiser, DDIM-10 at inference.

## D. Data plan
- Source datasets: my-org/shelf-tidy-v1@v1.0.
- Episodes: 450 train / 50 val.
- Operators: [A, B, C, D].
- Collection protocol reference:
  modules/mod-106-imitation-learning-and-demonstration-programs/exercise-05-umi-and-mobile-aloha-demonstration-rigs/
- Manifest SHA-256: <value>.
- Known issues: episodes 102, 274 quarantined (2-frame base-cam drop).

## E. Hyperparameters
... (full values) ...

## F. Deviations from the reference
| Component | Paper default | Local value | Reason |
|---|---|---|---|
| Image encoder | ViT | ResNet-18 | Compute budget; the paper tolerates either |
| Horizon | 16 | 24 | Shelf-tidy's primitives are longer than PushT |

... (continues through Sections G–L) ...

## J. Governance mapping
| Section | AI RMF function | OWASP ML row | ATLAS posture | Mitigation |
|---|---|---|---|---|
| D | Map, Manage | ML02, ML06 | — | signed manifest; pinned HF revision |
| D | Map | ML09 | eval-under-shift | lighting-shift scene in val set |
| G | Govern | ML05 | — | signed checkpoint bucket; no weights on rigs |
| H | Measure, Manage | ML09 | — | latency SLO 50 ms p95 at control rate 30 Hz |
| I | Measure | — | eval-under-shift | per-operator split + Wilson CI; 1 shifted scene |

## K. Change control
- Owner: A. Example.
- Reviewers: B. Trainer, C. Governance.
- Minor bump: hyperparameter sweep inside the recipe; no new data; no new eval scene.
- Major bump: new dataset revision; new policy class; new deployment surface.
- Deprecation: upon acceptance of v2.0, mark this v1.0 as `Status: superseded`.
```

The worked example is what the standard is *for*; it is included in
the repo so a new author can diff a blank template against a filled
one and see what a complete recipe looks like.

### 2.5 Review checklist — `review-checklist.md`

Reviewers use the checklist to decide. Any `No` is a review-blocking
defect.

```markdown
# IL-Recipe Review Checklist

## Hygiene
- [ ] Section A: Recipe ID, owner, revision, status all set.
- [ ] Section B: deployment surface explicit; "not intended for" non-empty.
- [ ] Section C: algorithm + citation present.

## Data
- [ ] Section D: dataset revision pinned (SHA or HF revision tag).
- [ ] Section D: manifest hash present and validates against the published dataset.
- [ ] Section D: known issues section non-boilerplate.

## Training
- [ ] Section E: every hyperparameter has a value.
- [ ] Section F: deviations table present even if empty.
- [ ] Section G: command line complete; container pinned.

## Deployment
- [ ] Section H: latency p50 + p95 at named hardware.
- [ ] Section H: scheduler / temporal ensembling settings logged if applicable.

## Evaluation
- [ ] Section I: N ≥ 50; seeds explicit.
- [ ] Section I: per-operator and per-scene splits defined.
- [ ] Section I: CI method named (Wilson or bootstrap).

## Governance
- [ ] Section J: ≥ 1 row per AI RMF function.
- [ ] Section J: ≥ 1 OWASP ML row.
- [ ] Section J: ATLAS evaluation posture stated.
- [ ] Section K: owner and reviewer list non-empty.
- [ ] Section K: minor/major bump rules explicit.

## References
- [ ] Section L: ≥ 3 external references.
- [ ] All external URLs reachable at review time.

## Approval
- [ ] Two reviewers sign off (names + date).
- [ ] Companion dataset card (if any) is public at the pinned revision.
```

### 2.6 Change-control process — the lifecycle

Standard v1 defines the lifecycle for both the standard itself
*and* every recipe written against it.

**Standard lifecycle**

| Transition | Rule |
|---|---|
| `draft` → `accepted` | Two reviewer approvals (one governance, one training); 2-week comment period |
| `accepted` → `v1.1 draft` | Non-breaking addition (new optional section, clarifications); 1-week comment |
| `v1.x` → `v2.0 draft` | Breaking change (section added/removed/renamed, acceptance criterion changed) |
| `accepted` → `superseded` | A new major version is accepted; old remains accessible |

**Recipe lifecycle**

| Transition | Rule |
|---|---|
| `draft` → `accepted` | Review checklist all green + two reviewer sign-offs |
| `accepted` → `minor bump` | No new data / no new eval protocol / no new deployment surface |
| `accepted` → `major bump` | Data, policy, or eval protocol change |
| `accepted` → `superseded` | New version accepted; pointer added |
| `accepted` → `withdrawn` | Deployment surface changes to "none" (post-mortem) |

Design decisions:

- **Comment periods built in.** Standards accepted in 24 hours by
  one reviewer are standards that get ignored; two weeks is a
  common minimum.
- **Breaking change = major.** Clear rule; prevents "we snuck a
  section rename into v1.6" surprises.
- **Withdrawn is a first-class state.** Recipes that were once
  accepted but are no longer safe to use must be retired loudly.

### 2.7 Governance mapping of the standard itself

The standard's own governance posture — the standard is also a
piece of AI governance infrastructure:

| RMF function | How the standard addresses it |
|---|---|
| Govern | Section K defines ownership and change control |
| Map | Section B mandates deployment surface and "not intended for" |
| Measure | Section I mandates CI method and per-operator splits |
| Manage | Section J maps every recipe section to OWASP ML rows |

| OWASP ML row | How the standard addresses it |
|---|---|
| ML02 Data Poisoning | Section D mandates manifest hash + dataset revision |
| ML05 Model Theft | Section G mandates signed checkpoint bucket |
| ML06 AI Supply-Chain | Section G mandates pinned container; Section L mandates external references |
| ML09 Output Integrity | Section H mandates latency SLO + alert |

| ATLAS posture | How the standard addresses it |
|---|---|
| Eval under shift | Section I mandates per-scene / per-operator splits and ≥ 1 shifted scene |
| Characterize training distribution | Section D mandates operator roster and dataset lineage |

## 3. Validation steps

1. **The standard is self-consistent.** Every "MUST" clause in
   Section 1–4 of the standard maps to an acceptance criterion in
   Section 4; every acceptance criterion corresponds to a line in
   the review checklist.
2. **The template contains every required section.** `grep -c '^##' templates/recipe.md` ≥ 12 (Sections A–L + root title).
3. **The worked example passes the review checklist.** Every
   checkbox is tickable against `examples/shelf-tidy-v1.md`
   without additional information.
4. **The review checklist is executable.** A reviewer who has
   never seen the task can walk through the checklist in a single
   pass.
5. **Change-control rules are testable.** A trial "minor bump" PR
   is tried against the rules and either passes or fails per
   Section K rules.
6. **No overlap or gap.** The 12 required sections do not overlap
   (Section E hyperparameters vs Section G training pipeline:
   values vs execution) and do not leave gaps (ML risk mapping
   lives in Section J, not scattered).
7. **The standard references its dependencies at version.**
   NIST AI RMF 1.0, OWASP ML Top 10 (dated version), MITRE
   ATLAS (dated snapshot).
8. **All URLs resolve at authoring time.** Both in the standard
   itself and in the worked example.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Standard has Status / Scope / Effective date / Supersedes block | Absent | Partial | All present |
| Required sections A–L defined with purpose + prompt + acceptance | Fewer than 12 | 12 without acceptance criteria | 12 with acceptance criteria |
| Template file has a placeholder per section with inline acceptance | Absent | Placeholders only | Placeholders + inline acceptance |
| Worked example instantiates every section against a real task | Absent | Partial | All sections populated |
| Review checklist has an item per acceptance criterion | Missing items | Partial | 1:1 mapping |
| Governance mapping table (Section J) has all AI RMF functions and ≥ 3 OWASP rows | Partial | Missing OWASP | All four RMF + ≥ 3 OWASP + ATLAS |
| Change-control process is defined for both the standard and recipes | Absent | Only one of the two | Both |
| Normative references include NIST AI RMF, OWASP ML Top 10, MITRE ATLAS | Any missing | Present without versions | Present with dated versions |
| Standard is itself versioned | Absent | Version tag only | Version + supersedes field + status block |

**Pass threshold:** 12 / 18, with **no 0** on sections-A–L,
template, or review-checklist rows.

## 5. Common mistakes

- **Prompt-only sections ("write stuff here").** Without an
  acceptance criterion, the reviewer has no basis to reject.
- **No "not intended for" in Section B.** Every production
  incident where a research prototype got deployed can be traced
  to an unstated scope.
- **A template without a worked example.** Authors do not know
  what "good" looks like; the first few recipes are
  inconsistent.
- **Review checklist that is a prose paragraph.** A checklist that
  cannot be checked off is not a checklist.
- **Acceptance criterion weaker than the prompt.** E.g., prompt
  says "manifest hash" but acceptance says "present". Without
  "is a real SHA that validates", the field becomes a string "TBD".
- **Governance table at the back as an appendix.** Appendices are
  not read. Sections J must be at the body-level.
- **Standard with no change control.** The first PR that adds a
  section becomes a deadlock because there is no process.
- **Mix-up of version numbers.** Minor vs major rules must be
  mechanical; "we'll decide case-by-case" is a lie.
- **Omitting MITRE ATLAS.** Eval-under-shift is the single most
  common failure mode of IL recipes; ATLAS is the literature on
  it.
- **Listing frameworks without citations.** Reviewers cannot
  confirm compliance; the standard becomes aspirational.
- **Mandatory sections that can be satisfied by boilerplate.** Make
  the acceptance criterion specific enough that a template fill
  does not pass.
- **Forgetting that the standard itself needs governance.**
  Section 2.7 addresses it; omitting is a meta-failure.
- **Making the standard too long.** A standard that nobody reads
  does not help. Target ≤ 10 pages for v1; the worked example
  can be longer.
- **No "withdrawn" state.** Recipes that turn out to be unsafe
  must be retired loudly; a silent delete erases the lineage.
- **Overlapping sections (hyperparameters and training pipeline
  both specify the batch size).** Pick one; cross-reference from
  the other.

## 6. References

- **Zhao, Kumar, Levine, Finn — ACT + ALOHA (RSS 2023).**
  Reference recipe #1; informs Sections E and I of the standard.
  <https://arxiv.org/abs/2304.13705>
- **Chi et al. — Diffusion Policy (RSS 2023 / IJRR 2024).**
  Reference recipe #2; informs Sections C and H.
  <https://arxiv.org/abs/2303.04137>
- **Zhao et al. — ALOHA Unleashed (CoRL 2024).** Reference for
  scaled-IL program conventions; informs Section I's
  per-operator split mandate.
  <https://arxiv.org/abs/2410.13126>
- **LeRobot project.** Reference dataset format and training
  framework the standard aligns to.
  <https://github.com/huggingface/lerobot>
- **NIST AI Risk Management Framework (AI RMF 1.0).** Governance
  framework mapped in Section J of every recipe and in the
  meta-table in Section 2.7.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** Risk surface rows
  the standard maps each recipe section to.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation-under-shift conventions the
  standard mandates. <https://atlas.mitre.org/>
- **IEEE 830-1998 / ISO/IEC/IEEE 29148.** Reference conventions
  for standards-document structure.
  <https://standards.ieee.org/ieee/830/1222/>
