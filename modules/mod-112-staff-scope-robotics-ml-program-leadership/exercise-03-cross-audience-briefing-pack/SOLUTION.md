# exercise-03: Cross-Audience Briefing Pack — Solution

> Module: `mod-112-staff-scope-robotics-ml-program-leadership`
> Paired learning file: `lessons/mod-112-staff-scope-robotics-ml-program-leadership/exercises/exercise-03-cross-audience-briefing-pack.md`
> Exercise type: design exercise (briefing pack across four audiences) with grading rubric

## 1. Solution overview

A robotics-ML staff engineer explains the same system to very
different audiences in a single week: an executive wants a
one-slide decision, an operator wants a runbook, a regulator
wants a conformity trace, and a peer engineer wants the
architecture. A **briefing pack** is the artifact that lets one
staff engineer serve all four audiences without writing four
contradictory stories. The grader is checking whether the
learner can hold the facts constant while varying the lens.

The pack is built around **one chosen system** (the learner
picks a specific policy or product — e.g., "the mixed-SKU
depalletisation policy pi_pnp_v3.2.1 shipped to Acme
Fulfillment's DC #2"). Each audience gets its own artifact
derived from the same ground truth:

1. **Executive brief** — one page, decision-oriented.
2. **Operations runbook** — one page, action-oriented for the
   on-call engineer and the cell operator.
3. **Regulator / safety-officer package** — a conformity trace
   mapped to the applicable standard(s).
4. **Peer-engineer / technical deep dive** — the design doc for
   the next staff engineer who has to debug it.

Plus:

- **Shared fact sheet** (`facts.yaml`). The single source of
  truth the four artifacts read from. If a number appears in
  two artifacts, it appears in `facts.yaml` once.
- **Translation key** (`translation.md`). Terms and metrics
  that change language per audience (e.g., Wilson lower-CI
  success rate → executive "worst case we'll see is X").

Grader priorities:

1. **One system, named and specific.** Not "our robot"; the
   specific policy SHA, hardware, cell, and date.
2. **Facts are reconciled.** Every quantitative claim appears
   in `facts.yaml` with a provenance link. Audience artifacts
   quote facts, not invent them.
3. **Each audience artifact answers *its* question.** The
   executive brief answers "ship or hold?". The runbook
   answers "what do I do when the robot stops?". The
   regulator package answers "how does this meet Clause X of
   standard Y?". The deep-dive answers "how does this work?".
4. **No fact contradicts another.** Shipping the pack with a
   "97%" in the exec deck and a "0.92 (Wilson 0.88–0.95)" in
   the deep-dive without stating they're the same measurement
   is a `0` on the reconciliation axis.
5. **Regulator package maps to real clauses.** The learner
   cites the clause number and version of the standard. If the
   clause cannot be verified, it is flagged
   `<!-- verify-source: ... -->` rather than invented.

Normative references drawn on below:

- **NIST AI Risk Management Framework.** *Govern* and the Map
  → Measure → Manage decomposition align with the four audience
  artifacts (executive = Govern/Manage; operations = Manage;
  regulator = Govern + evidence; engineer = Map + Measure).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **ISO 10218-1 / ISO 10218-2** (industrial robots safety) and
  **EU Machinery Regulation 2023/1230 + EU AI Act** are the
  conformity surfaces for the regulator package; the specific
  clauses depend on the system. Learners cite the current
  published text, not a prior edition.
- **OWASP ML Top 10** and **MITRE ATLAS.** Threat framing in
  the deep-dive and the regulator package.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

The example system is **`pi_pnp_v3.2.1`** — the mixed-SKU
depalletisation policy from
[[exercise-01-robotics-ml-roadmap-for-one-org]] — shipped to
Acme Fulfillment's DC #2, cell 03, on 2026-11-15. Numbers
below are illustrative; the pack's structure is the graded
artifact.

### 2.1 `facts.yaml` — the shared fact sheet

```yaml
system:
  policy_name: "pi_pnp_v3.2.1"
  policy_sha: "ab1234..."
  training_sim: "Isaac Lab 1.x.x; DR narrowed from sysID_2026_11.json"
  training_recipe: "mod-105 ex-02 (sysID + residual) + mod-105 ex-04 (massive parallel)"
  task_family: "mixed-SKU depalletisation"
  hardware:
    robot: "KUKA KR-210; s/n redacted"
    end_effector: "custom parallel-jaw + vacuum hybrid"
    camera: "ZED 2i overhead + RealSense D435i wrist"
    cell: "DC #2, cell 03; photo cell03_2026_11_01.jpg"
  cell_safety_scope: "ISO 10218-2:2011 compliant; audit 2026-09"

eval:
  contract_id: "sim2real-mixedSKU-2026_11"
  contract_version: "2.0"
  n_episodes: 200
  n_sessions: 8
  real_success_rate: 0.915
  real_wilson_95ci: [0.874, 0.945]
  sim_success_rate: 0.942
  sim_real_gap_pp: 2.7
  acceptance_target_success_rate: 0.90
  acceptance_wilson_lower: 0.85
  outcome: "Pass"
  stop_work_triggers_fired: 0
  failure_mode_breakdown:
    grasp_miss: 0.051
    drop_in_place: 0.023
    timeout: 0.011

deployment:
  go_live_date: "2026-11-20"
  owner_oncall: "A. Example (ML) + R. Example (Robotics)"
  rollback_plan: "revert to pi_pnp_v3.1.4 within 10 minutes; SOP RB-001"
  monitoring_dashboard: "<grafana link>"
  alert_warning_threshold: "trailing-100 success < 0.90"
  alert_page_threshold: "trailing-100 success < 0.85 OR any stop-work"

risk:
  register_rows_touched:
    - "ex-04/REG-03 — vision-camera DR coverage"
    - "ex-04/REG-02 — finger-pad wear"
    - "ex-04/REG-09 — policy supply-chain integrity (OWASP ML06)"
  residual_risk_level: "Low"

references:
  - "mod-105 ex-06 transfer-eval contract pattern"
  - "mod-111 ex-03 watchdog + e-stop deployed on cell 03"
  - "ISO 10218-2:2011 clauses 5.2 and 5.10 — risk assessment and integrated manufacturing systems"
```

Design decisions:

- **Every number has a single home.** The exec brief and the
  deep-dive quote from here.
- **Provenance is pinned.** Policy SHA, cell photo, audit
  date. A reviewer in 12 months can tell what was deployed.
- **Risk-register cross-links.** Each risk item names the
  exercise-04 register row; a reviewer traces the risk forward.

### 2.2 Executive brief (one page)

```markdown
# pi_pnp_v3.2.1 shipping decision — exec brief (2026-11-16)

## Decision requested
Approve go-live for mixed-SKU depalletisation at DC #2, cell 03, on 2026-11-20.

## One-line answer
Yes for cell 03. Passes the pre-committed cell-03 cutover contract at
91.5% success with a Wilson 95% lower bound of 87.4%, against the
contract's 85% lower-bound threshold. This does **not** clear the
portfolio-level N1 milestone on its own.

## Why it matters
First passing eval of the Q4 cutover pack; **progress toward, not
clearance of,** Now horizon item N1 on the roadmap (N1 requires
Wilson lower ≥ 0.90 across both pilot cells for two consecutive
weeks — this is the first cell and first week). Second pilot cell
and the second passing week remain before N1 can be declared clear
and before the Q1 push to DC #3 (Next horizon X2) can unblock.

## What could go wrong
- Camera DR coverage underestimates DC #3 (register row REG-03).
  Mitigation: added to Next-horizon risk tracking.
- Finger-pad wear is not in sysID (REG-02). Mitigation: weekly
  wear inspection, scheduled replacement at 2000 picks.

## Dollars + time
- Cost to date: 2.0 engineer-quarters
- Revenue impact (quarter): unlocks mixed-SKU revenue line
- Rollback cost: 10 minutes, SOP RB-001

## Signoffs received
- ML lead (A. Example) — 2026-11-15
- Robotics lead (R. Example) — 2026-11-15
- Safety lead (C. Example) — 2026-11-15

## Ask
Approve monitoring thresholds (warning 0.90, page 0.85).
No capital request. No headcount request.
```

Design decisions:

- **Decision requested in the first line.** The exec reads the
  first line; a well-written brief lets them stop there.
- **Dollars + time, not engineering jargon.** "Wilson lower
  bound" appears only in the "why" section with its executive
  translation; the rest of the artifact reads for a
  non-engineer.
- **What-could-go-wrong is budgeted, not catastrophised.**

### 2.3 Operations runbook (one page)

```markdown
# pi_pnp_v3.2.1 — operations runbook (cell 03, DC #2)

## What is running
- Policy `pi_pnp_v3.2.1` (SHA `ab1234...`)
- Watchdog + e-stop per mod-111 ex-03; green status required

## Normal operation
- Boot cell to "ready" state; watchdog shows green
- Policy starts on operator "go"
- Target rhythm: 15 picks / minute; 20 s per pick acceptable

## Dashboards
- Primary: <grafana link>
- Alerts route to #ops-cell-03 on Slack and PagerDuty rotation "DC2-primary"

## Thresholds
- Warning: trailing-100 success drops below 90%
- Page: trailing-100 success drops below 85% OR any stop-work trigger

## On warning
1. Confirm cell lighting is 650 ± 50 lux
2. Check finger-pad wear (visual + replace if > 2000 picks)
3. Confirm no new SKUs introduced without an eval update
4. If still degraded for 30 min, page the ML on-call

## On page
1. **Stop-work:** hit cell e-stop
2. Confirm no human in cell
3. Rollback to `pi_pnp_v3.1.4` per SOP RB-001 (ETA 10 min)
4. Open incident ticket in INCIDENTS board
5. Notify safety lead C. Example and ML lead A. Example

## On stop-work trigger (collision, over-force, cube off table, etc.)
1. Policy is **automatically halted** by watchdog; do not restart
2. Preserve cell state for review (video capture retained 90 days)
3. Call Robotics on-call R. Example
4. Do not restart until Safety signoff

## Known quirks
- First run of the morning: expect a lower pick rate for ~5 min
  (thermal settle); not a page unless success drops below 80%
- Cardboard boxes with condensation: current policy misses ~20% of
  the time; log the SKU and route it off-policy

## Contacts
- ML on-call: A. Example (paged via PagerDuty)
- Robotics on-call: R. Example
- Safety lead: C. Example
```

Design decisions:

- **Numbers match `facts.yaml`.** The warning / page thresholds
  are the same thresholds the executive brief quotes.
- **Step-by-step, not prose.** The operator at 3 a.m. does not
  read paragraphs.
- **Known quirks are listed.** An operator who is surprised
  twice stops trusting the runbook.
- **Stop-work authority is at the operator.** The runbook
  reiterates the safety-signoff item from the eval contract.

### 2.4 Regulator / safety-officer package

```markdown
# Conformity package — pi_pnp_v3.2.1 at cell 03, DC #2

## Scope
Industrial robot ML policy for mixed-SKU depalletisation on a
KUKA KR-210 in a caged cell. Jurisdiction: US; regulatory
scope: OSHA general duty clause; ISO 10218-1 / ISO 10218-2
voluntary conformance; ANSI/RIA R15.06 adopted.

## Mapping to ISO 10218-2:2011
| Clause | Requirement | Evidence |
|---|---|---|
| 5.2 (risk assessment) | Documented risk assessment covering intended use, foreseeable misuse | ex-04 register rows REG-03, REG-02, REG-09; audit 2026-09 |
| 5.10 (integrated manufacturing systems) | Perimeter guarding, safety-rated stop | cell 03 safety audit 2026-09; e-stop meets mod-111 ex-03 architecture |
| 5.11 (safety-related control system) | Category and performance-level evaluation | watchdog + e-stop PLd per ISO 13849-1 (verify current cell certification before citing) |

(Each cited clause number should be verified against the current
ISO 10218-2 edition the cell is certified against; this
walkthrough uses the 2011 edition, since Acme's cell audit cites
that version.)

## Mapping to NIST AI RMF
| Function | Evidence |
|---|---|
| Govern | Signoff chain on transfer-eval contract v2.0; staged policy-release procedure (SOP POL-REL-001); roadmap (ex-01) |
| Map | Risk register (ex-04); capability baseline |
| Measure | Transfer-eval contract execution (mod-105 ex-06); monitoring thresholds in runbook |
| Manage | Rollback plan SOP RB-001; incident protocol in runbook; weekly operations review |

## Mapping to OWASP ML Top 10 (where relevant to a deployed
policy)
| Entry | Evidence |
|---|---|
| ML02 data poisoning | Data-ingest manifest signing per roadmap item X3; sign-off on training-batch provenance |
| ML05 model theft | Policy artefact signed and stored in restricted registry; access logged |
| ML06 ML supply chain | Policy SHA pinned in the contract and this package; dependency SBOM available on request |
| ML09 output integrity | Independent sensor counting during eval; monitoring dashboard tracks drift |

## Change-control reference
- Staged policy-release procedure: SOP POL-REL-001 (1 cell → 3 cells → fleet, 2-week hold per stage; see ex-04 REG-01 mitigation. Not the engineer career rubric in ex-05.)
- Transfer-eval contract: mod-105 ex-06
- Rollback SOP: RB-001

## Residual risk
Low. See risk register rows REG-03, REG-02, REG-09 for ongoing
monitoring items.

## Signoff chain
- Safety: C. Example (2026-11-15)
- ML: A. Example (2026-11-15)
- Robotics: R. Example (2026-11-15)
- Cell audit: external auditor (2026-09) — report ref AC-2026-09

## Verification notes
- ISO 10218-2 clause numbers: verify against the specific
  edition the cell is certified against. The 2011 edition is
  referenced here; later edits of the standard or Technical
  Report ISO/TS 15066 (collaborative-robot applications) may
  apply for different cell topologies.
  <!-- verify-source: confirm the cell is certified to 2011 vs a later ISO 10218-2 edition and update clause numbers accordingly -->
- EU jurisdiction: EU Machinery Regulation 2023/1230 and EU AI
  Act apply only when shipping to EU markets; see mod-111 ex-08
  for the conformity path.
```

Design decisions:

- **Clause numbers are cited, not paraphrased.** A regulator
  reads the clause; the package must name it.
- **Uncertainty is flagged, not invented.** The `verify-source`
  note surfaces the version ambiguity.
- **Cross-references to other exercises.** The rubric expects
  evidence to trace to artifacts the team maintains, not
  one-off assertions in this package.

### 2.5 Peer-engineer / technical deep-dive

```markdown
# pi_pnp_v3.2.1 — technical deep-dive

## System
Mixed-SKU depalletisation policy. ResNet-50 visual encoder
(imagenet-pretrained, fine-tuned on DROID + internal data) +
transformer policy head; 7-DoF joint commands at 30 Hz.
Trained in Isaac Lab with narrowed DR sampled from a sysID
posterior over KUKA KR-210 dynamics; residual policy against
a KUKA built-in trajectory follower.

## Inputs / outputs
- Input: overhead ZED 2i RGB + depth @ 30 Hz; wrist RGB @ 30
  Hz; proprioception (joint + gripper) @ 1 kHz downsampled to
  30 Hz.
- Output: 7-DoF joint velocity command @ 30 Hz with gripper
  open/close bit.

## Training pipeline
- Dataset: ~12 M steps simulated (Isaac Lab), ~250 k steps real
  (DROID + internal).
- DR table: mod-105 ex-01 v1.4.
- SysID posterior: sysid_2026_11.json (ex-02 artifact).
- Reward: tracking + grasp success + collision penalty +
  energy regulariser.
- Phase 1: asymmetric PPO teacher.
- Phase 2: student with proprioceptive-history encoder.

## Evaluation
- Contract: sim2real-mixedSKU-2026_11 v2.0
- Protocol: 8 sessions × 25 episodes across 3 operators + 2
  SKU cohorts.
- Measured: 91.5% success, Wilson 95% [0.874, 0.945].
- Failure-mode breakdown: see facts.yaml.
- Sim baseline: 94.2% over 300 episodes.

## Deployment
- Policy served from on-cell NUC with Jetson Orin coprocessor
  for vision inference (mod-111 ex-01 TensorRT-Torch export).
- ROS 2 realtime kernel per mod-111 ex-02; watchdog + e-stop
  per mod-111 ex-03.
- Rollback: pi_pnp_v3.1.4 is hot-standby; replaceable by SOP
  RB-001 in ≤ 10 minutes.

## Known limitations
- Condensation on cardboard: 20% miss rate; SKU is routed off-
  policy manually.
- Finger-pad wear: not in sysID; scheduled wear replacement at
  2000 picks.
- Camera DR coverage underestimates DC #3 lighting; retraining
  on DC #3 data a Next-horizon item.

## Diagnostics
- Grafana dashboard: trailing-100 success; per-SKU breakdown;
  mean time-to-success.
- Per-episode trace: `/policy_action`, `/joint_states`,
  `/success_flag`, overhead camera at 30 fps (90-day
  retention).
- To debug a drop: grep `/success_flag == 0`; join against the
  SKU manifest; sample 5 episodes for video review.

## Security posture
- Policy SHA pinned; artifact signed in internal registry.
- Data ingest manifest signed per roadmap X3; red-team drill
  passed in Q3 (OWASP ML02 / ML06).
- Threat model: see MITRE ATLAS mapping in the regulator
  package; ATLAS-aligned adversary scenarios tracked in
  register rows REG-09 (supply chain) and REG-04 (poisoned
  teleop).

## Open questions
- Does a VLA fine-tune beat this pipeline on new-SKU bootstrap
  cost? → L1 experiment in mod-112 ex-01 roadmap.
- Can we remove the wrist camera? → not until the overhead
  depth noise floor improves.

## Who to ask
- Perception: K. Example
- Policy: D. Example
- Deployment: J. Example
- Safety sign-off: C. Example
```

Design decisions:

- **Architecture block names the layers, not just "neural
  network".** A peer debugging in 6 months needs this.
- **Known limitations are honest.** Deep-dives that omit these
  cost teams weeks when the limitation is rediscovered.
- **Diagnostics section is executable.** The grep commands are
  the same ones the on-call uses in the runbook.
- **Open questions link to roadmap items.** Keeps the deep-
  dive tied to the plan of record.

### 2.6 Translation key

```markdown
| Concept | Deep-dive language | Runbook language | Regulator language | Exec language |
|---|---|---|---|---|
| Success rate | 0.915 Wilson 95% [0.874, 0.945] | trailing-100 > 90% | 91.5% against a 90% target | "Hits the bar with margin" |
| Wilson lower CI | 0.874 | — (operators see trailing-100) | 87.4% lower 95% CI | "Our uncertainty on the eval success rate goes down to about 87% under these test conditions; not a guarantee against future distribution shift" |
| Stop-work trigger | watchdog halts policy | hit e-stop; preserve state | ISO 10218-2 clause 5.11 safety-rated stop | "Robot stops itself" |
| DR table | mod-105 ex-01 v1.4 | — | "Documented sim randomisation protocol" | — |
| Rollback | revert to v3.1.4 in 10 minutes | SOP RB-001 | change control reference | "10-minute rollback plan" |
```

Design decision: **translation keys prevent accidental
contradiction.** A reviewer compares the 4 artifacts
side-by-side; the translation key is the reconciliation table.

## 3. Validation steps

1. **One system, named.** Policy SHA, hardware, cell, dates
   appear identically in each artifact.
2. **`facts.yaml` reconciles.** Every number in every artifact
   can be grep'd back to `facts.yaml`.
3. **Audience fit, measured by first-sentence test.** The
   executive brief's first sentence answers "ship or hold?".
   The runbook's first sentence tells the operator what to do.
   The regulator package's first sentence names the standard.
   The deep-dive's first sentence states what the system is.
4. **Regulator package cites clause numbers, not paraphrases.**
5. **Any unverifiable claim flagged** with
   `<!-- verify-source: ... -->`.
6. **Cross-links to other exercises hold.** References to
   exercise-01 horizon items, exercise-04 register rows, and
   exercise-05 rubric exist and resolve.
7. **Translation key covers every term that appears in two
   artifacts with different wording.**
8. **Signoff chain identical across artifacts.**
9. **Runbook's thresholds match the executive brief's
   thresholds match the eval contract's acceptance thresholds.**
10. **Deep-dive and regulator package agree on the threat
    model** (OWASP / ATLAS mapping is not re-invented between
    them).

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Shared `facts.yaml` with single source of truth for every quantitative claim | Numbers scattered | Partial reconciliation | Full reconciliation, provenance pinned |
| Executive brief: decision, one-line answer, why, what-could-go-wrong, ask | Narrative | Missing one element | All elements, one page |
| Operations runbook: normal ops, thresholds, warning, page, stop-work, known quirks | Narrative | Missing one path | All paths, step-by-step |
| Regulator package: clause-level mapping to the applicable standard(s); NIST AI RMF function map; OWASP / ATLAS as relevant | Paraphrased | Clause numbers for one standard | Clause numbers across standards, uncertainty flagged |
| Peer-engineer deep-dive: architecture, I/O, training, eval, deployment, known limits, diagnostics, security posture, open questions | Partial | Most sections | All sections, diagnostics executable |
| Translation key for every concept that is phrased differently across artifacts | None | Partial | Full key |
| No fact contradicts another; signoffs identical | Contradictions present | One contradiction | Reconciled |
| References to other mod-112 / mod-105 / mod-111 exercises resolve; no invented citations | Invented or missing | Some | All |

**Pass threshold:** 12 / 16, with **no 0** on reconciliation
or no-invented-citations.

## 5. Common mistakes

- **One deck, four audiences.** A single slide deck shown to
  all four is almost always wrong for three of them.
- **Facts duplicated and drifted.** The exec deck says 97%
  because that was the number two weeks ago; the deep-dive
  says 91.5%. Reconcile via `facts.yaml`.
- **Executive brief buries the decision.** The exec reads the
  first line.
- **Runbook written in engineering prose.** The operator
  wants a step list.
- **Regulator package paraphrases the standard.** The
  regulator wants clause numbers.
- **Regulator package invents clause numbers.** If unsure,
  flag `<!-- verify-source: ... -->` — do not fabricate.
- **Deep-dive missing limitations.** Teams rediscover known
  limitations at cost; writing them down is the cheapest
  insurance.
- **Threat model only in the regulator package.** The deep-
  dive and the regulator package must agree; divergence
  creates audit risk.
- **Translation key omitted.** The first reviewer to compare
  two artifacts finds the first divergence.
- **Signoff chain inconsistent across artifacts.** If the
  safety lead signed the contract but is missing from the
  regulator package, the regulator package is incomplete.
- **Horizons referenced without links.** "This is for the Q1
  milestone" needs a horizon-item id.
- **The pack grows into a book.** The exec brief is one page.
  The runbook is one page. The regulator package maps clauses
  and points at evidence; it does not re-litigate the
  evidence.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** The
  Govern / Map / Measure / Manage decomposition the regulator
  package uses.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **ISO 10218-1 / ISO 10218-2** — industrial-robot safety
  standards; clause citations in the regulator package must
  name the specific edition the cell is certified against.
- **ISO/TS 15066** — collaborative-robot applications technical
  report; consult if the cell has cobot topology.
- **ANSI / RIA R15.06** — US adoption of ISO 10218; relevant
  to the US-jurisdiction example.
- **EU Machinery Regulation 2023/1230 + EU AI Act** — EU
  market conformity; see mod-111 ex-08 for the conformity path.
- **OWASP Machine Learning Security Top 10.** Entries ML02,
  ML05, ML06, ML09 map onto the deployed-policy threat
  surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Threat model vocabulary and ATT&CK-style
  decomposition used in the deep-dive security posture.
  <https://atlas.mitre.org/>
- **mod-105 exercise-06 (sim-to-real transfer-eval contract).**
  The acceptance thresholds and failure-mode decomposition
  quoted in the exec brief and runbook come from here.
- **mod-111 exercise-01 / 02 / 03 / 08.** Deployment,
  real-time kernel, watchdog + e-stop, EU conformity — the
  deep-dive and regulator package cite these.
- **[[exercise-01-robotics-ml-roadmap-for-one-org]]** (this
  module). Horizon items the exec brief references.
- **[[exercise-04-portfolio-scope-robot-risk-register]]** (this
  module). Register rows the regulator package traces evidence
  to.
- **[[exercise-05-robotics-ml-engineer-promotion-rubric-authoring]]**
  (this module). Engineer career rubric (L3–L7); the ML and
  robotics leads who sign the regulator package are evaluated
  against its Deployment & Safety Discipline dimension. The
  change-control procedure itself is SOP POL-REL-001, not
  ex-05.
