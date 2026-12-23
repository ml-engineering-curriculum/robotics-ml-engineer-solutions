# exercise-04: Portfolio-Scope Robot-Risk Register — Solution

> Module: `mod-112-staff-scope-robotics-ml-program-leadership`
> Paired learning file: `lessons/mod-112-staff-scope-robotics-ml-program-leadership/exercises/exercise-04-portfolio-scope-robot-risk-register.md`
> Exercise type: design exercise (risk-register template + worked rows) with grading rubric

## 1. Solution overview

A **portfolio-scope robot-risk register** is the artifact that
lets a staff engineer answer, on any day: *"What are the five
risks that can take our robotic fleet out of production today,
and who is working on each?"* Without it, teams track risks in
three incompatible ways — safety in a binder, security in Jira,
ML in a wiki — and the first incident shows how badly the three
diverged.

This exercise asks the learner to produce one register that
covers **safety, security, ML-specific, and operational** risks
across the whole robot fleet (every cell, every policy, every
integration), with explicit mappings to:

- **NIST AI Risk Management Framework** (Govern, Map, Measure,
  Manage functions)
- **OWASP ML Top 10** (deployed-ML risks)
- **MITRE ATLAS** (adversarial-ML tactics / techniques)
- Applicable safety standards (ISO 10218-1/-2, ISO/TS 15066,
  ISO 13482, IEC 61508, IEC 62061, FDA / EU regulators where in
  scope)

The register is **not** a list of everything that could ever go
wrong. It is a **scored, owned, review-cadenced, falsifiable**
list of risks the team has committed to tracking.

Deliverables:

1. **Register schema** (`register_schema.yaml`). The columns,
   their types, and their validation rules.
2. **Intake rules** (`intake.md`). How a candidate risk enters
   the register, who approves, and when.
3. **Scoring model** (`scoring.md`). Likelihood × impact
   decomposition with explicit bins and mitigation-adjusted
   residual score.
4. **Review cadence** (`cadence.md`). Weekly / monthly /
   quarterly review loops, attendees, and the trigger for
   promoting a row to an incident.
5. **Worked rows** — at least 10 rows filled across the four
   risk classes, with cross-links to the other mod-112
   exercises.
6. **Register YAML** (`register.yaml`). The machine-readable
   form of the worked rows.

Grader priorities:

1. **Portfolio scope.** The register covers every cell and
   every deployed policy. Per-cell registers are a failure
   mode; roll them up into one.
2. **Four risk classes represented.** Safety, security, ML-
   specific, and operational. Missing a class is a `0` on the
   coverage axis.
3. **Residual risk, not raw risk, is what drives review
   priority.** A high-likelihood / high-impact risk with a
   proven mitigation is lower residual than a low-likelihood /
   high-impact risk with none.
4. **Observable triggers for status changes.** Risk promotions
   and demotions are Boolean, not committee votes.
5. **Mapped to NIST AI RMF, OWASP ML Top 10, MITRE ATLAS, and
   applicable safety standards.** Each row cites the frame it
   lives in; a safety-only register misses ML-specific threats
   and vice versa.

Normative references:

- **NIST AI Risk Management Framework (AI RMF 1.0).** Govern /
  Map / Measure / Manage decomposition is the register's
  function column. The register is the Measure + Manage artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** ML01–ML10
  entries map onto rows in the security + ML-specific classes.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Adversarial-ML tactics / techniques; each
  relevant technique becomes a register row or a sub-item.
  <https://atlas.mitre.org/>
- **ISO 10218-1 / ISO 10218-2** (industrial robots safety),
  **ISO/TS 15066** (collaborative-robot application),
  **ISO 13482** (personal-care robots), **IEC 61508 / IEC 62061**
  (functional safety) — applicable depending on the fleet's
  regulatory scope.

## 2. Worked answer and implementation

### 2.1 Register schema

```yaml
register_schema:
  row:
    id: "REG-NNN (sequence)"
    title: "short, specific; one row per *distinct* failure mode"
    class: "safety | security | ml | operations"
    scope: "which cells / policies / products it applies to"
    rmf_function: "Govern | Map | Measure | Manage"
    frameworks:
      - "OWASP ML## | MITRE ATLAS ID | ISO/IEC clause | NIST RMF function"
    description: "two sentences, what could happen and why"
    likelihood_bin: "L0 (negligible) | L1 (rare) | L2 (occasional) | L3 (likely) | L4 (frequent)"
    impact_bin: "I0 (none) | I1 (minor) | I2 (moderate) | I3 (severe) | I4 (catastrophic)"
    raw_tier: "raw score = likelihood_bin x impact_bin -> Low | Medium | High | Critical"
    mitigations:
      - name: "<...>"
        status: "deployed | in-flight | planned"
        evidence: "<link or SOP id>"
    residual_tier: "Low | Medium | High | Critical (after mitigations)"
    owner: "one person"
    review_cadence: "weekly | monthly | quarterly"
    last_reviewed: "YYYY-MM-DD"
    promote_trigger: "Boolean condition that elevates the row to an incident"
    demote_trigger: "Boolean condition that lowers residual tier"
    cross_links:
      - "roadmap horizon id (ex-01)"
      - "paper that introduced the risk (ex-02)"
      - "deployed-policy evidence (ex-03)"
      - "related register rows"
    status: "active | monitoring | closed-mitigated | closed-obsolete"
```

Validation rules:

- Every row has `owner`, `residual_tier`, `promote_trigger`,
  `last_reviewed`.
- Rows with `residual_tier: Critical` have `review_cadence:
  weekly` and a deployed mitigation in flight, or they are
  automatically promoted to an incident.
- `frameworks` is non-empty — every row maps to at least one
  external frame.
- A row cannot carry `class: ml` without a NIST RMF function.

### 2.2 Intake rules

A new risk row enters through one of four surfaces:

1. **Monthly paper-reading cadence** (see
   [[exercise-02-monthly-paper-reading-cadence-template]]).
   Any OWASP / ATLAS / ISO refresh produces register-row
   candidates.
2. **Post-eval memo.** A `Probation` or `Fail` on the transfer-
   eval contract (mod-105 ex-06) produces register rows for
   each failure-mode diagnosis.
3. **Incident / near-miss.** Every closed incident ends with a
   register-row decision: "which row would have caught this?"
4. **Audit findings.** Safety / security audits produce rows
   directly.

Approval chain:

- **Safety rows:** safety lead approves + ML lead concurs.
- **Security + ML rows:** ML lead approves + security lead
  concurs.
- **Operations rows:** operations lead approves.
- All rows: the register owner signs off on scoring.

Design decision: **two-pair approval on safety and security**
prevents a single team closing the door on a cross-cutting
issue.

### 2.3 Scoring model

Likelihood bins (per **year**, portfolio-wide):

| Bin | Frequency | Example |
|---|---|---|
| L0 negligible | < 1 in 1000 robot-years | Novel adversarial exploit tightly scoped |
| L1 rare | 1 per 100 robot-years | Specific mechanical failure after calibration drift |
| L2 occasional | 1 per 10 robot-years | SKU-novelty-driven grip failure on a specific cardboard variant |
| L3 likely | 1 per robot-year | Finger-pad wear producing a drop |
| L4 frequent | > 1 per robot-year | Policy-success drift beyond warning threshold |

Impact bins:

| Bin | Example |
|---|---|
| I0 none | A log-only annoyance, no operational effect |
| I1 minor | Cell down < 30 min, no safety event, no data exposure |
| I2 moderate | Cell down < 1 shift, or minor data exposure, or audit finding |
| I3 severe | Fleet-wide impact, extended downtime, reportable safety event, ML security breach |
| I4 catastrophic | Injury to a worker, major data exfiltration, regulatory action |

Raw tier matrix:

|   | I0 | I1 | I2 | I3 | I4 |
|---|---|---|---|---|---|
| L0 | Low | Low | Low | Med | High |
| L1 | Low | Low | Med | High | Critical |
| L2 | Low | Med | Med | High | Critical |
| L3 | Low | Med | High | Critical | Critical |
| L4 | Med | High | High | Critical | Critical |

Residual tier is computed after applied mitigations:

- `deployed` mitigation moves tier one bin down.
- `in-flight` moves half a bin (round down, Critical→High only
  if evidence shows mitigation is partially effective).
- `planned` does not move tier.
- Mitigations must have **evidence** (SOP id, audit, test
  report) to count.

Design decisions:

- **Mitigations count only if they have evidence.** A paper
  mitigation with no SOP is a planned mitigation.
- **Residual tier, not raw tier, drives cadence.** A Critical
  residual tier forces weekly review and an in-flight
  mitigation; a Critical raw tier with deployed mitigation can
  sit at monthly.

### 2.4 Review cadence

```yaml
cadence:
  weekly:
    scope: "residual_tier: Critical"
    attendees: ["register owner", "row owner", "safety lead (if class=safety)"]
    duration_min: 20
    agenda:
      - trigger status
      - mitigation evidence delta
      - promotion / demotion decision
  monthly:
    scope: "residual_tier: High"
    attendees: ["register owner", "class leads"]
    duration_min: 45
    agenda:
      - trigger status for each row
      - new rows from intake surfaces this month
      - cross-link check (ex-01, ex-02, ex-03)
  quarterly:
    scope: "all rows"
    attendees: ["CTO", "ML lead", "Robotics lead", "Safety lead", "Operations lead"]
    duration_min: 90
    agenda:
      - framework refresh (OWASP, ATLAS, ISO)
      - closed-obsolete rows archived
      - scoring-model calibration vs trailing incidents
  incident_promotion_trigger:
    - "any promote_trigger fires"
    - "any Critical residual tier without an in-flight mitigation for > 2 weeks"
    - "any L4 likelihood observed on-fleet"
```

Design decisions:

- **Weekly for Critical only.** Weekly review of 60 rows is
  theatre. 2–5 Critical rows is the honest working set.
- **Quarterly calibration.** The scoring model is not
  immortal; last quarter's L2 may be this quarter's L4 if
  incident data says so.

### 2.5 Worked rows

Ten rows across the four classes. IDs are representative; a
real register uses an immutable sequence.

```yaml
rows:

  - id: "REG-01"
    title: "Policy regression after retrain not caught before fleet-wide rollout"
    class: "operations"
    scope: "all deployed policies on all cells"
    rmf_function: "Manage"
    frameworks: ["NIST AI RMF: Manage", "OWASP ML09"]
    description: >
      A retrained policy that passes eval on one cell is deployed
      fleet-wide. Cell-specific drift (lighting, SKU mix) shows up
      only after rollout, producing fleet-wide drop before monitoring
      alerts fire.
    likelihood_bin: "L3"
    impact_bin: "I3"
    raw_tier: "Critical"
    mitigations:
      - name: "Staged policy-release procedure (SOP POL-REL-001): 1 cell -> 3 cells -> fleet, with 2-week hold at each stage, gated on a passing transfer-eval contract at each stage"
        status: "deployed"
        evidence: "SOP POL-REL-001; per-stage contracts per mod-105 ex-06. (Not to be confused with the engineer career rubric in exercise-05.)"
      - name: "Per-cell transfer-eval contract (mod-105 ex-06) for cell-specific cutover"
        status: "deployed"
        evidence: "sim2real-<task>-<cell>-contract files in eval repo"
      - name: "Shadow-mode monitoring before promotion"
        status: "in-flight"
        evidence: "ops-ticket OPS-234"
    residual_tier: "High"
    owner: "A. Example (ML lead)"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any staged rollout skipped OR 2 consecutive cells show > 5 pp regression vs sim baseline"
    demote_trigger: "shadow-mode monitoring (OPS-234) deployed on >= 80% of cells"
    cross_links: ["ex-01: N1", "ex-03 pack regulator-package change-control", "SOP POL-REL-001 (staged policy release)"]
    status: "active"

  - id: "REG-02"
    title: "Finger-pad wear causes grasp drops not covered by sysID"
    class: "operations"
    scope: "all cells using the parallel-jaw end-effector"
    rmf_function: "Measure"
    frameworks: ["NIST AI RMF: Measure"]
    description: >
      Finger pads wear over ~2000 picks; the wear is outside the
      sysID posterior's domain-randomisation range, so the policy
      does not recover.
    likelihood_bin: "L3"
    impact_bin: "I1"
    raw_tier: "Med"
    mitigations:
      - name: "Scheduled pad replacement at 2000 picks per SOP M-004"
        status: "deployed"
        evidence: "SOP M-004"
      - name: "Daily visual wear inspection"
        status: "deployed"
        evidence: "SOP M-003"
      - name: "Extend sysID to include wear in next training run"
        status: "planned"
        evidence: "ex-01 L1 L-horizon tie-in"
    residual_tier: "Low"
    owner: "R. Example (Robotics lead)"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "> 2 wear-caused drops per robot-week"
    demote_trigger: "sysID retrain deployed; wear covered in DR table"
    cross_links: ["ex-03 deep-dive known limitations", "ex-01 L1 roadmap tie-in"]
    status: "active"

  - id: "REG-03"
    title: "Camera DR coverage underestimates new DC lighting"
    class: "ml"
    scope: "all cells deployed to a newly onboarded DC"
    rmf_function: "Map"
    frameworks: ["NIST AI RMF: Map", "OWASP ML09"]
    description: >
      A policy trained with DR on DC #1 + DC #2 lighting ranges
      drops performance when deployed to a DC with lighting outside
      those ranges, before the eval contract catches it.
    likelihood_bin: "L2"
    impact_bin: "I2"
    raw_tier: "Med"
    mitigations:
      - name: "Pre-deployment on-site lux survey; DR range extended before cutover"
        status: "deployed"
        evidence: "SOP D-002"
      - name: "Cell-specific eval contract per mod-105 ex-06"
        status: "deployed"
        evidence: "contract files"
    residual_tier: "Low"
    owner: "K. Example (Perception)"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any DC onboarded without lux survey"
    demote_trigger: "N/A — maintained as monitoring row"
    cross_links: ["ex-01 X2 (DC #3 pilot)", "ex-03 deep-dive known limitations"]
    status: "active"

  - id: "REG-04"
    title: "Training-data poisoning via unreviewed teleop contribution"
    class: "security"
    scope: "any policy trained on internally collected teleop data"
    rmf_function: "Govern"
    frameworks: ["OWASP ML02 (Data Poisoning)", "MITRE ATLAS: AML.T0020 Poison Training Data", "NIST AI RMF: Govern"]
    description: >
      A teleoperator contributes a batch of demonstrations that embed
      a backdoor trigger (e.g., a specific marker on the box drives a
      drop). The trigger makes it into a fine-tune.
    likelihood_bin: "L1"
    impact_bin: "I3"
    raw_tier: "High"
    mitigations:
      - name: "Signed manifest per training batch; teleop operators have signed keys"
        status: "in-flight"
        evidence: "ex-01 X3 roadmap item"
      - name: "Red-team drill: embed a known trigger, confirm it fails to land in a fine-tune"
        status: "planned"
        evidence: "ex-01 X3 L-horizon"
      - name: "Access control on teleop kiosks"
        status: "deployed"
        evidence: "SOP S-001"
    residual_tier: "High"
    owner: "SW platform lead"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "X3 manifest signing not deployed by end of Q1"
    demote_trigger: "X3 deployed AND red-team drill passes"
    cross_links: ["ex-01 X3", "ex-02 OWASP refresh intake"]
    status: "active"

  - id: "REG-05"
    title: "Model theft / policy exfiltration from on-cell NUC"
    class: "security"
    scope: "every cell NUC running a policy artifact"
    rmf_function: "Govern"
    frameworks: ["OWASP ML05 (Model Theft)", "MITRE ATLAS: AML.T0024 Exfiltration via Cyber Means", "NIST AI RMF: Govern"]
    description: >
      An attacker with network access to the cell NUC copies the
      policy artifact; policy weights are IP and in some scenarios
      enable adversarial-example generation.
    likelihood_bin: "L1"
    impact_bin: "I3"
    raw_tier: "High"
    mitigations:
      - name: "Policy artifact signed, stored in restricted registry, pulled on-boot"
        status: "deployed"
        evidence: "SOP S-010"
      - name: "Cell NUC network segment allows only inbound ops traffic"
        status: "deployed"
        evidence: "network ACL audit AC-2026-09"
      - name: "Access logs reviewed weekly"
        status: "deployed"
        evidence: "SOP S-011"
    residual_tier: "Medium"
    owner: "Security lead"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any unexplained artifact pull OR access log review finds > 0 anomalies in a month"
    demote_trigger: "N/A — maintained as monitoring row"
    cross_links: ["ex-03 regulator package OWASP map", "ex-02 OWASP refresh intake"]
    status: "active"

  - id: "REG-06"
    title: "Adversarial sticker or marker induces policy misbehaviour"
    class: "security"
    scope: "all cells with vision-driven policy"
    rmf_function: "Map"
    frameworks: ["OWASP ML01 (Adversarial Attacks) / ML09 (Output Integrity)", "MITRE ATLAS: AML.T0043 Craft Adversarial Data", "NIST AI RMF: Map"]
    description: >
      An attacker places a sticker / fiducial / printed pattern inside
      the cell's field of view and the policy misclassifies or mis-
      grasps.
    likelihood_bin: "L0"
    impact_bin: "I3"
    raw_tier: "Medium"
    mitigations:
      - name: "Cell is caged; non-operator access requires badge + video"
        status: "deployed"
        evidence: "SOP S-005"
      - name: "Policy monitors success rate; anomaly triggers investigation"
        status: "deployed"
        evidence: "runbook (ex-03)"
      - name: "Red-team adversarial-patch drill scheduled quarterly"
        status: "planned"
        evidence: "ex-02 quarterly refresh item"
    residual_tier: "Low"
    owner: "Security lead"
    review_cadence: "quarterly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any confirmed adversarial-patch attempt observed"
    demote_trigger: "N/A"
    cross_links: ["ex-03 regulator package OWASP map"]
    status: "active"

  - id: "REG-07"
    title: "Safety-rated stop fails under specific thermal condition"
    class: "safety"
    scope: "all cells with the Gen-2 e-stop hardware"
    rmf_function: "Manage"
    frameworks: ["ISO 10218-2: 5.11", "IEC 62061", "ISO 13849-1 PLd"]
    description: >
      Under a specific sustained thermal condition, the e-stop relay's
      response time has exceeded the 200 ms spec in bench testing.
      Confirmed root cause; patch in flight.
    likelihood_bin: "L1"
    impact_bin: "I4"
    raw_tier: "Critical"
    mitigations:
      - name: "Cell workload capped so that thermal condition cannot be reached operationally; cells blocked from exceeding target throughput"
        status: "deployed"
        evidence: "SOP T-002"
      - name: "Hardware patch (new relay batch) under qualification"
        status: "in-flight"
        evidence: "QUAL-2026-11-007"
    residual_tier: "High"
    owner: "C. Example (Safety lead)"
    review_cadence: "weekly"
    last_reviewed: "2026-11-15"
    promote_trigger: "any cell's thermal cap breached OR any e-stop response > 200 ms observed on-fleet"
    demote_trigger: "patched relay qualified AND deployed to >= 90% of fleet"
    cross_links: ["ex-01 N2", "ex-03 regulator package clause 5.11"]
    status: "active"

  - id: "REG-08"
    title: "Human enters safety envelope during pick"
    class: "safety"
    scope: "all cells with cobot-style light-curtain guarding"
    rmf_function: "Manage"
    frameworks: ["ISO 10218-2: 5.10", "ISO/TS 15066"]
    description: >
      A human crossing a light curtain while the robot is in motion
      is an injury risk. The system halts, but transient speed at
      halt matters.
    likelihood_bin: "L2"
    impact_bin: "I4"
    raw_tier: "Critical"
    mitigations:
      - name: "Guarded cell geometry; light curtain + fence; ISO 10218-2 audit passed"
        status: "deployed"
        evidence: "audit AC-2026-09"
      - name: "Power + force limits enforced in controller"
        status: "deployed"
        evidence: "controller config"
      - name: "Operator training + badge access"
        status: "deployed"
        evidence: "training records 2026-Q4"
    residual_tier: "Medium"
    owner: "C. Example (Safety lead)"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any curtain breach during motion OR > 1 near-miss per quarter"
    demote_trigger: "N/A"
    cross_links: ["ex-03 regulator package clause 5.10 / ISO/TS 15066 reference"]
    status: "active"

  - id: "REG-09"
    title: "Backdoor / supply-chain contamination of third-party dependency"
    class: "security"
    scope: "any policy depending on third-party weights, pretrained encoders, or datasets"
    rmf_function: "Govern"
    frameworks: ["OWASP ML06 (ML Supply Chain)", "MITRE ATLAS: AML.T0010 ML Supply Chain Compromise", "NIST AI RMF: Govern"]
    description: >
      A third-party encoder (e.g., DINOv2) or dataset (e.g., Open X-
      Embodiment) ships with a contamination or embedded signal that
      affects our policy.
    likelihood_bin: "L1"
    impact_bin: "I3"
    raw_tier: "High"
    mitigations:
      - name: "SBOM for every policy; dependency SHA pinned; dependency changes reviewed"
        status: "in-flight"
        evidence: "ex-01 X3"
      - name: "Red-team drill: known-trigger evaluation on representative inputs"
        status: "planned"
        evidence: "ex-02 quarterly refresh"
    residual_tier: "High"
    owner: "SW platform lead"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "any critical CVE on a pinned dependency OR unexplained drift coincident with dependency bump"
    demote_trigger: "SBOM + change review deployed AND red-team drill passes"
    cross_links: ["ex-01 X3", "ex-02 OWASP ML06 intake"]
    status: "active"

  - id: "REG-10"
    title: "Dataset drift between training and deployed distribution"
    class: "ml"
    scope: "all deployed policies"
    rmf_function: "Measure"
    frameworks: ["NIST AI RMF: Measure", "OWASP ML09 (Output Integrity)"]
    description: >
      The SKU mix, cell lighting, or operator behaviour drifts away
      from the training distribution faster than retraining cycles.
    likelihood_bin: "L3"
    impact_bin: "I2"
    raw_tier: "High"
    mitigations:
      - name: "Monthly drift dashboard; alert at 2-sigma per-feature drift"
        status: "deployed"
        evidence: "dashboard link"
      - name: "Monthly retraining cadence tied to drift-detection output"
        status: "in-flight"
        evidence: "ex-01 X1"
      - name: "Shadow-mode eval of candidate policy on-fleet"
        status: "planned"
        evidence: "OPS-234"
    residual_tier: "Medium"
    owner: "A. Example (ML lead)"
    review_cadence: "monthly"
    last_reviewed: "2026-11-01"
    promote_trigger: "drift alert sustained > 2 weeks OR a trailing-100 success drops below warning"
    demote_trigger: "shadow-mode + drift-triggered retraining deployed fleet-wide"
    cross_links: ["ex-01 X1", "ex-03 deep-dive diagnostics"]
    status: "active"
```

### 2.6 Register analytics

```yaml
portfolio_rollup:
  by_class:
    safety: {count: 2, critical_residual: 0, high_residual: 1}
    security: {count: 3, critical_residual: 0, high_residual: 2}
    ml: {count: 2, critical_residual: 0, high_residual: 0}
    operations: {count: 2, critical_residual: 0, high_residual: 1}
  by_tier:
    critical: 0
    high: 4
    medium: 3
    low: 3
  trend:
    last_quarter: {critical: 1, high: 3}
    this_quarter: {critical: 0, high: 4}
```

Design decision: the rollup is **the exec view**. The CTO
reads the rollup; the row owner reads the row. The rollup
feeds the exec brief in
[[exercise-03-cross-audience-briefing-pack]].

## 3. Validation steps

1. **Portfolio coverage.** Every cell and every deployed policy
   has at least one row that applies (`scope: all` rows count).
2. **Four classes populated.** Safety, security, ML,
   operations — each has at least one row.
3. **Every row cites at least one external frame.** OWASP /
   ATLAS / NIST / ISO as applicable.
4. **Every row has an owner.** No team names; one person.
5. **Promotion triggers are observable Booleans.**
6. **Residual tier computed from scoring model.** A reviewer
   can reproduce the tier by hand from the mitigations list.
7. **Critical residual rows have weekly cadence AND an
   in-flight or deployed mitigation.** A Critical row without
   mitigation action is an open incident, not a register row.
8. **Cross-links resolve.** References to exercise-01 / -02 /
   -03 / -05 slugs exist.
9. **Standards citations are real.** ISO clauses, OWASP IDs,
   ATLAS techniques verified against official sources. Any
   uncertain citation flagged `<!-- verify-source: ... -->`.
10. **Rollup matches rows.** A one-liner script summing the
    rows reproduces `portfolio_rollup`.
11. **Scoring-model calibration documented.** A scoring-model
    change in a given quarter has an auditable rationale.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Register schema: every column defined with validation rules | Columns only | Some validation | Full validation + required fields enforced |
| Intake rules: four surfaces, approval chain, two-pair approval on safety/security | Narrative | Surfaces named | Surfaces + approval chain + two-pair rules |
| Scoring model: likelihood × impact bins, raw tier matrix, residual tier rules (evidence-required mitigations) | Qualitative | Bins, no residual rule | Bins + raw + residual + evidence rule |
| Review cadence: weekly / monthly / quarterly scope, attendees, agendas, incident-promotion trigger | One cadence | Partial | All cadences + promotion trigger |
| Worked rows: ≥ 10, spanning four classes, every row with observable trigger and owner | < 10 or missing a class | Mostly complete | ≥ 10, all four classes, all triggers + owners |
| Framework mapping: each row cites NIST / OWASP / ATLAS / ISO as applicable; standards citations real | None | Some | All, uncertain ones flagged `verify-source` |
| Cross-links to ex-01 / -02 / -03 / -05; register feeds the briefing pack rollup | No cross-links | Partial | Full cross-link web |
| Rollup view: by class, by tier, trend; reproducible from rows | None | Numbers but not reproducible | Numbers + reproducible from rows |

**Pass threshold:** 12 / 16, with **no 0** on coverage,
observable-triggers, or real-citations.

## 5. Common mistakes

- **One register per cell.** Portfolios have structure. One
  register for all cells + a scope column.
- **Safety-only or security-only.** All four classes must be
  represented.
- **Raw tier drives cadence.** Mitigations that actually work
  should lower the cadence; otherwise the team optimises for
  the paperwork instead of the mitigation.
- **Mitigation with no evidence counts.** Papering over without
  SOP or test is planned, not deployed.
- **Promotion triggers that are committee votes.** A row's
  promotion is a Boolean. The committee reviews the trigger
  status, not re-decides the trigger.
- **Team as owner.** Rows need a named human.
- **Weekly review of 60 rows.** A weekly meeting that reviews
  every row is theatre; weekly is for Critical residual only.
- **Register and risk discussion diverge.** If the quarterly
  review surfaces risks not in the register, they're added at
  the meeting.
- **Framework columns are generic.** "Security" is not a
  framework entry; "OWASP ML02" is.
- **ISO clauses paraphrased.** Name the edition and the clause
  number.
- **Rollup computed by hand and contradicts rows.** Script it.
- **No trend view.** This quarter's 4 High rows were last
  quarter's 3 High + new intake; the delta matters.
- **Closed rows deleted.** `closed-mitigated` and
  `closed-obsolete` are retained for audit; deletion erases
  institutional memory.
- **Scoring model never recalibrated.** If last quarter's
  likelihood estimates are proved wrong by incident data,
  update them at the quarterly review and log the change.
- **Register has no owner.** The register itself has an owner
  separate from row owners; otherwise the thing drifts.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** The
  Govern / Map / Measure / Manage functions are the
  `rmf_function` column of every row.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** Entries ML01–
  ML10 map directly onto security + ML-specific row types.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Adversarial-ML tactics and techniques used
  as structured citations in the security rows; each AML.T####
  technique is a candidate row or sub-item.
  <https://atlas.mitre.org/>
- **ISO 10218-1 / ISO 10218-2** (industrial robots safety),
  **ISO/TS 15066** (collaborative-robot applications),
  **ISO 13482** (personal-care robots). Cite the applicable
  edition for the fleet's regulatory scope.
- **IEC 61508 / IEC 62061** (functional safety) and **ISO
  13849-1** (safety-related parts of control systems) for the
  safety-rated stop + performance-level discipline.
- **FDA 21 CFR 820 (quality system regulation)** and **IEC
  62304 (medical device software)** if any fleet member is a
  medical device; see mod-111 exercise-07.
- **EU Machinery Regulation 2023/1230 + EU AI Act** if EU
  market; see mod-111 exercise-08.
- **mod-105 exercise-06 (sim-to-real transfer-eval contract).**
  Post-eval memo surface for register intake.
- **mod-111 exercises 03–08.** The safety-rated stop
  architecture, industrial-robot safety slice, humanoid /
  cobot safety slice, surgical-robot slice, and EU conformity
  mapping are direct inputs to the register.
- **[[exercise-01-robotics-ml-roadmap-for-one-org]]** (this
  module). Register rows link to horizon items; mitigations
  often *are* horizon items.
- **[[exercise-02-monthly-paper-reading-cadence-template]]**
  (this module). Intake surface for new rows.
- **[[exercise-03-cross-audience-briefing-pack]]** (this
  module). Rollup feeds the exec brief and the regulator
  package.
- **[[exercise-05-robotics-ml-engineer-promotion-rubric-authoring]]**
  (this module). Engineer career rubric (L3–L7); the ML-lead
  owner of REG-01 is evaluated against its Deployment & Safety
  Discipline dimension. The staged policy-release procedure
  that mitigates REG-01 is tracked as SOP POL-REL-001, not in
  ex-05.
