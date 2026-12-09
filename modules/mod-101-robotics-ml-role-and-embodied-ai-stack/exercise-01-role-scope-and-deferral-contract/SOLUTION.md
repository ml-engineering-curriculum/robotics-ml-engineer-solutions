# exercise-01: Role Scope and Deferral Contract — Solution

> Module: `mod-101-robotics-ml-role-and-embodied-ai-stack`
> Paired learning file: `lessons/mod-101-robotics-ml-role-and-embodied-ai-stack/exercises/exercise-01-role-scope-and-deferral-contract.md`
> Exercise type: design (worked example + rationale + rubric)

## 1. Solution overview

A Staff-altitude **Robotics ML Engineer (RMLE)** sits inside an embodied-AI stack
that is deliberately co-owned. The exercise asks you to make that co-ownership
explicit: (a) write a one-page **role scope** that says what the RMLE *owns*,
*collaborates on*, and *defers*; and (b) write a short **deferral contract**
that defines *who gets the decision when the RMLE defers* and *what evidence
must travel with the handoff*.

The worked answer below gives:

1. A reference scope split across seven robot-stack domains (perception,
   state estimation, planning/control, policy learning, data/eval, sim-to-real,
   safety + deployment).
2. A deferral contract pattern with four fields (trigger, counter-party,
   evidence packet, exit condition).
3. A rubric a reviewer uses to grade a submitted scope + contract.
4. A set of failure modes that a graded submission should avoid.

All risk-language is anchored to the three listed official sources: the
**NIST AI Risk Management Framework (AI RMF 1.0)** core functions
(Govern / Map / Measure / Manage), the **OWASP Machine Learning Security
Top 10**, and **MITRE ATLAS**. See References for the primary URLs.

## 2. Implementation (worked answer)

### 2.1 Reference role scope (one-page)

| Domain | RMLE owns | RMLE collaborates on | RMLE defers to |
|---|---|---|---|
| Perception (vision, depth, tactile fusion) | Model architecture choice; training data curation; eval harness; drift monitors | Sensor selection & calibration budget (with hardware/sensing eng.); labeling schema (with ops) | Optical/mechanical sensor hardware selection (hardware eng.); safety-of-the-intended-functionality for the sensor (functional safety eng.) |
| State estimation (filtering, SLAM) | Learned components (e.g., learned front-ends, depth priors); evaluation on offline logs | Factor-graph / filter backbone (with controls/estimation eng.); map lifecycle (with mapping eng.) | Metric map geometry guarantees for safety cases (controls/safety eng.) |
| Planning & control | Learned skill models, residual policies, cost models | Hybrid planners (classical planner + learned heuristic); whole-body controller tuning (with controls eng.) | Low-level joint/torque control laws and stability proofs (controls eng.) |
| Policy learning (IL, RL, VLA) | Training pipeline, data mixture, reward/critic shaping, offline eval, policy registry | Task specification (with product/app eng.); demonstration collection protocol (with ops) | Human-subject protocols for teleoperation studies (IRB/compliance) |
| Data & evaluation | Dataset versioning, evaluation suites, red-team scenario catalog, regression gates | Logging schemas (with platform/eng.); labeling ops (with data ops) | Legal basis for recorded data (privacy/legal) |
| Sim-to-real | Sim asset coverage, domain randomization design, sim-vs-real eval dashboards | Physics engine selection, asset ingestion (with simulation eng.) | Final acceptance test methodology for a certification regime (QA/regulatory) |
| Safety & deployment | ML-side safety monitors (OOD detectors, uncertainty gates); release gating criteria; model cards & limitations | Operational envelopes, safety-stop integration (with safety eng.); staged rollout (with site reliability / field eng.) | The **safety case** itself, functional-safety hazard analysis, incident response authority (functional-safety eng., field eng., legal) |

Two rules make this split durable:

- **One-owner rule.** Every row has exactly one *owner* column. If two teams
  believe they own the same decision, it is unowned — the contract has failed.
- **Learned-component carve-out.** Classical control and functional safety stay
  with their owners. The RMLE owns the *learned* contribution and the *evidence*
  that the learned contribution does not make the overall system worse on the
  owner's acceptance tests.

### 2.2 Deferral contract pattern

Each deferral in the scope above becomes a filled-out contract with four
fields. The template:

```yaml
deferral:
  id: DEF-<short-id>
  trigger:            # the condition that forces the handoff
    description: "<state the trigger in observable terms>"
  counter_party:
    role: "<team or role that owns the decision after handoff>"
    named_approver: "<role title, not a person>"   # swap-safe
  evidence_packet:    # what the RMLE must hand over, minimum
    - artifact: "<e.g., eval suite results on named dataset version>"
    - artifact: "<model card / limitations section>"
    - artifact: "<red-team log citing MITRE ATLAS / OWASP ML Top 10 IDs>"
    - artifact: "<uncertainty / OOD monitor telemetry from staging>"
  exit_condition:     # what must be true before the RMLE re-engages
    description: "<objective, auditable condition, not 'approver happy'>"
```

#### Two worked instances

**DEF-01 — Hazard that requires a formal safety case.**

```yaml
deferral:
  id: DEF-01
  trigger:
    description: >
      A proposed release introduces a new operational scenario (new payload
      class, new workcell layout, or new human-interaction mode) that is not
      covered by the current safety case.
  counter_party:
    role: "Functional safety engineering"
    named_approver: "Safety case owner"
  evidence_packet:
    - artifact: "Scenario delta vs. current safety case (free-text + diagram)"
    - artifact: "Updated hazard list with pre- and post-mitigation residual risk"
    - artifact: "Policy eval results on the new-scenario red-team suite"
    - artifact: "OOD monitor FP/FN rates on staging logs that resemble the new scenario"
  exit_condition:
    description: >
      Updated safety case is signed off and the acceptance-test suite the
      safety owner specified passes on the candidate build.
```

**DEF-02 — Adversarial / integrity threat surfaced by eval or red team.**

```yaml
deferral:
  id: DEF-02
  trigger:
    description: >
      A reproducible failure matches a MITRE ATLAS technique (e.g., evasion,
      poisoning, model extraction) or an OWASP ML Top 10 category, and the
      mitigation changes the deployment posture (new network boundary,
      new auth/signing requirement, new provenance control).
  counter_party:
    role: "Security engineering"
    named_approver: "Security reviewer for the ML asset class"
  evidence_packet:
    - artifact: "Reproduction notebook / script with pinned data + model versions"
    - artifact: "Threat mapping to MITRE ATLAS technique IDs and/or OWASP ML Top 10 IDs"
    - artifact: "Proposed mitigation with eval showing it does not regress task success"
  exit_condition:
    description: >
      Security review closes the finding, residual-risk statement is recorded,
      and the mitigation ships behind the usual release gate.
```

### 2.3 How the contract maps to NIST AI RMF, OWASP ML Top 10, MITRE ATLAS

- **NIST AI RMF (Govern / Map / Measure / Manage).** The scope table is a
  *Govern* + *Map* artifact (roles and system boundaries). The evidence packet
  is a *Measure* artifact (named datasets, named monitors, auditable results).
  The exit condition is a *Manage* artifact (who decides to re-engage and on
  what grounds). The four core functions are defined in NIST AI RMF 1.0;
  see References for the primary source.
- **OWASP ML Top 10.** Red-team logs and model-card limitation statements
  should cite the OWASP ML Top 10 category(ies) each finding maps to, so
  reviewers can see coverage without re-reading prose.
- **MITRE ATLAS.** Adversarial / ML-threat findings should be tagged with
  ATLAS technique IDs where applicable; ATLAS gives the vocabulary that
  security review will already be using.

## 3. Validation steps

A submitted scope + contract is validated by walking it through four checks:

1. **Coverage check.** Every row in the scope table has exactly one owner.
   No domain is missing. Run this as a spreadsheet lint: unique(owner) per row
   must have exactly one entry.
2. **Reachability check.** For each "defers to" cell, there exists a
   deferral contract with (trigger, counter-party, evidence, exit) populated.
3. **Evidence-is-real check.** Every artifact named in an evidence packet is
   either (a) an artifact that already exists in the repo (eval harness,
   model-card template, red-team catalog) or (b) a named ticket to create it.
   Vague artifacts ("results", "a document") fail this check.
4. **Independence check.** The exit condition is not "approver is happy"
   — it is an objective, auditable condition. Re-read every exit condition
   and ask: "could an auditor who has never met the team verify this?"

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Scope table covers the seven domains with one owner per row | Rows missing, or multiple rows share "owner" ambiguously | All rows present but 1–2 overlap or are vague | Seven rows, one owner each, "defers to" named by role not by person |
| Learned-component carve-out is explicit | Not addressed | Mentioned in prose only | Called out as a rule in the scope document |
| At least two filled-out deferral contracts | None | One, or two but missing fields | Two with all four fields populated |
| Evidence packets name versioned, auditable artifacts | Prose only | Names artifacts but not versions / sources | Names dataset + eval + monitor + red-team artifacts, each versioned |
| Mapping to NIST AI RMF functions | Absent | Mentioned once in passing | Explicit mapping of scope → Govern/Map, evidence → Measure, exit → Manage |
| OWASP ML Top 10 and MITRE ATLAS referenced where threats appear | Absent | Referenced generically | Specific category/technique IDs cited in the worked contracts |
| Exit conditions are objective | "Approver happy" style | Partly objective | Every exit is auditable by a third party |

**Pass threshold:** 10 / 14 and no 0 in the scope table or deferral contract rows.

## 5. Common mistakes

- **"Owner" collapses into a team name rather than a role.** `Controls team`
  is not an owner; `whole-body controller lead` is. When the team is
  reorganized, the role survives.
- **Deferral contracts that read like process docs.** A good contract fits
  on half a page; it is a boundary, not a workflow.
- **Mixing deferral with escalation.** Deferral is a planned handoff for a
  decision the RMLE *should not* own. Escalation is what happens when
  something breaks. Keep them in separate documents.
- **Evidence packets that are "a report".** Reports rot. Named dataset
  versions, pinned eval suites, and monitor telemetry do not.
- **Tagging only OWASP, or only ATLAS, but not both.** They cover different
  things. OWASP ML Top 10 is organized around application-security categories;
  MITRE ATLAS is organized around adversary techniques. A mature submission
  cites both where they apply.
- **Letting "safety" become the RMLE's owned column.** The RMLE owns
  *ML-side safety signals* (OOD, uncertainty, red-team regressions). The
  *safety case* is owned by functional safety. Blurring this is the single
  most dangerous failure mode in this exercise.

## 6. References

- NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*.
  <https://www.nist.gov/itl/ai-risk-management-framework>
  (Govern / Map / Measure / Manage are the four core functions used above.)
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — Adversarial Threat Landscape for AI Systems.
  <https://atlas.mitre.org/>
