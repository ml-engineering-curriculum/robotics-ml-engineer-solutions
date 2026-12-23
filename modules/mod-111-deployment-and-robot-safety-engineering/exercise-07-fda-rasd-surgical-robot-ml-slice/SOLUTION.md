# exercise-07: FDA / RASD Surgical Robot ML Slice — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-07-fda-rasd-surgical-robot-ml-slice.md`
> Exercise type: regulatory ML-in-medical-device slice + grading rubric

## 1. Solution overview

A Robotically-Assisted Surgical Device (RASD) with an ML component
inside the control path is a medical device whose software is
regulated by FDA's Center for Devices and Radiological Health
(CDRH). The ML component is a Software-as-a-Medical-Device (SaMD)
embedded in hardware — i.e. Software in a Medical Device (SiMD) —
and its market authorization is governed by the device's premarket
pathway, not by an independent software clearance. The learner's
job is to produce the regulatory slice of the design file: the
documents an FDA reviewer reads when the sponsor files a 510(k),
De Novo, or PMA for an ML-enabled surgical robot. The exercise is
*not* the clinical trial — it is the artifacts that frame it.

Deliverables the learner commits:

1. A **classification memo** (`classification.md`) that places the
   product in an FDA device class, names the product code and
   predicate (if any), and states the premarket pathway (510(k) vs
   De Novo vs PMA). Cites the 2019 RASD guidance and the 21 CFR
   subsection the product code lives under.
2. A **software-level memo** (`software_level.md`) that assigns
   the ML component Basic or Enhanced Documentation Level under
   the June 2023 FDA guidance, with the Enhanced deliverable list
   (SDD, SRS, SDS, architecture, V&V, SBOM, cybersecurity).
3. A **Predetermined Change Control Plan** (`pccp.md`) built on
   the December 2024 FDA PCCP guidance, with the three required
   components: Description of Modifications, Modification
   Protocol, Impact Assessment.
4. A **GMLP mapping** (`gmlp.md`) that resolves each of the ten
   October 2021 FDA/HC/MHRA GMLP principles to a concrete
   artifact in the design file.
5. A **human-factors file** (`hf.md`) scoped to IEC 62366-1 with
   explicit treatment of the surgeon-in-the-loop hand-off
   between automated and manual control.
6. A **risk file** (`risk.md`) applying ISO 14971:2019 to the ML
   hazards and assigning an IEC 62304 software safety class
   (almost always Class C for RASD motion-control ML).
7. A **validation plan** (`validation.md`) staging V&V across
   benchtop, cadaver, animal (GLP), and limited clinical (IDE),
   with dataset-provenance / bias assessment (GMLP #3, #5) and
   cybersecurity linked to FDA's Sep 2023 guidance.
8. A **decision artifact** (`decision.md`) naming the pathway
   (510(k) vs De Novo vs PMA) with trade-offs on time, cost,
   evidentiary burden, labeling, and PCCP eligibility.

The grader cares about six things:

1. **Classification cites CFR and product code.** 21 CFR part
   876 or 878 subsection, three-letter product code (RASD
   umbrella code **NAY**), and predicate K-number if 510(k) —
   with TODO/`needs-research` tags for unknowns.
2. **Enhanced documentation named and scoped.** A RASD motion-
   control ML is Enhanced; the Enhanced-specific deliverables
   are listed.
3. **PCCP has all three legs** — DoM + MP + IA. A PCCP without a
   Modification Protocol is not a PCCP.
4. **GMLP principles mapped to artifacts**, not quoted.
5. **Human factors covers the automation hand-off** in both
   directions (automated → manual and manual → automated).
6. **IEC 62304 Class C with rationale** (§4.3 Note 2: classify
   *before* external risk controls).

Normative references drawn on below (all primary sources on
fda.gov, iso.org, iec.ch, nist.gov, owasp.org, mitre.org); full
titles and URLs in §6:

- FDA 2019 — "Robotically-Assisted Surgical Devices" (final, Aug
  2019). Scopes RASD premarket submission expectations.
- FDA 2023 — "Content of Premarket Submissions for Device Software
  Functions" (final, Jun 2023). Defines Basic vs Enhanced levels.
- FDA 2024 — PCCP guidance (final, Dec 2024). The DoM + MP + IA
  triangle.
- FDA / Health Canada / MHRA 2021 — GMLP ten guiding principles.
- FDA 2023 — "Cybersecurity in Medical Devices" (final, Sep 2023).
  SPDF, SBOM, threat modelling, labeling.
- ISO 14971:2019 — risk management.
- IEC 62304:2006 + Amd 1:2015 — SW lifecycle; Class A/B/C.
- IEC 62366-1:2015 + Amd 1:2020 — usability engineering.
- IEC 60601-1 + IEC 60601-2-77 — medical-electrical horizontal +
  RASD particular standard.
- NIST AI RMF 1.0 — cross-walk; OWASP ML Top 10; MITRE ATLAS.

Primary-source note: all guidance titles above are stable. Where a
specific date or document ID is less certain, it is marked
`<!-- needs-research: ... -->`. Do not fabricate guidance or 510(k)
numbers.

## 2. Worked answer and implementation

### 2.1 Device classification and premarket pathway

The classification memo places the product in the device class that
governs the entire submission and names the regulatory pathway.

```markdown
# classification.md — RASD-with-ML classification memo

## Product
A RASD for soft-tissue laparoscopic procedures: patient-side
manipulator, surgeon-side console, and an ML component
("AssistNet") in the patient-side motion controller providing
automated instrument-tip stabilisation during fine suturing. The
surgeon retains control authority; AssistNet is a command-shaping
function with a hard-coded workspace envelope.

## Device class and pathway
Class II (Special Controls) or Class III depending on IFU and
predicate availability.

- **Default: 510(k).** RASD product code **NAY** ("Endoscope and
  accessories, surgical, robotic") is Class II.
  <!-- needs-research: confirm the 21 CFR subsection for NAY -->
- **No acceptable predicate → De Novo** under section 513(f)(2)
  FD&C Act, creating a new Class II classification with special
  controls.
- **Life-sustaining / high-risk → PMA.** Not required for most
  RASD ML slices because the surgeon retains direct control.

## Framework
- 2019 FDA RASD guidance sets premarket expectations for bench-
  cadaver-animal-clinical validation and labeling.
- CDRH is the lead center; a surgical-devices division within
  CDRH reviews RASDs. <!-- needs-research: confirm division name -->
- The ML component is a Device Software Function under section
  520(o) FD&C Act — not exempt SaMD.

## Predicate (510(k) only)
- Candidate: an already-cleared RASD with equivalent intended use
  and technological characteristics. K-number TBD.
  <!-- needs-research: do not invent K-numbers -->
- SE argument: AssistNet is a performance enhancement that does
  not change intended use or raise new questions of safety /
  effectiveness beyond the special controls.

## Decision
- Primary: **510(k) with PCCP**.
- Fallback: **De Novo** if SE cannot be argued.
- PMA ruled out — surgeon retains direct control.
```

Classification is load-bearing because every downstream artifact's
depth is governed by class and pathway. Class III requires a PMA
with clinical evidence of safety and effectiveness; Class II 510(k)
requires substantial equivalence to a predicate. ML, cybersecurity,
and HF content are the same for both — what changes is the
evidentiary threshold.

### 2.2 Software documentation level (Basic vs Enhanced)

The 2023 FDA guidance replaces the older Minor / Moderate / Major
level-of-concern language with **two levels: Basic and Enhanced.**
Enhanced applies when a software failure could present a probable
risk of serious injury or death before external risk-control
measures are credited. A RASD motion-control ML meets this bar.

```markdown
# software_level.md — ML component documentation level

## Documentation level: ENHANCED
Rationale: AssistNet is in the patient-side motion-control loop. A
software failure could shape instrument motion in a way that
contributes to patient injury, before the external risk controls
(workspace envelope, watchdog, surgeon override) are credited.
Under the June 2023 FDA guidance §V, this meets the Enhanced
Documentation Level definition.

## Enhanced deliverables (per FDA 2023 §VI.B)
The submission's software section must contain:

1. **Software Description Document (SDD).** Narrative of what the
   software does and how the ML component fits.
2. **System and Software Architecture Diagram.** ML drawn as a
   logical unit; surrounding safety architecture (watchdog,
   limiter) shown.
3. **Software Requirements Specification (SRS).** AssistNet
   acceptance criteria as numbered requirements plus the hard
   limits enforced by the enclosing software.
4. **Software Design Specification (SDS).** Model architecture,
   training procedure, inference deployment, interfaces.
5. **Data-flow diagram.** Runtime data paths; PHI handling.
6. **Software Development and Maintenance Practices.** QMS /
   IEC 62304 process, configuration management, CCB.
7. **V&V Testing.** Unit, integration, system, acceptance with
   coverage + defect rates; ML offline evaluation report.
8. **Software Version History.**
9. **Unresolved Anomalies (bug list)** with risk-based
   dispositions.
10. **Cybersecurity Documentation.** SBOM, threat model,
    security risk assessment, controls, vuln-mgmt, labeling
    (see §2.7).

## Enhanced-specific depth
- The SDS for the ML component names: training-data provenance,
  dataset-splits schema, hyperparameter configuration, training
  objective, convergence criteria, model card, and the offline
  evaluation report with subgroup breakdowns.
- The V&V section includes a **held-out external test set**
  (temporal and site split) evaluation, not just a random split.
- The architecture diagram shows the model as a numbered IEC 62304
  SOUP item if any open-source weights or code are reused.
```

The distinction between the two levels is depth, not the list.
Both require SDD, SRS, SDS, and V&V. What changes is how much
formal evidence is in the submission vs held in the DHF.

### 2.3 Predetermined Change Control Plan (PCCP)

The December 2024 FDA PCCP guidance lets a manufacturer pre-specify
post-market modifications to an AI-enabled device software function
that can be made without a new 510(k), De Novo, or PMA supplement,
as long as they follow the pre-approved protocol.

```markdown
# pccp.md — Predetermined Change Control Plan for AssistNet

## Scope of this PCCP
AssistNet v1.0 is the device-cleared model. This PCCP covers
retraining and deployment of future AssistNet versions (v1.x, v2.x)
subject to the Modification Protocol below. Modifications outside
this envelope require a new premarket submission.

## 1. Description of Modifications (DoM)
A bounded list of pre-specified change types:

- DoM-A: **Retrain on expanded training data** in the same
  intended patient population (adult laparoscopic, US sites),
  no architecture / IO / IFU change. ≤ 1 retrain per quarter.
- DoM-B: **Add surgical-site classes** from a pre-specified list
  (CPT-coded procedures in Annex A). Activated only after a
  successful MP run.
- DoM-C: **Numerical-stability refactor** (e.g. FP32 → BF16) that
  preserves the mathematical model. Equivalence test only.

Modifications NOT in scope (require new submission): IFU change,
architecture-family change (CNN → Transformer), new patient
population (pediatric), new input modality, change of output
semantics (command-shaping → autonomous).

## 2. Modification Protocol (MP)
How each DoM is executed, step by step:

1. **Data management.** Dataset pulled from post-market pipeline;
   PHI stripped at hospital edge under a BAA; dataset card
   updated; version pinned (DVC / Git LFS); demographic breakdown
   logged.
2. **Retraining and performance eval.** Version-controlled
   training; fixed hyperparameters; pre-specified convergence.
3. **Equivalence / non-inferiority test.** On the locked external
   test set: non-inferior AUC and non-inferior subgroup AUC
   (age, sex, race, site).
4. **Verification.** Full V&V re-run; deterministic bench replay.
5. **Cybersecurity re-assessment.** SBOM update, vuln scan,
   threat-model delta.
6. **Usability check.** Formative with ≥ 5 surgeons; summative
   only if UI changes.
7. **Labeling check.** No labeling changes outside the DoM.
8. **Change-control review and sign-off.** DHF updated; release
   notes in electronic logbook; signed-update deployment.

Every DoM run produces a dossier retained for FDA inspection.

## 3. Impact Assessment (IA)
Benefit–risk delta:

- **Benefits:** better performance on new data; reduced subgroup
  disparity; adaptation to the growing installed base.
- **Risks:** regression in rare subgroups; distribution shift;
  silent failure under weak monitoring.
- **Mitigations:** locked external test set; subgroup gates;
  canary rollout; one-click rollback; post-market surveillance.

The IA argues the in-scope changes, under the MP, do *not* raise
new questions of safety or effectiveness.

## PCCP decision gates
- Change outside envelope → new submission.
- MP failure → freeze, root-cause, re-plan.
- Hazard signal → CAPA, MDR, consider recall.
```

The PCCP triangle (DoM + MP + IA) is the load-bearing three-part
structure: a "description without a protocol" does not qualify.

### 2.4 Good Machine Learning Practice — ten principles mapping

The 2021 FDA / Health Canada / MHRA GMLP document lists ten
guiding principles. The GMLP mapping artifact resolves each to a
specific document or table elsewhere in the design file.

```markdown
# gmlp.md — GMLP ten-principles mapping for AssistNet

| # | GMLP principle | Mapped artifact in the AssistNet design file |
|---|----------------|-----------------------------------------------|
| 1 | Multi-Disciplinary Expertise Leveraged Throughout the TPLC | DHF signoff matrix (`qms/dhf-signoffs.md`); surgeon input in Use Spec (`hf.md` §1). |
| 2 | Good Software Engineering and Security Practices Implemented | IEC 62304 process (`risk.md` §3); SPDF (`cybersecurity/spdf.md`). |
| 3 | Participants and Data Sets Representative of the Intended Patient Population | Datasheet (`data/datasheet.md`); demographic / site breakdown; `validation.md` §4.3 subgroup analysis. |
| 4 | Training Data Sets Independent of Test Sets | `data/splits.md`: temporal + site- + patient-holdout; pre-commit patient-ID check. |
| 5 | Reference Datasets Based on Best Available Methods | `data/benchmarks.md`; consensus-dataset pointers. |
| 6 | Model Design Tailored to Data and Reflects Intended Use | `model/model_card.md` (Mitchell et al.); IFU quote; architecture rationale. |
| 7 | Performance of the Human-AI Team | `hf.md`; summative protocol; surgeon-override envelope in `risk.md`. |
| 8 | Testing Demonstrates Performance in Clinically Relevant Conditions | `validation.md`: cadaver, animal, IDE. |
| 9 | Users Provided Clear, Essential Information | `labeling/ifu.md`; model-card patient summary; training outline. |
| 10 | Deployed Models Monitored; Re-training Risks Managed | `pms/plan.md`; drift thresholds; PCCP reference. |
```

GMLP is guiding principles, not law, but reviewers expect it
*operationalised*, not quoted. A mapping table gives a one-click
path from principle to artifact. A NIST AI RMF cross-walk (MAP 1.1,
MEASURE 2.11, GOVERN 1.3 / 5.1) is often added as a second column.

### 2.5 Human-factors and usability (IEC 62366-1)

For a RASD, use-related hazards cluster at *transitions* between
control modes. IEC 62366-1 requires a use specification, a
use-related risk analysis, and a summative usability evaluation.
The ML slice is the automation-handoff portion.

```markdown
# hf.md — Human factors for AssistNet (IEC 62366-1)

## 1. Use Specification
- Users: board-certified surgeons credentialed on the RASD
  platform with device-specific training.
- Environment: hospital OR, controlled lighting, OR team present.
- Indication: adult soft-tissue laparoscopic procedures.
- Patient population: adults 18–80, ASA I–III.
- Operating principle: AssistNet shapes motion; surgeon retains
  full authority; disagreements resolve in the surgeon's favour.

## 2. User-Interface Specification
- Visual: on-console "AI-Assist: ON / STANDBY / OFF" indicator.
- Auditory: distinct tone on mode transition.
- Haptic: proportional resistance when AssistNet clamps motion.
- Override: dedicated foot pedal disables AssistNet in < 50 ms.

## 3. Use-Related Hazards (mapped to ISO 14971)
- H-UR1: **Surgeon unaware AssistNet is active** → fights assist.
  Mitigation: indicator + haptic cue + mandatory training.
- H-UR2: **Surgeon unaware AssistNet is NOT active** → over-trust.
  Mitigation: standby tone + panel colour change.
- H-UR3: **Hand-off auto → manual.** Disengagement leaves motion
  unassisted. Mitigation: linear ramp-down ≥ 200 ms, announced.
- H-UR4: **Hand-off manual → auto.** Engage with non-zero latent
  state → jerk. Mitigation: surgeon-initiated gesture; soft
  engage ramp ≥ 200 ms.
- H-UR5: **Alarm fatigue.** Mitigation: IEC 60601-1-8 compliant
  alarm scheme verified in summative.
- H-UR6: **Training not completed.** Mitigation: login gate.
- H-UR7: **OR-team shared-mental-model failure.** Mitigation:
  large external indicator on the patient-side cart.

## 4. Summative Usability Evaluation
- HE75 / IEC 62366-1 Annex D structured task list; ≥ 15 users
  per user-task group; scenarios cover each H-UR including the
  hand-offs. Success: no critical use errors; task success
  ≥ 95 %; NASA-TLX within predicate band; deviations
  investigated and corrected or justified.
```

The 2019 RASD guidance directs reviewers to user training and
surgeon-interface design; IEC 62366-1 is the vehicle for both.
The ML slice *must* produce §3's H-UR hazard list — reviewers
consistently cite missing hand-off hazards as a deficiency.

### 2.6 Risk management and SW lifecycle (ISO 14971 + IEC 62304)

ISO 14971 governs device-level risk management. IEC 62304 governs
the software lifecycle and assigns a safety classification based on
potential harm from software failure.

```markdown
# risk.md — Risk management and software safety class for AssistNet

## 1. Risk-management process (ISO 14971:2019)
- Risk-management plan approved by QMS §7.1.
- Hazard analysis table: hazard → sequence → situation → harm,
  with pre- and post-mitigation prob × severity and residual-risk
  statement.
- Risk-acceptability criteria stated in advance.
- Overall residual-risk and benefit-risk statement.
- Risk-management report linked to the DHF.

## 2. ML-specific hazards (abbreviated)
| ID | Hazardous situation | Harm | Pre | Control | Post |
|----|---|---|---|---|---|
| H-ML1 | Motion exceeds workspace envelope | Tissue damage | High | SW limiter clamps commands to envelope; test-verified | Low |
| H-ML2 | Silent degrade on OOD anatomy | Surgeon error | Med | Confidence score + abstention; UI reverts to manual | Low |
| H-ML3 | Post-deploy distribution shift | Latent regression | Med | Drift monitoring; PCCP retrain; MDR trigger | Low |
| H-ML4 | Adversarial sensor input (ATLAS) | Mis-stabilised motion | Low | Input-range checks; sensor watchdog; access controls | Low |
| H-ML5 | Model file tampered in transit | Rogue behaviour | Low | Signed updates; SBOM; cyber controls | V.Low |
| H-ML6 | Surgeon over-trust | Delayed failure detection | Med | Haptic feedback; training; HF study | Low |
| H-ML7 | Surgeon under-trust | Unused benefit | Low | Training; labeling | Low |
| H-ML8 | Inference latency spike | Delayed motion | Med | Hard deadline; auto-degrade to manual | Low |

## 3. IEC 62304 Software Safety Classification
- **Class C** for AssistNet and the enclosing motion-control
  software item.
- Rationale (IEC 62304 §4.3): a SW failure could contribute to a
  hazardous situation resulting in SERIOUS INJURY. Per §4.3
  Note 2, classify *before* external risk controls — the workspace
  envelope, surgeon override, and watchdog are credited in ISO
  14971 but not here.
- Lifecycle: Class C requires full planning, requirements,
  architectural, detailed-design, unit, integration, system-test,
  and release activities; SOUP management; problem-resolution.
```

IEC 62304 class is where sponsors most often under-classify. §4.3
Note 2 is explicit. Every published RASD SSED on FDA's 510(k) and
De Novo pages classifies motion-control software as C.

### 2.7 Validation program (benchtop → clinical) and cybersecurity

The 2019 RASD guidance lays out a four-stage validation ladder.
The ML slice adds dataset-provenance and subgroup analyses at every
rung.

```markdown
# validation.md — AssistNet validation plan

## 1. Bench testing
- Static: instrument-tip accuracy against a jig vs SRS criterion.
- Dynamic: tracking accuracy under scripted perturbations
  (vibration, cable slop) per IEC 60601-2-77.
- Fault injection: watchdog deadline, loss-of-sensor, bad-packet;
  graceful degrade to manual in ≤ 50 ms.
- Offline evaluation: AUC + mean/p99 tracking error on the
  held-out external test set.

## 2. Dataset and bias (GMLP #3, #4, #5)
- Datasheet (Gebru et al. 2021).
- Splits: patient-, site-, temporal-holdout.
- Demographic breakdown: age, sex, race/ethnicity, BMI, ASA,
  site; reported on train and test.
- Subgroup AUC + tracking error with pre-set non-inferiority
  margin and disparity metric.
- Documented exclusions (e.g. paediatric, non-US sites in v1.0).

## 3. Cadaver study
- Pre-registered protocol; tissue-level motion metrics and
  surgeon-reported task success; independent blinded raters;
  powered sample size.

## 4. Animal study (GLP)
- Live-tissue model with post-op pathology; IACUC-approved; GLP
  per 21 CFR 58; cadaver endpoints + hemostasis/trauma scoring.

## 5. Clinical study (IDE)
- IDE under 21 CFR 812; multicentre; representative population
  (GMLP #3); independent DSMB; pre-specified stopping rules and
  SAP-specified subgroup analysis.

## 6. Human factors
- Formative throughout development; summative per IEC 62366-1
  §5.9 and the FDA 2016 HF/UE guidance; ≥ 15 users per
  user-task group.

## 7. Cybersecurity (FDA 2023 guidance)
- SPDF under AAMI TIR57; STRIDE threat model informed by MITRE
  ATLAS and OWASP ML Top 10.
- Security Risk Assessment linked to ISO 14971 safety risks.
- Controls: authenticated updates, signed model artifacts, SBOM
  (SPDX/CycloneDX), vuln monitoring.
- Labeling: cybersecurity instructions for users.
- Post-market: 90-day disclosure window; MDR for harmful cyber
  events.
```

Cybersecurity is a parallel file with its own risk register — not
an appendix to the safety risk file. The 2023 FDA cyber guidance
elevated the SPDF and SBOM from expectations to
contents-of-submission requirements.

### 2.8 Decision artifact: 510(k) vs De Novo vs PMA

The decision artifact is a one-page memo the regulatory lead can
defend to management.

```markdown
# decision.md — Premarket-pathway decision for AssistNet

## Recommendation
File a **traditional 510(k) with a PCCP** for AssistNet v1.0 as a
performance-enhancement feature of the existing RASD platform.

## Trade-offs considered
| Pathway | Time | Cost | Evidentiary burden | Labeling flex | PCCP eligibility |
|---------|------|------|--------------------|---------------|-------------------|
| 510(k) | 6–12 mo review clock | Lower | Substantial equivalence + V&V | Must match predicate IFU | Yes |
| De Novo | 10–14 mo clock | Medium | Full safety + effectiveness; new special controls | New IFU allowed | Yes |
| PMA | 18+ mo clock | Highest | Clinical evidence of S&E | Flexible | Yes |

## Decision rationale
- Acceptable predicate identifiable (current RASD platform
  without AssistNet; intended use unchanged).
  <!-- needs-research: predicate K-number TBD -->
- Special controls on product code NAY address new questions
  AssistNet raises.
- PCCP eligibility retained under all three pathways; 510(k)
  minimises time-to-market.
- Fallback: if Q-Sub signals no acceptable predicate, shift to
  De Novo; engineering work unchanged and most content reusable.
- PMA ruled out: surgeon retains direct control.

## Risks of the chosen pathway
- Predicate identification could fail → Q-Sub pre-check.
- PCCP scope too wide → negotiate in pre-sub meeting.
- HF summative may reveal a critical use error → design window.

## Named risk cross-walks
- OWASP ML02 (poisoning) → data-ingest pipeline (§2.3).
- OWASP ML06 (supply chain) → SBOM + signed artifacts (§2.7).
- MITRE ATLAS TA0040 (impact) → watchdog + manual revert (§2.6).
- NIST AI RMF MAP 1.1 / MEASURE 2.11 → GMLP mapping (§2.4).
```

The decision artifact ties all upstream sections together and
makes the regulatory trade-off explicit — the single page a
reviewer or executive reads first.

## 3. Validation steps

A reviewer grading the learner's submission should:

1. **Classification sanity.** `classification.md` names a 21 CFR
   subsection, product code, and explicit pathway. Any numeric
   K-identifier not marked `<!-- needs-research: -->` must point
   to a real entry in FDA's 510(k) database.
2. **Documentation level.** `software_level.md` names **Enhanced**
   and lists ≥ 10 Enhanced deliverables.
3. **PCCP triangle.** `pccp.md` has DoM + MP + IA, and the DoM
   lists what is *out* of scope.
4. **GMLP mapping.** `gmlp.md` has ten rows, each pointing at a
   filename or section.
5. **HF hand-off.** `hf.md` lists both hand-off directions
   (auto → manual and manual → auto) as use-related hazards.
6. **IEC 62304 class.** `risk.md` is Class C with §4.3 Note 2
   rationale.
7. **ISO 14971 chain.** `risk.md` has the full hazard chain
   (hazard → sequence → situation → harm) with pre- and
   post-mitigation.
8. **Validation ladder.** `validation.md` has all four rungs
   (bench, cadaver, animal GLP, clinical IDE) plus a datasheet
   and subgroup plan.
9. **Cybersecurity file.** References the 2023 cybersecurity
   guidance; names SBOM, SPDF, threat model; includes user
   labeling.
10. **Decision artifact.** `decision.md` names *one* pathway with
    ≥ 2 trade-offs and an explicit fallback.
11. **Primary-source citations.** No vendor or blog URLs; only
    the VeriSwarm practitioner note is permitted non-primary.
12. **`needs-research` audit.** Every unresolved specific
    (K-number, division name, CFR subsection) is tagged;
    un-tagged guesses fail.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All eight artifacts present | ≤ 5 | 6–7 | All 8 |
| Classification cites CFR + product code + pathway | None cited | CFR OR code | CFR AND code AND pathway + 2019 RASD guidance ref |
| Documentation level | Called Basic | Called Enhanced but no deliverables list | Called Enhanced + ≥ 10 Enhanced deliverables listed |
| PCCP has three components | Missing one | All three, but Modification Protocol is a sketch | DoM + MP + IA, each with ≥ 3 enforceable bullets |
| GMLP ten-principles mapping | Fewer than 10 rows | All 10 rows but quotes-only | All 10 rows map to artifacts by filename/section |
| Human-factors hand-off | Missing both directions | One direction | Both directions + ramp parameters + alarm scheme |
| ISO 14971 structure | Flat hazard list | Hazards without post-mitigation | Full chain with pre- and post-mitigation per hazard |
| IEC 62304 Class C | Classified A or B | Class C asserted without rationale | Class C with §4.3 rationale and pre-controls note |
| Validation staging | ≤ 2 rungs | 3 rungs | All 4 rungs + GMLP #3/#4/#5 mapping |
| Cybersecurity file | Missing | SBOM only, no threat model | SPDF + SBOM + threat model + labeling + 2023 guidance citation |
| Decision artifact | No pathway named | Pathway named without trade-offs | Pathway + ≥ 2 named trade-offs + fallback |
| Only primary-source citations | Blog posts | Mixed | fda.gov / iso.org / iec.ch / nist.gov / owasp.org / mitre.org only |

**Pass threshold:** 18 / 24, with **no 0** on the "PCCP has three
components," "IEC 62304 Class C," and "Human-factors hand-off" rows.

## 5. Common mistakes

- **Classifying by analogy to a consumer AI product.** A motion-
  shaping ML inside a surgical robot is a Device Software
  Function in a Class II/III device; it inherits the enclosing
  device's class. Treating the ML as an app misses IEC 60601-1
  and IEC 60601-2-77.
- **Choosing Basic documentation level.** A RASD motion-control
  ML is Enhanced. The 2023 guidance's level test is risk-based;
  a Basic assertion is almost always a fail.
- **PCCP without a Modification Protocol.** A list of changes
  without an execution protocol is not a PCCP. The 2024 guidance
  requires all three legs.
- **PCCP scope creep.** A DoM so broad it covers future
  architecture changes or new patient populations. FDA refuses
  open-ended PCCPs; the out-of-scope list must be explicit.
- **Treating GMLP as aspirational.** Quoting the ten principles
  without a mapping table is a 1.
- **Ignoring the automation hand-off.** Treating the surgeon as
  a constant "user in the loop" rather than a user whose control
  authority *transitions* misses the single highest-risk HF class.
- **Under-classifying IEC 62304.** Crediting watchdog/limiter/
  override to downgrade from C to B violates §4.3 Note 2.
- **Flat hazard table.** Missing the ISO 14971 chain (hazard →
  sequence → situation → harm) with pre- and post-mitigation.
- **Dataset-splits sloppiness.** Random splits leak when a
  patient appears multiple times. Patient-/site-/temporal-
  holdout is the GMLP #4 default.
- **Subgroup analysis absent from V&V.** Headline AUC on a mixed
  test set is not evidence.
- **Cybersecurity treated as an appendix.** The 2023 guidance
  makes SPDF, SBOM, and threat model part of the submission.
- **Confusing SaMD with SiMD.** SaMD is standalone; SiMD is
  embedded. ML inside a RASD is SiMD. GMLP applies to both.
- **No fallback to De Novo.** A 510(k) decision without a
  stated no-predicate fallback is brittle.
- **Blog-post citations.** Vendor blogs / LinkedIn / conference
  recaps instead of primary sources are an automatic fail.
- **Inventing K-numbers.** Any identifier not verifiable in
  FDA's public databases must be marked
  `<!-- needs-research: -->` or omitted.
- **Missing the IEC 60601 horizontal.** IEC 60601-1 and
  IEC 60601-2-77 apply to a RASD regardless of ML content.

## 6. References

Primary FDA guidance:

- FDA — "Robotically-Assisted Surgical Devices" (final, Aug 2019).
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/robotically-assisted-surgical-devices>
- FDA — "Content of Premarket Submissions for Device Software
  Functions" (final, Jun 2023).
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/content-premarket-submissions-device-software-functions>
- FDA — "Marketing Submission Recommendations for a Predetermined
  Change Control Plan for Artificial Intelligence-Enabled Device
  Software Functions" (final, Dec 2024).
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/marketing-submission-recommendations-predetermined-change-control-plan-artificial>
- FDA / Health Canada / UK MHRA — "Good Machine Learning Practice
  for Medical Device Development: Guiding Principles" (Oct 2021).
  <https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles>
- FDA — "Cybersecurity in Medical Devices: Quality System
  Considerations and Content of Premarket Submissions"
  (final, Sep 2023).
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/cybersecurity-medical-devices-quality-system-considerations-and-content-premarket-submissions>
- FDA — "Applying Human Factors and Usability Engineering to
  Medical Devices" (final, Feb 2016).
  <https://www.fda.gov/regulatory-information/search-fda-guidance-documents/applying-human-factors-and-usability-engineering-medical-devices>
- FDA — SaMD landing page.
  <https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd>
- FDA — AI/ML-Enabled Medical Devices landing page.
  <https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices>
- FDA — 510(k) and De Novo databases.
  <https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm>
  <https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/denovo.cfm>

International consensus standards (FDA-recognised):

- ISO 14971:2019. <https://www.iso.org/standard/72704.html>
- IEC 62304:2006 + Amd 1:2015.
  <https://webstore.iec.ch/publication/22794>
- IEC 62366-1:2015 + Amd 1:2020.
  <https://webstore.iec.ch/publication/61690>
- IEC 60601-1 (horizontal).
  <https://webstore.iec.ch/publication/67497>
- IEC 60601-2-77:2019 (RASD particular).
  <https://webstore.iec.ch/publication/33886>
- IEC 60601-1-8 (alarms).
  <https://webstore.iec.ch/publication/67178>
- AAMI TIR57 (medical device security risk mgmt);
  AAMI/ANSI HE75 (human factors). <https://www.aami.org/>

Horizontal frameworks:

- NIST AI Risk Management Framework 1.0 (Jan 2023).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP ML Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>

Supporting primary material:

- IMDRF — "SaMD: Key Definitions" (N10, 2013) and
  "Possible Framework for Risk Categorization" (N12, 2014).
  <https://www.imdrf.org/documents/software-medical-device-samd-key-definitions>
- Gebru et al. — "Datasheets for Datasets."
  <https://arxiv.org/abs/1803.09010>
- Mitchell et al. — "Model Cards for Model Reporting."
  <https://arxiv.org/abs/1810.03993>
- 21 CFR Part 812 (IDE), Part 820 (QSR), Part 58 (GLP).
  <https://www.ecfr.gov/current/title-21/chapter-I>

Practitioner example (non-primary, context only):

- VeriSwarm — open-source reference implementations of
  FDA / ISO / IEC medical-device regulatory artifacts.
  <!-- needs-research: VeriSwarm project URL and current scope -->
