# exercise-04: ISO 10218 / ISO/TS 15066 Industrial Robot Safety Slice — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-04-iso-10218-ts-15066-industrial-robot-safety-slice.md`
> Exercise type: regulatory safety-slice walkthrough + decision artifact + grading rubric

## 1. Solution overview

A **safety slice** is a scoped, auditable safety case for a single
robot cell or product. It is the subset of the safety argument a
reviewer (internal safety engineer, notified body, customer
acceptance-test engineer) needs to walk from hazard to mitigation
to verification evidence without re-deriving the whole standards
tower. In an ML-driven cell the slice has one job that is easy to
forget under hype pressure: **document precisely which parts of
the safety envelope the ML policy is allowed to touch, and which
parts it is forbidden from touching.** The ML may *inform* the
safe behaviour; it must not *implement* the safety function.

The exercise asks the learner to produce that slice for a
concrete archetype: a **6-DoF collaborative robot** (UR10e / ABB
GoFa / FANUC CRX / Techman TM12 — archetype-independent) doing
**bin picking** with a vision-based ML policy, sharing workspace
with an operator who approaches every few minutes to swap bins.
The collaborative mode is chosen from the four defined in **ISO
10218-1:2011 §5.10** and elaborated in **ISO/TS 15066:2016 §5**:
SRMS, HG, SSM, PFL. The slice carries HAZID, risk assessment with
Required Performance Levels (PLr) per **ISO 13849-1:2023**,
mitigations, validation (including biomechanical limit testing
against **ISO/TS 15066 Annex A**), a traceability matrix, and a
decision artifact for the SSM-vs-PFL call.

Deliverables the learner commits:

1. **`scope.md`** — robot, payload, cell geometry, human-
   interaction pattern, collaborative mode with argument.
2. **`hazid.md`** — HAZID in the style of ISO 12100 §5.4,
   extended with ML-specific rows (misperception,
   human-vs-object misclassification, adversarial inputs,
   concept drift, OOD).
3. **`risk.md`** — one row per safety function with PLr
   derived from ISO 13849-1 Annex A S/F/P. For SSM, the ISO
   10218-1 §5.4 / §5.10.4 floor is PLd Cat 3.
4. **`mitigations.md`** — each mitigation tagged SAFETY
   (certified, independent of ML) or PERF (may be ML; must
   fail safe when it disagrees with the safety function).
5. **`validation.md`** — Type-A/B/C matrix, biomechanical tests
   against ISO/TS 15066 Annex A, ML drift and OOD plan.
6. **`traceability.md`** — one row per hazard: hazard → risk →
   mitigation → safety-function PLr → verification evidence.
7. **`decision.md`** — defended answer to "SSM or PFL?" plus
   named residual risks.

The grader cares about five things:

1. **The ML is not the safety function.** The safety-rated
   function (safety scanner, safety PLC, joint-torque
   monitoring, safety-rated stop) is certified hardware +
   firmware; the ML sits inside the envelope the safety
   function polices. A slice that puts ML in the stop-decision
   path is an automatic fail — no current standard supports
   arguing the required Performance Level from an ML component
   alone.
2. **Correct collaborative mode.** SRMS, HG, SSM, PFL mean
   different things, need different hardware, carry different
   validation obligations. Conflating them fails the first
   rubric row.
3. **PLr per safety function.** Not per hazard, not per
   mitigation — per safety function. Derived from the S / F / P
   graph in ISO 13849-1 Annex A; the slice spells S, F, P, not
   just the PLr.
4. **Biomechanical limits referenced by region and condition,
   not quoted.** ISO/TS 15066 Annex A publishes pressure/force
   thresholds per body region (quasi-static and transient); the
   slice names the binding region/condition — never the number.
5. **Drift monitoring is in the validation plan.** The slice
   names the drift signals, threshold, and trip action.

Normative references drawn on below (full URLs in §6):

- **ISO 10218-1:2011 §5.10** defines the four collaborative
  operation modes; **ISO 10218-2:2011** is the integrator's
  obligation at the cell level. The **2025 revised editions**
  fold ISO/TS 15066 into the main parts and tighten functional-
  safety software requirements; the slice must say which edition
  its PLr arguments are built against.
- **ISO/TS 15066:2016 §5** elaborates the collaborative modes
  and **Annex A** publishes the biomechanical pressure and force
  limits per body region (quasi-static and transient).
- **ISO 12100:2010** is the Type-A standard supplying HAZID
  vocabulary and the iterative risk-reduction process.
- **ISO 13849-1:2023** defines Performance Levels, Categories,
  and the S / F / P graph used to derive PLr; **ISO 13849-2:2012**
  governs validation. **IEC 61508 / IEC 62061:2021** parallel
  the PL framework in the SIL language some suppliers prefer.
- **ISO/IEC Guide 51:2014** defines harm, hazard, risk,
  tolerable risk.
- **NIST AI RMF 1.0 (2023)** MEASURE 2.5 (test env validity),
  2.7 (deployment env), 2.11 (robustness under shift) sit above
  the functional-safety argument, not inside it. The **NIST AI
  600-1 Generative AI Profile** applies only if a generative
  component (LLM task-planner) is in the loop.
- **OWASP ML Top 10** ML01 (adversarial), ML02 (poisoning),
  ML03 (inversion), ML05 (theft), ML06 (supply chain) apply to
  the perception stack.
- **MITRE ATLAS** physical-world evasion and inference-time
  evasion categories feed the HAZID.
- **ANSI/RIA R15.06-2012** and **ANSI/RIA TR R15.606-2016** are
  the US national adoptions; cite ISO as authority and cross-
  reference for US-market shipments.
- VeriSwarm safety-case practitioner guidance is used as a
  working-team example only — not quoted as authority.

## 2. Worked answer and implementation

### 2.1 Scope and collaborative operation mode

```markdown
# scope.md — Bin-picking cobot cell, line L4

## System under consideration
- Robot: 6-DoF collaborative manipulator (archetype: UR10e,
  10 kg payload, 1300 mm reach). Equivalent arguments apply
  to FANUC CRX-10iA/L, ABB GoFa CRB 15000, Techman TM12.
  Named model locked in decision.md.
- End-effector: electric parallel-jaw gripper (Robotiq 2F-85)
  with integrated grip-force limit configurable via safety-
  rated digital I/O.
- Perception stack (ML — NOT a safety function): two RGB-D
  cameras over the bin + one overhead 2D context camera. A
  grasp-selection network (ResNet-50 encoder + head) runs on
  an industrial PC, 30 ms inference budget.
- Safety-rated perception (SAFETY FUNCTION): one safety-rated
  2D/3D area scanner at kick-plate height (SICK microScan3 Core
  or Pilz PSENscan) wired to a safety-rated PLC (Pilz PNOZmulti
  2 or Siemens SIMATIC Safety, certified to ISO 13849-1 PLd
  Cat 3 / IEC 62061 SIL 2).
- Human-interaction pattern: operator approaches every 3–5 min
  to swap bins; 45 s cycle inside the cell. Operator is NOT in
  the workspace during a pick.
- Cell geometry: 2.4 m × 2.0 m enclosed on three sides with
  1800 mm guarding; operator side protected only by the
  scanner (no physical interlock gate).

## Collaborative operation mode — Speed and Separation Monitoring (SSM)
- Robot and human occupy the workspace at different times;
  operator approach triggers scanner-mediated retreat. Textbook
  SSM (ISO 10218-1 §5.10.4, ISO/TS 15066 §5.5.4).
- PFL (ISO/TS 15066 §5.5.5) requires Annex A biomechanical
  limits to be met *at contact*; sheet-metal edges violate the
  quasi-static pressure limits for hand/lower-arm regions
  regardless of robot speed. PFL is out.
- HG (ISO 10218-1 §5.10.3) is inapplicable (autonomous policy);
  SRMS alone (§5.10.2) would require full stop on any operator
  presence, breaking cycle time.
- Choice: SSM with safety-rated scanner, protective stop on
  zone-1 trip, reduced speed on zone-2 trip.

## Out of scope
- Teach-pendant jog/teach modes.
- End-effector swap-station risks (separate safety case).
- Fire, electrical (site-wide EHS), EMC/immunity (IEC 61000-6-2).
```

**Why SSM and not PFL** is the single most important paragraph in
`scope.md`. Learners often choose PFL because it "sounds more
collaborative." PFL constrains the *robot design* — joint torque
limits, link inertia, surface compliance, Annex-A-compatible
end-effector geometry — in ways that do not compose with
production bin-picking payloads. SSM constrains the *cell
environment* and is routinely the correct call for cobot cells
that move non-biocompatible parts. The slice must *name* that
trade-off.

### 2.2 Hazard identification (ISO 12100 + ML-specific hazards)

ISO 12100 §5.4 names the top-level hazard categories (mechanical,
electrical, thermal, noise, radiation, material, ergonomic,
environment-of-use, combinations). The slice extends that list
with ML-specific hazards and traces each to a mechanical
consequence — the Type-A/B/C standards only recognise harm that
lands as a physical outcome. The excerpt below shows the pattern;
the learner's full HAZID is expected to have 25–40 rows.

```markdown
# hazid.md — Bin-picking cobot cell

Columns: ID | ISO 12100 class | Hazard | Hazardous situation | Harm | Operating mode where it arises | ML-specific? | Notes

| ID | Class | Hazard | Situation | Harm | Mode | ML? | Notes |
|---|---|---|---|---|---|---|---|
| H01 | Mechanical | Crushing between arm and fixed structure | Robot sweeps into enclosure wall at full speed | Finger/hand crush | Automatic | No | Mitigated by SSM scanner zone-1 + joint-limit soft axes. |
| H02 | Mechanical | Impact with human in workspace | Operator enters while robot is moving | Blunt-force impact on torso | Automatic | No | Mitigated by SSM scanner zone-1 → protective stop. |
| H03 | Mechanical | Stabbing by sharp payload | Robot moves while holding sheet-metal part | Penetration of hand/arm | Automatic | No | Rules out PFL for this cell; see scope.md. |
| H04 | Mechanical | Payload drop | Grip failure mid-motion | Foot/leg impact | Automatic | Partial | Drop detection uses safety-rated gripper force sense; ML grasp-quality score is advisory only. |
| H05 | Mechanical / Electrical / Thermal / Noise / Ergonomic / Environment | Classical hazards (entanglement, live-part contact during maintenance, hot motor housing, pneumatic exhaust, awkward posture at bin swap, trip hazard from debris) | Operator in cell during swap or maintenance | Laceration, shock, burn, hearing fatigue, lumbar strain, fall | All | No | Each gets a row in the full worksheet, mitigated per ISO 12100 §6 (cable mgmt, LOTO, thermal labels, mufflers, bin-stand height, housekeeping SOP). |
| H11 | ML — perception | Misperception of human as object | Vision policy labels operator's gloved hand as a part and plans a grasp onto it | Grip on human hand | Automatic | Yes | The SICK microScan3 (NOT the ML stack) is what prevents motion while a human is present. The ML must also refuse to grasp when a human-hand classifier fires, but that refusal is a performance control, not the safety function. |
| H12 | ML — perception | Misclassification of hazardous object (occupied vs empty bin) | Policy commands a pick into an occupied bin | Hand/arm impact | Automatic | Yes | Defense-in-depth: scanner stops motion regardless; ML stack has an "occupied-bin" gate that fails closed. |
| H13 | ML — adversarial | Physical-world adversarial pattern on bin | Printed sticker on bin flips perception output | Collision with bin wall at speed | Automatic | Yes | MITRE ATLAS *physical-world evasion*. Mitigated by SSM envelope + joint-torque monitoring. |
| H14 | ML — distribution shift | New SKU introduced without model retraining | Policy regresses to random grasps on unfamiliar parts | Payload drop, bin bang | Automatic | Yes | Drift monitor on confidence, grasp-success rate, embedding distance. |
| H15 | ML — supply chain | Compromised pretrained backbone weights | Policy behaves adversarially on trigger geometry | Collision | Automatic | Yes | OWASP ML06. Pin backbone by SHA-256; verify at boot. |
| H16 | ML — supply chain | Model file swapped by unauthorised actor | Attacker replaces grasp network at rest | Any of H11–H14 | All | Yes | OWASP ML05/ML06. Signed model artifacts; read-only partition; secure boot. |
| H17 | ML — inversion | Model-inversion of training data | Adversary recovers proprietary part geometries | Informational, not physical | N/A | Yes | OWASP ML03. Relocate to governance slice, not physical safety slice. |
| H18 | ML — denial | Camera occluded or saturated | Policy outputs low-confidence garbage in a loop | Cell deadlock; operator reaches in | Automatic | Yes | Watchdog + low-confidence-safe-stop (M07). |
| H19 | Interaction | Operator bypasses scanner (box on mute switch) | Any mechanical hazard | Any | All | No | Tamper evidence on mute; audit log. |
| H20 | Interaction | Operator disables ML fail-closed for throughput | Toggles gate off | H11 / H12 | All | Partial | Safety function (scanner) still active; governance violation. Access-controlled config; audit. |
| H21 | Interaction | Operator trusts ML "all clear" over scanner lamp | Operator steps in | H02 | Bin swap | Partial | Training; no ML-sourced go-ahead signal emitted to operator. |
| H22 | Combination | Zone-2 reduced speed + ML refuses to pick → indefinite hold | Operator approaches to intervene | Overheating; H02 | Automatic | Yes | Watchdog times out → safe-pose + stop after 15 s. |
```

**Two patterns to notice** in the ML rows:

- Every ML hazard terminates in a *mechanical* consequence (the
  "Harm" column), because that is the only kind of harm the
  Type-A/B/C machinery standards recognise. If a learner lists
  an ML hazard with an informational-only harm (H17), they must
  move it *out* of the physical-safety slice and into the
  governance slice (NIST AI RMF). It does not go away; it goes
  elsewhere.
- The "ML?" column is tri-valued: **No / Partial / Yes**.
  "Partial" marks hazards where the ML is a *contributing cause*
  but the safety function is non-ML. H04 (payload drop) and H20
  (gate-bypass) are the canonical "partial" examples.

### 2.3 Risk assessment and required Performance Level (PLr)

ISO 13849-1:2023 §4.3 defines PLr via the S / F / P graph in
Annex A:

- **S** (severity of possible harm): S1 slight, usually
  reversible; S2 serious, usually irreversible including death.
- **F** (frequency/duration of exposure to the hazard): F1 seldom
  to less often or short duration; F2 frequent to continuous or
  long duration.
- **P** (possibility of avoiding the hazard or limiting the
  harm): P1 possible under specific conditions; P2 scarcely
  possible.

From the graph: S1/F1/P1 → PLa; S1/F1/P2 → PLb; S1/F2/P1 → PLb;
S1/F2/P2 → PLc; S2/F1/P1 → PLc; S2/F1/P2 → PLd; S2/F2/P1 → PLd;
S2/F2/P2 → PLe.

The per-safety-function risk table (one *row per safety function*,
not per hazard):

```markdown
# risk.md — Safety functions and their required PL

| SF-ID | Safety function | Hazards addressed | S | F | P | PLr | Minimum structure | Source of minimum |
|---|---|---|---|---|---|---|---|---|
| SF-01 | Protective stop on area-scanner zone-1 trip | H01, H02, H04, H11, H12, H13, H18 | S2 | F2 | P2 | PLe | Cat. 4 | Learner's S/F/P. Note: ISO 10218-1 §5.4 names PLd Cat 3 as the *minimum* for emergency-stop + enabling device; many integrators specify PLe Cat 4 for the perimeter scanner because F=2 and P=2 on a bin-swap-every-5-min workflow. |
| SF-02 | Reduced-speed mode on zone-2 trip | H02, H03 | S2 | F2 | P1 | PLd | Cat. 3 | ISO 10218-1 §5.10.4 (SSM) explicit minimum. |
| SF-03 | Emergency stop (dual-channel pushbutton) | all mechanical | S2 | F2 | P2 | PLe | Cat. 4 | ISO 10218-1 §5.5.2; ISO 13850 for the E-stop device itself. |
| SF-04 | Safety-rated joint torque / force monitoring | H03 payload stabbing; H13 adversarial collision | S2 | F1 | P2 | PLd | Cat. 3 | ISO 10218-1 §5.4.3 (power/force limiting); even in SSM mode, torque monitoring is a defense-in-depth safety function. |
| SF-05 | Safety-rated monitored stop at safe pose (bin swap) | H02, H05 | S2 | F2 | P1 | PLd | Cat. 3 | ISO 10218-1 §5.5.3 (safety-rated monitored stop). |
| SF-06 | Enabling device during teach | H01, H02 | S2 | F1 | P2 | PLd | Cat. 3 | ISO 10218-1 §5.7 (three-position enabling device). |
| SF-07 | Grip-force limit (end-effector) | H04 payload drop secondary; H11 contact w/ human | S2 | F2 | P2 | PLe | Cat. 4 | Learner S/F/P; redundant pressure sense + mechanical slip clutch. |
| SF-08 | Model-integrity verification at boot | H15, H16 | S2 | F1 | P2 | PLd | Cat. 3 | NOTE: ISO 13849-1:2023 §4.6 covers *software* safety-related parts; signature verification of a non-safety ML artifact is a governance control that *gates* the safety function (the safety PLC refuses to come out of Safe State if SF-08 fails). |
| SF-09 | Watchdog on perception loop + safe-pose fallback | H18, H14 | S2 | F2 | P2 | PLd | Cat. 3 | The *watchdog itself* is safety-rated; what it watches (the ML) is not. |

Legend of S/F/P choices worth defending:
- F2 on SF-01: operator approach every 3–5 min = frequent.
- P2 on SF-01: full-speed impact; operator cannot avoid.
- F1 on SF-04: stabbing needs geometric alignment, less frequent.
- P2 on SF-07: uncontrolled drop at arm height; scarcely avoidable.
```

Two grader checks: (1) PLr is derived, not asserted — each row
names S/F/P and the ISO 10218 clause that sets a floor (if any);
(2) PLe exists. Capping every row at PLd by habit is a common
failure — for a perimeter scanner in SSM with S=2/F=2/P=2 and no
standard cap, PLe is the right answer.

### 2.4 Mitigations and the "ML is not the safety function" rule

Mitigations follow the ISO 12100 §6 hierarchy (1 inherently safe
design, 2 safeguarding + complementary protective measures, 3
information for use). Each is tagged `SAFETY` (safety function,
ISO 13849-1 compliant) or `PERF` (performance/governance, may be
ML-driven, must fail safe when the safety function overrules).

```markdown
# mitigations.md

| M-ID | Hierarchy | Mitigation | Implements SF-ID | Tag | Owner | Notes |
|---|---|---|---|---|---|---|
| M01 | 1 | Replace sharp-edged payload with deburred stock | - | PERF (process) | Process eng. | Eliminates H03 at source. |
| M02 | 2 | Safety-rated area scanner (SICK microScan3 Core), 2 protective zones | SF-01, SF-02 | SAFETY | Safety eng. | Commissioned per scanner TÜV cert; cat-level per ISO 13849-1. |
| M03 | 2 | Safety-rated PLC with certified function blocks for SSM arbitration | SF-01, SF-02, SF-04, SF-05 | SAFETY | Safety eng. | Firmware pinned; change-controlled. |
| M04 | 2 | Dual-channel E-stop at operator station + teach pendant | SF-03 | SAFETY | Safety eng. | ISO 13850 device; wired to safety PLC. |
| M05 | 2 | Safety-rated joint torque monitoring; stop on deviation | SF-04 | SAFETY | Safety eng. | Cobot-native feature. |
| M06 | 2 | Programmed SRMS at "bin-swap safe pose" | SF-05 | SAFETY | Safety eng. | Robot controller's own SRMS; not ML. |
| M07 | 2 | Watchdog on perception loop; no valid frame or confidence < τ → SRMS | SF-09 | SAFETY (watchdog) wraps PERF (ML) | Controls + ML eng. | Watchdog is a safety-rated timer in the PLC; its input from ML is a liveness ping, not a safety signal. |
| M08 | 2 | Signed model artifacts; SHA-256 verified at boot, version registered in safety PLC | SF-08 | SAFETY (verifier) wraps PERF (model) | Platform eng. | OWASP ML05/ML06. Secure boot + read-only partition. |
| M09 | 2 | ML grasp stack with confidence threshold + human-hand classifier; fails closed | - | PERF | ML eng. | NOT a safety function. Reduces load on SF-01; does NOT replace it. |
| M10 | 2 | OOD detector (embedding-distance + confidence calibration) → safe pose on OOD | - | PERF | ML eng. | NOT a safety function. Availability control. |
| M11 | 2 | Drift monitor: rolling success rate, embedding KL, confidence shift; opens model-review ticket | - | PERF (governance) | ML + MLOps | NIST AI RMF MEASURE 2.5 / 2.11. |
| M12 | 2 | Independent classical-geometry "virtual fence" via second RealSense; intrusion → safety-PLC-visible DO | - | PERF with safety-adjacent interlock | Controls eng. | Does NOT replace SF-01; a second performance control. |
| M13 | 3 | Operator training SOP; cross yellow zone only when lamp off | - | INFO | EHS | ISO 10218-2 §6.4 information for use. |
| M14 | 3 | Fixed guarding on three sides at 1800 mm | - | SAFETY (physical) | Mech eng. | ISO 14120. |
| M15 | 3 | LOTO procedure for maintenance | - | SAFETY (procedural) | EHS | Not ML. |
| M16 | 2 | Role-based access control on ML configuration and parameters | - | SAFETY-adjacent | Platform eng. | Prevents H20; bounds H16. |
```

The one rule the slice must state in prose, not as a table row, is:

> **The ML perception and planning stack is not a safety function
> and is not credited for any Performance Level in this safety
> case.** It may be used to *improve availability, throughput, and
> graceful degradation* and it may *contribute defense in depth*.
> The safety-rated functions SF-01 through SF-09 are discharged
> by certified non-ML components (safety scanner, safety PLC,
> safety-rated joint torque monitoring, dual-channel E-stop,
> watchdog, signed-boot). Removing the ML stack would reduce cell
> availability; it would not reduce the safety argument.

That paragraph is the slice's load-bearing sentence. Any slice
whose argument fails without the ML is wrong — not because ML is
unsafe, but because there is no accepted standards path to argue
PLd/PLe from a learned component alone. See ISO 13849-1:2023 §4.6
and IEC 61508-3 for the state of software-safety argumentation;
neither currently admits a learned decision tree as a Category-3
SRP/CS element.

### 2.5 Validation program (incl. ISO/TS 15066 biomechanical limits)

Validation is organised by the **Type-A / Type-B / Type-C**
hierarchy of machinery standards:

- **Type A** standards — basic safety standards, generic to all
  machinery (ISO 12100).
- **Type B** standards — generic safety standards, apply across
  many machinery types (ISO 13849, ISO 13850, ISO 14120, IEC
  61508, IEC 62061, ISO 11161).
- **Type C** standards — machine-specific (ISO 10218-1, ISO
  10218-2, ISO/TS 15066 for cobots; ISO 13482 for personal-care;
  ISO 22737 for low-speed AVs; these are the "Type-C" *product*
  standards).

Precedence rule: where a Type-C standard contradicts a Type-B
standard, the Type-C wins (ISO 12100 §3.4). Learners should name
the precedence rule in the slice.

```markdown
# validation.md

## V1 — Safety-function validation (per ISO 13849-2:2012)
For each safety function SF-01 … SF-09:
  - Design: schematic, Category derivation, MTTFd / DCavg,
    PFHd (per ISO 13849-1:2023 Annex K or SISTEMA).
  - Review: code / parameter review signoff.
  - Test: functional test under nominal and single-fault-
    injection conditions (power cycle, broken wire, stuck high,
    stuck low); fault list from ISO 13849-2 Annex A.

## V2 — Cell-level integration validation (per ISO 10218-2 §5)
  - Reach, stop-time, stop-distance tests under worst-case TCP
    velocity and maximum payload. Scanner zone geometry is
    derived from these: zone 1 = stop-distance + safety margin;
    zone 2 = reduced-speed zone.
  - Separation-distance verification per ISO/TS 15066 §5.5.4
    (SSM): S_p(t_0) >= S_h + S_r + S_s + C + Z_d + Z_r, where
    the terms are human intrusion speed, robot reaction + stop
    distance, speed uncertainty, position uncertainty,
    detection uncertainty. Each term measured, not guessed.
  - Stop-category-1 time to standstill per ISO 10218-1 §5.5.2.

## V3 — Biomechanical limit testing (per ISO/TS 15066 Annex A)
Even though this cell is SSM, residual-contact scenarios exist
(e.g. hand entering zone 2 between scanner scans while robot
is at reduced speed). Procedure, using an instrumented body-
model surrogate (Kolibri pressure/force fixture, Cobotect
sensor, or equivalent HSE-cited rig):
  - Identify plausibly-contacted body regions. For a waist-
    height bin-pick cell: upper arm, lower arm, back-of-hand
    primarily; lower leg at floor-level bin retrieval.
  - For each region, run contact tests at the highest TCP speed
    reachable in zone 2 and at the highest grip-force setting.
    Record quasi-static (compressive pressure sustained > 0.5 s)
    and transient (impact) pressure and force values.
  - Compare against the pain-threshold table in ISO/TS 15066
    Annex A for that region and condition. The slice does not
    reproduce Annex A numbers; the validator records measured
    value, the limit from Annex A, and margin.
  - Any region/scenario combination that exceeds the Annex-A
    limit must be mitigated (padding, reduced speed, geometry
    change, zone re-classification) and re-tested. SSM cells
    are still obliged to show residual contact in zone 2 is
    below Annex-A limits for the region most likely to be
    contacted — SSM is not a biomechanics "free pass."

## V4 — ML-specific validation (governance, NOT a safety function)
  - **Functional.** Grasp-success, false-negative, false-
    positive, per class.
  - **Human-hand classifier.** Precision/recall against a
    deliberately-collected gloved/ungloved dataset.
  - **Adversarial (OWASP ML01, MITRE ATLAS).** Physical-world
    patches on bins/parts; digital L_p perturbations. The
    acceptance criterion is NOT that the ML is robust; it is
    that the safety function (scanner + torque, independent of
    the ML) still trips when adversarially induced ML errors
    drive the arm at operator or wall. This is the "safety
    does not rely on the attacked component" test.
  - **OOD detection.** Held-out SKU class; must trigger ≥ 95 %
    on true OOD before producing a grasp pose.
  - **Supply-chain integrity (OWASP ML05/ML06).** Boot-time
    hash verification; tampering produces fail-closed.
  - **Drift (NIST AI RMF MEASURE 2.5 / 2.11).** Define in
    writing: drift signals (confidence histogram shift, grasp-
    success rate, embedding distance to training centroid),
    threshold, alert destination, action (model-review ticket;
    freeze on sustained alert).

## V5 — Acceptance
FAT at integrator site; SAT at customer site including V3
re-test with actual cell geometry; 30-day shadow period
(ML advisory for week 1, activated weeks 2–4 with daily
review of SF-09 watchdog trips).

## V6 — Residual risk disclosure (ISO 12100 §6.4)
Residual risks named in the user manual; operator relies only
on the safety-PLC lamp — never on any ML "all clear" signal.
```

### 2.6 Traceability matrix

The traceability matrix is the artifact a notified body actually
reads. It is the glue between HAZID, risk, mitigation, and
verification. One row per hazard; every column populated or
explicitly marked N/A.

```markdown
# traceability.md

| Hazard ID | Hazard (short) | Safety function(s) addressing | PLr | Mitigation(s) | Verification evidence | Residual risk disclosure |
|---|---|---|---|---|---|---|
| H01 | Crush against enclosure | SF-01, SF-02 | PLe / PLd | M02, M03, M14 | V1 (SF-01 cat), V2 reach/stop | Maintenance mode outside slice. |
| H02 | Impact with operator | SF-01, SF-05 | PLe | M02, M03, M06, M13 | V1, V2 separation-distance, V5 SAT | Operator training (M13). |
| H03 | Stab by sharp payload | SF-02, SF-04 | PLd | M01 (preferred), M05 | V1 (SF-04), V3 Annex A for upper arm | Rules out PFL. |
| H04 | Payload drop | SF-07 | PLe | M05, M09 | V1 (SF-07), V4 functional | PPE for proximate operator. |
| H05 | Classical ISO 12100 rows (electrical, thermal, noise, ergonomic, environment) | SF-03, SF-06, M13–M15 | PLd for E-stop/enabling | M04, M13–M15 | V1 (SF-03 cat), V2, SOP | Standard mitigations. |
| H11 | ML misperceives human as object | SF-01 | PLe | M02, M09, M12 | V1 (scanner), V4 human-hand recall | ML is NOT a credited line of defense. |
| H12 | ML picks into occupied bin | SF-01, SF-04 | PLe / PLd | M02, M05, M09 | V1, V4 functional | Throughput impact if M09 fires. |
| H13 | Physical-world adversarial pattern | SF-01, SF-04 | PLe / PLd | M02, M05, M12 | V4 adversarial; safety-not-attacked test | OWASP ML01 / MITRE ATLAS. |
| H14 | Distribution shift (new SKU) | SF-09; governance M11 | PLd | M10, M11 | V4 OOD; V5 shadow | Model-review ticket on drift. |
| H15/H16 | Compromised backbone / model swap | SF-08 | PLd | M08, M16 | V4 supply-chain; V1 (SF-08) | OWASP ML05/06. |
| H18 | Camera occluded | SF-09 | PLd | M07 | V1 (watchdog); V4 OOD | 15-s hold → SRMS. |
| H19 | Operator bypass of scanner | SF-01 integrity | PLe | M02 tamper-evident, M13, M16 | V5 SAT; audit log | Disciplinary SOP. |
| H20 | Operator disables ML fail-closed | — (non-safety) | n/a | M16, M11 | V4 config audit | Throughput falls; safety unaffected. |
| H21 | Operator trusts ML "clear" over lamp | SF-01 | PLe | M13, M16 | V5 training evidence | ML UI never emits "all clear." |
| H22 | Zone-2 reduced speed + ML refuses → indefinite hold | SF-09 | PLd | M07 | V1 (watchdog) | Logged. |
```

### 2.7 Decision artifact: SSM vs PFL for this cobot cell

```markdown
# decision.md — SSM vs PFL for the L4 bin-pick cell

## Context
- 6-DoF cobot, 10 kg payload (sheet-metal parts ~2 kg each,
  edges deburred but not rounded). One operator, bin swap
  every 3–5 min. Cycle-time budget 45 s. Quarterly SKU churn.
- Available kit: SICK microScan3 Core, Pilz PNOZmulti 2,
  cobot-native safety-rated joint torque monitoring, grip-
  force-limited electric gripper.

## Options
- **A — pure SSM (ISO 10218-1 §5.10.4; ISO/TS 15066 §5.5.4).**
  Scanner zone-1 → protective stop; zone-2 → reduced speed.
  Compatible with the sheet-metal payload; full speed outside
  zone 2; separation-distance equation is measurable in V2.
  Cons: footprint is tight; residual-contact in zone 2 still
  obliges Annex-A margin.
- **B — pure PFL (ISO 10218-1 §5.10.5; ISO/TS 15066 §5.5.5).**
  Vetoed by the payload: sheet-metal edges violate Annex-A
  quasi-static pressure limits for the hand/lower-arm regions
  regardless of robot speed. PFL cannot be certified with a
  payload that is itself a biomechanical hazard. Cycle time
  also suffers; quarterly SKU churn re-opens biomech every
  time.
- **C — hybrid SSM + PFL-equivalent zone-2 speed.** Primary
  mode SSM; zone-2 reduced speed tuned so transient Annex-A
  limits for the plausibly-contacted regions (back-of-hand,
  lower arm) are honoured. Validation is the union of V2 and
  V3.

## Recommendation
Ship **Option C.** Pure PFL is vetoed by payload geometry;
pure SSM leaves a residual-contact gap that Option C closes
with a reduced-speed envelope tuned to Annex A. The ML stack
contributes M09, M10, M11, M12 — all performance controls;
none is credited for PLr.

## Named residual risks
- **Payload geometry change** invalidates V3 — change-mgmt
  SOP flags payload edge geometry.
- **Scanner occlusion** mitigated by M12 and scanner self-
  diagnostic.
- **Operator over-trust in ML** — UI emits no "all clear"
  from the ML; operator sees only the safety-PLC lamp.
- **OOD on new lighting** — seasonal shadow-mode day.
- **Model drift** — NIST AI RMF MEASURE 2.5 governance.
- **Software supply chain** — OWASP ML05 / ML06; signed
  artifacts, pinned backbones.

## Change triggers that reopen this safety case
Payload mass > ±10 % or edge-geometry change; robot model
change; scanner model change; safety-PLC firmware > minor;
ISO 10218-1:2025 / 10218-2:2025 adoption.
```

## 3. Validation steps

A reviewer should run these in order and reach pass/fail in
about an hour.

1. **File inventory.** `scope.md`, `hazid.md`, `risk.md`,
   `mitigations.md`, `validation.md`, `traceability.md`,
   `decision.md` all present; missing file = auto-fail.
2. **Scope names the collaborative mode and defends it.** One
   of SRMS, HG, SSM, PFL (or an explicit hybrid), with the
   ISO 10218-1 §5.10 clause cited.
3. **HAZID has both classical and ML rows.** At least one row
   per ISO 12100 hazard class and ≥ 5 rows tagged `ML?=Yes`.
   Every ML row terminates in a mechanical consequence or is
   relocated to the governance slice.
4. **Risk table is per-safety-function.** Each row names a
   safety function, carries S/F/P and derived PLr with a one-
   line justification. Rows that just write "PLd" fail.
5. **The "ML is not the safety function" paragraph** appears
   verbatim or paraphrased in `scope.md` or `mitigations.md`.
6. **Mitigations tagged SAFETY/PERF/INFO.** Any SAFETY row
   implemented by the ML is a 0.
7. **V3 biomechanical** names regions and quasi-static/
   transient conditions; does NOT reproduce Annex A numbers.
8. **V4 ML-specific validation** covers functional,
   adversarial, OOD, supply-chain, and drift with thresholds
   and actions.
9. **Traceability matrix has one row per hazard**, every row
   populated or marked N/A with a reason.
10. **Decision artifact** names a mode choice and ≥ 3 residual
    risks tied to OWASP / NIST / MITRE / ISO/TS 15066.
11. **References include ISO 10218-1, 10218-2, ISO/TS 15066,
    ISO 12100, ISO 13849-1, IEC 61508, NIST AI RMF, OWASP ML
    Top 10, MITRE ATLAS.** Missing 13849-1 or ISO/TS 15066 =
    0 on the References row.
12. **No Annex A numeric values quoted.** Regions and quasi-
    static / transient split only.
13. **No invented incidents.** Unsourced incidents replaced
    with `<!-- needs-research: ... -->`.
14. **The 2025 edition note appears.** Slice acknowledges ISO
    10218-1:2025 / 10218-2:2025 and its re-keying path.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Scope statement names collaborative mode and defends it | No mode, or mode asserted | Mode named, partial defence | Mode named with clause-level ISO 10218-1 §5.10 citation and a paragraph of defence vs the other three modes |
| HAZID with classical + ML rows (≥ 25 rows total) | ≤ 10 rows or no ML rows | 10–24 rows or < 5 ML rows | ≥ 25 rows, ≥ 5 ML rows, each ML row terminates in a mechanical consequence |
| ML row → mechanical consequence trace | Informational-only "harm" treated as a safety hazard | Some ML rows have mechanical harm, some do not | Every ML row terminates in a mechanical consequence or is explicitly relocated to the governance slice |
| Risk table is per safety function (not per hazard) | Table rows are per hazard | Mix | Each row = one safety function, with hazards addressed listed as a sub-column |
| PLr derived from named S / F / P | PLr asserted without S/F/P | S/F/P given but PLr inconsistent | S/F/P named and PLr follows ISO 13849-1 Annex A graph; ISO 10218-1 minimum (PLd Cat 3) respected |
| "ML is not the safety function" rule stated explicitly | Not stated | Hinted | Stated as a load-bearing sentence; mitigation table tagging confirms it (no SAFETY row implemented by the ML) |
| Mitigations tagged SAFETY / PERF / INFO | No tags | Some tags | All rows tagged; ambiguous rows justified in prose |
| Independent safety-rated perception (scanner) named | Not named; ML is the only perception | Named without supplier / certification path | Scanner model and certification level named; distinct from ML stack; wired to safety PLC |
| ISO/TS 15066 Annex A biomechanical tests referenced by region and contact type | Not referenced | Referenced but numeric limits quoted | Referenced by region and quasi-static/transient split; numeric values NOT quoted |
| ML-specific validation (adversarial, OOD, supply-chain, drift) | Not covered | 1–2 covered | All four covered, with thresholds and actions |
| Traceability matrix populated per hazard | Missing or sparse | ≥ 50 % rows populated | Every hazard row populated or marked N/A with a reason |
| Decision artifact names mode choice with ≥ 3 named residual risks | No decision | Decision without residual risks | Decision + named risks + change-trigger list |
| 2025 edition note appears | Not acknowledged | Acknowledged obliquely | Explicitly: slice re-keys onto 10218-1:2025 / 10218-2:2025 |
| Only primary-source citations | Blog posts cited as authority | Mixed | Only ISO/IEC/NIST/OWASP/MITRE + repos; practitioner notes labelled as such |

**Pass threshold:** 22 / 28, with **no 0** on the "ML is not the
safety function," "Independent safety-rated perception," and "PLr
derived" rows. A 0 on any of those three is a rebuild, not a
revision.

## 5. Common mistakes

1. **Treating the ML as the safety function.** The single
   most common failure. "The vision model detects humans and
   stops the robot" is not a safety argument — no standards
   path credits an ML component with PLd/PLe. The safety
   function must be certified non-ML (scanner, safety PLC,
   hard-wired E-stop); the ML may assist, not *be*, the
   function.
2. **Confusing the four collaborative modes.** SRMS = stopped
   when human present. HG = operator physically guides. SSM =
   separation distance monitored, speed scaled. PFL = contact
   allowed, contact energy bounded. Different hardware,
   different validation.
3. **Choosing PFL by default because "cobots are PFL."** PFL
   imposes payload-geometry, arm-inertia, and surface-
   compliance constraints most real-world payloads violate.
   Sheet metal cannot run in a certified PFL cell without
   edge treatment or padded end-effector.
4. **Asserting PLr without S/F/P.** PLr is derived from the
   ISO 13849-1:2023 Annex A graph. Writing "PLd" without
   naming S, F, P is uncheckable.
5. **Quoting Annex A numeric values.** The ISO/TS 15066 Annex
   A table is copyrighted and under active revision. Pasting
   values into the slice violates copyright and locks the
   safety case to a specific edition. Reference by region and
   condition only.
6. **Missing the "residual contact under SSM" obligation.**
   SSM still owes a demonstration that contact in zone 2
   stays under Annex-A limits for the plausibly-contacted
   regions.
7. **Informational-harm rows in the physical safety slice.**
   Model inversion, model theft, IP leakage are governance
   hazards, not machinery hazards. Relocate them to the
   governance slice explicitly.
8. **One safety function covers everything.** Expect 7–10
   distinct safety functions in a realistic cell (scanner,
   E-stop, enabling device, SRMS, torque monitoring, grip-
   force limit, watchdog, boot-integrity, ...).
9. **Treating the watchdog as "just a timer."** The watchdog
   that catches a hung ML is itself a safety function with
   its own PLr (typically PLd Cat 3). Lives in the safety
   PLC, not the ML runtime.
10. **No supply-chain story for the model.** OWASP ML05/ML06
    apply: signed artifacts, boot-time verification, pinned
    backbones, fail-closed on signature mismatch.
11. **No drift plan.** NIST AI RMF MEASURE 2.5/2.11 require
    signals, thresholds, actions, owners. "We'll retrain
    quarterly" is not a drift plan.
12. **Ignoring the 2025 ISO 10218 revisions.** As of 2026 the
    revised Parts 1 and 2 fold ISO/TS 15066; a slice built on
    2011 must name the re-keying path or it becomes stale on
    adoption.
13. **No change-trigger list.** The decision artifact must
    name which changes (payload geometry, robot model,
    safety-PLC firmware, scanner model, standard edition)
    reopen the safety case.
14. **Crediting "advisory" ML for PLr by the back door.**
    Defense in depth is a resilience argument, not a PLr
    argument. PLr is set by the S/F/P graph regardless of
    how many non-safety layers sit atop.
15. **Blog posts cited as authority.** Only ISO/IEC/NIST/
    OWASP/MITRE/notified-body publications count; supplier
    white-papers are context, not authority.

## 6. References

- ISO 10218-1:2011 — Robots and robotic devices — Safety
  requirements for industrial robots — Part 1: Robots.
  <https://www.iso.org/standard/51330.html>
- ISO 10218-2:2011 — Robots and robotic devices — Safety
  requirements for industrial robots — Part 2: Robot systems
  and integration.
  <https://www.iso.org/standard/41571.html>
- ISO 10218-1:2025 (revised edition).
  <https://www.iso.org/standard/73933.html>
- ISO 10218-2:2025 (revised edition).
  <https://www.iso.org/standard/73934.html>
- ISO/TS 15066:2016 — Robots and robotic devices —
  Collaborative robots.
  <https://www.iso.org/standard/62996.html>
- ISO 12100:2010 — Safety of machinery — General principles
  for design — Risk assessment and risk reduction.
  <https://www.iso.org/standard/51528.html>
- ISO 13849-1:2023 — Safety of machinery — Safety-related
  parts of control systems — Part 1.
  <https://www.iso.org/standard/85625.html>
- ISO 13849-2:2012 — Part 2: Validation.
  <https://www.iso.org/standard/53640.html>
- ISO 13850:2015 — Safety of machinery — Emergency stop
  function.
  <https://www.iso.org/standard/59970.html>
- ISO 14120:2015 — Safety of machinery — Guards.
  <https://www.iso.org/standard/59545.html>
- IEC 61508 (parts 1–7):2010 — Functional safety of
  electrical/electronic/programmable electronic safety-related
  systems.
  <https://webstore.iec.ch/publication/22273>
- IEC 62061:2021 — Safety of machinery — Functional safety of
  safety-related control systems.
  <https://webstore.iec.ch/publication/59927>
- ISO/IEC Guide 51:2014 — Safety aspects — Guidelines for
  their inclusion in standards.
  <https://www.iso.org/standard/53940.html>
- ANSI/RIA R15.06-2012 (R2022) — US adoption of ISO 10218.
  <https://webstore.ansi.org/standards/ria/ansiriar15062012r2022>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- NIST AI RMF Generative AI Profile (NIST AI 600-1).
  <https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS.
  <https://atlas.mitre.org/>
- SICK microScan3 safety laser scanner product page (practitioner
  reference for the independent safety-rated 2D/3D scanner).
  <https://www.sick.com/>
- Pilz PSENscan safety laser scanner product page (practitioner
  reference).
  <https://www.pilz.com/>
