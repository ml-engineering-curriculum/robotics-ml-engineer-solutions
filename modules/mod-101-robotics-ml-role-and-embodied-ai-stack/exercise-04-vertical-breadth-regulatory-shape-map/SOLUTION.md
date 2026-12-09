# exercise-04: Vertical Breadth and Regulatory Shape Map — Solution

> Module: `mod-101-robotics-ml-role-and-embodied-ai-stack`
> Paired learning file: `lessons/mod-101-robotics-ml-role-and-embodied-ai-stack/exercises/exercise-04-vertical-breadth-regulatory-shape-map.md`
> Exercise type: design (worked map + rationale + rubric)

## 1. Solution overview

The exercise asks you to map *where robotics ML ships* (the verticals) against
*what shape of regulation / evidence each vertical imposes* (the regulatory
shape). The point is not to list every applicable standard — it is to show
that the **release engineering** and **ML-side evidence** that a Robotics ML
Engineer (RMLE) has to produce changes qualitatively with the vertical.

A staff-altitude RMLE uses this map two ways:

- When joining a new vertical, read the map top-to-bottom and recognize which
  evidence buckets they will need to populate (e.g., clinical evidence vs.
  functional-safety evidence vs. commercial reliability).
- When making a design decision in-vertical, read the map left-to-right to
  decide whether a candidate feature changes the regulatory shape — crossing
  shapes is a release-gating event.

The worked answer below uses the **NIST AI Risk Management Framework (AI RMF
1.0)** core functions (Govern / Map / Measure / Manage) as the structuring
backbone so that the map is portable across verticals; specific
vertical regulators / regimes are *named only when they are canonical to
that vertical*. Every regime below should be verified in-vertical before
being treated as current law; the citations are orientation anchors, not
legal advice.

## 2. Implementation (worked answer)

### 2.1 Vertical × regulatory-shape map

Columns are **regulatory shape dimensions**: things that structurally
change how the RMLE ships a change. Rows are robotics-ML verticals.

| Vertical | Primary safety regime (shape) | Data regime (shape) | Human-interaction / autonomy regime (shape) | Evidence artifact the RMLE must produce |
|---|---|---|---|---|
| Industrial manipulation (factory, warehouse fixed cells) | Functional safety for industrial robots (shape: hazard analysis + safety-rated stop + risk reduction). Canonical anchors: ISO 10218 series, ISO/TS 15066 for collaborative (verify current revision against the regulator before citation). | Operator-data minimization; usually enterprise, not personal | Controlled space; interaction via collaborative-robot standards | Hazard list w/ residual risk; policy-eval regressions on cell-specific scenarios; OOD monitor rates |
| Mobile logistics / AMRs (indoor + outdoor on private property) | Functional safety for autonomous industrial trucks / AMRs (shape: safety envelope + speed/zoning + perception redundancy). Canonical anchors: ISO 3691-4 for driverless industrial trucks (verify current revision before citation). | Site layouts, people in the loop — redaction + retention policies | Shared space with workers; tele-op fallback is assumed | Perception eval on site-specific obstacle set; dynamic-zone enforcement logs; incident-report template |
| Autonomous on-road vehicles | Vehicle safety + functional safety (shape: operational design domain (ODD), safety case, SOTIF for the intended function). Canonical anchors: ISO 26262 (functional safety of road vehicles); ISO 21448 (SOTIF). Verify current revisions and jurisdictional overlays before citation. | Personal data in cameras (plates, faces) — strict retention + consent regimes vary by jurisdiction (e.g., GDPR in EU; confirm jurisdictional applicability before citation) | Public space; humans not in the loop | ODD description; SOTIF analysis; eval on named scenario catalogs; disengagement / intervention logs |
| Medical robotics (surgical / rehab / assistive) | Medical device regulation (shape: pre-market submission + clinical evaluation + post-market surveillance). Canonical anchors: FDA 21 CFR Part 820 (QSR) / newer QMSR in the US; EU MDR in the EU. Verify regime currency and ML-specific guidance versions at submission time. | Protected health information; HIPAA in the US and GDPR health-data category in the EU (confirm exact scope and applicability per jurisdiction at submission time) | Highly controlled; operator credentialed | Clinical evaluation plan; algorithm change protocol; model-card equivalent in the submission; adverse-event reporting |
| Agricultural robotics (field / orchard / barn) | Workplace and environmental safety (shape: risk assessment, chemical handling where applicable). Canonical anchors: OSHA / EU Machinery Regulation (verify current revision before citation). | Mostly operational data; animal-welfare telemetry may apply | Open / semi-open environment; stakeholders are operators + landowners | Field-scenario eval; animal-interaction policy where relevant |
| Consumer robotics (home assistants, vacuum robots, lawn, pool) | Product safety (shape: product-level safety + cybersecurity for connected products). Canonical anchors: IEC 60335 series / similar national product-safety regimes; EU Cyber Resilience Act for connected consumer products. Verify applicability per product class and the Act's entry-into-force date before citation. | Personal data (home video, floor plans); consumer privacy regimes | Free interaction with untrained users, children, pets | Consumer-safety test report; privacy impact assessment; connected-product security posture |
| Defense / dual-use | National export controls + military use policies (shape: export licensing, end-use restrictions). Canonical anchors: ITAR / EAR in the US and equivalents elsewhere (verify current scope for ML / robotics items before citation). | Classified or controlled data pipelines | Mission-specific rules of engagement | Export-control classification; model and data provenance; red-team report mapped to MITRE ATLAS |

### 2.2 Regulatory-shape primitives (vertical-agnostic)

Across the verticals above, five *shapes* recur. The map is easier to extend
to a new vertical if you can name the shape it sits in:

1. **Functional-safety shape.** Hazard analysis + safety-rated stop + risk
   reduction; evidence is a safety case. Industrial, AMR, on-road fit here.
2. **Clinical / regulated-device shape.** Pre-market submission + clinical
   evaluation + post-market surveillance; evidence is a clinical-evaluation
   plan + change protocol. Medical devices fit here.
3. **Consumer-product-safety shape.** Product-level safety + cybersecurity
   of connected products + consumer privacy. Home robots fit here.
4. **Workplace / environmental-safety shape.** Risk assessment for workers +
   environmental or animal interactions. Agricultural fits here.
5. **Dual-use / export-control shape.** License-to-ship + end-use
   restrictions + provenance. Defense fits here, plus parts of advanced
   robotics that touch controlled items.

Any vertical can be mapped as a weighted combination of these five shapes.
A warehouse AMR, for example, is 70% functional-safety shape, 20%
workplace, 10% consumer-ish if it is deployed at a retail-adjacent site.

### 2.3 NIST AI RMF overlay

Across every vertical and every shape, the AI RMF functions give the
cross-cutting structure the RMLE's evidence must satisfy:

- **Govern:** who owns the release decision in-vertical (functional-safety
  officer vs. clinical lead vs. consumer-product safety manager).
- **Map:** what the system is, what the ODD / use context is, which
  stakeholders are in the loop.
- **Measure:** named datasets, named eval suites, named monitors — these are
  the artifacts that *travel across verticals* unchanged; the RMLE's
  investment in evaluation infrastructure pays off here.
- **Manage:** release gates, post-deployment monitoring, incident response.

Threat-model evidence (data poisoning, evasion, model extraction, prompt
injection against a VLA) uses **OWASP ML Top 10** and **MITRE ATLAS**
categories regardless of vertical. The vertical regime decides what is
*submitted* with the release; the threat frameworks decide *what is
measured*.

### 2.4 How this changes RMLE behavior in-vertical

- **Industrial manipulation:** eval suites are tied to the cell layout; a
  layout change is a release-gating event. The RMLE invests in a parametric
  scenario generator for the cell.
- **AMR:** perception redundancy is non-negotiable; a policy improvement that
  removes a sensor channel without replacing the detection margin fails the
  regulatory shape, not just the eval.
- **On-road:** ODD is the contract. A learned policy that generalizes outside
  the ODD is *worse*, not better, because it hides where it is permitted to
  operate.
- **Medical:** the *change protocol* is more important than the point-estimate
  of performance. RMLEs who come from other verticals often over-invest in
  a one-shot benchmark and under-invest in the predetermined change control
  plan that regulators want to see.
- **Consumer:** privacy and cybersecurity are co-equal with safety, because
  home video is personal data and connected products are attack surfaces.
- **Defense:** data and model provenance must be auditable end-to-end. The
  registry and signing infrastructure from
  [exercise-02](../exercise-02-production-embodied-ai-stack-block-diagram/SOLUTION.md)
  is load-bearing.

## 3. Validation steps

1. **Shape placement.** For every vertical, name the dominant regulatory
   shape (one of the five primitives) and list any secondary shapes. A
   vertical with no shape named fails.
2. **Evidence artifact column.** Every row names an artifact the RMLE
   produces. Vague entries ("documentation") fail; named artifacts
   ("predetermined change control plan", "ODD description", "cell-scenario
   eval suite") pass.
3. **AI RMF overlay.** The submission maps each row to Govern / Map /
   Measure / Manage. Measurement + management are the columns where the
   RMLE's work most directly appears; if they are blank, the map is thin.
4. **Threat frameworks coexist with regime.** The submission explicitly
   says that OWASP ML Top 10 and MITRE ATLAS are used *in* evidence, not
   *instead of* vertical regime evidence. Confusing the two is a
   recurring error.
5. **Citation-verification discipline.** Any specific regulation / standard
   cited is either verified to currency or explicitly flagged as pending
   verification (e.g., "verify current revision before citation"). Un-verified
   citations treated as authoritative are not acceptable in a staff-level
   artifact.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Table covers ≥ 5 verticals with distinct regulatory shapes | ≤ 2 verticals | 3–4 verticals | ≥ 5 verticals with distinct shapes |
| Names a dominant regulatory shape per vertical | Absent | Named for some rows | Named for every row |
| Evidence-artifact column has named, producible artifacts | "Documentation"-level | Some named artifacts | Named + producible per row |
| Explicit NIST AI RMF (Govern / Map / Measure / Manage) overlay | Absent | Mentioned | Mapped column-by-column |
| OWASP ML Top 10 and MITRE ATLAS are used *in addition to* vertical regime | Used as substitute | Mentioned | Stated as complementary with an example |
| Unverifiable claims explicitly flagged for verification | Unmarked speculation | Some flagged | All unverifiable claims flagged |
| Maps are usable left-to-right (feature decision → shape check) | Reads like trivia | Readable | Usable as a decision aid |

**Pass threshold:** 10 / 14 and no 0 on the shape, evidence-artifact, or
NIST overlay rows.

## 5. Common mistakes

- **Treating ISO/IEC standards and the NIST AI RMF as interchangeable.**
  They are not. ISO/IEC standards live inside the regulatory shape of a
  specific regime (or are adopted by one); the NIST AI RMF is a
  cross-cutting risk-management framework. The map above uses AI RMF as
  the backbone and standards as vertical anchors.
- **Confusing threat frameworks with regulation.** OWASP ML Top 10 and
  MITRE ATLAS are *threat and vulnerability* catalogs. They describe what
  can go wrong; they do not grant a release. Submitting ATLAS tags to a
  medical-device regulator does not constitute clinical evaluation.
- **Citing specific regulation numbers from memory.** Regulations and their
  numbers / revisions change. A staff-level artifact flags citations as
  pending verification when the current revision has not been checked
  rather than asserting the number.
- **Using one vertical's evidence shape in another.** A "safety case"
  framing is right for on-road and industrial; the medical analogue is a
  *clinical evaluation* and *change control plan*, not a safety case. The
  consumer analogue is a *product safety test report*. Using the wrong
  shape-name is a signal that the submission has not internalized the
  vertical.
- **Missing the dual-use / export-control shape entirely.** Any vertical
  that touches advanced robotics in regions with export controls has this
  overlay, and it is easy to miss because it is not usually "safety".
- **Collapsing "autonomy" into one axis.** The relevant axis is *who is in
  the loop* and *what the operating envelope is* — autonomy is a
  consequence, not an input.

## 6. References

- NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — Adversarial Threat Landscape for AI Systems.
  <https://atlas.mitre.org/>
