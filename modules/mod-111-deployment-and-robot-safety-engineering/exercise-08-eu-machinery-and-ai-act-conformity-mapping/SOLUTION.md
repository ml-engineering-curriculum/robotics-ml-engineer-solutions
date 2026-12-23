# exercise-08: EU Machinery Regulation + AI Act Conformity Mapping — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-08-eu-machinery-and-ai-act-conformity-mapping.md`
> Exercise type: regulatory conformity-mapping walkthrough + decision artifact + grading rubric

## 1. Solution overview

A robot that learns — and ships into the EU after the Machinery
Regulation enters application on **20 January 2027** — lives under
two CE-marking regimes simultaneously:

- **Regulation (EU) 2023/1230 — Machinery Regulation.** Replaces
  Directive 2006/42/EC. Introduces explicit categories for
  "machinery with fully or partially self-evolving behaviour" and
  "safety components . . . with fully or partially self-evolving
  behaviour using machine-learning approaches," and lists both in
  Annex I (high-risk machinery requiring third-party conformity
  assessment). Enters into application **20 January 2027**.
  <https://eur-lex.europa.eu/eli/reg/2023/1230/oj>
- **Regulation (EU) 2024/1689 — AI Act.** Entered into force
  **1 August 2024**. Staggered application: prohibited-AI and
  AI-literacy duties **2 February 2025**; GPAI obligations
  **2 August 2025**; most of the Act and Annex-III high-risk
  obligations **2 August 2026**; high-risk AI that is a safety
  component of a product in the AI Act's Annex I (which includes
  the Machinery Regulation) **2 August 2027**. Art 6(1) classifies
  an AI system that is a safety component of such a product as
  high-risk by law.
  <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>

The exercise asks the learner to pick an ML-driven industrial
cobot sold B2B into EU manufacturers, first-placed-on-market in
**Q3 2027** (so both regimes apply in their full form), walk
through the conformity assessment under both regimes, and decide
whether to submit **one unified technical file to one notified
body** or **two separate submissions**.

Deliverables the learner commits:

1. `product_scope.md` — archetype, first-placing-on-market date,
   AI Act application-date windows.
2. `conformity_flow.md` (or `.mmd`) — Mach Reg Annex I high-risk
   → notified body under Art 25 + Annex XI → CE marking under
   both regimes, with AI Act Art 8 / Art 43(3) carrying over the
   machinery notified-body output.
3. `standards_map.md` — ISO 10218 series, ISO 13849-1, ISO 12100,
   ISO/TS 15066 (Machinery) and CEN-CENELEC JTC 21 draft
   deliverables (AI Act, no OJEU listing yet).
4. `annex_iv_map.md` — AI Act Annex IV and Mach Reg Annex IV
   items mapped to engineering artifacts.
5. `pmm_incident.md` — AI Act Art 72 post-market monitoring +
   Art 73 serious-incident windows + Mach Reg Art 20 safeguard.
6. `human_oversight.md` — Art 14 measures (stop, override,
   information) in a robotic machinery context.
7. `decision.md` — unified vs separate conformity assessments.

The grader cares about five things:

1. **Dates are not fabricated.** The learner uses the published
   application dates and flags any additional date with
   `<!-- needs-research: ... -->`.
2. **The right article is cited for the right obligation.** AI
   Act Art 6 (high-risk classification), Art 8 (single technical
   documentation), Art 9 (risk management), Art 10 (data
   governance), Art 11 (tech doc), Art 12 (logging), Art 13
   (transparency), Art 14 (human oversight), Art 15 (accuracy /
   robustness / cybersecurity), Art 17 (QMS), Art 43 (conformity
   assessment), Art 47 (DoC), Art 72 (post-market monitoring),
   Art 73 (incidents). Mach Reg Art 20 (safeguard), Art 25
   (notified bodies), Annex I (high-risk), Annex III (EHSRs),
   Annex IV (tech doc), Annex XI (conformity modules).
3. **Presumption of conformity is handled correctly.** ISO
   standards are harmonised only once listed in the OJEU under
   Reg (EU) 2023/1230; AI Act standards are in development at
   JTC 21 — the learner names each status.
4. **The notified-body question has a defensible answer.** AI
   Act Art 43(3) allows the Mach-Reg notified body (if designated
   under both acts) to discharge the AI Act conformity assessment
   on the same technical file.
5. **Regulation text is paraphrased, not quoted.**

Normative references drawn on below (full URLs in §6):

- **Regulation (EU) 2023/1230** — Machinery Regulation (replaces
  Dir 2006/42/EC; application 20 January 2027).
- **Regulation (EU) 2024/1689** — AI Act (entry into force
  1 August 2024; staged application through 2 August 2027).
- **European Commission** — AI Act regulatory-framework page and
  entry-into-force news item (digital-strategy.ec.europa.eu).
- **CEN-CENELEC JTC 21** and **Commission standardisation
  request M/593** — the AI-Act harmonised-standards pipeline.
- **ISO 10218-1 / -2** (industrial-robot safety; 2011 editions,
  2025 revisions in late-stage ballot), **ISO 12100:2010**
  (machinery risk assessment), **ISO 13849-1:2023**
  (safety-related control-system design), **ISO/TS 15066:2016**
  (collaborative robots, referenced by 10218-2).
- **NIST AI RMF 1.0**, **OWASP ML Top 10**, **MITRE ATLAS** as
  complementary (non-regulatory) frameworks.

## 2. Worked answer and implementation

### 2.1 Product scope and placing-on-market timeline

The chosen archetype is a **6-DoF collaborative industrial cobot**
pairing a manipulator with a learned perception + planning stack.
Variant A uses supervised-learned perception with weights frozen
at CE marking (grasp planning is classical). Variant B
fine-tunes its grasp-planning model on-site from operator
demonstrations and therefore is "machinery . . . with fully or
partially self-evolving behaviour using machine-learning
approaches" under Reg (EU) 2023/1230.

```markdown
# product_scope.md

## Archetype
- 6-DoF collaborative cobot for machine tending / bin-picking.
- Variant A: ML frozen at placing-on-market; perception only.
- Variant B: On-site fine-tuning of grasp-planning model (ML as
  safety component; this variant drives the regulatory worst
  case).
- Payload 5 kg; max TCP speed 1.5 m/s; collaborative speed- and
  separation-monitoring per ISO/TS 15066.
- Buyer: EU B2B manufacturer (automotive tier-2, electronics).

## Placing-on-market dates
- Variant A: Q1 2027 (post 20 January 2027 Mach Reg date).
- Variant B: **1 September 2027** (Q3 2027) — after both the
  Mach Reg application date and the AI Act's 2 August 2027
  obligations for high-risk AI that are safety components of
  Annex-I products.

## Regulatory calendar
- Mach Reg (Reg (EU) 2023/1230) application: 20 January 2027
  (Art 54). Before that date, Directive 2006/42/EC applies.
  <https://eur-lex.europa.eu/eli/reg/2023/1230/oj>
- AI Act (Reg (EU) 2024/1689) entry into force: 1 August 2024
  (<https://digital-strategy.ec.europa.eu/en/news/ai-act-enters-force>).
  Staged application (Art 113):
  - Prohibitions + AI-literacy: 2 February 2025.
  - GPAI: 2 August 2025.
  - Most of the Act + Annex-III high-risk: 2 August 2026.
  - Annex-I safety-component high-risk (our case): 2 August 2027.

## Classifications
- Mach Reg: Variant B is **high-risk machinery** (Annex I —
  machinery embedding safety-function ML with self-evolving
  behaviour). Requires notified-body procedure under Art 25 +
  Annex XI.
- AI Act: The grasp-planning model is a safety component of a
  product covered by AI Act Annex I Union harmonisation
  legislation, so it is **high-risk under Art 6(1)**.
```

Variant A (frozen weights, no safety-function ML) is not
high-risk under either regime and uses the non-Annex-I Mach Reg
procedure (manufacturer-led technical file; notified body
optional). Variant B lands in the strictest window of both
regimes — that is the worked case below.

### 2.2 Dual-regime conformity-assessment flowchart

The Mermaid flow in `conformity_flow.md`:

```mermaid
flowchart TD
  A[Product classification] --> B{ML in a safety function?}
  B -- No --> B1[Variant A: non-Annex-I Mach Reg path]
  B -- Yes --> C[Variant B: Mach Reg Annex I high-risk machinery]
  C --> D[Choose procedure under Art 25 + Annex XI]
  D --> D1[Module B+C: EU-type exam + conformity to type]
  D --> D2[Module H: Full quality assurance]
  D1 --> E[Engage notified body]
  D2 --> E
  E --> F[Mach Reg technical file - Annex IV]
  C --> G[AI Act Art 6 1 - high-risk AI system]
  G --> H[Art 9 risk / 10 data / 11 tech doc / 12 logs\n13 transparency / 14 oversight / 15 accuracy / 17 QMS]
  H --> I[AI Act Annex IV technical file]
  F --> J{Unified file or separate?}
  I --> J
  J --> K[One NB - Art 43 3 joint assessment]
  J --> L[Two NBs - separate submissions]
  K --> M[EU-type exam certificate]
  L --> M
  M --> N[Single DoC covering both regulations - Art 47 3]
  N --> O[CE marking - Mach Reg Art 21 + AI Act Art 48]
  O --> P[Place on EU market]
  P --> Q[Post-market monitoring - Art 72 + Mach Reg Art 44]
  Q --> R{Serious incident?}
  R -- Yes --> S[Art 73 report + Mach Reg Art 20 safeguard]
  R -- No --> Q
```

Regulation-text basis:

- **AI Act Art 43(3).** When an AI system is a safety component
  of a product covered by one of the Annex-I Section A acts
  (which includes the Machinery Regulation), the conformity-
  assessment procedure follows that act. A notified body
  designated under both acts assesses the AI-Act obligations in
  the same procedure.
- **AI Act Art 8(2).** A single technical documentation may
  cover several Union harmonisation acts applicable to the same
  product.
- **AI Act Art 47(3).** The EU Declaration of Conformity can be
  a single document for all acts applicable.
- **Mach Reg Art 25 + Annex XI.** Notified-body procedures:
  Module B + C (EU-type examination + conformity to type) or
  Module H (full quality assurance). For a high-risk Annex-I
  product with novel ML safety components, Module H is the
  usual choice because it covers lifecycle QMS.

The design question is which modules to pick and whether the
notified body is designated under **both** acts.

### 2.3 Harmonised-standards map (ISO + CEN-CENELEC JTC 21)

The Machinery Regulation's harmonised standards are mature;
references for the Machinery Directive 2006/42/EC have been in
the OJEU for a decade, and the Commission re-lists them (or
their revisions) under Reg (EU) 2023/1230 via Implementing
Decision. The AI Act's harmonised standards are **in
development**: CEN-CENELEC JTC 21 is executing standardisation
request M/593 (<https://ec.europa.eu/growth/tools-databases/enorm/mandate/593_en>)
and, as of late 2026, none of the horizontal AI-Act standards
has an OJEU reference. A 2027-launch product cannot claim
presumption of conformity under the AI Act — it demonstrates
compliance directly or against a referenced draft, flagged with
`<!-- needs-research: publication date -->`.

```markdown
# standards_map.md

## Machinery Regulation (Reg (EU) 2023/1230) — presumption of conformity

| Standard | Covers | Status (verify in OJEU) |
|---|---|---|
| ISO 12100:2010 | General principles for design, risk assessment, and risk reduction | Harmonised under 2006/42/EC; expected to carry over |
| ISO 13849-1:2023 | Safety-related parts of control systems (performance levels PL a–e) | Harmonised under 2006/42/EC; 2023 version expected to be relisted under 2023/1230 |
| ISO 13849-2:2012 | Validation of SRP/CS | Harmonised under 2006/42/EC |
| ISO 10218-1 (2011, revision 2025) | Industrial-robot safety — robot | 2011 harmonised under 2006/42/EC; 2025 revision expected to replace |
| ISO 10218-2 (2011, revision 2025) | Industrial-robot safety — robot system and integration | Same as above |
| ISO/TS 15066:2016 | Collaborative robots — power/force-limited and speed/separation monitoring | Referenced by ISO 10218-2; harmonised status through 10218-2 |
| IEC 61508 series | Functional safety of E/E/PE safety-related systems | Not strictly harmonised for machinery; used to argue PL via SIL |
| IEC 62443 series | Industrial communication networks — security | Used for Art 15 cybersecurity argument |

> Verify each row against the OJEU citation list for Reg (EU)
> 2023/1230 at <https://eur-lex.europa.eu/eli/reg/2023/1230/oj>
> before signing the Declaration of Conformity. The cross-reference
> lists are updated by Commission Implementing Decision.

## AI Act (Reg (EU) 2024/1689) — presumption of conformity

| Draft deliverable | Target AI-Act article | Status (CEN-CENELEC JTC 21, late 2026) |
|---|---|---|
| AI risk-management framework | Art 9 | Drafting / Enquiry <!-- needs-research: publication date --> |
| AI quality-management system | Art 17 | Drafting <!-- needs-research: publication date --> |
| AI data governance and quality | Art 10 | Drafting |
| AI transparency and information to users | Art 13 | Drafting |
| AI human oversight | Art 14 | Drafting |
| AI accuracy, robustness, cybersecurity | Art 15 | Drafting |
| AI logging | Art 12 | Drafting |
| AI conformity-assessment framework | Art 43 | Drafting |

Source: CEN-CENELEC JTC 21 work programme and Commission
standardisation request M/593
(<https://www.cencenelec.eu/areas-of-work/cen-cenelec-topics/artificial-intelligence/>,
<https://ec.europa.eu/growth/tools-databases/enorm/mandate/593_en>).

## Non-EU references used as supporting technique

- **NIST AI RMF 1.0** — not a harmonised standard; used as the
  internal risk-management structure and mapped column-by-column
  to AI Act Art 9.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10** — threat catalogue for the Art 15
  cybersecurity argument.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS** — adversarial-ML threat matrix; used in the
  risk register for the fine-tuning pipeline.
  <https://atlas.mitre.org/>
```

The practical consequence: as of Q3 2027 the manufacturer cannot
sign a DoC "in accordance with harmonised standard EN NNN" for
the AI Act parts, because EN NNN does not yet have an OJEU
reference. The DoC either references the draft (and documents
the deviation) or demonstrates compliance directly. Either way,
**the notified body has to review the ML-specific parts of the
technical file on its own merits** — this is the single biggest
driver of 2027 cost.

### 2.4 Technical file content mapping (AI Act Annex IV)

AI Act Annex IV lists the mandatory contents of the technical
documentation under Art 11(1); Mach Reg Annex IV lists the
Art 10(2) documentation. The unified-file decision requires that
every item in both annexes is covered once.

```markdown
# annex_iv_map.md — AI Act Annex IV → artifacts

| Annex IV item | Content | Artifact |
|---|---|---|
| 1 | General description, intended purpose, provider, version, hardware, prior versions | `docs/system_description.md`, `product_manifest.yaml` |
| 2 | ML architecture, pretraining set, fine-tuning objective, training + validation methodology | `docs/model_card.md`, `docs/training_report.md`, Git tags on shipped checkpoints |
| 3 | Monitoring + expected accuracy + acceptable output | `docs/runtime_monitor.md`, `ops/slo.yaml` |
| 4 | Risk-management system (Art 9) | `docs/risk_register.xlsx` cross-linked to ISO 12100 hazards and MITRE ATLAS techniques |
| 5 | Lifecycle changes; substantial-modification definition (Art 72(2) / Mach Reg Annex III §1.2) | `docs/change_mgmt.md`, `ops/model_promotion.yaml` |
| 6 | Harmonised standards applied in full / in part | `docs/standards_applied.md` |
| 7 | Copy of EU DoC | `docs/eu_doc.pdf` |
| 8 | Post-market monitoring plan | `docs/pmm_plan.md` (see 2.5) |
| 9 | Training/validation/test datasets, provenance, labelling, bias | `data/datasheet.md`, `data/labelling_protocol.md`, `data/bias_report.md` |
| 10 | Validation + testing procedures; accuracy/robustness metrics (Art 15) | `tests/eval_report.md`, `tests/robustness/`, `tests/adversarial/` |
| 11 | Cybersecurity measures | `docs/sbom.spdx`, `docs/sec_assessment.md`, MITRE ATLAS threat model |

## Mach Reg Annex IV → artifacts
- Drawings / schematics → `cad/`, `docs/electrical_schematics.pdf`.
- Risk assessment under Annex III §1.1.2 → **same** ISO 12100
  document used for AI Act Art 9.
- EHSR applied list → `docs/ehsr_checklist.md` cross-referencing
  Annex III of the Mach Reg line-by-line.
- Test reports → `tests/`.
- Instructions → `docs/user_manual.pdf` (residual risks per
  ISO 20607; AI-specific chapter for Art 13).
- EU DoC → `docs/eu_doc.pdf` (same file as AI Act item 7).

## Join points
- One ISO 12100 risk assessment satisfies both Mach Reg Annex III
  §1.1.2 and AI Act Art 9. Two separate risk documents drift;
  keep one and annotate it twice.
- One DoC covers both regulations (AI Act Art 47(3); Mach Reg
  Annex V format).
```

### 2.5 Post-market monitoring and serious-incident reporting

The AI Act obligations are **days-count windows**, not annual
reports.

```markdown
# pmm_incident.md

## Post-market monitoring — AI Act Art 72
- Provider sets up a PMM system proportionate to the nature of
  the AI system and the risks; actively collects, documents,
  and analyses performance data over the system's lifetime.
- For Annex-I safety-component high-risk AI (our case), the PMM
  plan is part of the technical documentation (Art 72(3)) and
  works alongside Mach Reg Art 44 post-market surveillance.

## Serious-incident reporting — AI Act Art 73
- "Serious incident" is defined in Art 3(49) (death; serious
  harm to health; serious and irreversible disruption of critical
  infrastructure; infringement of Union law protecting
  fundamental rights; serious harm to property or environment).
- Reporting windows (Art 73(2)–(4)):
  - Default: not later than **15 days** after becoming aware of
    the incident and its causal link.
  - Death of a person: not later than **10 days**.
  - Widespread infringement or serious and irreversible
    disruption of critical infrastructure: not later than
    **2 days**.
- Report to the market-surveillance authority of the Member
  State where the incident occurred.

## Machinery Regulation safeguard — Art 20
- Where a Member State sees that machinery presents a risk to
  health or safety, its market-surveillance authority can require
  corrective action, withdrawal, or recall. The Commission, after
  consulting Member States, decides whether the national measure
  is justified.

## Operational plan
1. Runtime telemetry: every inference writes a signed log line
   (model version, input hash, output, confidence, safety
   envelope) to tamper-evident storage per AI Act Art 12.
   Retention: AI Act Art 18 — 10 years after placing-on-market.
2. Automated detection: output-distribution drift (weekly KL vs
   validation set), near-miss counter (stop triggers per 1000 h),
   operator-report queue.
3. Triage: any Art 3(49)-candidate event reaches the safety
   officer within 1 hour.
4. Reporting: if serious incident confirmed, file via the
   Member-State market-surveillance authority within the Art 73
   window.
5. Notify the notified body that issued the EU-type certificate
   — the certificate may need suspension.
6. If a model-version regression is implicated, pin the fleet to
   the previous version via `ops/model_promotion.yaml`.

## Interaction with other regimes
- GDPR Art 33: 72-hour breach window for personal-data incidents.
- NIS2 (Directive (EU) 2022/2555): customer-side reporting if
  they are an essential or important entity.
```

The 15/10/2-day windows are the most-tested fact of this
exercise.

### 2.6 Human oversight implementation (Art 14)

AI Act Art 14 obligations have to land on hardware for a robot.

```markdown
# human_oversight.md

## Oversight roles
- Line operator — starts/stops cell; jogs; receives alerts.
- Line supervisor — reviews telemetry; authorized to roll back
  a fine-tuned checkpoint to the last-certified version.
- Safety officer — receives serious-incident alerts; owns the
  Art 73 clock.

## Art 14 measures (mapping the sub-paragraphs)
1. Art 14(4)(a) — understand capacities/limits. Shipped data sheet
   lists model version, labelled training distribution, named
   out-of-scope conditions (translucent bins, mirrored surfaces,
   loose fabric). Operator training module required before
   enabling autonomous mode.
2. Art 14(4)(b) — automation-bias awareness. Operator UI shows
   the classical-planner alternative alongside the learned
   prediction during a trust-building window.
3. Art 14(4)(c) — interpret output. Every grasp attempt logs
   predicted pose, confidence, model version; UI shows top-3
   candidates with scores.
4. Art 14(4)(d) — override / "do not use." Three-button pendant
   (GREEN / AMBER / RED); "Classical only" mode switch disables
   ML inference and reverts to deterministic planning.
5. Art 14(4)(e) — intervene / stop. Category-1 e-stop per
   IEC 60204-1 §9.2.5.3, hardware-wired to the drives (not
   through the ML pipeline). Protective stop wired from the
   safety scanner + ISO/TS 15066 SSM watchdog.

## Hardware architecture (the load-bearing claim)
- ML inference runs on application CPU + accelerator; it proposes
  *intents* (target poses, grasp trajectories).
- A separate safety controller (IEC 61508 SIL 2 / ISO 13849-1
  PL d) gates every motion command against the ISO/TS 15066
  speed-and-separation envelope.
- The gating controller is **not** replaced by ML. This is the
  entire conformity argument for Variant B: ML is advisory
  within an envelope enforced by a classical certified
  controller. Lose this separation and the ML model *is* the
  safety function — certification burden explodes.

## Instructions-for-use (Art 13 + Mach Reg Annex III §1.7.4)
- One combined manual following ISO 20607:2019 structure with
  a dedicated AI chapter (intended purpose, limitations,
  out-of-scope conditions, operator competence, residual risks,
  how to log safety concerns).
```

### 2.7 Decision artifact: unified vs separate conformity assessments

```markdown
# decision.md

## Question
One unified technical file to one notified body designated under
BOTH Reg (EU) 2023/1230 and Reg (EU) 2024/1689, or two
assessments in parallel?

## Option A — Unified file, one notified body
- One EU-type examination under Mach Reg Annex XI Module B (or
  Module H) covers the whole machine including the ML safety
  component.
- NB is designated under both regimes; per AI Act Art 43(3) it
  performs the AI Act assessment in the same procedure.
- Single technical file per AI Act Art 8(2); single DoC per
  Art 47(3).

Pros: one reviewer, one invoice, one iteration cycle; no risk
of contradictory findings; matches Commission policy intent for
Annex-I safety components.

Cons: joint-designated NBs will be scarce in 2027 (AI Act Art 28
designations still being published as of late 2026
<!-- needs-research: count of joint-designated bodies -->);
single point of failure if the NB's AI-Act designation is
withdrawn.

## Option B — Separate submissions
- NB1 (mature machinery NB) performs Mach Reg Module B/H.
- NB2 (AI-Act-designated) performs Art 43 assessment of the ML
  safety component.
- Two technical files cross-referenced; one unified DoC still
  allowed by Art 47(3).

Pros: best-fit NB per regime; more NB supply; independent
reviewers catch different defects.

Cons: ~1.5–2× cost; risk of divergent findings delaying
placing-on-market; the ML safety component is rarely cleanly
separable so both NBs want visibility of the same artifacts.

## Recommendation
**Option A, provided a joint-designated NB can be secured before
Q3 2027.** Begin NB scoping in Q1 2027 against the Mach Reg
designation list at
<https://ec.europa.eu/growth/tools-databases/nando/> and the
Commission's AI-Act designated-body list. If no joint NB by
end-Q2 2027, revert to Option B.

Named risks:
- Art 72(4) / 73(2) timelines apply either way.
- OWASP ML06 (AI supply chain) + ML05 (model theft): document
  pretrained-weight and fine-tuning-data provenance.
- MITRE ATLAS: on-site fine-tuning is a learning-from-user
  surface; in the threat model.
- NIST AI RMF (MAP / MEASURE / MANAGE): internal structure; not
  a substitute for the Art 9 deliverable.

## Open questions
- Member-State of first placing-on-market and primary
  market-surveillance authority (needed for Art 73 reporting).
- Which data sets are "data used" (Art 10(3)) vs "data generated
  during post-market monitoring" (Art 72)? Different obligations.
- Customer-side fine-tuning policy: default position is that
  fine-tuning *within* the methods and data envelopes described
  in the manual is an acceptable use; fine-tuning *outside*
  those envelopes is a substantial modification requiring a new
  provider-side conformity assessment under Art 72(2).
```

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `product_scope.md`, `conformity_flow.md` (or `.mmd`),
   `standards_map.md`, `annex_iv_map.md`, `pmm_incident.md`,
   `human_oversight.md`, `decision.md`. Missing file = automatic
   fail.
2. **Date-fact check.** Each date the learner states — Machinery
   Regulation application 20 January 2027, AI Act entry into
   force 1 August 2024, AI Act prohibitions 2 February 2025, GPAI
   2 August 2025, Annex III high-risk 2 August 2026, Annex-I
   safety-component high-risk 2 August 2027 — matches the primary
   source. Any date not in this set is flagged
   `<!-- needs-research: ... -->` or sourced inline.
3. **Article-citation check.** Every regulatory obligation names
   the regulation and the article. "AI Act requires risk
   management" → fail. "AI Act Art 9 requires . . . " → pass.
4. **No-direct-quotation check.** Grep the deliverables for long
   runs of regulation text. Paraphrase only.
5. **Annex-IV coverage check.** Every item in AI Act Annex IV (1
   through 9) maps to a specific artifact file name. Every item
   in Machinery Regulation Annex IV maps to a specific artifact.
   No "TBD" or empty cells.
6. **ISO-standard status check.** `standards_map.md` labels each
   ISO standard with its harmonised-standards status (listed in
   OJEU / expected / not yet). No bare "ISO 13849-1 applies"
   without a status.
7. **JTC 21 status check.** The AI Act standards table names
   CEN-CENELEC JTC 21 and the Commission standardisation request
   M/593. Any AI Act standard listed without a status is a
   silent-presumption-of-conformity bug.
8. **Art 73 timeline check.** The post-market-monitoring doc
   names the 15-day / 10-day / 2-day windows explicitly, with
   the Art 73 reference.
9. **Art 14 hardware check.** The human-oversight doc names a
   hardware safety controller independent of the ML pipeline;
   the ML pipeline does not drive actuators directly.
10. **Art 43(3) join-point check.** The conformity flowchart has
    the joint-notified-body merge node; the decision artifact
    explicitly discusses whether that join is feasible given NB
    availability.
11. **DoC content check.** The DoC artifact covers both
    regulations in one document per AI Act Art 47(3).
12. **No-fabricated-fine check.** The learner does not state a
    specific maximum fine amount under either regulation unless
    they cite the article. (AI Act fines are in Art 99; the
    headline figures — €35 M or 7 % of global turnover for
    prohibited-AI violations; €15 M or 3 % for most other
    violations; €7.5 M or 1 % for incorrect information —
    change per infringement class and must be cited by article.)

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All seven artifacts present | ≤ 4 | 5–6 | All 7 |
| Dates verified against primary sources | Any date invented | Some fabricated or unsourced | Every date cited or flagged `needs-research` |
| Correct article cited for each obligation | Named obligations without articles | Some articles cited, some missing | Every obligation (Art 6, 8, 9, 10, 11, 12, 13, 14, 15, 17, 43, 47, 72, 73 of AI Act; Art 20, 21, 25 + Annexes I, III, IV, XI of Mach Reg) cited correctly |
| Machinery high-risk classification | Not stated | Stated without Annex I reference | Variant B classified under Mach Reg Annex I with the self-evolving-ML phrasing |
| AI Act high-risk classification via Art 6(1) + Annex I of AI Act | Not stated | Stated without article reference | Correct chain: safety component → Annex I product → Art 6(1) → high-risk |
| Harmonised-standards map with OJEU status | Standards listed as "harmonised" without checking | Some status labels | Every row labelled "listed", "expected", or "in drafting" with JTC 21 reference for AI Act |
| Annex IV content mapping | Fewer than half the items mapped | Partial mapping | Every AI-Act Annex IV item and every Mach Reg Annex IV item mapped to a named artifact |
| Post-market monitoring + Art 73 windows | No incident process | Process without the 15/10/2-day windows | All three windows named, Art 73 cited, triage workflow defined |
| Art 14 human-oversight in hardware | ML drives actuators directly | Mixed | Separate certified safety controller gates all motion; e-stop hardware-wired |
| Notified-body decision | No decision | Decision without NB-availability caveat | Option named + Art 43(3) basis + NB-availability open question + fallback option |
| Only primary-source citations | Blog posts | Mixed | Only EUR-Lex, Commission pages, CEN-CENELEC, ISO, NIST, OWASP, MITRE |
| No direct quotation of regulation text | Long block quotes | A few quoted phrases | Pure paraphrase with inline article citations |

**Pass threshold:** 18 / 24, with **no 0** on the "article cited
for each obligation," "AI Act high-risk classification via Art 6(1)
+ Annex I," and "Art 14 human-oversight in hardware" rows.

## 5. Common mistakes

- **Treating the Machinery Directive 2006/42/EC as still in force
  after 20 January 2027.** The Directive is repealed on that
  date by Reg (EU) 2023/1230 Art 53. A 2027-launch product
  cannot cite the Directive.
- **Citing AI Act obligations against a product placed on market
  before the relevant application date.** The Act's staggered
  application matters: an Annex-I safety-component AI system
  placed on market on 1 August 2027 does not yet owe the Art 6(1)
  Annex-I-product obligations; one placed on market on 3 August
  2027 does. The exercise specifies Q3 2027 precisely so that
  both regimes apply; the learner must call this out.
- **Assuming CEN-CENELEC JTC 21 harmonised standards already give
  presumption of conformity under the AI Act.** As of late 2026,
  none has an OJEU reference. The learner must flag the gap.
- **Writing two separate risk documents** — one for the
  Machinery Regulation Annex III §1.1.2 (ISO 12100 risk
  assessment) and one for the AI Act Art 9 (risk-management
  system). They are different in emphasis but share the same
  hazard enumeration; the competent engineering practice is one
  risk document annotated against both regimes.
- **Mis-citing AI Act fine amounts** or presenting a single
  "maximum fine" when Art 99 defines three bands by infringement
  class. If you cite a fine, cite the article and the class.
- **Confusing "safety component" with "safety function."** A
  safety component is defined in Mach Reg Art 3(3); not every ML
  model in a robot is a safety component. If the ML is advisory
  and a separate certified controller gates motion, the ML may
  not be a safety component. The learner must defend their
  classification.
- **Treating ISO/TS 15066 as a standalone collaborative-robot
  standard.** ISO/TS 15066:2016 supplements ISO 10218-2; it is
  cited through 10218-2 in the harmonised-standards list. Also,
  the 2025 revision of ISO 10218 is expected to absorb much of
  15066 content.
- **Claiming Module A (internal control of production)** under
  the Machinery Regulation for Variant B. Variant B is in
  Annex I and therefore requires a notified-body procedure under
  Annex XI. Module A is only available for non-Annex-I machinery.
- **Forgetting the user-manual chapter on AI.** AI Act Art 13
  requires "instructions for use" that cover performance
  characteristics, limitations, and oversight measures. The
  Machinery Regulation requires instructions under Annex III
  §1.7.4. One combined manual works, with an AI-specific chapter.
- **Setting the serious-incident clock to a generic "report
  promptly."** Art 73 gives numeric windows. The ops team must
  meet them by the clock.
- **Treating on-site fine-tuning as outside the technical file.**
  Mach Reg Annex III §1.2 and AI Act Art 72(2) both require that
  the manufacturer defines what substantial modifications look
  like and who is responsible when the end-user (not the
  provider) performs them.
- **Over-relying on NIST AI RMF, OWASP ML Top 10, or MITRE ATLAS
  as a substitute for the Art 9 / Art 10 / Art 15 deliverables.**
  They are useful techniques but have no EU regulatory standing;
  the Art 9 risk-management system must be a self-contained
  document aligned to the Act.
- **Assuming CE marking under the AI Act is physical.** For an AI
  system embedded in machinery, the single CE marking under
  Mach Reg Art 21 also attests AI Act compliance — Art 48(1) of
  the AI Act requires the CE marking be affixed to the AI system
  (or its packaging / documentation when physical affixing is
  impossible), and when embedded in a product the product's
  marking carries it.

## 6. References

- Regulation (EU) 2023/1230 — Machinery Regulation. <https://eur-lex.europa.eu/eli/reg/2023/1230/oj>
- Regulation (EU) 2024/1689 — Artificial Intelligence Act. <https://eur-lex.europa.eu/eli/reg/2024/1689/oj>
- European Commission — AI Act regulatory-framework page. <https://digital-strategy.ec.europa.eu/en/policies/regulatory-framework-ai>
- European Commission — AI Act enters into force (1 August 2024). <https://digital-strategy.ec.europa.eu/en/news/ai-act-enters-force>
- Commission standardisation request M/593 to CEN-CENELEC. <https://ec.europa.eu/growth/tools-databases/enorm/mandate/593_en>
- CEN-CENELEC JTC 21 — Artificial Intelligence. <https://www.cencenelec.eu/areas-of-work/cen-cenelec-topics/artificial-intelligence/>
- NANDO — information system on notified bodies. <https://ec.europa.eu/growth/tools-databases/nando/>
- ISO 12100:2010 — Safety of machinery — General principles for design, risk assessment and risk reduction. <https://www.iso.org/standard/51528.html>
- ISO 13849-1:2023 — Safety-related parts of control systems, Part 1. <https://www.iso.org/standard/73481.html>
- ISO 13849-2:2012 — Safety-related parts of control systems, Part 2 (Validation). <https://www.iso.org/standard/53640.html>
- ISO 10218-1:2011 — Industrial robots, safety, Part 1 (Robot). <https://www.iso.org/standard/51330.html>
- ISO 10218-2:2011 — Industrial robots, safety, Part 2 (System and integration). <https://www.iso.org/standard/41571.html>
- ISO/TS 15066:2016 — Collaborative robots. <https://www.iso.org/standard/62996.html>
- ISO 20607:2019 — Instruction-handbook drafting principles. <https://www.iso.org/standard/68519.html>
- IEC 60204-1:2016 — Electrical equipment of machines. <https://webstore.iec.ch/publication/26037>
- IEC 61508 series — Functional safety of E/E/PE safety-related systems. <https://www.iec.ch/functional-safety>
- IEC 62443 series — Industrial automation and control systems security. <https://www.iec.ch/cyber-security>
- NIST AI Risk Management Framework 1.0. <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10. <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
