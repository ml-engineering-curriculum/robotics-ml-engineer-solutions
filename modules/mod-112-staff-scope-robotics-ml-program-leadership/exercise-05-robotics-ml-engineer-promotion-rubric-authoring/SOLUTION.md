# exercise-05: Robotics-ML Engineer Promotion Rubric Authoring — Solution

> Module: `mod-112-staff-scope-robotics-ml-program-leadership`
> Paired learning file: `lessons/mod-112-staff-scope-robotics-ml-program-leadership/exercises/exercise-05-robotics-ml-engineer-promotion-rubric-authoring.md`
> Exercise type: design exercise (career-ladder rubric + worked review packet) with grading rubric

## 1. Solution overview

A robotics-ML team without a shared career rubric runs
promotion decisions on the loudest advocate and the most
recent memory. A **written promotion rubric** is the artifact
that forces the team to decide, in advance, what "Senior
robotics-ML engineer" means on *this* team — what evidence
counts, how it is weighed, and what the band boundaries are.
It also bounds a Staff engineer's time: calibration without a
rubric is a dozen hours of politics.

This exercise asks the learner to author:

1. **A 5-band career rubric** (`rubric.md`) covering L3 → L7,
   or the organisation's equivalent. Bands are defined by
   observable artifacts and behaviours, not by headcount
   impact alone.
2. **Dimension definitions** (`dimensions.md`). Four to six
   dimensions that span the robotics-ML job: **ML craft**,
   **Robotics / systems craft**, **Deployment & safety
   discipline**, **Program leadership**, **Collaboration &
   communication**, optionally **Research synthesis**.
3. **Band descriptions** for each dimension at each band.
4. **Evidence inventory** (`evidence.md`). The artifacts that
   count: shipped policies, risk-register ownership, roadmap
   authorship, paper-reading-cadence leadership, incident
   leadership, mentorship, external contributions, publications.
5. **Review process** (`review.md`). Packet contents, review
   panel composition, timelines, and the appeal path.
6. **One worked packet** — a **fictional** engineer's
   promotion review, scored across dimensions, with a decision
   memo. Do **not** use a real colleague.

Grader priorities:

1. **Observable evidence, not self-report.** Every band
   description points at artifacts the organisation can
   produce (a shipped policy, a signed promotion rubric for a
   staged rollout, a chaired risk-register review).
2. **Robotics-ML specific.** A generic SWE ladder with
   "systems" relabeled will not fit the job. The rubric must
   reference the unique craft: policy evaluation, sim-to-real,
   safety signoffs, on-call authority during a robot
   incident.
3. **Band boundaries are falsifiable.** "Operates at Senior
   level" is not a boundary; "owns the transfer-eval contract
   for at least one shipped policy" is.
4. **Review process survives disagreement.** Appeal path,
   calibration meeting, and conflict-of-interest rules exist.
5. **No invented or borrowed language.** Learner writes their
   own; citations where another organisation's published
   ladder is referenced.

Normative references:

- **NIST AI Risk Management Framework.** The rubric's
  Deployment & Safety Discipline dimension is the people-side
  mirror of Govern / Manage. Engineers who sign off on the
  Manage artifacts are evaluated on their handling of them.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10** and **MITRE ATLAS.** Security
  competencies the rubric names at higher bands.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
  <https://atlas.mitre.org/>
- Published engineering-ladder references (e.g., CircleCI's
  open-sourced engineering ladder, Rent the Runway's,
  Dropbox's) may be cited as **structural** inspiration;
  copying language or the exact band structure is not
  acceptable without attribution and adaptation.

## 2. Worked answer and implementation

### 2.1 Rubric structure

```yaml
rubric:
  version: "1.0"
  bands:
    - id: "L3"
      title: "Robotics-ML Engineer I"
      scope: "Owns task-level contributions on a defined policy or subsystem."
    - id: "L4"
      title: "Robotics-ML Engineer II"
      scope: "Owns a subsystem end-to-end within a defined scope."
    - id: "L5"
      title: "Senior Robotics-ML Engineer"
      scope: "Owns an end-to-end deployed policy or a major subsystem across cells; on-call during robot incidents."
    - id: "L6"
      title: "Staff Robotics-ML Engineer"
      scope: "Owns a program or horizon; sets technical direction; shares signoff authority on roadmap, risk register, and promotion rubric."
    - id: "L7"
      title: "Principal Robotics-ML Engineer"
      scope: "Owns portfolio-scope outcomes; represents the organisation externally; mentors Staff engineers."
  dimensions:
    - "ML craft"
    - "Robotics / systems craft"
    - "Deployment & safety discipline"
    - "Program leadership"
    - "Collaboration & communication"
  weighting: "No single dimension can carry a promotion; see band expectations."
  calibration_cadence: "biannual"
  version_change_control: "Any rubric edit requires the same two-pair approval (Eng + People) and a changelog."
```

Design decisions:

- **Scope statements, not performance statements.** Bands
  describe what the engineer owns, not how well they do it.
  Performance is per-review; scope is per-band.
- **Five bands.** Fewer bands fit four-to-eight-person teams;
  more bands fit organisations over 100. Five is the median
  for 50-to-200-head teams.
- **Collaboration is a dimension, not a modifier.** Senior
  engineers who can't collaborate stop the organisation; the
  rubric names it instead of smuggling it in as a vibe.

### 2.2 Dimension definitions

**ML craft.** Policy training, evaluation discipline,
statistical reasoning, reproducibility, model-engineering
depth (architectures, loss design, data curation). Does the
engineer know which experiment to run, and can the team
reproduce the result?

**Robotics / systems craft.** Perception, state estimation,
control, real-time systems, hardware intuition. Does the
engineer know what will actually break on a real robot, and
can they instrument it?

**Deployment & safety discipline.** Transfer-eval contracts,
risk registers, promotion rubrics, incident command,
watchdog + e-stop architecture, regulatory conformity
tracking. Does the engineer treat shipping as a discipline?

**Program leadership.** Roadmap authorship, cross-team
alignment, hiring, running paper-reading cadences, decision
documentation, mentorship. Does the engineer scale the team?

**Collaboration & communication.** Writing, cross-audience
briefings, conflict management, listening. Does the engineer
leave teammates smarter and the artifacts clearer?

### 2.3 Band descriptions by dimension

#### L3 — Robotics-ML Engineer I

| Dimension | Expectation |
|---|---|
| ML craft | Trains and evaluates a defined policy under supervision; runs ablations a reviewer prescribes; produces reproducible results in the team's pipeline. |
| Robotics / systems craft | Operates a cell safely; reads a URDF; traces a ROS 2 topic; writes a small node under review. |
| Deployment & safety discipline | Executes the on-call runbook; files an incident ticket; follows the transfer-eval contract. |
| Program leadership | Contributes to a sub-task; raises blockers; writes clear status in weekly updates. |
| Collaboration & communication | Writes a readable PR; asks clarifying questions; receives feedback without defensiveness. |

Representative evidence: 2–3 PRs that extended an existing
policy; participation in the cell handover for at least one
deployment; one completed on-call rotation with no incident
mishandled.

#### L4 — Robotics-ML Engineer II

| Dimension | Expectation |
|---|---|
| ML craft | Owns a sub-policy or a subsystem of the pipeline (e.g., DR table, sysID posterior, perception encoder); proposes ablations; interprets results without hand-holding. |
| Robotics / systems craft | Debugs a real-robot failure to a layer (perception / planner / controller / hardware) with tools rather than guesses. |
| Deployment & safety discipline | Authors a transfer-eval contract for their subsystem (see mod-105 ex-06); holds eval-week stop-work authority; owns at least one risk-register row (see exercise-04). |
| Program leadership | Mentors an L3 teammate on a scoped area; drives a weekly standup block for their area; contributes to roadmap items with cost and risk input. |
| Collaboration & communication | Writes the deep-dive section of a briefing pack (see exercise-03); runs a walk-through for a peer team. |

Representative evidence: owns a subsystem through 2+
retrain cycles; named owner on at least one register row; one
completed on-call rotation that handled a page without
escalation beyond the runbook.

#### L5 — Senior Robotics-ML Engineer

| Dimension | Expectation |
|---|---|
| ML craft | Owns a shipped end-to-end policy; makes architecture-level calls (which encoder, which training phase, which reward term) with evidence; identifies and fixes training pathologies. |
| Robotics / systems craft | Signs off on on-cell deployment of the policy; owns the cell + policy + hardware contract; debugs cross-layer issues (e.g., a vision drift that looks like a controller bug). |
| Deployment & safety discipline | Signs the transfer-eval contract as ML lead; chairs the risk-register weekly review for Critical rows; leads at least one incident response end-to-end. |
| Program leadership | Authors a Now-horizon item on the roadmap (exercise-01); runs the monthly paper-reading cadence for a quarter (exercise-02); mentors one L3 or L4. |
| Collaboration & communication | Writes briefing packs for cross-audience consumption (exercise-03); represents the team to the safety officer; runs a design-doc review. |

Representative evidence: at least one deployed policy under
signed contract; at least two incident responses led; at
least one quarter as monthly-cadence curator with a filled
decision log; mentorship record for one teammate's promotion
to L4.

Hard threshold: a candidate without a **named, signed-eval,
deployed policy** is not L5.

#### L6 — Staff Robotics-ML Engineer

| Dimension | Expectation |
|---|---|
| ML craft | Sets ML direction for multiple policies / cells; picks and justifies the recipe family (e.g., VLA vs vanilla pipeline) with evidence; publishes internal design docs that outlast their tenure. |
| Robotics / systems craft | Sets systems direction; writes the deployment architecture (mod-111 ex-01 / 02 / 03 applied to the fleet); resolves cross-team disputes on hardware / software contracts. |
| Deployment & safety discipline | Co-authors the promotion rubric (this exercise); shares signoff authority on the roadmap (exercise-01) and the risk register (exercise-04); on the review panel for Senior promotions. |
| Program leadership | Authors or co-authors a horizon (Now / Next) on the roadmap; chairs quarterly roadmap reviews; owns hiring loop(s); runs calibration meetings. |
| Collaboration & communication | Writes for the CTO, the regulator, and the operator in the same week without contradictions; handles cross-team conflict without escalation for first 2+ attempts. |

Representative evidence: author / co-author of the
organisation's roadmap artifact; chair of at least one
quarterly roadmap review; author or co-author of this
promotion rubric itself; mentorship record for at least one
Senior promotion.

Hard threshold: Staff candidates must have **observable
multi-team influence** — their artifacts (roadmap, rubric,
register) are used by teams outside their direct scope.

#### L7 — Principal Robotics-ML Engineer

| Dimension | Expectation |
|---|---|
| ML craft | Sets the technical bar for the organisation's robotics-ML work; capable of both deep craft and the "no, we are not doing this" call across programs. |
| Robotics / systems craft | Represents the organisation's systems choices externally (standards bodies, conferences, industry working groups) without needing a chaperone. |
| Deployment & safety discipline | Owns portfolio-level outcomes; final signoff authority on roadmap, register, rubric; direct relationship with the CTO on strategic risk. |
| Program leadership | Mentors Staff engineers; shapes organisational structure (team topology, hiring ladder, external hiring pipeline); champions cross-org initiatives (safety culture, research cadence). |
| Collaboration & communication | Writes externally: conference talks, published blog posts, standards contributions. Internally: the artifact a new CTO reads to understand the team. |

Representative evidence: shaped the technical direction of
multiple programs across 2+ years; mentorship record for
Staff promotions; external representation (talks,
publications, standards work).

Hard threshold: Principal is **extremely rare**. A team
without a current L7 candidate is normal. Promoting into L7
without evidence of multi-year portfolio-scope influence is a
calibration failure.

### 2.4 Evidence inventory

Evidence that counts:

- **Shipped policies.** Named policies in production with
  signed transfer-eval contracts. Date, SHA, cells, trailing-
  100 performance metric.
- **Risk register ownership.** Rows owned (see exercise-04).
  A Critical-residual row's ownership record is Senior / Staff
  evidence.
- **Roadmap authorship.** Named author / co-author on a
  horizon item (see exercise-01).
- **Promotion-rubric authorship.** Named author / co-author
  on this rubric.
- **Paper-reading cadence leadership.** Curator rotation
  record; decision logs that led to roadmap advances (see
  exercise-02).
- **Incident leadership.** Named incident commander on at
  least one incident with written post-mortem.
- **Mentorship.** Named mentor for a teammate whose
  promotion was approved; feedback letters from mentees.
- **External contributions.** Open-source contributions,
  conference presentations, standards participation.
- **Design docs and briefings.** Authored briefing packs (see
  exercise-03), design docs referenced in subsequent work.

Evidence that **does not** count on its own:

- Lines of code written.
- Length of tenure.
- Having "led a project" without a named artifact.
- Self-reported impact without corroboration from a cross-
  functional peer.

Design decision: **evidence is auditable**. A reviewer
should be able to grep git, Jira, and the meeting notes
to confirm each listed artifact.

### 2.5 Review process

```yaml
review_process:
  cadence: "biannual calibration window; Spring and Autumn"
  packet:
    - "self-assessment (≤ 2 pages) with dimension-by-dimension evidence citations"
    - "manager assessment (≤ 2 pages)"
    - "three peer reviews from cross-functional partners (not direct reports)"
    - "evidence inventory in prescribed format"
    - "scope summary of ownership over trailing 12 months"
  panel:
    composition: "manager + two engineers one band or more above the target band + one engineer outside the candidate's team + the rubric owner"
    conflict_of_interest: "no panel member who has worked under the candidate"
    size: "4 or 5"
  scoring:
    method: "per-dimension score of 'Below expectations | Meets expectations | Exceeds expectations' against the *target band*, with evidence citations"
    decision: "promotion requires 'Meets' or better on every dimension at the target band, and a hard-threshold evidence item where the rubric requires one (L5 deployed policy, L6 cross-team artifact)"
  timeline:
    - "Day 0: packet submitted"
    - "Day 7: panel reads packet independently"
    - "Day 10: calibration meeting (90 min)"
    - "Day 11: written decision memo"
    - "Day 14: feedback delivered to candidate"
  appeal:
    path: "candidate may request a second panel if evidence was not reviewed; appeal reviewed by the rubric owner + one L7 or the CTO"
    timeline: "14 days from decision"
```

Design decisions:

- **Three cross-functional peer reviews.** Peers from the
  same team are prone to echo chambers.
- **No direct reports on the panel.** A candidate's reports
  cannot vote on the candidate's promotion.
- **Hard thresholds reiterated at the panel.** An L5
  candidate with no deployed policy is not promoted.
- **Written decision memo.** Even declines produce a written
  rationale with specific evidence gaps and a timeline to
  revisit.
- **Appeal exists.** Without an appeal, the rubric is a star
  chamber.

### 2.6 Worked packet (fictional)

**Candidate: Taylor Nova** (fictional; placeholder name).
Current band: **L4 Robotics-ML Engineer II**. Target band:
**L5 Senior Robotics-ML Engineer**. Review period: 2026-04 to
2026-10.

#### Self-assessment (abbreviated)

> Over the last two review cycles, I have owned the
> perception subsystem for the mixed-SKU depalletisation
> policy (`pi_pnp_v3.x`). I drove the ZED 2i + RealSense
> dual-camera migration, authored the DR table extension
> (v1.4), and signed the perception side of the transfer-
> eval contract v2 as subsystem owner. I ran the monthly
> paper-reading cadence in 2026-Q3 (decision log committed).
> I led one incident response (2026-08) when a drift in
> depth noise crossed the warning threshold at DC #2; I
> opened the ticket, coordinated the rollback to v3.1.4,
> and authored the post-mortem. I mentored one L3 teammate
> (K. Ribbon) who was promoted to L4 in the same cycle.

Evidence cited (abbreviated):

- `facts.yaml` perception SHA entries for v3.0.0, v3.1.0,
  v3.1.4, v3.2.0, v3.2.1
- transfer-eval contract v2 perception signoff line
- cadence decision log 2026-Q3
- incident ticket INC-2026-08-014 + post-mortem PR
- K. Ribbon's promotion packet (mentor reference)

#### Manager assessment (abbreviated)

> Taylor owns perception end-to-end; the v3.2.1 shipping
> decision depended on the DR table work and the dual-camera
> integration they led. The incident in August was handled
> inside the runbook; the post-mortem produced a measurable
> improvement to the depth-noise drift monitoring. They
> have grown into on-call ownership. The ask to promote
> them to Senior rests on: (a) subsystem ownership proven,
> (b) one incident led start-to-finish, (c) cadence
> curator rotation completed, (d) first mentee promoted.

#### Peer reviews (abbreviated, three from across teams)

- **Robotics peer (R. Example):** "Taylor's depth-noise
  investigation surfaced a controller-side latency that we
  had mis-attributed. I expect them to handle cross-layer
  debugging at Senior level."
- **Safety peer (C. Example):** "Clear, well-structured
  incident command. The runbook was followed; stop-work
  authority exercised correctly."
- **Platform peer (J. Example):** "Clean PRs; reviews my
  area without being defensive about theirs. Good listener."

#### Panel scoring

| Dimension | Score at L5 target | Evidence |
|---|---|---|
| ML craft | Meets | Owned perception for v3.0→v3.2.1; DR table v1.4 authorship; training pathology fixed in v3.1.3 |
| Robotics / systems craft | Meets | Dual-camera integration; depth-noise investigation that crossed layers |
| Deployment & safety discipline | Meets | Perception signoff on contract v2; incident command on INC-2026-08-014; register row REG-03 owner |
| Program leadership | Meets | Cadence curator 2026-Q3; mentor to one L3 → L4 promotion |
| Collaboration & communication | Meets | Three peer reviews consistent; post-mortem well-structured |

Hard threshold check for L5: **named, signed-eval, deployed
policy**. Taylor is the perception subsystem owner for
`pi_pnp_v3.2.1`, which is signed and deployed. Panel accepts
subsystem ownership on a deployed policy as meeting the
threshold.

#### Decision memo

> Decision: **Promote to L5 Senior Robotics-ML Engineer**,
> effective 2026-11-01.
>
> Rationale: all five dimensions assessed at `Meets` with
> evidence; hard threshold satisfied by perception
> subsystem ownership on a signed, deployed policy.
>
> Growth area: ML craft expectation at L6 requires
> *end-to-end* policy ownership, not subsystem ownership.
> Taylor's path to L6 is contingent on either owning a full
> policy end-to-end for a shipping product or co-authoring
> a horizon on the roadmap (exercise-01).
>
> Panel: M. Mentor (manager), S. Staff (L6), T. Staff
> (L6, cross-team), R. Rubric (rubric owner).
>
> Candidate signoff on decision memo: 2026-11-04.

### 2.7 Ties to the rest of mod-112

- The rubric is **reviewed every quarter alongside the
  roadmap** (exercise-01) and **the risk register**
  (exercise-04). Rubric edits are version-controlled with
  the same change-control as the register.
- Staff promotions (L6) require co-authoring an artifact
  the organisation is using — **this rubric itself**, the
  roadmap, or the register.
- Incident leadership experience (L5 threshold) comes
  from register-row promotion events; the register and
  the rubric are mutually reinforcing.
- Cross-audience communication is assessed via actual
  briefing packs (exercise-03), not through interview
  performance.

## 3. Validation steps

1. **Five bands, each with a scope statement.** Reject
   bands defined by headcount or by one-word labels.
2. **Four to six dimensions, each defined once.**
3. **Every (dimension × band) cell has an expectation.** No
   empty cells.
4. **Every band has representative evidence that is
   auditable** (grep-able in git, Jira, meeting notes).
5. **Hard thresholds named** for L5 and L6 at minimum.
6. **Review process survives disagreement:** panel
   composition, conflict-of-interest, appeal path.
7. **One worked packet, fictional candidate.** Do not use a
   real teammate's name.
8. **Panel scoring tied to evidence.** Each score cell has
   an evidence line.
9. **Decision memo identifies growth area for next band**,
   even on a promotion.
10. **Rubric cross-links to exercises 01, 02, 03, 04.**
11. **No borrowed language without attribution.** If a
    published ladder is cited structurally, name it.
12. **Scoring model recalibrated biannually** and the
    calibration minutes are kept.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Five bands with scope statements (not perf labels) | Perf labels | Partial scope | Scope throughout |
| Dimensions: 4–6 defined; cover ML, systems, deployment, leadership, communication | Fewer or more | Covered but light | All five / six fully defined |
| (Dimension × Band) grid filled with observable expectations | Gaps | One or two gaps | Fully populated |
| Hard thresholds for L5 and L6 | None | L5 only | L5 + L6 |
| Evidence inventory: auditable artifacts; does-not-count list included | Narrative | Artifacts listed | Artifacts + does-not-count |
| Review process: panel, COI rule, appeal path, timeline | Review only | Panel + timeline | All four |
| Worked packet: fictional candidate; packet, scoring, decision memo | Scoring only | Packet, no memo | Full packet + memo + growth area |
| Ties to mod-112 ex-01/02/03/04; no plagiarised ladder language | No ties | Partial ties | All ties + any borrowed structure attributed |

**Pass threshold:** 12 / 16, with **no 0** on observable
expectations, hard thresholds, or the fictional-candidate
rule.

## 5. Common mistakes

- **Band labels that are performance adjectives.** "Great
  engineer at L5" is not a band; scope is.
- **Dimensions that collapse to one word.** "Impact" is a
  catch-all; the rubric must decompose it.
- **Empty (dim × band) cells.** Even "same as previous band"
  is a conscious choice.
- **Hard thresholds missing.** L5 without a "deployed signed
  policy" threshold slides into seniority-by-tenure.
- **Evidence described but unauditable.** "Led a big
  project" is not evidence; a horizon id, a contract signed,
  a register-row owned, is.
- **Review panel includes direct reports.** Bias risk.
- **No appeal path.** Rubrics without appeals breed
  resentment.
- **Promotion decisions without written rationale.** Even
  declines must produce a written memo with specific gaps.
- **Using a real colleague in the worked packet.** Fictional
  only.
- **Borrowed language without attribution.** If another
  organisation's ladder is cited for structure, name it;
  do not paste.
- **Rubric frozen.** No biannual calibration; last year's
  rubric drifts away from the work's reality.
- **Rubric disconnected from mod-112 artifacts.** L6
  co-authoring the roadmap or register should be the
  expectation, not a surprise.
- **Different thresholds for similar candidates.** The
  calibration meeting exists to prevent this; without it,
  "same evidence, different outcome" shows up and demoralises
  everyone.
- **Mentorship invisible.** The rubric should name mentorship
  explicitly; otherwise senior engineers avoid it.
- **Communication as a modifier.** Make it a dimension so
  weak-communication candidates get the feedback.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** The
  Deployment & Safety Discipline dimension is the people-side
  mirror of Govern / Manage. Engineers' handling of the
  Manage artifacts is the assessable behaviour.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** Security
  competencies the rubric names at L5+ (data-poisoning
  awareness, supply-chain controls, output-integrity
  monitoring).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Adversarial-ML vocabulary expected at L6+.
  <https://atlas.mitre.org/>
- **ISO 10218-1 / ISO 10218-2 / ISO/TS 15066** and related
  safety standards: the Deployment & Safety Discipline
  dimension at L5 and above requires fluency in the
  applicable standards for the fleet. Cite the applicable
  edition.
- **CircleCI's open-sourced engineering ladder; Rent the
  Runway's and Dropbox's published ladders.** Structural
  references for how to lay out a per-band grid. If the
  learner borrows structure, attribute; language is written
  fresh. (Verify the current canonical URLs for each
  published ladder before citing in a shipped rubric;
  availability and exact wording drift.)
  <!-- verify-source: refresh the canonical URLs for any public ladders cited structurally -->
- **mod-105 exercise-06 (transfer-eval contract).** The L5
  deployed-policy hard threshold references signed eval
  contracts; this is where the signature artifact is defined.
- **mod-111 exercises 01–08.** Deployment, safety, and
  conformity artifacts referenced in Deployment & Safety
  Discipline at L5 and above.
- **[[exercise-01-robotics-ml-roadmap-for-one-org]]** (this
  module). Roadmap authorship is an L6 expectation.
- **[[exercise-02-monthly-paper-reading-cadence-template]]**
  (this module). Cadence curator rotation is an L5 evidence
  item.
- **[[exercise-03-cross-audience-briefing-pack]]** (this
  module). Briefing-pack authorship is an L5 Collaboration
  & Communication expectation.
- **[[exercise-04-portfolio-scope-robot-risk-register]]** (this
  module). Register-row ownership is an L4 expectation;
  Critical-row chair is an L5 / L6 expectation.
