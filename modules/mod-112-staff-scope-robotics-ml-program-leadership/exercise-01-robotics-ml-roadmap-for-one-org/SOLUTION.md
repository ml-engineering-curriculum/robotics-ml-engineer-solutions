# exercise-01: Robotics-ML Roadmap for One Organisation — Solution

> Module: `mod-112-staff-scope-robotics-ml-program-leadership`
> Paired learning file: `lessons/mod-112-staff-scope-robotics-ml-program-leadership/exercises/exercise-01-robotics-ml-roadmap-for-one-org.md`
> Exercise type: design exercise (roadmap artifact + decision rationale) with grading rubric

## 1. Solution overview

A staff-scope robotics-ML roadmap is not a wish list of techniques
to adopt. It is a **time-bounded, assumption-tested commitment**
that ties the team's robotic capabilities (perception, policy,
deployment, safety) to a product outcome a non-ML executive can
defend to the business. The grader is checking whether the learner
can produce a document that the CTO, the head of operations, and
the safety officer can all sign.

The artifact the learner commits is a `roadmap.md` plus a
machine-readable `roadmap.yaml`, written for **one specific
organisation** (the learner picks: a warehouse-automation
start-up, an industrial co-bot integrator, a surgical-robotics
scale-up, a humanoid research lab inside a consumer-robotics
company, or a university lab spinning out a commercial product).
The rubric is identical across organisations; the specifics are
not. "Pick one" is intentional — a generic roadmap is the
primary failure mode.

Deliverables (see §2 for the worked example):

1. **Org snapshot** (1 page). Product, team size, ML / robotics /
   safety headcount split, hardware fleet, revenue state,
   regulatory scope.
2. **Capability baseline** (1 page). What the team can reliably do
   today (named, not aspirational), what is in flight, what is
   explicitly out of scope. Each row is tied to evidence (an
   artifact, a dashboard, a committed benchmark).
3. **Horizon plan: Now / Next / Later** (2–3 pages). Each horizon
   has: objective, success predicate, dependencies, estimated
   cost in engineer-quarters, named owner, named risks, the
   decision that moves the item from Next → Now (the "trigger").
4. **Risk & assumption register** (1 page). Explicit assumptions
   the roadmap depends on (e.g., "a second robot cell is funded
   in Q3"), the test that would falsify each, and the ripple
   effect on the horizon plan if falsified.
5. **Measurement contract** (1 page). The metrics that mark
   progress — tied to [[exercise-04-portfolio-scope-robot-risk-register]]
   on the risk side and to the deployment-eval contract pattern
   from mod-105 / mod-111 on the capability side.
6. **Decision artifact** (1 page). Three-way alternatives
   considered, why each was rejected, what evidence would flip
   the decision.

Grader priorities:

1. **One organisation, named.** A roadmap written for "a robotics
   team" fails. "Acme Fulfillment, 180 heads, $40M ARR, one DC
   live, two pilots, Series B" is the floor.
2. **Now / Next / Later with triggers, not dates.** Calendar
   dates on an 18-month roadmap are fiction. Each horizon
   advance is gated by an *observable trigger*: "Next → Now
   when the Q1 depalletisation pilot clears the measurement
   contract."
3. **Named owners, not teams.** "The ML team owns" is diffuse.
   One name per objective; a backup; a RACI line if more than
   two teams touch it.
4. **Falsifiable assumptions, not aspirations.** Every "we
   assume X" has a test that would prove it wrong and a planned
   response.
5. **Reconciles safety, product, and research in one document.**
   The safety officer does not get a separate roadmap. The
   research-paper tracking (see
   [[exercise-02-monthly-paper-reading-cadence-template]]) lands
   as inputs to **Later**, not as a parallel universe.

Normative references drawn on below:

- **NIST AI Risk Management Framework (AI RMF 1.0).** *Govern* and
  *Map* functions cover the assumption register and risk ripple
  analysis; the roadmap is the artifact that keeps *Govern* out
  of a binder and in the same document as engineering work.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **MITRE ATLAS.** Threats to deployed ML systems the roadmap
  must map to capability gaps (adversary access to policy
  weights, data-pipeline tampering, tele-operation replay).
  <https://atlas.mitre.org/>
- **OWASP Machine Learning Security Top 10.** Entries map one-to-
  one onto "Later"-horizon capability work the roadmap needs to
  budget (e.g., ML02 data poisoning → data-governance capability;
  ML06 ML supply chain → provenance capability).
  <https://owasp.org/www-project-machine-learning-security-top-10/>

## 2. Worked answer and implementation

The example organisation is **Acme Fulfillment** (fictional,
representative). Learners pick their own; the structure is the
assessed artifact.

### 2.1 Organisation snapshot

```yaml
org_snapshot:
  name: "Acme Fulfillment"
  product: "Mixed-SKU depalletisation + induction for e-commerce DCs"
  stage: "Series B, $40M ARR, one DC live (10 cells), two pilots"
  headcount:
    total: 180
    robotics_engineers: 22
    ml_engineers: 14
    perception: 6
    controls: 8
    safety_engineers: 3
    operations_on_call: 12
    sw_platform: 8
  fleet:
    production_cells: 10
    pilot_cells: 4
    robot_make_model: "KUKA KR-210 + custom end-effector"
    perception: "ZED 2i + wrist-mounted Intel RealSense D435i"
  revenue_pressure:
    current_runway_months: 22
    board_target_q4_2027: "$80M ARR, three DCs live, 40 cells"
  regulatory_scope:
    primary: "US OSHA; ISO 10218-1/-2; ANSI/RIA R15.06"
    secondary: "EU Machinery Regulation 2023/1230 (not yet in scope)"
```

Design decisions:

- **Named hardware and camera.** A roadmap that is vague about
  the sensor stack cannot cost perception work.
- **Revenue pressure stated.** The roadmap must defend its
  schedule against the board target; omitting this detaches it
  from the business.
- **Regulatory scope named now, not later.** Because capability
  work that spans jurisdictions has 6–12 month lead time (see
  mod-111 exercise-08 EU Machinery + AI Act walkthrough).

### 2.2 Capability baseline

| Capability | State | Evidence | Owner |
|---|---|---|---|
| Depalletisation of homogeneous boxes (3 SKUs) | Shipping | Weekly cell dashboard, 97% success over trailing 1000 picks | Robotics lead (R. Example) |
| Depalletisation of mixed-SKU | Pilot | Pilot DC #2, 82% success trailing 500 picks | ML lead (A. Example) |
| Imitation-learning for novel-SKU bootstrap | Research prototype | mod-106 recipe internal, not deployed | ML research (D. Example) |
| Sim-to-real pipeline (narrowed DR, sysID) | In-flight | mod-105 exercise-02 artifact; sysID posterior v1.4 | Perception + ML |
| Deployment safety envelope | Shipping | ISO 10218-2 compliance, cell audit 2026-09 | Safety lead (C. Example) |
| Watchdog + e-stop architecture | Shipping | mod-111 exercise-03 reference deployed | Controls + Safety |
| VLA / foundation-model policies | Out of scope | — | — |
| Humanoid locomotion | Out of scope | — | — |

Design decision: **out-of-scope rows are mandatory**. An
organisation that cannot say "we are not doing this" is not
making decisions; its roadmap will drift.

### 2.3 Horizon plan

#### Now (0–6 months)

```yaml
now:
  - id: "N1"
    objective: "Clear mixed-SKU depal to 92% trailing 1000 picks across 2 pilot cells"
    success_predicate: "wilson_95ci_lower >= 0.90 on mixed-SKU eval contract v2"
    dependencies: ["sysID posterior v1.5", "DR narrowed from v1.4"]
    cost_eng_quarters: 2.0
    owner: "A. Example (ML), R. Example (Robotics)"
    risks: ["camera DR coverage underestimates DC #2 lighting", "finger-pad wear not in sysID"]
    trigger_to_advance: "exit — pilot clears contract for 2 consecutive weeks"

  - id: "N2"
    objective: "Deploy mod-111 ex-03 watchdog + e-stop to all 10 production cells"
    success_predicate: "mean_time_to_estop < 200 ms measured on-cell; zero audit findings"
    dependencies: ["controls team Q1 bandwidth"]
    cost_eng_quarters: 0.75
    owner: "C. Example (Safety), controls lead"
    risks: ["ROS 2 realtime kernel bump breaks motor-driver ABI"]
    trigger_to_advance: "exit — 10/10 cells audited pass"

  - id: "N3"
    objective: "Stand up the roadmap-level risk register (see mod-112 exercise-04)"
    success_predicate: "register covers all ten fleet cells; monthly review cadence running"
    dependencies: []
    cost_eng_quarters: 0.25
    owner: "A. Example (ML) + C. Example (Safety)"
    risks: []
    trigger_to_advance: "exit — register adopted; two review cycles complete"
```

#### Next (6–12 months)

```yaml
next:
  - id: "X1"
    objective: "Imitation-learning bootstrap for 20 novel SKUs per quarter without per-SKU retraining"
    success_predicate: "mean 10-demo bootstrap reaches 80% success at new-SKU t+2 weeks"
    dependencies: ["N1 clears", "data pipeline audited (see X3)"]
    cost_eng_quarters: 3.0
    owner: "D. Example (ML research → ML eng transfer)"
    risks: ["demonstrator variance across operators", "data drift against pilot DC #3"]
    trigger_to_next_to_now: "N1 clears AND demo-collection throughput >= 5 SKUs / week"

  - id: "X2"
    objective: "Third DC pilot cell live at 85% mixed-SKU success"
    success_predicate: "cell meets production-cutover contract; 2-week shadow at >= 85%"
    dependencies: ["X1 produces at least 40 new-SKU-capable policies", "safety audit of DC #3"]
    cost_eng_quarters: 2.5
    owner: "R. Example (Robotics)"
    risks: ["DC #3 lighting out of DR band", "customer SKU mix novel vs. pilot"]
    trigger_to_next_to_now: "DC #3 facility handover complete AND X1 is 'Now'"

  - id: "X3"
    objective: "Data provenance + pipeline-integrity controls (OWASP ML02 / ML06 surface)"
    success_predicate: "every training-data batch tied to signed manifest; red-team drill passes"
    dependencies: []
    cost_eng_quarters: 1.0
    owner: "SW platform lead + ML lead"
    risks: ["manifest signing bottlenecks the data pipeline"]
    trigger_to_next_to_now: "ML02 / ML06 risk items upgraded to 'High' in the register (see exercise-04)"
```

#### Later (12–24 months)

```yaml
later:
  - id: "L1"
    objective: "Evaluate a robot-foundation-model fine-tune (RT-2 / OpenVLA / pi-0) for new-SKU bootstrap, decide ship-or-skip"
    success_predicate: "written decision memo; capability demo on 50 SKUs"
    dependencies: ["X1 at 'Now'", "L2 produces GPU budget for fine-tune"]
    cost_eng_quarters: 2.0
    owner: "D. Example + ML research"
    risks: ["GPU cost blows budget", "foundation-model latency outside cell cycle"]
    trigger_to_later_to_next: "evidence that X1 plateaus below target OR new SKU rate sustainably > 30/quarter"

  - id: "L2"
    objective: "GPU fleet + training infra for foundation-model fine-tune work"
    success_predicate: "fine-tune of a 3B VLA repeatable in < 48h at < $X cost"
    dependencies: ["SW platform roadmap"]
    cost_eng_quarters: 1.5
    owner: "SW platform lead"
    risks: ["cloud contract renegotiation"]
    trigger_to_later_to_next: "L1 approved"

  - id: "L3"
    objective: "EU Machinery Regulation 2023/1230 conformity capability built (see mod-111 ex-08)"
    success_predicate: "conformity path drafted and reviewed by external notified body"
    dependencies: ["commercial decision to pursue EU market"]
    cost_eng_quarters: 2.0
    owner: "C. Example (Safety) + legal"
    risks: ["standard revisions mid-work"]
    trigger_to_later_to_next: "sales pipeline confirms EU DC deal"
```

Design decisions:

- **Horizons are capacity-bounded, not calendar-bounded.** The
  Now horizon totals 3.0 engineer-quarters; the team has 3.5 of
  slack after reserved on-call. Next is sized for Q3–Q4 capacity
  if N1 clears.
- **Every objective has a quantitative success predicate.** The
  rubric rejects "improve mixed-SKU performance".
- **Every Later item has an upgrade trigger.** Later is not a
  graveyard; it is a watchlist with explicit promotion criteria.
- **Research-paper tracking lands here via L1.** The monthly
  reading cadence (see
  [[exercise-02-monthly-paper-reading-cadence-template]]) feeds
  L1's decision memo.
- **Costs in engineer-quarters, not head-months.** Engineer-
  quarters are the native unit of a staff-level planning
  conversation.

### 2.4 Risk and assumption register

| Assumption | Falsifier | Response if falsified |
|---|---|---|
| Series-B runway covers the Now + Next roadmap | Monthly burn exceeds plan by > 15% for 2 months | Freeze Next; rescope Now to the top-two objectives |
| ROS 2 realtime kernel bump lands cleanly | N2 integration test fails for > 2 weeks | Pin kernel; ship watchdog on existing stack; delay N2 by 1 quarter |
| DC #3 contract closes by Q3 | Sales pipeline misses forecast | X2 reassigned to a second cell at DC #2 |
| New-SKU rate stays below 30/quarter | SKU-mix report for 2 consecutive months above 30 | Promote L1 to Next |
| Mixed-SKU eval contract v2 is sufficient | Customer rejects pilot despite passing contract | Revise contract; treat as a Fail per mod-105 ex-06 |
| No regulatory change in year 1 | FDA or EU regulator publishes guidance affecting us | Safety lead opens an incident per the risk register (exercise-04) |

Design decision: the **falsifier is observable without
interpretation**. "Burn exceeds plan by 15% for 2 months" is a
metric; "burn is uncomfortable" is a vibe.

### 2.5 Measurement contract

```yaml
measurement:
  monthly:
    - trailing_1000_pick_success_rate (per cell, per SKU family)
    - mean_time_to_estop (per cell)
    - new_sku_bootstrap_time_to_80pct (p50, p90)
    - open_risk_items_by_tier (ties to exercise-04)
  quarterly:
    - roadmap_progress: "N / X / L horizons status + trigger review"
    - audit_cycle: "safety cell audits, data-pipeline red-team drill"
    - paper_reading_cadence_outputs: "L-horizon items upgraded or dropped (ties to exercise-02)"
  governance:
    monthly_review:
      attendees: ["CTO", "Head of Operations", "ML lead", "Robotics lead", "Safety lead"]
      agenda:
        - trigger status for each Now objective
        - risk register delta since last review
        - assumption falsifier check
        - roadmap edits (versioned)
    quarterly_review:
      attendees: ["CTO", "Head of Operations", "ML lead", "Robotics lead", "Safety lead", "CFO or finance"]
      agenda:
        - horizon advances / demotions
        - cost reconciliation (engineer-quarters vs actual)
        - external environment (regulatory, competitive)
```

### 2.6 Decision artifact

Three alternatives considered for the Now horizon:

- **Option A (chosen).** Clear mixed-SKU to 92% at 2 pilot cells
  (N1), deploy watchdog to all 10 production cells (N2), stand
  up the risk register (N3). Reason: the business commitment
  depends on mixed-SKU clearing; safety audit findings tolerate
  no more than one quarter of slip; the register is near-free
  and unblocks everything downstream.
- **Option B (rejected).** Push foundation-model fine-tune (L1)
  into Now. Rejected because N1 is the gating business risk; a
  VLA detour with N1 unresolved risks landing a research artifact
  on a product problem that still needs the vanilla pipeline.
- **Option C (rejected).** Add X2 (DC #3 pilot) to Now. Rejected
  because DC #3 contract is unsigned; capacity is already full.

Flip conditions:

- Flip to B if N1 success rate plateaus below 85% for 2 months
  AND a 50-SKU fine-tune demo clears a feasibility bar.
- Flip to C if DC #3 contract signs in month 1 of the horizon
  AND N1 is clearly on track at mid-horizon.

## 3. Validation steps

1. **One organisation, named.** The snapshot has product,
   headcount split, fleet, revenue state, and regulatory scope.
   A CI script greps for `ACME`, `example.com`, or placeholder
   tokens; no bare placeholders remain in the learner's final
   artifact.
2. **Horizon totals add up.** Sum of `cost_eng_quarters` per
   horizon is ≤ available engineer-quarters for that horizon.
3. **Every objective has a success predicate that is
   machine-checkable or externally auditable.** Reject English
   paraphrases like "improve performance".
4. **Every Next and Later item has an advance trigger.** The
   trigger is a Boolean observable, not a date.
5. **Every assumption has a named falsifier and response.**
6. **Risk register links.** Each Risk row in the horizon items
   points at the register slug used by
   [[exercise-04-portfolio-scope-robot-risk-register]].
7. **Measurement contract covers monthly and quarterly cadence
   with named attendees per review.**
8. **Decision artifact names rejected options and flip
   conditions.** Not just "we chose A".
9. **Referenced standards are real.** NIST AI RMF, OWASP ML Top
   10, MITRE ATLAS, ISO 10218 — spot-check any cited clause
   against the official source before approval.
10. **No invented metrics or incidents.** Public claims about
    the industry (adoption rates, outage statistics) are flagged
    `<!-- verify-source: ... -->` if they cannot be sourced.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Org snapshot (product, stage, headcount, fleet, revenue, regulatory scope) | ≥ 2 fields missing | 1 missing | All present and specific |
| Capability baseline with evidence per row and explicit out-of-scope rows | Narrative only | Table, no evidence | Table with evidence + out-of-scope |
| Now / Next / Later horizons, each item with objective, success predicate, cost, owner, risks, trigger | Horizons present, items under-specified | Some items complete | All items complete across all horizons |
| Triggers are observable Booleans, not calendar dates | Dates only | Mix | Boolean triggers throughout |
| Assumption register with falsifier + response per row | Assumptions only | Falsifier, no response | Falsifier + response + ripple |
| Measurement contract with monthly + quarterly cadence and named attendees | Metrics only | Cadence, no attendees | Monthly + quarterly + attendees + agendas |
| Decision artifact with rejected alternatives and flip conditions | Chosen option only | Alternatives, no flip conditions | Alternatives + flip conditions |
| References tie to NIST AI RMF, OWASP ML Top 10, MITRE ATLAS, relevant ISO / regulatory standards; any unverifiable claim flagged `verify-source` | None | Some | All + explicit flags where needed |

**Pass threshold:** 12 / 16, with **no 0** on horizon items,
triggers, or assumption-register rows. A learner who scores 2 on
every criterion except references passes; a learner who ships a
roadmap with dates-instead-of-triggers does not, regardless of
total score.

## 5. Common mistakes

- **Generic roadmap.** "For a robotics team" is not an
  organisation. Pick one, name it, commit to its constraints.
- **Dates instead of triggers.** An 18-month calendar is
  fiction. Observable triggers survive reality.
- **Objectives without success predicates.** "Improve mixed-SKU
  success" has no exit criterion.
- **Costs in head-months or FTE-years.** Engineer-quarters are
  staff-level units; translating down to head-months hides
  dependency structure.
- **Team names as owners.** Teams don't make decisions; people
  do. One name per objective; a backup.
- **Assumptions without falsifiers.** "We assume the pipeline is
  stable" is unfalsifiable; the register must bind it to a
  metric.
- **Safety roadmap in a separate document.** The safety officer
  signs the same artifact; otherwise the roadmap and the safety
  plan diverge on day one.
- **Research reading parked outside the roadmap.** The paper-
  reading cadence (exercise-02) is an input; the roadmap's Later
  horizon receives its promotions.
- **Risk register duplicated.** The horizon items reference the
  portfolio register slug (exercise-04); they do not re-state
  the register.
- **No out-of-scope rows.** A team that cannot say "not this"
  will over-commit.
- **Alternatives section is a list of one.** A decision without
  rejected options is not a decision.
- **Horizon sum exceeds capacity.** The arithmetic has to work;
  the reviewer should be able to run `sum(cost_eng_quarters)` on
  Now and get a number ≤ engineer-quarters available.
- **Invented metrics.** "Industry-standard 95% uptime for mobile
  manipulators." Reject unless sourced; flag with
  `<!-- verify-source: ... -->` if the learner needs the claim
  but cannot source it.
- **Promotion criteria phrased as hope.** "If the market is
  ready" is not a trigger. "If sales closes a signed EU DC
  contract" is.
- **No versioning.** Every roadmap edit changes decisions; the
  file is a `v<N>.yaml` with a changelog.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** *Govern*
  and *Map* functions define the roadmap's assumption-register
  and risk-ripple discipline; the quarterly governance cadence
  is the Measure + Manage pattern applied to planning instead
  of to a single policy.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **MITRE ATLAS.** Threat model that the roadmap's security and
  data-provenance capability work (horizon items like X3) must
  cover. <https://atlas.mitre.org/>
- **OWASP Machine Learning Security Top 10.** The entries map
  onto Later-horizon capability work (data-pipeline integrity,
  supply-chain controls, output-integrity monitoring). Use the
  entries as a checklist against the roadmap's capability
  baseline + Later horizon.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **ISO 10218-1 / ISO 10218-2 / ISO/TS 15066** (industrial robot
  safety), relevant to the regulatory scope for industrial-robot
  organisations. Verify the specific clause against the current
  version before citing to a shipped roadmap.
- **EU Machinery Regulation 2023/1230** and **EU AI Act**, if
  the organisation serves EU markets. Published texts are
  authoritative; the roadmap's Later horizon references them for
  conformity-capability work (see mod-111 exercise-08).
- **mod-105 exercise-06 (sim-to-real transfer-eval contract).**
  The measurement-contract pattern used in §2.5 is the same
  pre-commitment discipline, lifted from per-policy evaluation
  to per-horizon planning.
- **mod-111 exercise-08 (EU Machinery + AI Act conformity
  mapping).** The L3 Later-horizon item is the direct consumer
  of this exercise's artifact.
- **[[exercise-02-monthly-paper-reading-cadence-template]]**
  (this module). The Later horizon is the downstream of the
  monthly reading cadence; this exercise says *where* reading
  outputs land.
- **[[exercise-04-portfolio-scope-robot-risk-register]]** (this
  module). The register is the downstream of this roadmap's
  Risk column; the roadmap and the register are two views of
  the same portfolio.
