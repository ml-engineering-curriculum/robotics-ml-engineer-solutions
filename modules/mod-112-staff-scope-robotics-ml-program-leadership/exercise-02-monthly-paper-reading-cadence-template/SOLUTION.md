# exercise-02: Monthly Paper-Reading Cadence Template — Solution

> Module: `mod-112-staff-scope-robotics-ml-program-leadership`
> Paired learning file: `lessons/mod-112-staff-scope-robotics-ml-program-leadership/exercises/exercise-02-monthly-paper-reading-cadence-template.md`
> Exercise type: design exercise (cadence template + one worked month) with grading rubric

## 1. Solution overview

Robotics-ML moves faster than a single engineer can track. A
staff-scope leader needs a **cadence** — a repeatable monthly
rhythm — that converts the paper firehose into a short list of
items that either change the team's roadmap or do not. The
output is not a reading club. The output is a **decision log**
that links each paper either to a horizon on the roadmap
(see [[exercise-01-robotics-ml-roadmap-for-one-org]]) or to a
"watch-only" status with a re-visit trigger.

The deliverable is a **template plus one filled example month**.
The template is the artifact the team reuses; the filled month
is the learner's proof that the template is executable.

Deliverables:

1. **Cadence spec** (`cadence.md`). Roles, cadence steps, time
   budget, deliverables, and inputs / outputs.
2. **Intake rubric** (`intake_rubric.md`). How a candidate paper
   is scored and triaged before deep reading.
3. **Deep-read template** (`deep_read.md`). The 1-page summary
   format applied to every paper that clears intake.
4. **Decision log** (`decisions.md`). The month's output: paper
   → status (Act / Plan / Watch / Drop) → owner → re-visit
   trigger.
5. **Worked month** — six to eight real papers picked by the
   learner, triaged through the template, with the decision log
   filled in. (Papers must be real; falsifying a decision log
   is a `0` on the rubric.)

Grader priorities:

1. **Cadence costs < 1 engineer-week per month per reader, total.**
   A cadence that demands a reading retreat will be skipped.
2. **Every paper exits with a decision, not a summary.** A paper
   that is "interesting" but has no owner and no next action is
   a Drop.
3. **Decisions tie back to the roadmap.** Act / Plan items name
   the horizon item they modify.
4. **Watch items have re-visit triggers.** "Revisit next year"
   is not a trigger. "Revisit if a second independent
   reproduction publishes" is.
5. **Real papers in the worked month, with real links.** No
   invented citations. `<!-- verify-source: ... -->` is allowed
   only for *claims about a paper's impact*, not for the paper's
   existence.

Normative references drawn on below:

- **NIST AI RMF (Govern, Map).** The cadence is the Govern-side
  input that keeps the roadmap honest; a Map step reflects
  external capability shifts into the team's capability
  baseline. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10** and **MITRE ATLAS.** New attack / defense
  papers map to risk-register entries (see
  [[exercise-04-portfolio-scope-robot-risk-register]]); the
  cadence is one of the register's intake surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Cadence specification

```yaml
cadence:
  frequency: "monthly"
  duration: "one week, offset so it ends 5 business days before monthly roadmap review"
  participants:
    curator: "one name, rotating quarterly"
    readers: "4-6 engineers across ML, perception, controls, safety"
    decision_owner: "staff engineer or team lead; sits once per month"
  time_budget:
    curator_per_month_hours: 6
    reader_per_month_hours: 4
    decision_owner_per_month_hours: 2
    total_per_month_hours: "<= 32 team-hours"
  steps:
    - id: "step-1-sweep"
      day: "Mon"
      actor: "curator"
      output: "longlist.yaml (15-30 candidate papers with abstract + source link)"
      sources:
        - "arXiv cs.RO, cs.LG, cs.CV (trailing 4 weeks)"
        - "CoRL, RSS, ICRA, IROS proceedings (if within window)"
        - "Google DeepMind, NVIDIA, Meta FAIR, Toyota Research, Figure, PI blogs"
        - "OWASP ML Top 10 and MITRE ATLAS update feeds"
        - "team Slack #papers backlog"
    - id: "step-2-intake"
      day: "Mon-Tue"
      actor: "curator + decision_owner"
      output: "shortlist.yaml (6-10 papers scored through the intake rubric)"
    - id: "step-3-assign"
      day: "Tue"
      actor: "decision_owner"
      output: "one reader assigned per shortlist paper; a buddy reader for high-score papers"
    - id: "step-4-deep-read"
      day: "Wed-Thu"
      actor: "readers"
      output: "deep_read/<paper_slug>.md per paper"
    - id: "step-5-synth"
      day: "Fri"
      actor: "all, 60 minutes"
      output: "decisions.md with Act / Plan / Watch / Drop and owner + trigger per row"
    - id: "step-6-escalate"
      day: "next Monday"
      actor: "decision_owner"
      output: "Act and Plan items sent to roadmap monthly review"
  anti_patterns:
    - "reading-club mode: no decisions made"
    - "curator takes > 1 day per month"
    - "deep-reads produced without the intake step"
```

Design decisions:

- **Fixed total time budget.** The cadence is designed to fit
  within one engineer-week per reader. Scope creep is the first
  failure mode.
- **Offset to the roadmap review.** Decisions must land in the
  monthly roadmap review the following week, otherwise they
  decay.
- **Rotating curator.** A single curator biases the sweep;
  rotation surfaces a broader set of papers.

### 2.2 Intake rubric

A candidate paper is scored 0–2 on four axes. The sum determines
whether it enters deep-read.

| Axis | 0 | 1 | 2 |
|---|---|---|---|
| **Relevance** — does it touch a capability on the roadmap or the risk register? | No touchpoint | Touches an adjacent capability | Touches a current or next-quarter capability |
| **Evidence quality** — is there enough to decide? | Blog post, no artifacts | arXiv preprint with a limited benchmark | Peer-reviewed proceedings, open code, or a replication by a third party |
| **Actionability** — if real, does it change what we do? | Interesting only | Could change a Later item | Could change a Now or Next item |
| **Cost to validate** — what does a ship decision require? | Full research program | Prototype, 1–2 engineer-quarters | Small experiment or a config change |

Rules:

- **Deep-read if total ≥ 5** (out of 8), unless no axis scored 0.
- **Deep-read** regardless if a 2 is scored on Actionability
  AND Evidence (two 2s override the total threshold).
- **Watch-list** if total is 3–4 with a 2 on Relevance.
- **Drop** otherwise, with the score logged.

Design decisions:

- **Evidence quality is a hard axis.** A single arXiv preprint
  with no code and no replication cannot drive a horizon
  change; promote to Watch with a replication trigger.
- **Actionability guards against "interesting" papers.** The
  team optimises for decisions, not knowledge.
- **The score is logged.** The reviewer can re-score the next
  month if conditions change (replication publishes, team
  capability expands into adjacency).

### 2.3 Deep-read template

```markdown
# <paper title>

- **Authors / venue / year:** <...>
- **Link:** <arXiv / proceedings / repository>
- **Source checked:** <YYYY-MM-DD> by <reader>

## What problem does it solve?
<one paragraph; name the problem in the team's own language>

## What is the claim?
<concrete claim with headline metrics; include confidence intervals if the paper reports them>

## How does the method work?
<two paragraphs, architecture + training signal + evaluation protocol>

## What evidence backs the claim?
- Benchmarks / datasets / tasks
- Ablations the paper runs and does not run
- Baselines compared against
- Known replications (name them) and known rebuttals (name them)

## What would break it on our stack?
<two to four concrete risks; tie each to a capability in the baseline>

## What would validation look like for us?
<one paragraph; the smallest honest test we could run; tie to an existing eval contract (e.g., mod-105 ex-06)>

## Decision input
- **Suggested status:** Act / Plan / Watch / Drop
- **If Act / Plan:** which horizon item in exercise-01?
- **If Watch:** what is the re-visit trigger?
- **If Drop:** one-line reason

## Risk-register hooks
<if the paper is about an attack, defense, or failure mode, which
exercise-04 register row does it update?>
```

Design decisions:

- **"In the team's own language."** The reader translates the
  paper into the team's vocabulary; otherwise the decision
  owner cannot act.
- **Explicit section for what would break it on our stack.**
  Papers are published on benchmarks; our stack is not a
  benchmark. The section forces the honesty gap.
- **Risk-register hooks.** Security and failure-mode papers
  feed the portfolio register (exercise-04) even when they
  don't change the roadmap directly.

### 2.4 Decision log

```yaml
decision_log:
  month: "YYYY-MM"
  decision_owner: "<name>"
  rows:
    - paper: "<slug>"
      status: "Act | Plan | Watch | Drop"
      horizon_item_or_register_row: "<id from exercise-01 or exercise-04>"
      owner: "<name>"
      next_action: "<one line>"
      revisit_trigger: "<trigger expression, only if Watch>"
      effort_estimate_eng_quarters: "<number or '—'>"
  summary:
    acted: <count>
    planned: <count>
    watched: <count>
    dropped: <count>
    total_hours_spent: <number>  # vs budget of 32
```

Design decision: **every row has an owner**, even for Watch.
The owner's job for Watch is to notice when the trigger fires.

### 2.5 Worked example month

Below is one month of the cadence, filled for a plausible team.
The learner picks their own month and papers; the format is the
graded artifact. The papers below are real and widely cited;
their classification as Act/Plan/Watch/Drop is **illustrative**
for the example team and should not be read as a general verdict.

**Longlist (abbreviated):** OpenVLA, RT-2, π₀, Octo, HPT,
Diffusion Policy, 3D Diffuser Actor, ALOHA, Mobile ALOHA,
AnySkin, Real-World Humanoid Locomotion (Radosavovic 2024),
PumpNet, DexMV, GR00T N1 (NVIDIA), Eureka (NVIDIA), RMA, Walk
These Ways, Expressive Whole-Body Control, Deep Whole-Body
Control, SayCan, Code-as-Policies, ReKep, DROID dataset release,
Open X-Embodiment dataset, Agile But Safe quadruped, ISO 10218
update tracking, OWASP ML Top 10 refresh.

**Shortlist (after intake rubric):**

| Paper | Relevance | Evidence | Actionability | Cost to validate | Total | Action |
|---|---|---|---|---|---|---|
| **OpenVLA** (Kim et al. 2024) | 2 | 2 | 2 | 1 | 7 | Deep-read |
| **π₀ flow-matching VLA** (Physical Intelligence 2024) | 2 | 1 | 2 | 1 | 6 | Deep-read |
| **Octo generalist policy** (Octo team 2024) | 2 | 2 | 1 | 1 | 6 | Deep-read |
| **DROID / Open X-Embodiment dataset expansion** | 2 | 2 | 2 | 2 | 8 | Deep-read |
| **RMA for legged robots** (Kumar et al. 2021) | 1 | 2 | 1 | 2 | 6 | Deep-read |
| **OWASP ML Top 10 2025 refresh** | 2 | 2 | 2 | 2 | 8 | Deep-read |
| **AnySkin tactile sensor** (Bhirangi et al. 2024) | 1 | 2 | 1 | 1 | 5 | Deep-read |
| **GR00T N1 humanoid foundation model** (NVIDIA) | 1 | 1 | 1 | 0 | 3 | Watch |

(Verify the author lists, venues, and metric claims against the
canonical arXiv/project pages before shipping this log; the
scores above are illustrative.)

**Decision log (abbreviated):**

| Paper | Status | Horizon / register | Owner | Next action | Revisit trigger |
|---|---|---|---|---|---|
| OpenVLA | Plan | ex-01 L1 (VLA ship-or-skip) | D. Example | Scope a 10-SKU bootstrap experiment inside L1 | — |
| π₀ | Watch | ex-01 L1 | D. Example | Add to L1's evidence bank | Second independent reproduction published |
| Octo | Watch | ex-01 L1 | D. Example | Add to L1's evidence bank | Octo + Open X demonstrates new-SKU generalisation beyond published benchmarks |
| DROID / Open X-Embodiment expansion | Act | ex-01 X1 (imitation bootstrap) | ML lead | Mirror relevant subset to internal dataset; re-benchmark X1 pipeline | — |
| RMA | Drop | — | — | Not relevant to manipulation stack; already covered in team's locomotion out-of-scope row | — |
| OWASP ML Top 10 2025 refresh | Act | ex-04 register | Safety lead | Reconcile register tiers with the 2025 entries | — |
| AnySkin | Watch | ex-01 capability baseline (perception) | Perception lead | Evaluate for mixed-SKU grasp retry | Finger-pad wear observed on-fleet drives a sensor bet |
| GR00T N1 | Watch | ex-01 L1 | D. Example | — | Public weights + commercial-license-compatible terms |

**Summary:** 2 Act, 1 Plan, 4 Watch, 1 Drop; total hours spent
across readers + curator + decision_owner: 28 (budget 32).

Design decisions:

- **Act items go into this month's roadmap review.** Owners
  cannot defer; Act changes a current horizon.
- **Plan items are scoped in the next month.** D. Example owes
  a 10-SKU scoping memo for L1 by the next cadence cycle.
- **Watch items have specific triggers.** "Independent
  reproduction" or "public weights + licence" is observable;
  "when it matures" is not.
- **Drop items log the score.** Future-month revisits can
  re-score if conditions change.

### 2.6 Governance ties

- The decision log is **appended** to the risk register
  (exercise-04) wherever a security / failure-mode paper
  updates a row.
- The decision log is **referenced** in the roadmap's
  measurement contract (exercise-01 §2.5) as a quarterly
  output.
- The cadence spec itself is reviewed quarterly; curator
  rotation confirms during the quarterly review.

## 3. Validation steps

1. **Cadence stays inside the budget.** Total hours spent in
   the worked month ≤ the declared budget. A log with 60 hours
   against a 32-hour budget invalidates the cadence.
2. **Longlist > shortlist > decisions.** Each stage prunes
   explicitly. Ratios of ~20 → ~8 → ~6 decisions are typical;
   a longlist of 2 is under-sweep; a longlist of 100 is noise.
3. **Intake scores recorded per row.** Score the Drop rows too;
   the next curator may need to re-score.
4. **Deep-read template filled fully.** No `TODO` or empty
   sections.
5. **Every decision row has an owner.** Watch rows included.
6. **Watch rows have observable triggers.** Reject "revisit
   next quarter" without a Boolean.
7. **Act rows flow into exercise-01's monthly review.** The
   roadmap meeting minutes reference the cadence outputs for
   the month.
8. **Security / failure-mode papers hit the risk register.**
   Any OWASP / ATLAS update produces an exercise-04 register
   row delta.
9. **Papers are real.** Spot-check by URL.
10. **No "the paper proves" claims without reading the
    paper.** Deep-read must happen before Act or Plan status.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Cadence spec: roles, steps, time budget, anti-patterns | Steps only | Steps + time budget | All four |
| Intake rubric: scored axes, promotion rules, hard axes called out | Narrative triage | Axes without rules | Axes + rules + hard-axis overrides |
| Deep-read template: breaks-on-our-stack + validation sections present | Summary only | Missing one | All sections |
| Decision log: Act / Plan / Watch / Drop with owner and (Watch) trigger | Status only | Status + owner | Status + owner + trigger |
| Worked month: real papers, scored intake, filled decision log, within budget | Single paper | Partial | Full longlist → shortlist → decisions with real links |
| Hooks: Act / Plan rows reference exercise-01 horizon ids; security papers reference exercise-04 register rows | No hooks | One side hooked | Both sides hooked |
| No invented citations; any uncertain claim flagged `verify-source` | Any invented citation | Mixed | Verifiable throughout + flagged where honest |
| Governance tie: outputs land in the monthly roadmap review | No tie stated | Tie narrative | Tie with offset in the cadence step list |

**Pass threshold:** 12 / 16, with **no 0** on the budget,
owner-per-row, or verifiable-citations rows.

## 5. Common mistakes

- **Reading club mode.** Summaries without decisions. Reject.
- **Longlist is a dump.** The curator role exists specifically
  to prune before readers burn time.
- **Watch means forget.** Without triggers, Watch is a quiet
  Drop with guilt. Make triggers observable.
- **Score hidden.** The intake score is the first thing a
  future curator will re-use; log it.
- **Deep-read does not say what would break it on our stack.**
  Papers are benchmarks; our stack is not a benchmark.
- **Act items without owners.** Act without an owner is a
  wish; the next cadence inherits the wish.
- **Roadmap is informed by the cadence but never changes.** If
  no horizon item has moved in six months because of cadence
  output, the roadmap is overfitted to initial conditions.
- **Security and safety papers routed only to engineers.** The
  safety lead must receive the OWASP / ATLAS / ISO updates;
  without this tie, exercise-04's register goes stale.
- **Invented citations.** Immediate rubric fail. Flag any
  unverifiable claim about a paper with `<!-- verify-source:
  ... -->` instead of making up numbers.
- **Budget blown.** 32 hours is a budget, not an aspiration. A
  cadence that costs 60 hours will be skipped by month three.
- **No curator rotation.** One curator's taste biases the
  longlist; rotate quarterly.
- **No connection to risk register.** OWASP / MITRE updates
  that do not land in exercise-04 are lost.
- **Papers chosen because they're famous.** The intake rubric
  catches this — fame is not relevance to this team.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** Govern +
  Map functions: external capability shifts (papers) are mapped
  into the team's capability baseline. The cadence is the
  mechanism.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** The cadence's
  intake step treats OWASP updates as first-class inputs; a
  refreshed top-10 is a Change request against the risk
  register.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** New tactics / techniques / procedures are
  routed through the cadence to the register (exercise-04).
  <https://atlas.mitre.org/>
- **arXiv, CoRL, RSS, ICRA, IROS, NeurIPS, ICML** — the primary
  sweep surfaces for the curator. Use official proceedings
  links where available.
- **mod-105 exercise-06 (sim-to-real transfer-eval contract).**
  The deep-read template's "validation" section is a pointer at
  this contract pattern.
- **[[exercise-01-robotics-ml-roadmap-for-one-org]]** (this
  module). Act / Plan decisions update horizon items; the
  cadence feeds the Later horizon.
- **[[exercise-04-portfolio-scope-robot-risk-register]]** (this
  module). Security / failure-mode papers update register
  rows; the cadence is one of the register's intake surfaces.
