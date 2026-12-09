# exercise-02: Production Embodied-AI Stack Block Diagram — Solution

> Module: `mod-101-robotics-ml-role-and-embodied-ai-stack`
> Paired learning file: `lessons/mod-101-robotics-ml-role-and-embodied-ai-stack/exercises/exercise-02-production-embodied-ai-stack-block-diagram.md`
> Exercise type: design (worked diagram + rationale + rubric)

## 1. Solution overview

The exercise asks for a **production** block diagram of an embodied-AI stack —
not a research reference architecture. The distinguishing properties of a
*production* diagram are:

- **Every data path has a direction and a latency budget.**
- **Every ML asset has a release boundary** (what gates it moving from
  training to shadow to on-robot).
- **Every runtime block has an owner column** that matches the role scope
  from [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).
- **Safety monitors, OOD gates, and tele-op fallback are first-class blocks**,
  not annotations.

The worked diagram below is drawn in Mermaid for portability. Latency budgets
are given as *upper bounds on a single pass*; they are typical ranges you
would use to shape the diagram and are intentionally wide — a submission that
narrows them for a specific robot is stronger, not weaker.

## 2. Implementation (worked answer)

### 2.1 Runtime block diagram (on-robot + edge)

```mermaid
flowchart LR
  subgraph SENSORS["Sensors (hardware eng. owns)"]
    S_CAM["Cameras<br/>RGB + depth"]
    S_PROP["Proprioception<br/>joint enc. / IMU / F-T"]
    S_EXT["Extero<br/>LiDAR / tactile / audio"]
  end

  subgraph PERC["Perception (RMLE owns learned, controls owns calib.)"]
    P_FUSE["Sensor fusion + sync"]
    P_VIS["Vision models<br/>(detect / segment / depth)"]
    P_STATE["State estimation<br/>(filter / SLAM)"]
  end

  subgraph POLICY["Policy stack (RMLE owns)"]
    POL_HL["Task / skill selector<br/>(VLA or planner)"]
    POL_LL["Low-level policy<br/>(learned skill / residual)"]
  end

  subgraph CTRL["Classical control (controls eng. owns)"]
    CTRL_WB["Whole-body controller<br/>/ joint controller"]
    CTRL_SAFE["Safety-rated stop<br/>and limits"]
  end

  subgraph SAFETY["ML-side safety (RMLE owns signals, safety eng. owns case)"]
    SF_OOD["OOD / uncertainty monitor"]
    SF_SPEC["Spec / constraint monitor"]
    SF_FALL["Fallback arbiter<br/>(nominal / cautious / tele-op)"]
  end

  subgraph TELEOP["Teleop & recovery (field eng. owns)"]
    T_LINK["Teleop link"]
    T_OP["Remote operator"]
  end

  S_CAM --> P_FUSE
  S_PROP --> P_FUSE
  S_EXT --> P_FUSE
  P_FUSE --> P_VIS
  P_FUSE --> P_STATE
  P_VIS --> POL_HL
  P_STATE --> POL_HL
  P_STATE --> POL_LL
  POL_HL --> POL_LL
  POL_LL --> CTRL_WB
  CTRL_WB --> CTRL_SAFE
  CTRL_SAFE -->|torque / vel cmd| S_PROP

  P_VIS --> SF_OOD
  P_STATE --> SF_OOD
  POL_LL --> SF_SPEC
  SF_OOD --> SF_FALL
  SF_SPEC --> SF_FALL
  SF_FALL -->|arbitration| POL_LL
  SF_FALL -->|request handover| T_LINK
  T_OP --> T_LINK
  T_LINK -->|command stream| CTRL_WB
```

Latency budgets (single pass, upper bound — tighten per robot):

| Edge | Budget | Why it matters |
|---|---|---|
| Sensors → Perception fusion | 10–30 ms | Sync must beat the control-loop period |
| Perception → State estimation | 10–50 ms | Drives observation freshness in the policy |
| Policy (HL + LL) → Controller | 10–50 ms for LL skills; 100–500 ms for HL planning | LL must run inside the control cadence; HL can be slower if LL hedges |
| Controller → Actuators | 1–5 ms | Set by the safety-rated controller |
| Any sensor → Safety fallback trigger | ≤ 50 ms end-to-end | Below human reaction time for nontrivial failure modes |

### 2.2 Offline / training plane

```mermaid
flowchart LR
  subgraph FLEET["Fleet (robots + sims)"]
    FL_ROB["Robots<br/>(nominal + red-team)"]
    FL_SIM["Simulators<br/>(digital twin / DR)"]
  end

  subgraph DATA["Data plane (RMLE + data ops own)"]
    D_ING["Ingest + redact<br/>(sensor logs, teleop demos)"]
    D_LAKE["Versioned data lake"]
    D_LABEL["Labeling + curation"]
    D_EVAL["Eval sets + red-team scenarios"]
  end

  subgraph TRAIN["Training plane (RMLE owns)"]
    T_IL["Imitation learning"]
    T_RL["Reinforcement learning<br/>(sim + offline)"]
    T_FM["Foundation model / VLA<br/>fine-tune"]
  end

  subgraph REG["Model registry + release (RMLE + release eng. own)"]
    R_REG["Model registry<br/>(cards, lineage, signatures)"]
    R_SHADOW["Shadow + canary<br/>on-fleet eval"]
    R_PROM["Promotion gates<br/>(safety case + eval regressions)"]
  end

  FL_ROB --> D_ING
  FL_SIM --> D_ING
  D_ING --> D_LAKE
  D_LAKE --> D_LABEL
  D_LAKE --> D_EVAL
  D_LABEL --> T_IL
  D_LABEL --> T_FM
  D_LAKE --> T_RL
  FL_SIM --> T_RL
  T_IL --> R_REG
  T_RL --> R_REG
  T_FM --> R_REG
  R_REG --> R_SHADOW
  D_EVAL --> R_SHADOW
  R_SHADOW --> R_PROM
  R_PROM -->|signed artifact| FL_ROB
```

### 2.3 Rationale (why these blocks, in this order)

- **Perception and state estimation are separate blocks.** State estimation
  carries mapping / filter state that survives across policy steps; perception
  is per-frame. Collapsing them hides the place where learned components most
  often regress silently.
- **Policy is split into HL and LL.** The high-level selector (task / skill
  router, often a VLA or planner) can be slower and farther from the
  controller; the low-level policy must fit inside the control cadence. The
  split makes latency budgets concrete.
- **Classical control is a distinct lane with its own safety-rated stop.**
  It is deliberately drawn *downstream* of the policy, so that the safety-rated
  stop sits between the learned stack and the actuators. This matches the
  deferral contract in [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).
- **Safety is a block, not a label.** OOD / uncertainty, spec/constraint
  monitors, and a fallback arbiter are first-class. The arbiter has three
  named modes (nominal / cautious / tele-op), not a binary gate.
- **Tele-op is drawn as recovery, not control.** Tele-op enters the diagram
  at the controller via the fallback arbiter — it is not a sibling of the
  policy. This prevents "silent" tele-op where the policy ships regressions
  that humans paper over in the field.
- **Training and runtime are drawn as two planes with one arrow between them
  (signed artifact → fleet).** The single arrow is the release boundary. All
  gating lives on that arrow.
- **Simulators are in the fleet.** They are a source of data and a source of
  evaluation; placing them inside "Fleet" makes it visible that sim-to-real
  evaluation is a release gate, not a developer convenience.

### 2.4 Security + risk overlay

Adversarial and ML-security considerations are not a separate diagram; they
are overlays on the two planes above. The table below lists each block and the
threat category to read it under. Categories are cited as **OWASP ML Top 10**
or **MITRE ATLAS**; see References.

| Block | Threat lens |
|---|---|
| Sensors | Sensor spoofing / adversarial inputs → MITRE ATLAS *AML.T0043* (Craft Adversarial Data); OWASP ML Top 10 *ML01* (Input Manipulation Attack) |
| Data ingest + lake | Data poisoning → MITRE ATLAS *AML.T0020* (Poison Training Data); OWASP ML Top 10 *ML02* (Data Poisoning Attack) and *ML10* (Model Poisoning) |
| Model registry / release | Model theft, supply chain → MITRE ATLAS *AML.T0024* (Exfiltration via ML Inference API) and *AML.T0025* (Exfiltration via Cyber Means); OWASP ML Top 10 *ML05* (Model Theft) and *ML06* (AI Supply Chain Attacks) |
| Safety monitors | Monitor bypass / blind spots → covered under the NIST AI RMF *Measure* function (MEASURE 2.x subcategories on system trustworthiness, test / evaluation / validation / verification, and context-of-use measurement) |
| Teleop link | Transport-layer attacks → outside the ML-specific threat models; handed to platform security |

## 3. Validation steps

1. **Latency closure check.** Sum the budgets on every path from a sensor to
   an actuator. If the total exceeds the robot's control-loop period, the
   diagram is not production-ready.
2. **Owner check.** Every block has exactly one owner, and every owner
   matches a row in the role-scope table from
   [exercise-01](../exercise-01-role-scope-and-deferral-contract/SOLUTION.md).
3. **Release boundary check.** Trace the *only* arrow from training to the
   fleet. It must go through the registry and the promotion gate. Multiple
   arrows means models can ship un-gated.
4. **Fallback coverage check.** For each failure the safety monitors are
   expected to catch, name the mode (`nominal`, `cautious`, `tele-op`) and
   the signal that triggers it. A monitor without a named mode is a monitor
   that will not fire in production.
5. **Threat overlay check.** Every block has at least one OWASP ML Top 10
   category *or* one MITRE ATLAS technique mapped. A block with no threat
   lens either does not touch adversarial inputs (document that) or is
   missing coverage.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Perception, state estimation, policy, control, safety, tele-op are all distinct blocks | Blocks collapsed or missing | All present but boundaries are fuzzy | All seven planes clear, with explicit arrows |
| Latency budget annotated on sensor → actuator paths | Absent | Mentioned in prose | Budgeted on each edge, closes under the control period |
| Policy split into HL and LL | Single block | Named as one block in prose | Two blocks, each with its own latency budget |
| Safety is a block with ≥ 3 sub-blocks (OOD / spec / arbiter) | Single label | Two sub-blocks | OOD + spec + fallback arbiter with named modes |
| Tele-op is drawn as recovery via the arbiter, not as a sibling of the policy | Sibling of policy | Ambiguous | Drawn through the fallback arbiter + safety-rated stop |
| Training plane and runtime plane connected by a single signed-artifact edge through a registry + promotion gate | Many arrows | One arrow but no registry | One arrow, through registry, with promotion gate named |
| Threat overlay cites OWASP ML Top 10 and MITRE ATLAS per block | Absent | Generic references | Specific categories / techniques per block |
| Diagram is readable (Mermaid or equivalent) and one page | Oversized or unreadable | Readable with effort | Readable at a glance |

**Pass threshold:** 12 / 16 and no 0 on the safety, release-boundary, or tele-op rows.

## 5. Common mistakes

- **Drawing a research block diagram.** Research diagrams show "model → task
  reward". Production diagrams show `signed artifact → fleet` through a
  registry. If the diagram cannot answer "how does a new model get onto
  this robot?", it is a research diagram.
- **Collapsing perception and state estimation.** Hides where the learned
  components regress silently.
- **Safety as an annotation.** Writing "safety" across the top of the diagram
  is not a safety block. Draw OOD + spec + arbiter and name the three
  fallback modes.
- **Tele-op parallel to the policy.** Leads to field operators stabilising
  regressions that should have blocked release.
- **Fleet with no simulator.** Means sim-to-real evaluation is treated as a
  developer convenience, not a release gate.
- **Threat overlay as a separate diagram.** The overlay belongs on the blocks
  so reviewers do not have to context-switch.
- **Latency budgets given as point values.** Robots have cadences, not point
  latencies. Use ranges and show closure.

## 6. References

- NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — Adversarial Threat Landscape for AI Systems.
  <https://atlas.mitre.org/>
