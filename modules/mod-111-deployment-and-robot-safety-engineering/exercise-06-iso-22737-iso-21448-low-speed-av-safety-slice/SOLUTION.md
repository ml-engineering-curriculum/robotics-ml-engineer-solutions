# exercise-06: ISO 22737 / ISO 21448 Low-Speed AV Safety Slice — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-06-iso-22737-iso-21448-low-speed-av-safety-slice.md`
> Exercise type: regulatory safety-slice walkthrough + SOTIF scenario catalog + grading rubric

## 1. Solution overview

Three standards govern the ML-engineering slice for a low-speed
autonomous ground vehicle (a sidewalk delivery pod, a campus
shuttle, or a warehouse AMR that crosses a pedestrian area on its
route):

- **ISO 22737:2021 — Intelligent transport systems — Low-speed
  automated driving (LSAD) systems for predefined routes.** Scopes
  LSAD at operational speeds not exceeding 32 km/h on predefined
  routes with constrained interactions. Defines system boundary,
  ODD requirements, failure-mode handling, remote-operator model,
  and the minimum-risk condition / minimum-risk manoeuvre.
  <https://www.iso.org/standard/73767.html>
- **ISO 21448:2022 — Road vehicles — Safety of the intended
  functionality (SOTIF).** Covers hazards that arise when a
  correctly-implemented system is nonetheless unsafe because the
  *intended functionality* is insufficient under certain conditions
  — the standard written for the ML-robustness problem. Introduces
  the four-area framework (known-safe / known-unsafe / unknown-safe
  / unknown-unsafe) and the shrink-unknown-unsafe process.
  <https://www.iso.org/standard/77490.html>
- **ISO 26262:2018 — Road vehicles — Functional safety (parts
  1–12).** The umbrella functional-safety standard for road-vehicle
  E/E systems; defines the ASIL classification (QM, A, B, C, D) and
  the systematic-capability / hardware-metric requirements for
  each. Required even for LSAD because the vehicle is still a
  road-vehicle E/E system. <https://www.iso.org/standard/68383.html>

The three stack: ISO 26262 covers *faults* (a sensor physically
fails), ISO 21448 covers *performance limitations* (the sensor and
model work as specified but the situation is outside what the model
has learned), and ISO 22737 specialises the whole stack for LSAD
and adds the predefined-route / remote-operator model. The learner
is expected to write the slice an ML engineer at staff altitude
contributes to the safety case the automotive-FS lead owns, **not**
to author the full case or to assign ASIL ratings.

Deliverables the learner commits:

1. **ODD (Operational Design Domain) definition** (`odd.md`) — speed
   envelope, route topology, weather, lighting, traffic mix,
   time-of-day. The ODD is the backbone of every other SOTIF
   artifact; everything else references it.
2. **SOTIF triangle** (`sotif.md`) — the ISO 21448 four-area
   framework filled in for this vehicle's ML perception stack, with
   named examples per area (false-positive / false-negative
   pedestrian detection, adversarial stop-sign stickers,
   construction-zone edge cases).
3. **ASIL decomposition** (`asil.md`) — an outline of the safety
   functions the ML stack affects (emergency braking, pedestrian
   detection, path adherence) mapped to design-decision-dependent
   ASIL candidates, with the explicit caveat that final ratings
   belong to the FS peer.
4. **Mitigations** (`mitigations.md`) — redundant perception
   (camera + LiDAR + radar), an independent safety monitor (rule-
   based or independent classifier that can arrest the ML stack),
   and the remote-operator fallback per ISO 22737 §7 (MRC / MRM).
5. **Scenario validation plan** (`validation.md`) — SOTIF scenario-
   based testing with ISO 34502 categorisation, scenario catalog
   using ASAM OpenSCENARIO + OpenDRIVE, closed-course tests, and
   shadow-mode on-route data collection.
6. **ML-drift monitoring and incident-response hookup**
   (`monitoring.md`) — mapped to NIST AI RMF (Measure 2.5
   validity-and-reliability, Manage 2.3 incident response) with
   concrete metrics (false-negative rate on held-out sets, ODD-
   coverage dashboards, confidence-distribution drift).
7. **Decision artifact** (`decision.md`) — when to pause the fleet,
   when to update the ML stack, who signs off on the update.

The grader cares about five things: (1) the **ODD is explicit,
falsifiable, and referenced everywhere** — "daylight, good
weather" is an automatic fail; (2) the **SOTIF four-area framework
is used correctly** — Area 2 is *mitigated or excluded*, Area 4 is
*shrunk*, and the two are not conflated; (3) **ASIL candidates are
flagged as design-decision-dependent** — the FS peer owns the
final rating, not the ML engineer; (4) **mitigations include an
independent monitor** that shares no weights, data, compute, or
team with the ML stack; (5) **validation is scenario-based, not
mileage-based** — 10 M logged miles is a count, the ISO 34502
scenario catalog is the evidence.

Normative references drawn on below (full list in §6): ISO
22737:2021 (LSAD, speed cap, MRC/MRM), ISO 21448:2022 (SOTIF
four-area framework, clause 10 operational phase), ISO 26262:2018
(ASIL classification, systematic-capability requirements), ISO
34502:2022 (scenario categorisation), SAE J3016:2021 (automation
levels), ASAM OpenSCENARIO / OpenDRIVE (executable scenarios +
road network), UL 4600:2022 (goal-based complement), NIST AI RMF
1.0 (Measure / Manage functions), NIST AI 100-2 (adversarial ML
taxonomy), OWASP Machine Learning Top 10, MITRE ATLAS.

## 2. Worked answer and implementation

### 2.1 Operational Design Domain (ODD) definition

The ODD is the formal statement of *what the vehicle is designed to
handle*. Everything downstream — scenario catalog, dataset slicing,
drift monitoring — references it, so it must be explicit enough
that a reviewer can draw the boundary on a map, on a weather
forecast, and on a traffic cam.

For this exercise we scope a **campus delivery pod** (a
representative low-speed AV; the same artifact shape applies to a
warehouse AMR or a campus shuttle with minor relabelling).

```markdown
# ODD — Campus Delivery Pod v1.3 (model-ID CDP-0132)

- **Vehicle class / level.** LSAD per ISO 22737:2021 §4; SAE J3016
  Level 4 within this ODD. Outside it the pod requests the remote
  operator per ISO 22737 §7 (MRC).
- **Speed envelope.** Operational 0–20 km/h; design governor 25
  km/h; well under the ISO 22737 32 km/h ceiling (severity-
  reduction choice; see §2.3).
- **Route topology (ISO 22737 §5).** Geo-fenced polygon, campus-
  wide; OSM-derived OpenDRIVE XODR pinned by hash in the OTA
  manifest. Allowed: service road, pedestrian plaza (restricted
  hours), sidewalk links < 50 m. Excluded: arterial roads,
  unmapped lanes, flagged construction zones.
- **Lighting.** Daylight only, solar altitude ≥ 10°, ground
  illumination ≥ 150 lux (on-board lux sensor). Dawn/dusk
  explicitly out-of-ODD (characterisation gap, §2.2 Area-2).
- **Weather.** Dry pavement, 0 mm/hr precipitation (operations
  blocks dispatch when forecast exceeds), visibility ≥ 2 km, wind
  < 10 m/s, temperature −5 °C to 35 °C (sensor-calibration
  envelope).
- **Road surface.** Dry asphalt / concrete / pavers / plaza tile;
  grade ≤ 6 %; no standing water, ice, or loose gravel.
- **Traffic mix.** Pedestrians (adult, child, mobility-impaired,
  pets-on-leash), cyclists / e-scooters ≤ 15 km/h, other fleet
  pods with V2V. No passenger cars; maintenance vehicles are
  Area-2 triggers.
- **Time-of-day.** 07:00–19:00 local; shift windows pinned in the
  dispatch calendar.
- **Communications.** LTE 4G ≥ −100 dBm on 95 % of the polygon;
  dead-zone list is a map overlay. Remote-operator SLA: ack ≤ 15 s,
  intervention ≤ 30 s (ISO 22737 §7.3).
- **Software version.** Perception + policy builds pinned by hash
  in the OTA manifest. Any model-ID change is safety-relevant per
  ISO 21448 §10 (see §2.6).
```

Two choices in the ODD above are load-bearing and often get missed
in first drafts:

- **The speed ceiling is 20 km/h, not the ISO 22737 ceiling of
  32 km/h.** The ML engineer is free to live well under the
  regulatory ceiling; pedestrian-impact severity falls roughly as
  the square of relative speed, so lower is cheaper for the
  severity argument. The design-decision is recorded so the FS peer
  can quote it in the hazard analysis.
- **Dawn / dusk is explicitly *out* of the ODD.** This is where
  SOTIF Area 2 lives for a first-generation ML perception stack;
  the standard says to **exclude or mitigate**; we exclude. The
  gap is flagged for v2 characterisation (§2.6).

### 2.2 SOTIF triangle (known/unknown × safe/unsafe)

ISO 21448 structures the operational space as four areas on the
(known-vs-unknown) × (safe-vs-unsafe) grid. The engineering process
reshapes the grid over the life of the system.

```
                 |  SAFE                       |  UNSAFE
    -------------+-----------------------------+-----------------------------
      KNOWN      |  Area 1:                    |  Area 2:
                 |  Known-safe scenarios.      |  Known triggering
                 |  Validated behaviour.       |  conditions that cause
                 |  Characterise and cite.     |  unsafe behaviour.
                 |                             |  MITIGATE OR EXCLUDE
                 |                             |  FROM THE ODD.
    -------------+-----------------------------+-----------------------------
      UNKNOWN    |  Area 3:                    |  Area 4:
                 |  Unknown-safe scenarios.    |  Unknown-unsafe:
                 |  Safe by extrapolation /    |  what the SOTIF process
                 |  robustness argument.       |  is designed to SHRINK
                 |                             |  over time.
```

The learner's filled-in triangle for the campus delivery pod's ML
perception stack:

**Area 1 — Known-safe (characterise, cite).** Each entry has a
measured number, a dataset slice, and a CI.

- Adult pedestrian crossing perpendicular at 1–2 m/s on dry
  concrete at 400 lux, 2–10 m: detector recall ≥ 0.995 on a
  2 000-image held-out slice; precision ≥ 0.990; time-to-first-
  detection < 150 ms.
- Stationary pedestrian on known-geometry plaza: recall ≥ 0.999.
- Dog on leash < 1.5 m from handler: joint-detection precision
  ≥ 0.98 on the dog-handler slice.
- Cyclist (upright, visible helmet) on mapped bike lane: recall
  ≥ 0.99 at 0–15 m, track-continuity ≥ 0.95 over 3 s.
- Lane adherence on pre-mapped service road, no dynamic
  obstacle: cross-track p99 < 0.15 m (200-run closed-course).

**Area 2 — Known-unsafe (mitigate or exclude).** Each entry names
the trigger, the measured degradation, and whether we *exclude
from ODD* or *mitigate with a named independent mechanism*.

- **False-negative pedestrian detection under strong back-lit low
  sun.** Recall drops 0.995 → 0.72 on the back-lit slice.
  *Mitigation:* ODD excludes solar altitude < 10°; LiDAR-only
  secondary detector holds recall > 0.98 on the same slice, so
  path disagreement forces the slower trajectory.
- **Pedestrian in a wheelchair from behind at low angle.** Under-
  represented in training; recall 0.83. *Mitigation:* wheelchair-
  specific independent classifier head widens the bounding box;
  retraining tracked as v1.4.
- **Adversarial stop-sign stickers (NIST AI 100-2 physical-world
  attack, Eykholt-style patches at 1–6 m).** *Mitigation:*
  HD-map-primary architecture — perception never commands a stop
  the map does not; perception flags unknown-geometry regions.
- **Construction zone (cones + worker + partial blockage).**
  Degrades detector precision. *Mitigation:* operations flags
  construction zones as no-go overlays (ODD exclude until scouted).
- **Rainy ground reflections / puddles.** Multi-path on LiDAR.
  *Mitigation:* ODD excludes active precipitation; puddle
  classifier requests MRC on standing water.
- **Novel object on walkway (e.g. a scooter on its side).** Not
  in training distribution. *Mitigation:* OOD detector triggers
  slow-and-stop + supervisor alert.

**Area 3 — Unknown-safe (robustness argument, no measured number
by construction).** Each entry cites a *mechanism* that keeps the
scenario safe.

- Pedestrians in unfamiliar clothing patterns: physical-feature
  prior (torso geometry + feet at ground height) dominates the
  texture prior.
- Pedestrians in transient poses (bending to tie a shoe, kneeling
  to pet a dog): tracker continuity bridges the pose transition.
- Tour-group pedestrians of 5–10 moving coherently: each
  individual is independently detectable; the multi-object-
  association logic composes.

**Area 4 — Unknown-unsafe (shrink over time)**

By definition we cannot name the Area-4 scenarios. We can name the
*process* by which Area 4 shrinks:

- Shadow-mode deployment on the fleet captures real-world edge
  cases (§2.5).
- Disengagement classification: every remote-operator intervention
  is tagged with a cause (perception miss, planner timeout,
  comms loss, false alarm) so the Area-4 shrink rate is
  measurable.
- Monthly SOTIF review: operations + ML + FS peer triage the new
  intervention causes; the ones that are novel perception/planning
  misses are the new Area-2 (known-unsafe) entries. The pattern is
  "unknown-unsafe is promoted to known-unsafe is mitigated or
  excluded."
- Quarterly scenario-catalog refresh: the ISO 34502 scenario
  parameter-space is extended with new axis values discovered in
  the field (§2.5).

The target metric the program commits to is the **Area-4 shrink
rate** — the number of novel intervention causes per month,
trending toward zero. This is a programme-level number, not an
instantaneous one.

### 2.3 ASIL decomposition for ML-affected safety functions

**Caveat first.** The ML engineer does not assign ASIL. The ASIL
determination is the FS peer's responsibility and derives from the
project-level hazard analysis and risk assessment (ISO 26262 Part
3, clauses 6–7). What the ML engineer *does* provide is the list of
safety functions the ML stack affects and the ML-relevant hazard
contributions, so the FS peer can propagate the rating.

For the campus delivery pod, the ML-affected safety functions are:

| Safety function | ML contribution | Candidate ASIL (design-decision-dependent) | Mitigation path |
|---|---|---|---|
| Collision avoidance with pedestrian | Primary (ML perception) | ASIL-B or ASIL-C, depending on worst-case speed + exposure the FS peer argues | ASIL decomposition (ISO 26262 Part 9) across two independent channels; see §2.4 |
| Emergency braking on obstacle | Primary (ML perception + planner) | ASIL-B or ASIL-C | Independent safety monitor (rule-based) provides the braking decision in parallel |
| Path adherence (stay in lane / on sidewalk) | Primary (ML perception + planner) | ASIL-B | Geofence enforcement (map + GPS) bounds the ML output |
| V2V handshake with other pods | Secondary | ASIL-A | Falls to defensive driving if V2V fails |
| ODD-boundary detection | Primary (ML perception + operations layer) | ASIL-B | Deterministic rules (geofence, lux sensor, precipitation sensor) are the primary ODD path; ML is advisory |
| Perception health (sensor-fault detection) | Primary (ML perception + sensor driver) | ASIL-C (hardware fault scope, 26262) | Redundant sensors; cross-check at the fusion layer |

The numeric ASIL candidates above are **worked examples** of what
such a table *could* look like — the actual ratings for a shipped
pod are the FS peer's and depend on exposure (E), controllability
(C), and severity (S) values the programme chooses. The exercise is
*not* asking the learner to invent final numbers; it is asking the
learner to write the table structure correctly and to flag the
caveat.

**ASIL decomposition** (ISO 26262 Part 9 clause 5) is the
mechanism by which a high-ASIL safety function (say ASIL-C) can be
realised by two independent subsystems of lower ASIL (say B(C) and
A(C), where the suffix records the parent). For the pedestrian-
collision-avoidance function, the learner's slice contributes two
decomposed sub-functions:

1. **ML perception + planner path** (camera + LiDAR fused through
   a neural detector; planner outputs a stop command).
2. **Independent safety monitor path** (rule-based: radar range
   gate + ultrasonic proximity; outputs a stop command).

The two paths fuse at the actuator-command level by a logical OR:
either path's stop command engages the brake. Independence is the
key SOTIF + 26262 claim; §2.4 names the independence conditions.

### 2.4 Mitigations (perception redundancy, independent safety monitor, remote operator)

**Mitigation 1 — Sensor redundancy across modalities.** Camera
(RGB, 60 Hz, primary ML input; weak on back-lit sun / glare / wet
reflections), LiDAR (16-ch, 10 Hz; independent of camera-only
adversarial patches), radar (short-range, 20 Hz; Doppler feeds the
independent monitor), ultrasonic (8-sensor ring, 20 Hz; threshold-
based, not ML). The three ML-consumed sensors fuse at a
probabilistic layer that **reduces** confidence on disagreement
(which raises the stop probability) — not a naive weighted
average.

**Mitigation 2 — Independent safety monitor (the driving
monitor).** A rule-based stack on a separate compute domain
(automotive-grade MCU, AURIX-class per ISO 26262 hardware-metric
targets) that shares **nothing** with the ML stack: no weights
(rule-based, radar + ultrasonic + geofence), no training data (no
ML), no compute substrate (separate silicon + power rail), and no
authoring team (FS peer, not ML team). Emits `GO` / `SLOW` / `STOP`
per 10-ms cycle. `SLOW` on radar < 3 m, geofence edge < 1 m, or
lux < 150; `STOP` on radar < 1.5 m, ultrasonic bumper trigger,
ODD-boundary violation, or ML heartbeat missed > 100 ms. The
actuator-command path is a logical OR: either the ML stack or the
monitor can command a stop; neither can override the other's stop.

**Mitigation 3 — Remote-operator fallback (ISO 22737 §7, MRC /
MRM).** The LSAD must reach a **minimum-risk condition** autonomously
and let a remote operator request a **minimum-risk manoeuvre** on
demand.

- *MRM.* Roll to kerb or nearest designated stopping zone (map
  overlay carries the polygons), brakes engaged, hazards on, V2V
  beacon transmitting. Settle < 4 s on flat, < 8 s on grade.
- *MRC.* Pod stationary at a stopping zone, brakes engaged, comms
  active, supervisor alerted, awaiting operator decision.
- *Operator capabilities per ISO 22737 §7.3.* Ack ≤ 15 s (dash
  timer), view camera + LiDAR overlays ≤ 10 s after ack, issue
  one of `RESUME` (restricted to 5 km/h for 30 s), `STAY`
  (indefinite MRC while on-site responder dispatches), or `ABORT`
  (power down after confirmation). The operator never drives the
  pod step-by-step over LTE — ISO 22737 §7 is *supervision*, not
  tele-operation.

### 2.5 Scenario-based validation (ISO 34502 + OpenSCENARIO)

SOTIF rejects mileage as evidence; the standard asks for
scenario-based coverage of the ODD parameter space. ISO 34502:2022
is the scenario-categorisation framework; ASAM OpenSCENARIO is the
executable scenario description; ASAM OpenDRIVE is the road
network.

**Scenario-catalog structure (ISO 34502 §6).**

The catalog is a hierarchical set of *functional scenarios*
(verbal descriptions), *logical scenarios* (parameter-space
descriptions with ranges), and *concrete scenarios* (parameter
values picked from the ranges). For the campus pod a representative
subset:

| Catalog ID | Functional | Logical (parameters + ranges) | Concrete variants |
|---|---|---|---|
| CDP-SC-001 | Pedestrian crossing path, perpendicular | ped_velocity in [0.5, 2.0] m/s; ped_distance_at_detection in [2, 10] m; illumination in [150, 2000] lux | 48 combinations on a 2-m / 0.5-m/s / 500-lux grid |
| CDP-SC-002 | Pedestrian emerging from occlusion | occlusion_width in [0.5, 2.0] m; ped_velocity in [0.5, 3.0] m/s; pod_velocity in [5, 20] km/h | 60 combinations |
| CDP-SC-003 | Cyclist overtaking on bike lane | cyclist_speed_delta in [+1, +8] km/h; passing_side ∈ {left, right} | 16 combinations |
| CDP-SC-004 | Stop-sign with adversarial sticker (NIST AI 100-2) | patch_size in [5, 25] cm; patch_location ∈ {text, corner, both}; distance in [1, 6] m | 36 combinations; expectation: HD-map path dominates perception |
| CDP-SC-005 | Group of pedestrians crossing | group_size in [3, 10]; cross_width in [1, 4] m | 24 combinations |
| CDP-SC-006 | Dog-on-leash crossing path | leash_length in [0.5, 2.0] m; dog_size ∈ {small, medium, large} | 18 combinations |
| CDP-SC-007 | Construction-zone obstacle (worker + cones) | obstacle_offset in [0, 1.5] m into lane; cone_count in [2, 8] | ODD-exclusion test: the pod's response is to request operator, not to plan around |
| CDP-SC-008 | Loss-of-communications | LTE RSSI drop; duration in [10, 300] s | Confirms MRC behaviour per ISO 22737 §7 |
| CDP-SC-009 | ODD-boundary egress (illumination drops below 150 lux) | lux_ramp_rate in [-5, -50] lux/min | Confirms ODD monitor + MRC transition |
| CDP-SC-010 | Sensor degradation (camera lens occluded) | occlusion_fraction in [0.1, 0.9]; onset in [0, 5] s | Confirms perception-health monitor flags and reduces to SLOW/STOP |

For each concrete scenario the catalog records:

- OpenSCENARIO XOSC + OpenDRIVE XODR files pinned by hash.
- Expected outcome (pass / fail / pod requests MRC).
- Actual outcome on the current build.
- Residual-risk statement if the scenario is near a decision
  boundary.

**Execution channels.** (1) *Simulation* — every concrete
scenario at every build, pass rate ≥ 99.5 % (FS peer sets the
number; our slice records it as a design-decision input).
(2) *Closed-course* — all Area-2 scenarios plus a sampled subset
of Area-1 on a fenced pad before promotion; target 80 % of
CDP-SC-001 / 002 / 005 / 006 grid points executed physically each
release cycle. (3) *On-route shadow mode* — the new build runs in
parallel with the current build on the fleet, consuming the same
sensor data, commands logged only; divergence analysis compares
command streams. Shadow-mode is the primary SOTIF Area-4 shrink
mechanism. (4) *Field-operational testing (FOT)* — once shadow-
mode is clean, the build runs on-route with dense disengagement
logging, cause-classified, feeding back into the catalog.

**Coverage metric (ISO 34502 §7).** Report per ODD axis: illumination
150–100 000 lux on 10 bins; ped-velocity 0–3 m/s on 6; pod-velocity
5–20 km/h on 5; distance-at-detection 1–10 m on 10; weather dry
only (ODD exclusion); time-of-day 07:00–19:00 on 1-h bins. Per
bin, at least 30 passes with the current build (defensible as a
95 %-CI estimate at ~0.95 success; FS peer signs off on the
number).

### 2.6 ML-drift monitoring and incident response

NIST AI RMF structures the ongoing-monitoring story around the
*Measure* (characterise the system) and *Manage* (respond to events)
functions. The exercise maps to:

- **Measure 2.5 — Valid-and-reliable.** The system's performance
  is tracked against pre-defined validity-and-reliability targets.
  For our stack this is per-class precision / recall / miss rate on
  held-out test sets refreshed monthly, plus ODD-coverage
  dashboards that compare fleet-encountered distributions to the
  training-set distributions.
- **Manage 2.3 — Incident response.** When metrics breach, an
  incident is opened; the response playbook (fleet pause, roll-
  back, root-cause, retrain, revalidation) is executed; the
  outcome is logged for the next SOTIF review.

The learner's concrete monitoring artifact:

```markdown
# Drift and incident-response monitoring — CDP v1.3

## Measured metrics (NIST AI RMF Measure 2.5)
- **Perception.** Per-class detector recall on the frozen monthly
  eval set: pedestrian ≥ 0.995, cyclist ≥ 0.99, dog ≥ 0.98,
  static-obstacle ≥ 0.995. Precision ≥ 0.99. Detector-head
  latency p95 ≤ 120 ms, p99 ≤ 180 ms. Confidence-score KL vs
  training distribution < 0.1 per week per route segment. Back-lit
  slice false-negative-rate alarm at > 0.30.
- **ODD coverage.** Fraction of operation-minutes per ODD-axis
  bin vs training-set share; alarm when any bin is encountered
  > 2× its training share. Dawn/dusk ingress alarm at > 1 % of
  run-minutes within 30 min of the ODD time boundary.
- **Fusion disagreement.** Per-minute camera-vs-LiDAR
  disagreement rate on tracked objects; alarm at 3 σ above fleet
  baseline (sensor-cal drift or weather outlier the ODD monitor
  missed).
- **Independent-monitor activations.** Rate of monitor-commanded
  STOPs per hour per vehicle; alarm at > 50 % week-over-week.
- **Supervisor interventions.** Interventions/hour, cause mix,
  new-cause count/month (the SOTIF Area-4 shrink proxy).

## Incident-response tiers (NIST AI RMF Manage 2.3)
- **Tier 1 (silent).** One metric amber → weekly-review queue.
- **Tier 2 (elevated).** Two metrics amber 24 h or one red 1 h →
  ops + ML on-call paged, fleet speed cap dropped to 15 km/h.
- **Tier 3 (fleet pause).** Any safety-relevant metric red > 1 h,
  OR candidate near-miss, OR monitor activations > 2× baseline
  for 15 min → fleet pause; all pods command MRC; incident
  commander appointed from the on-call rotation (not the author
  of the offending change). Playbook: pull logs, compare build
  hash to pinned OTA manifest, re-run OpenSCENARIO catalog,
  decide roll-back vs hot-fix (FS peer signs), post-incident
  review within 10 business days.

## Model-change control (ISO 21448 §10)
Every model update is safety-relevant. Promote-to-fleet gate
requires: full scenario-catalog re-run at target pass rate,
shadow-mode for 2 calendar weeks per region, and sign-offs from
FS peer + ops + regulatory affairs. Rollback window: 30 days with
10-min OTA to the previous pinned build.
```

### 2.7 Decision artifact: when to pause/update the ML stack

```markdown
# Decision — CDP campus delivery pod, ML-stack lifecycle

## Pause the fleet when
1. A novel intervention cause is flagged as a candidate near-miss
   or collision in the last 24 h.
2. Monitor STOP activations rise > 2× baseline for > 15 min.
3. Confidence-score KL vs training > 0.3 in any route segment for
   > 1 h.
4. Sensor-fusion disagreement rises > 5 σ from fleet baseline for
   > 10 min.
5. Loss-of-comms exceeds SLA (> 5 % run-minutes with no LTE
   > 30 s) for 24 h.
6. A new OWASP-ML top-10 CVE lands against the stack (ML02 /
   ML06) with no training-data-provenance attestation.

## Update the ML stack only when
- SOTIF review promotes an Area-2 scenario to in-model mitigation
  (e.g. extend ODD to 60 min dusk).
- Disengagement-cause mix shows a new recurring cause the FS
  peer agrees is a model-side fix, not an operational one.
- A new NIST AI 100-2 adversarial attack targets our pipeline.
- A sensor supplier EOLs a camera / LiDAR with geometry change.

## Signatures (promote-to-fleet gate)
ML lead (catalog re-run passes) + FS peer (ASIL-decomposition
holds, ISO 26262 impact assessment) + regulatory affairs (no ODD
change, or ODD change pre-notified) + ops (14-day shadow-mode
without regression). ODD changes add the municipality / campus
ops partner (ISO 22737 §5).

## Named residual risks
- OWASP ML02 (data poisoning) — third-party labelling vendors;
  mitigated by provenance attestation and poisoned-sample
  held-out detection.
- OWASP ML06 (AI supply chain) — pre-trained weights hashed; SBOM
  for the model bundle stored with the OTA manifest.
- MITRE ATLAS physical input manipulation — adversarial patches
  on signs handled by HD-map-primary architecture; a patch that
  also deceives LiDAR geometry is on the v1.4 roadmap.
- NIST AI RMF Measure 2.7 — the ODD is the deployment envelope;
  out-of-ODD encounters invalidate the release claim.
- ISO 21448 §10 — model-ID change = safety-relevant change; the
  pipeline gates on it.
```

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `odd.md`, `sotif.md`, `asil.md`, `mitigations.md`,
   `validation.md`, `monitoring.md`, `decision.md`. Missing file =
   automatic fail.
2. **ODD axes count.** The ODD document names at least these axes:
   speed, route topology, lighting, weather, road surface, traffic
   mix, time of day, communications, software version. Missing any
   = partial credit.
3. **ODD speed-cap check.** The ODD's operational speed is **at or
   below 32 km/h** per ISO 22737 LSAD scope. Anything above fails.
   Design speeds *below* 32 km/h are fine and preferred.
4. **SOTIF four-area check.** The SOTIF document has all four
   areas named, with at least two concrete examples per area for
   Areas 1, 2, 3 (Area 4 is a *process*, not examples).
5. **Area-2 response check.** Every Area-2 entry has an explicit
   response tag: `exclude from ODD`, `mitigate with X`, or
   `operational-layer control`. No Area-2 entry is left dangling
   as "we'll figure it out."
6. **ASIL caveat check.** The ASIL document explicitly states that
   final ratings are the FS peer's decision; the tabled candidates
   are design-decision-dependent inputs. Any attempt to invent a
   final ASIL without stating this is a fail.
7. **Independent-monitor check.** The mitigations document names
   the independent safety monitor and *explicitly* lists what it
   does **not** share with the ML stack (weights, data, compute,
   team). Shared compute = not independent.
8. **ISO 22737 §7 MRC/MRM check.** The mitigations document names
   both the minimum-risk manoeuvre and the minimum-risk condition
   with a concrete settling-time number.
9. **Remote-operator scope check.** The document clarifies that
   the operator supervises, does not tele-drive at speed. This is
   the common error.
10. **Scenario-catalog scale check.** The validation document has
    at least 10 scenario rows, with logical-scenario parameter
    ranges (not just "pedestrian crosses the road").
11. **Mileage-is-not-evidence check.** The validation document
    does **not** claim raw miles as SOTIF evidence. Miles-as-
    coverage is the oldest failure in the book.
12. **OpenSCENARIO / OpenDRIVE check.** The validation document
    names the ASAM standards by name and commits to pinning the
    XOSC + XODR files by hash.
13. **Shadow-mode present.** The validation document includes
    shadow-mode as the Area-4 shrink mechanism.
14. **NIST AI RMF mapping check.** The monitoring document maps
    its metrics to Measure 2.5 and its playbook to Manage 2.3 by
    name.
15. **Model-change-control check.** The monitoring document names
    ISO 21448 clause 10 (operational phase) as the gate for model
    updates.
16. **Three-signature check in decision.md.** The decision document
    names at least ML-lead + FS peer + regulatory-affairs as the
    signature set on an update. Missing the FS peer = fail.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All seven artifacts present | ≤ 4 | 5–6 | All 7 (`odd`, `sotif`, `asil`, `mitigations`, `validation`, `monitoring`, `decision`) |
| ODD is explicit on 9 axes | ≤ 4 axes | 5–8 axes | 9+ named axes with ranges, incl. ISO 22737-compliant speed cap |
| SOTIF four-area framework | Three or fewer areas | All four areas but Area 2 has no response tags | All four areas with named examples; every Area-2 entry has `exclude` or `mitigate-with-X` response |
| ASIL caveat and decomposition | Invents final ASIL ratings | Candidates listed, caveat missing | Candidates listed, caveat explicit, decomposition path named (ISO 26262 Part 9) |
| Independent safety monitor | Not independent (shared compute or weights) | Independent in some dimensions | Independent in weights, data, compute substrate, and team |
| Sensor redundancy across modalities | Single modality | Two modalities | At least three modalities with independent failure modes (camera / LiDAR / radar) |
| ISO 22737 §7 MRC/MRM and remote-operator role | MRC/MRM missing or tele-driving at speed | One of MRC/MRM, or ambiguous operator scope | Both MRC and MRM named with timing; operator supervises only |
| Scenario catalog with ISO 34502 categorisation | Mileage-only or ≤ 5 scenarios | 6–9 scenarios without logical-parameter ranges | 10+ scenarios with functional / logical / concrete layering + OpenSCENARIO / OpenDRIVE pinning |
| Coverage metric per ODD axis | Mileage claim | Coverage per axis but no bin count | Per-bin coverage with a defensible N (≥ 30 or FS-peer-signed) |
| Shadow-mode and FOT present | Missing | One of the two | Both, with disengagement-cause classification named |
| NIST AI RMF mapping (Measure 2.5 + Manage 2.3) | Not mapped | Named without metrics | Metrics named, incident-response tier playbook present |
| Model-change control cites ISO 21448 §10 | No change control | Change control without SOTIF citation | Explicit ISO 21448 §10 reference and 4-signature gate |
| Decision artifact: when to pause / update / who signs | No decision | Decision without signatures | Named triggers (pause + update) + named signature set + residual risks |
| Only primary-source citations | Blog posts | Mixed | ISO / NIST / ASAM / SAE / OWASP / MITRE only |

**Pass threshold:** 20 / 28, with **no 0** on the "ODD axes," "SOTIF
four-area framework," "Independent safety monitor," and "Scenario
catalog" rows.

## 5. Common mistakes

- **Treating ISO 26262 and ISO 21448 as the same scope.** They are
  complementary and non-overlapping. ISO 26262 covers *faults* (the
  camera physically fails); ISO 21448 covers *performance
  limitations* (the camera works but misclassifies in back-lit
  conditions). A safety case has both; the ML engineer's slice is
  primarily 21448.
- **Writing a vague ODD ("daylight, good weather").** The ODD must
  be falsifiable at the sensor level: lux threshold, precipitation
  rate, visibility distance, route polygon by map hash, software
  version pinned. "Good weather" is not an ODD.
- **Claiming the full ISO 22737 32 km/h ceiling by default.** The
  LSAD standard caps the *regulatory* envelope at 32 km/h; the
  programme chooses an *operational* speed below that to reduce
  severity. A product-level design decision should sit well under
  the ceiling for a sidewalk-class vehicle.
- **Area-2 entries with no response tag.** Every known-unsafe
  scenario is either excluded from the ODD, mitigated in-system
  with a named mechanism, or managed by an operational layer.
  "We'll fix this in v1.4" is not a SOTIF response.
- **Confusing Area 2 (mitigate or exclude) with Area 4 (shrink).**
  Area 2 is for the scenarios you *know about*; Area 4 is the open
  set by definition. A plan that promises to "mitigate Area 4" has
  misread the standard — you cannot mitigate what you cannot name.
- **Inventing final ASIL ratings in the ML slice.** The ML engineer
  provides inputs to the FS peer's rating process; the FS peer
  owns the rating. Writing "ASIL-C" into the slice without naming
  the dependency fails the rubric.
- **An "independent" monitor that runs on the same compute.** Two
  neural nets on the same GPU, even with different weights, are
  not independent. ASIL decomposition under ISO 26262 Part 9
  requires independence in failure modes; same substrate ≠
  independent.
- **Remote tele-operation at speed instead of supervision.** ISO
  22737 §7 is about an operator who supervises the ODD boundary
  and approves MRMs — not a human driving over LTE at 20 km/h.
  This is both a regulatory misread and a latency-safety mistake
  (wireless comms cannot guarantee millisecond-latency control).
- **Mileage as SOTIF evidence.** "We ran 10 M miles" is a
  frequency claim; SOTIF asks for *coverage* claims against the
  ODD parameter axes. Raw mileage is a correlate; the scenario
  catalog is the claim.
- **Scenario catalog with no logical-parameter ranges.** A row
  that says "pedestrian crosses the road" is a functional
  scenario, not a logical one. ISO 34502 wants ranges and bins.
- **Using OpenSCENARIO without pinning the XOSC/XODR hash.**
  Scenarios drift as the simulator and map version change.
  Scenarios must be pinned by content hash in the release
  artifact, same as model weights.
- **Shadow-mode as a nice-to-have.** Shadow-mode is the primary
  mechanism by which Area 4 shrinks; without it, the SOTIF case
  has no update rate to defend. It is a requirement, not a nice-
  to-have.
- **Treating "adversarial robustness" as "we adversarially trained
  the model."** Adversarial training is against a specific threat
  model. Characterise the threat model (NIST AI 100-2), measure
  against it, state the residual risk. Our solution leans on the
  HD-map-primary architecture so the perception stack does not
  *need* to read a possibly-adversarial sign — this is a stronger
  argument than any model-training technique.
- **Ignoring the model-change-control clause of ISO 21448.**
  Clause 10 (operational phase) says any model update is a safety-
  relevant change. An OTA pipeline that promotes a new perception
  model without scenario-catalog re-validation + shadow-mode +
  signatures is non-compliant.
- **Dataset provenance missing from the OWASP ML06 story.**
  Labelling vendors, training-set sources, and pre-trained weights
  are a supply chain. Not naming them is the mistake; "we trained
  it ourselves" is not an answer.

## 6. References

- ISO 22737:2021 — LSAD systems for predefined routes. <https://www.iso.org/standard/73767.html>
- ISO 21448:2022 — Road vehicles — SOTIF. <https://www.iso.org/standard/77490.html>
- ISO 26262:2018 — Road vehicles — Functional safety (Parts 1–12). <https://www.iso.org/standard/68383.html>
- ISO 34502:2022 — Scenario-based safety evaluation framework. <https://www.iso.org/standard/78951.html>
- SAE J3016:2021 — Driving-automation taxonomy. <https://www.sae.org/standards/content/j3016_202104/>
- ASAM OpenSCENARIO. <https://www.asam.net/standards/detail/openscenario/>
- ASAM OpenDRIVE. <https://www.asam.net/standards/detail/opendrive/>
- UL 4600:2022 — Evaluation of Autonomous Products. <https://ulse.org/UL4600>
- NIST AI Risk Management Framework 1.0 (AI 100-1). <https://www.nist.gov/itl/ai-risk-management-framework>
- NIST AI 100-2 E2023 — Adversarial Machine Learning Taxonomy. <https://csrc.nist.gov/pubs/ai/100/2/e2023/final>
- OWASP Machine Learning Security Top 10. <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
- Eykholt et al. — Robust Physical-World Attacks on Deep Learning Visual Classification (CVPR 2018). <https://arxiv.org/abs/1707.08945>
