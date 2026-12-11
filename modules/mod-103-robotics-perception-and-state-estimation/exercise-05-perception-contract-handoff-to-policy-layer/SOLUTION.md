# exercise-05: Perception + State Contract Handoff to the Policy Layer — Solution

> Module: `mod-103-robotics-perception-and-state-estimation`
> Paired learning file: `lessons/mod-103-robotics-perception-and-state-estimation/exercises/exercise-05-perception-contract-handoff-to-policy-layer.md`
> Exercise type: design (versioned interface contract + review checklist)

## 1. Solution overview

This is the exercise where perception stops being an algorithms problem
and starts being an *interface* problem. The policy layer — a learned
skill network, a VLA, a planner, or a hybrid — consumes what perception
produces. If the contract between the two is loose, the whole embodied
stack becomes untestable: a policy regression could be a model change,
a sensor change, a calibration drift, or a silent schema change in the
upstream.

The exercise asks for three artefacts:

1. **A versioned perception→policy observation contract** that pins
   down what the policy can rely on.
2. **A handoff / deferral protocol** that says what happens when
   perception cannot meet the contract (degraded modes, hand-off to
   classical fallback or tele-op).
3. **A review checklist and rubric** a reviewer uses to grade a
   submitted contract.

The worked answer below:

- Builds the contract as a *schema*, not a document — because schemas
  can be checked in CI.
- Keeps the contract small enough to fit on one page and expressive
  enough that a VLA, a classical planner, and a learned residual can
  all consume it.
- Separates **invariants** (things the policy may assume always
  hold) from **advertised fields** (things the policy may use but must
  gate behind a `present` flag).
- Ties degradation signalling back to [exercise-04](../exercise-04-multi-modal-fusion-rgb-depth-imu-tactile)
  and threat signalling back to MITRE ATLAS + OWASP ML Top 10 so the
  safety case and the ML case share one vocabulary.

Two rules shape every design decision below:

- **Versioned or it is not a contract.** Every schema change bumps a
  version; policies declare which version(s) they consume.
- **The policy must be able to fail safely with only what the contract
  advertises.** If a VLA secretly relies on an unadvertised field
  (depth image, raw point cloud), that is a contract bug.

## 2. Implementation (worked answer)

### 2.1 The observation schema — `observation_v1`

```yaml
# observation_v1.schema.yaml — JSON-schema-compatible, protobuf-adjacent.
# Published on a ROS 2 topic or shared-memory channel; same fields regardless.

$id: "https://example.com/schemas/observation_v1"
schema_version: 1
description: |
  Perception + state contract delivered to the policy layer.
  Every field is either required (R) or advertised (A).

required:
  - schema_version
  - t_ref_ns
  - clock_id
  - frame_id
  - pose
  - velocity
  - modalities
  - degraded_flags
  - estimator_health

properties:

  schema_version:            { type: integer, const: 1 }               # R

  t_ref_ns:                  { type: integer, description: "Nanoseconds since epoch, clock_id defines the clock." }  # R
  clock_id:                  { enum: ["ptp", "host_monotonic", "trigger"] }  # R
  frame_id:                  { type: string, description: "Body frame (e.g., base_link)." }                          # R

  pose:                                                                 # R
    type: object
    properties:
      xyz_m:                 { type: array, items: number, minItems: 3, maxItems: 3 }
      quat_xyzw:             { type: array, items: number, minItems: 4, maxItems: 4 }
      cov_6x6:               { type: array, items: number, minItems: 36, maxItems: 36 }
      source:                { enum: ["vio", "lidar_slam", "ekf", "dead_reckon"] }
      map_frame_id:          { type: string, description: "The map frame this pose is expressed in." }

  velocity:                                                             # R
    type: object
    properties:
      lin_mps:               { type: array, items: number, minItems: 3, maxItems: 3 }
      ang_rps:               { type: array, items: number, minItems: 3, maxItems: 3 }
      cov_6x6:               { type: array, items: number, minItems: 36, maxItems: 36 }

  modalities:                                                           # R (map of A entries)
    type: object
    patternProperties:
      "^(rgb|depth|imu|tactile|lidar|audio)$":
        type: object
        required: [present, t_ns, seq, stale_ms]
        properties:
          present:           { type: boolean }
          t_ns:              { type: integer }
          seq:               { type: integer, description: "Monotonic sequence number per modality." }
          stale_ms:          { type: number, description: "t_ref_ns minus t_ns, in ms." }
          # Modality-specific advertised fields:
          contact:           { type: boolean, description: "tactile only" }
          f_n:               { type: number,  description: "tactile only, normal force in N" }
          exposure_ms:       { type: number,  description: "rgb/depth only" }
          saturated_frac:    { type: number,  description: "rgb/depth: fraction of saturated pixels" }

  scene:                                                                # A (optional)
    type: object
    description: "Semantic scene summary from upstream (detections, tracks)."
    properties:
      detections:
        type: array
        items:
          type: object
          required: [id, class, bbox_px, confidence, map_pose]
          properties:
            id:              { type: string }
            class:           { type: string }
            bbox_px:         { type: array, items: integer, minItems: 4, maxItems: 4 }
            confidence:      { type: number }
            map_pose:        { type: object, description: "SE(3) in map frame or null if un-localised" }
            attributes:      { type: object, additionalProperties: true }
      occupancy_summary:
        type: object
        description: "Summary of the local occupancy grid or voxel map; not the full map."
        properties:
          occupied_cells:    { type: integer }
          free_cells:        { type: integer }
          unknown_cells:     { type: integer }
          grid_resolution_m: { type: number }

  degraded_flags:                                                        # R (may be empty)
    type: array
    items:
      type: string
      description: "Human-readable degradation causes; stable strings from a known enum."
      examples: ["rgb_dropped_frame", "tactile_absent", "vio_lost_tracking",
                 "atlas_submap_merge_pending", "ood_detector_firing"]

  estimator_health:                                                       # R
    type: object
    required: [nees, nis, mahalanobis_last_update, consistency_ok]
    properties:
      nees:                  { type: number, description: "Normalised estimation error squared, moving-window mean." }
      nis:                   { type: number, description: "Normalised innovation squared, moving-window mean." }
      mahalanobis_last_update: { type: number }
      consistency_ok:        { type: boolean, description: "True iff NEES/NIS lie inside their expected chi-squared band." }
```

The schema is intentionally *small*: no raw images, no raw point
clouds. Those are available on a side channel for the engineers who
need them — the *policy* consumes this.

### 2.2 Invariants the policy may rely on

An invariant is a property guaranteed by *perception*, independent of
the scene. Declare these explicitly so the policy's contract is
testable:

1. **Monotone clock.** `t_ref_ns` is monotonically non-decreasing
   between messages on the same stream.
2. **Pose covariance is positive-semi-definite.** `pose.cov_6x6`
   deserialises to a symmetric PSD matrix.
3. **Frame hierarchy is stable.** `frame_id` and `pose.map_frame_id`
   change only across session boundaries, and a session boundary is
   advertised via `degraded_flags: ["session_reset"]`.
4. **Freshness bound.** For each present modality,
   `stale_ms <= stale_budget[modality]`; see §2.5.
5. **Covariance reflects reality.** `estimator_health.consistency_ok`
   is true. If false, the pose covariance may be mis-sized; the
   policy must gate on this bit.
6. **No silent degradation.** Any failure mode has a corresponding
   string in `degraded_flags` from a known enum. New strings require
   a schema version bump.

If invariant 1–3 or 6 is ever violated, perception must emit an
`observation_v1` with `degraded_flags: ["invariant_violation"]`
*before* the invariant is broken; the policy's handling of that flag
is the next section.

### 2.3 Handoff / deferral protocol (perception → policy → classical)

```mermaid
flowchart LR
  P["Perception front-end"] -->|observation_v1| POL["Policy layer"]
  P -->|degraded_flags| ARB["Fallback arbiter"]
  POL --> ARB
  ARB -->|nominal| CTRL["Learned low-level policy"]
  ARB -->|cautious| CTRL_C["Classical planner + control"]
  ARB -->|handoff| TOP["Tele-op"]
  ARB -->|stop| STOP["Safety-rated stop"]
```

The fallback arbiter (owned by RMLE + safety engineering, as scoped in
`mod-101/exercise-01`) consumes `observation_v1` and decides *which
consumer runs*. Three transitions are mandatory:

| From | To | Trigger |
|---|---|---|
| nominal | cautious | `estimator_health.consistency_ok == false` OR `degraded_flags` contains any of `{"rgb_dropped_frame", "depth_absent", "vio_lost_tracking"}` |
| cautious | handoff | Any modality reports `stale_ms > handoff_budget` OR `degraded_flags` contains `"ood_detector_firing"` (MITRE ATLAS mapping on record) |
| any | stop | `"invariant_violation"` OR `"tactile_absent_during_contact"` OR safety-rated input breaks |

No transition up (toward "nominal") is allowed on a *single* good
observation — require `N` consecutive good observations (default
`N = 20` at 20 Hz, i.e. 1 s of stability). This is the standard
hysteresis pattern that prevents chattering on noisy inputs.

### 2.4 Threat + OOD surfacing

The policy cannot invent threat detection; perception must surface it
on the shared channel. Two concrete signals the schema supports today:

- `degraded_flags: ["ood_detector_firing"]` — the perception
  front-end's OOD or uncertainty monitor has flagged the input as
  out-of-distribution. Record the MITRE ATLAS technique ID
  (e.g., evasion / physical adversarial patch) and OWASP ML Top 10
  category in the detector's own telemetry; the flag's job on the
  policy channel is only to say "something is off — do not trust the
  scene fields".
- `degraded_flags: ["sensor_spoof_suspected"]` — the perception
  front-end has independent consistency checks (e.g., GPS vs. VIO vs.
  wheel odometry) that disagree beyond their modelled covariance.
  OWASP ML Top 10 and ATLAS both treat this family of threats; map in
  the telemetry layer, not in the schema.

### 2.5 Freshness and health budgets (fill in on-rig)

| Modality | `stale_budget_ms` (nominal) | `handoff_budget_ms` | Notes |
|---|---|---|---|
| imu | 10 | 50 | Highest-rate; a dropped IMU window is near-fatal |
| rgb | 60 | 200 | Policies that look at the image must have a fresh frame |
| depth | 80 | 200 | Lags RGB on most consumer rigs |
| tactile | 20 | 60 | Required for contact-phase skills |
| lidar | 120 | 400 | Rotational LiDAR is inherently low-rate |

| Health signal | Nominal band | Trigger |
|---|---|---|
| `nees` | 0.5 – 3× state dimension | out-of-band → `consistency_ok = false` |
| `nis` | within 95 % chi-squared band for $m = $ meas. dim. | out-of-band → `consistency_ok = false` |

See [exercise-04](../exercise-04-multi-modal-fusion-rgb-depth-imu-tactile)
for how the per-modality freshness is produced.

### 2.6 Review checklist (print this and walk it on a submission)

- [ ] Schema has a `schema_version` field that is a literal integer.
- [ ] Every required field is listed under `required:`.
- [ ] Every modality the robot actually has is in `modalities`.
- [ ] `degraded_flags` enumerates values from a **named** enum; new
      values require a version bump.
- [ ] `estimator_health` includes NEES, NIS, Mahalanobis of last
      update, and a single `consistency_ok` bit.
- [ ] Policy-layer tests gate on `consistency_ok`, not on NEES/NIS
      directly (keep thresholds in perception).
- [ ] All transitions in §2.3 are implemented and unit-tested.
- [ ] Hysteresis on the "up" transition is implemented.
- [ ] The schema is checked in CI against a sample message and the
      actual node publishing the message.
- [ ] A contract test in CI replays a known bag and asserts that no
      unknown `degraded_flags` strings appear.
- [ ] A regression test publishes an invalid message and confirms the
      consumer rejects it rather than crashing.
- [ ] Deprecation story: adding `schema_version: 2` is documented and
      policies declare the set of versions they consume.

### 2.7 Required artifact: submission package

1. The `observation_v1.schema.yaml` (or protobuf equivalent) committed
   under `interfaces/`.
2. A `freshness_budgets.yaml` filled in for your rig.
3. A one-page `handoff_policy.md` with the three transitions and
   hysteresis values.
4. A CI job that:
   - Validates a sample message against the schema.
   - Runs a short replay and asserts no unknown `degraded_flags`.
   - Fails the build if the schema changes without a version bump.
5. A mapping document (half page) from each `degraded_flags` string
   to a MITRE ATLAS technique ID and/or OWASP ML Top 10 category
   when applicable.

## 3. Validation steps

1. **Schema validates.** `jsonschema -i sample_message.json
   observation_v1.schema.yaml` (or protobuf verifier equivalent)
   passes on a positive example and fails on each negative example
   (missing field, wrong type, matrix size mismatch).
2. **Consumer tolerance.** A dummy policy consumer must accept an
   observation with the optional `scene` field absent *and* with
   extra unknown modalities present (forward-compatibility smoke
   test).
3. **Replay invariants.** Record a bag of real `observation_v1`
   messages; a CI script asserts every message satisfies the
   invariants in §2.2. A violation blocks the merge.
4. **Transition tests.** A unit test drives the arbiter through each
   of the three transitions by synthesising observations with the
   relevant `degraded_flags` set. Assert correct target state and
   that the "up" transition requires `N` consecutive good samples.
5. **Threat-tag mapping.** For each `degraded_flags` string in the
   enum, assert the mapping document names at least one of (ATLAS
   technique ID, OWASP ML Top 10 category, or "no mapping" with
   justification).
6. **Version bump test.** Introduce a new `degraded_flags` string on
   a branch; CI must fail with "schema change without version bump".
   This test is the whole point of the versioning rule.
7. **Negative: invariant violation.** Publish one message with
   `t_ref_ns` smaller than the previous one; the consumer must drop
   the message and raise a monitoring signal, not crash.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Schema is machine-checkable (JSON Schema / protobuf) | Prose only | Schema given but not validated in CI | Schema + CI validator on sample messages |
| `schema_version` is a required literal and policies declare what they consume | No versioning | Version present but unused | Version present and consumers gate on it |
| Pose + covariance + source are on the required path | Pose only | Pose + covariance | Pose + covariance + `source` + `map_frame_id` |
| Per-modality `present` + `t_ns` + `seq` + `stale_ms` | Collapsed to one timestamp | Partial per-modality fields | All four fields per modality, plus contact/exposure/saturation where relevant |
| `estimator_health` includes NEES, NIS, and `consistency_ok` | Absent | One of the three | All three, with a single gate bit `consistency_ok` |
| `degraded_flags` is an enumerated list with CI check on new values | Unbounded strings | Enum but no CI check | Enum + CI check that fails on undocumented strings |
| Three-state fallback arbiter with hysteresis | Absent | Transitions listed, no hysteresis | Transitions implemented, hysteresis `N` consecutive good |
| Threat-tag mapping to ATLAS + OWASP ML Top 10 | Absent | One framework | Both frameworks + per-flag mapping doc |

**Pass threshold:** 12 / 16 and no 0 on the schema-is-machine-checkable
row or the `degraded_flags` enum row.

## 5. Common mistakes

- **Treating the interface as a doc.** A Markdown description is not
  a contract. The schema must be checked in CI, or the policy and
  perception will drift silently.
- **One timestamp per observation.** Collapsing to a single
  `t_ref_ns` without per-modality `stale_ms` makes degradation
  invisible to the policy. Keep per-modality freshness.
- **Covariance without a `consistency_ok` gate.** A policy that
  blindly uses the covariance matrix will scale badly when the
  filter is overconfident or underconfident. The single bit
  `consistency_ok` is the correct interface — thresholds live in
  perception where NEES / NIS are defined.
- **Unbounded `degraded_flags` strings.** Free-text flags look
  flexible and are untestable in CI. Enumerate; new values force a
  schema bump.
- **No hysteresis on upward transitions.** The arbiter chatters on
  noisy inputs; the policy sees a flapping state and makes
  inconsistent decisions. Require $N$ consecutive good observations
  before promoting state.
- **"Silent" invariant violations.** Dropping a monotone-clock
  violation without surfacing it on the policy stream is the
  highest-cost failure mode in the system — it is indistinguishable
  from a latent policy bug for weeks. Always surface via
  `degraded_flags`.
- **Policy consuming side-channel data.** If the VLA secretly reads
  the raw depth topic because the contract did not expose enough
  structure, the whole versioning story is void. During review, run
  `ss -tnp` or the DDS discovery dump and verify the policy node is
  only subscribed to the advertised topics.
- **Lumping threat flags with health flags.** OOD and spoof flags
  change the trust model, not just the accuracy; the fallback
  arbiter must treat them separately from "stale frame". Keep them
  in the same list but map them differently to transitions.
- **Policy that cannot fail safely with only what the contract
  advertises.** The ultimate contract test: unplug any single
  modality at runtime and verify the system reaches a safe state
  using only `observation_v1` fields. If it cannot, the contract is
  under-specified.

## 6. References

- NIST, *AI Risk Management Framework (AI RMF 1.0)*. The *Govern /
  Map / Measure / Manage* functions each map onto parts of this
  contract: schema versioning is Govern; invariants are Map;
  estimator health is Measure; the fallback arbiter is Manage.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10. Perception is the ML
  system's attack surface for sensor-spoofing and data-poisoning
  categories; the `degraded_flags` mapping names the relevant
  categories per flag.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. Adversarial techniques against perception models
  (evasion, physical patches, prompt injection via scene text) must
  be surfaced via `ood_detector_firing` and tagged with ATLAS IDs in
  telemetry.
  <https://atlas.mitre.org/>
- Bar-Shalom, Y., Li, X. R., Kirubarajan, T. *Estimation with
  Applications to Tracking and Navigation*, Wiley. Standard
  reference for NEES / NIS consistency diagnostics used in
  `estimator_health`.
  <https://www.wiley.com/en-us/9780471416555>
- ROS 2 QoS and interface best-practices documentation.
  <https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html>
- JSON Schema specification (used in the schema above).
  <https://json-schema.org/specification.html>
- Protocol Buffers (acceptable alternative schema representation).
  <https://protobuf.dev/>
