# exercise-04: Tactile-Guided Manipulation at Working Depth — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-04-tactile-guided-manipulation-working-depth.md`
> Exercise type: structured literature read + sensor-stack decision + integration sketch with rubric

## 1. Solution overview

A manipulation stack that can only see is a manipulation stack
that drops things. Once contact is made, the camera is occluded
by the gripper itself, depth sensors stop updating at the
sub-millimetre scale that matters for slip / shear, and the
*only* signal that reflects the actual object–finger interface is
tactile. The exercise asks the learner to build fluency in the
practitioner stack of tactile sensors (vision-based and otherwise),
tactile-feature extractors, and tactile-conditioned policies —
and to produce a decision artifact for a specific manipulation
task.

Deliverables the learner commits:

1. A **sensor comparison matrix** (`sensors.md`) over the four
   practitioner-relevant tactile sensor families — DIGIT,
   GelSight, TacTip, BioTac — covering sensing modality,
   resolution, control-loop latency, open-source status, and
   known failure modes.
2. A **feature-extractor + dataset matrix** (`features.md`)
   covering the tactile representation choices (raw image,
   force / torque normal map, marker-displacement field, learned
   embedding) and the public datasets available for training
   them.
3. An **integration sketch** (`integration.md`) showing how a
   tactile stream enters an existing visuomotor policy: ROS 2
   topic layout, synchronization with the camera stream, and
   failure-mode handling (sensor drop-out, bias drift).
4. A **decision artifact** (`decision.md`) selecting a sensor +
   feature-extractor + integration pattern for a defined task.

The grader cares about four things:

1. **Fluency with the sensor-modality trade-off.** Vision-based
   gel sensors give high spatial resolution and are cheap but
   have calibration drift; capacitive / force-torque sensors give
   fast force readings but low spatial resolution. The learner
   must name both axes and pick a sensor against them.
2. **Primary-source grounding.** Every claim cites the sensor's
   introducing paper or the official project page, not a blog
   post.
3. **Realistic integration.** The ROS 2 topic layout is
   well-formed, with explicit QoS choices and synchronization
   policies.
4. **Honest limitations.** Tactile is still a long-tail research
   area; the decision artifact must name at least two risks
   (calibration drift, sim-to-real gap) and tie them to OWASP /
   NIST rows.

Normative references drawn on below:

- **Lambeta et al. — DIGIT: A Novel Design for a Low-Cost
  Compact High-Resolution Tactile Sensor with Application to
  In-Hand Manipulation (IEEE RA-L 2020).** The DIGIT paper.
  <https://arxiv.org/abs/2005.14679>
- **Suresh et al. and the FAIR tactile stack.** DIGIT reference
  implementation and open-source hardware.
  <https://digit.ml/>
- **Yuan et al. — GelSight: High-Resolution Robot Tactile
  Sensors for Estimating Geometry and Force (Sensors 2017).**
  The GelSight paper.
  <https://www.mdpi.com/1424-8220/17/12/2762>
  <!-- needs-research: confirm the Sensors 2017 DOI is the
       canonical GelSight reference the learner should cite --\>
- **Wang et al. — GelSight Wedge: Measuring High-Resolution
  3D Contact Geometry with a Compact Robot Finger (ICRA 2021).**
  The compact-finger GelSight extension.
  <https://arxiv.org/abs/2106.08851>
- **Ward-Cherrier et al. — The TacTip Family: Soft Optical
  Tactile Sensors with 3D-Printed Biomimetic Morphologies
  (Soft Robotics 2018).** TacTip.
  <https://doi.org/10.1089/soro.2017.0052>
- **Fishel & Loeb — BioTac SP.** The capacitive multi-modal
  tactile sensor from SynTouch (now 3M).
  <!-- needs-research: primary paper for the current BioTac SP
       generation; confirm Fishel & Loeb 2012 is still the right
       citation for the "modern" BioTac --\>
- **Suresh et al. — Tactile SLAM: Real-Time Inference of Shape
  and Pose from Planar Pushing (ICRA 2021).** Reference for a
  tactile feature pipeline.
  <https://arxiv.org/abs/2011.07044>
- **PyTouch / `facebookresearch/pytouch`.** FAIR's open-source
  tactile-feature extractor library.
  <https://github.com/facebookresearch/pytouch>
- **TACTO / `facebookresearch/tacto`.** FAIR's tactile-sensor
  simulator for DIGIT-style sensors.
  <https://github.com/facebookresearch/tacto>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterization
  of a tactile training distribution and the gap to deployment
  conditions.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** The tactile dataset
  and the trained encoder are supply-chain surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Mapping of adversarial inputs (sticker /
  thermal grease on the gel) for a tactile sensor.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Sensor comparison matrix — `sensors.md`

| Axis | DIGIT (FAIR) | GelSight (MIT family) | TacTip (Bristol) | BioTac SP (SynTouch / 3M) |
|---|---|---|---|---|
| Sensing modality | Optical: camera inside the finger images a gel surface deformed by contact | Optical: same operating principle as DIGIT; family of gels and finger shapes | Optical: camera images a pin array printed on the inside of a biomimetic gel | Multi-modal: fluid-pressure (force), electrode array (contact location), thermal, vibration |
| Resolution (spatial) | High (~15-30 taxels equiv via CNN on 320 × 240 image); exact figure in Lambeta et al. §III | Very high (full image, tens of thousands of pixels) | Moderate — bounded by the number of pins (~127 in the biomimetic design) | Low spatial resolution; 19 electrodes per fingertip |
| Resolution (force) | Normal-force resolution obtained post-hoc from image deformation; not natively calibrated to Newtons | Calibrated normal/shear via marker tracking | Marker-array displacement; force derived from an inverse model | Direct fluid-pressure reading, calibrated to Newtons |
| Bandwidth | Camera frame rate (~30-60 Hz) | Camera frame rate (~30-60 Hz) | Camera frame rate (~30-60 Hz) | ~100 Hz (pressure); much higher (kHz) for vibration channel |
| Latency to policy | Image capture + ROS 2 transport + encoder forward pass; typical ~30-60 ms end-to-end on an NX | Same as DIGIT in order of magnitude | Same | Much lower (small vector per cycle); typical ~10 ms |
| Open-source status | Hardware + firmware + CAD released; software via FAIR | Hardware CAD released by MIT; several variants published (Wedge, Mini) | Hardware CAD released by Bristol | Proprietary; must be purchased |
| Cost (rough) | ~$15 in BoM per finger (Lambeta et al. §I) | Low-to-moderate (open CAD, ~$100-500 in parts, varies) | Low (open CAD) | High (hundreds of dollars per finger from vendor) |
| Simulator support | TACTO (`facebookresearch/tacto`) — contact-image simulation | Various; see MIT releases | Publications on sim-to-real with TacTip; per-paper | None open-source at this level |
| Known failure modes | Gel wear; lighting drift; thermal expansion of the gel | Gel wear; markers drift; thermal expansion | Pin wear; marker misdetection; gel-stiffness ageing | Fluid leak over time; expensive to replace |
| License / vendor | FAIR / Meta — hardware open-source; tools MIT-licensed | MIT — mostly CC-BY or MIT-like | Bristol — mostly academic licence; see per-paper SI | Vendor (3M SynTouch) — proprietary |

Rubric rows for the matrix:

- **Modality row distinguishes optical-gel (DIGIT/GelSight/TacTip)
  from multi-modal fluid/electrode (BioTac).**
- **Bandwidth row distinguishes "camera-limited" from
  "sensor-limited."**
- **Open-source + licence row is populated.**
- **Any number that cannot be pulled directly from a cited paper
  is marked `<!-- needs-research: ... -->`.**

### 2.2 Feature extractor + datasets — `features.md`

| Feature family | What it emits | Training requirement | Representative dataset / code |
|---|---|---|---|
| Raw gel image | (H, W, 3) image per time step; downstream policy learns from pixels | None at feature stage | Any DIGIT / GelSight capture from the teleoperation rig |
| Force-normal map | Per-pixel (fx, fy, fz) field from gel deformation | Needs calibration data: known force applied, known gel deformation | PyTouch / `pytouch.normal_force` module |
| Marker-displacement field | 2D displacement vector per marker; sparse | Needs a non-contact reference image and marker tracker | PyTouch / `pytouch.markers` |
| Learned embedding (contrastive or masked) | Fixed-dim vector per time step | Needs a large tactile dataset; representative: SSL on video of gel streams | T3 / tactile-SSL projects; <!-- needs-research: cite the T3 tactile-SSL paper if the learner uses it; otherwise document local SSL recipe --> |
| Discrete contact / no-contact | 1-bit per time step | Threshold on a force channel | PyTouch / `pytouch.contact_area` |
| Slip detector | Binary per time step | Needs labelled slip events (teleop replays with annotation) | Typically bespoke per rig; TACTO can generate synthetic slip events |

Datasets of note (cite the primary release in each case):

- **DIGIT Open Dataset** — small object-contact dataset released
  with the DIGIT paper. Confirm licence and version before use.
  <!-- needs-research: current DIGIT dataset download link --\>
- **TACTO-generated synthetic contact** — unlimited synthetic
  contact images conditioned on object mesh + press pose; use
  for pretraining the raw-pixel encoder.
- **Public contact-rich teleoperation datasets** — e.g.
  task-specific datasets accompanying imitation-learning papers
  that use DIGIT or GelSight; the learner must cite the specific
  dataset.

### 2.3 Integration sketch — `integration.md`

```markdown
# Tactile integration — ROS 2 topic layout + policy interface

## Hardware stream
- Sensor: 2 × DIGIT (one per finger), 1 × RGB-D camera
  (workspace).
- DIGIT drivers publish the camera image on
  `/digit/left/image_raw`, `/digit/right/image_raw` at 60 Hz.
- RGB-D publishes `/camera/color/image_raw` at 30 Hz and
  `/camera/depth/image_rect_raw` at 30 Hz.
- Robot proprio on `/joint_states` at 1 kHz.

## Synchronization
- Use `message_filters.ApproximateTimeSynchronizer` across:
  (left DIGIT, right DIGIT, RGB, depth, proprio).
- Slop = 1 / (2 × min topic rate) = 1 / (2 × 30) ≈ 17 ms.
- QoS: SensorData for all image streams (BEST_EFFORT, depth 5);
  RELIABLE for proprio and policy actions.

## Policy interface
- Policy consumes:
    (t, obs_rgb, obs_depth, obs_digit_left, obs_digit_right,
     obs_proprio, obs_proprio_vel)
  where each `obs_digit_*` is the raw (H, W, 3) image OR the
  precomputed feature vector depending on the policy design.
- Policy emits an action chunk on `/robot/action_chunk`; the
  controller executes a prefix with temporal ensembling.

## Failure-mode handling
- Sensor drop-out: if a DIGIT stream stalls for > 100 ms, the
  policy MUST (a) log the event, (b) refuse to issue a new
  action if the current task is in a "closed-loop tactile"
  phase (as tagged in the task state machine), and (c) fall
  back to a safe-stop.
- Bias drift: before each pick, the policy computes a 10-frame
  running mean on each DIGIT with the fingers open; this is the
  per-session no-contact baseline. All downstream features are
  computed relative to that baseline.
- Gel wear: a daily calibration routine presses each DIGIT
  against a known reference surface and logs the RMSE against a
  stored reference image; RMSE above threshold fails the pre-op
  check.

## Logging + provenance
- Every rollout records raw DIGIT video + policy action chunk +
  proprio to an immutable bucket.
- Per episode, record the DIGIT firmware version and a
  per-session calibration hash — these are the two things that
  silently change between runs.
```

### 2.4 Decision artifact — `decision.md`

```markdown
# Which tactile stack for <task>?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal, requires engineering + supply-chain sign-off

## Context
- Task: <define — cable routing? berry picking? assembly
  insertion?>.
- Required bandwidth: <how fast must the policy react to
  slip?>.
- Required spatial resolution: <mm-scale contact patch?>.
- Rig: <arm + gripper model>.
- Budget per finger: <USD>.
- Deployment footprint: <lab / factory / outdoor>.

## Three options

### Option A — DIGIT + raw-pixel policy (optical, simplest)
- Pros: Cheap (~$15 BoM); open hardware; TACTO simulator
  available; PyTouch library for features.
- Cons: Latency bounded by camera frame rate; requires the
  policy to learn its own features; no calibrated force.

### Option B — GelSight variant + explicit force field
- Pros: High-resolution calibrated 3D contact; well-studied
  academic baseline.
- Cons: Finger geometry is often larger than DIGIT; calibration
  pipeline is non-trivial; many different variants to choose
  from.

### Option C — BioTac SP + direct force vector
- Pros: Fastest force signal (kHz vibration channel is unique
  among the four); robust to lighting.
- Cons: Proprietary; expensive; no open simulator; vendor
  dependency is an OWASP ML06 (supply-chain) risk.

## Recommendation
Pick **Option X** because: <three sentences tying bandwidth,
spatial resolution, budget, and open-source posture to the
choice>.

## Named risks
- NIST AI RMF Measure 2.7: training distribution of tactile
  images is a function of the specific DIGIT units in the lab;
  swapping a DIGIT may cause silent regression. Mitigate with
  per-unit calibration hash logged per episode.
- NIST AI RMF Measure 2.11: tactile encoders trained on short
  object sets do not generalize to new materials (e.g.,
  cloth vs. plastic). Mitigate with explicit material-level
  test splits.
- OWASP ML02: a tactile dataset is a small, bespoke corpus;
  poisoning risk is a malicious demonstrator injecting biased
  episodes. Mitigate with per-demonstrator signing.
- OWASP ML06: BioTac depends on a single vendor; the risk here
  is supply discontinuity, not malware.
- MITRE ATLAS — Evasion: a sticker or thermal-grease smear on
  the gel can confuse a vision-based tactile sensor at test
  time. Mitigate with a per-session calibration check.
```

## 3. Validation steps

1. **File inventory.** `sensors.md`, `features.md`,
   `integration.md`, `decision.md`. All four required.
2. **Modality-row check.** The sensors matrix must distinguish
   optical-gel from multi-modal BioTac. A matrix that treats
   them as the same modality is an automatic 0 on this row.
3. **Feature-table check.** The features matrix must include at
   least four of: raw image, force-normal map, marker
   displacement, contact binary, slip binary, learned embedding.
4. **ROS 2 integration check.** The integration sketch must
   include an explicit QoS choice, an explicit slop value for
   synchronization, and a drop-out fallback behaviour.
5. **Calibration-drift check.** The integration sketch names a
   per-session no-contact baseline and a daily calibration
   routine.
6. **Decision-memo check.** The decision picks one option, ties
   it to the stated task, and names at least two risks with
   OWASP / NIST row numbers.
7. **`needs-research` markers check.** Every number the learner
   could not verify from the cited source is marked; no silent
   fabrication.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All four artifacts present | ≤ 2 | 3 | All 4 |
| Sensor matrix distinguishes optical-gel vs. multi-modal (BioTac) | Collapsed | Partially distinct | Clear separation with modality + bandwidth rows |
| Feature matrix covers ≥ 4 extractor families | ≤ 2 | 3 | ≥ 4 |
| ROS 2 integration includes QoS + sync slop + drop-out fallback | Missing | Partial | All three present |
| Calibration (per-session + daily) is documented | Missing | Mentioned without detail | Both routines specified with triggers |
| Decision memo picks one option + ≥ 2 risks mapped to OWASP / NIST / ATLAS | No decision | Decision without risks | Full memo |
| Primary-source citations only | Blog posts present | Mixed | Only papers + official project sites |
| `needs-research` used for unverifiable numbers | Hallucinated numbers | Mixed | Every unverifiable claim marked |

**Pass threshold:** 11 / 16, with **no 0** on the "sensor
modality" and "ROS 2 integration" rows.

## 5. Common mistakes

- **Treating DIGIT and GelSight as the same product.** They
  share an operating principle but differ in finger geometry,
  gel chemistry, and release licence. Cite them separately.
- **Confusing BioTac with the optical gel family.** BioTac is
  fluid-pressure + electrodes; it is categorically a different
  sensor.
- **Omitting calibration drift.** A tactile stack that does not
  recalibrate daily will fail silently; this is the single
  biggest reason tactile-conditioned policies regress in
  production.
- **Treating "image per frame" as the policy input.** The
  encoder choice (raw vs. feature) is a first-class design
  decision and must appear in the features matrix and the
  integration sketch.
- **Ignoring QoS.** ROS 2's default QoS is RELIABLE with KEEP_LAST
  depth 10 — fine for `/joint_states`, wrong for high-rate
  image streams because it can block the publisher. Use
  SensorData QoS for all image topics.
- **Claiming kHz tactile bandwidth with an optical sensor.** The
  camera frame rate caps the bandwidth of DIGIT / GelSight /
  TacTip; only BioTac's vibration channel exceeds this.
- **Over-crediting simulator transfer.** TACTO produces useful
  pretraining data, but tactile sim-to-real has a known gap; a
  policy trained only in sim is not production-ready.
- **Omitting licence.** BioTac is proprietary and cannot be
  casually integrated into an open stack; the decision artifact
  must name the supply-chain risk.
- **No `needs-research` markers.** If every number is quoted
  confidently, the grader will assume fabrication.
- **Treating slip as a single number.** Slip detection is
  typically a learned binary; the dataset for it needs explicit
  labelling, not a threshold on the force channel.

## 6. References

- Lambeta et al. — DIGIT (IEEE RA-L 2020).
  <https://arxiv.org/abs/2005.14679>
- DIGIT project page. <https://digit.ml/>
- Yuan et al. — GelSight (Sensors 2017).
  <https://www.mdpi.com/1424-8220/17/12/2762>
- Wang et al. — GelSight Wedge (ICRA 2021).
  <https://arxiv.org/abs/2106.08851>
- Ward-Cherrier et al. — TacTip (Soft Robotics 2018).
  <https://doi.org/10.1089/soro.2017.0052>
- Suresh et al. — Tactile SLAM (ICRA 2021).
  <https://arxiv.org/abs/2011.07044>
- `facebookresearch/pytouch`.
  <https://github.com/facebookresearch/pytouch>
- `facebookresearch/tacto`.
  <https://github.com/facebookresearch/tacto>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
