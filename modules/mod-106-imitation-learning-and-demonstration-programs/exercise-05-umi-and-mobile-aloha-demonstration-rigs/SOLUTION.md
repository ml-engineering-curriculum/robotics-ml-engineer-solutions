# exercise-05: UMI and Mobile ALOHA Demonstration Rigs — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-05-umi-and-mobile-aloha-demonstration-rigs.md`
> Exercise type: design comparison (rig selection + protocol) with grading rubric

## 1. Solution overview

Teleoperation is the dominant source of imitation-learning data in
2024–2026. The two reference open rigs that practitioners weigh are:

- **UMI (Universal Manipulation Interface)** — a hand-held
  gripper-plus-GoPro apparatus that lets a human collect policy-ready
  demonstrations *without a robot in the loop*. The rig records
  stereo visual-inertial pose + gripper width + sound at ~59 fps; the
  recorded trajectories are then retargeted to a robot arm offline.
- **Mobile ALOHA** — an all-in-one teleoperated mobile manipulator
  built on the ALOHA bimanual arm pair, now mounted on an AgileX
  Tracer mobile base with leader arms rigidly attached so the
  operator walks with the robot and teleoperates the arms in real
  time.

They occupy opposite corners of a design matrix. UMI is cheap, fast,
embodiment-flexible, and asynchronous (no robot at collection time).
Mobile ALOHA is expensive, same-embodiment, and real-time (every
episode is one robot-session). The practitioner has to pick the one
that matches the task family, the operator roster, and the budget.

This exercise asks the learner to produce **a rig-selection memo for
one concrete program**, plus a per-rig collection protocol and a data
format spec. Deliverables:

1. A rig-selection matrix comparing UMI and Mobile ALOHA against the
   program's task family, budget, and embodiment constraints.
2. A chosen-rig collection protocol: who, where, how, what's logged,
   what's QA'd.
3. A data format spec matching the chosen rig to a downstream
   imitation-learning dataset format (LeRobot by default — see
   Exercise 07).
4. A governance appendix covering operator safety (Mobile ALOHA) and
   embodiment-retargeting risk (UMI).

The grader cares about four things:

1. **The matrix cells are populated with evidence, not opinion.**
   Each pro/con is tied to the published rig description or to an
   explicit assumption called out as "assumption, not confirmed".
2. **The choice is defended with a clear criterion.** "We chose UMI
   because the task family is embodiment-portable and the operator
   roster can't be onsite" — not "UMI felt right".
3. **The protocol is executable.** Hours per session, operator
   onboarding, calibration, scene definition, QA loop.
4. **The data format is bridged to a downstream trainer.** Either a
   LeRobotDataset recipe (preferred) or a documented alternative with
   justified columns.

The example program used throughout is **"shelf tidy-up in a retail
back room"** — a long-horizon mobile task (navigate to the shelf,
pick items, place in a bin) that the two rigs handle very
differently. This is the right vehicle to stress the matrix.

Normative references drawn on below:

- **Chi et al. — Universal Manipulation Interface: In-The-Wild Robot
  Teaching Without In-The-Wild Robots (RSS 2024).** The UMI paper;
  defines the hardware, the firmware, and the retargeting pipeline.
  <https://arxiv.org/abs/2402.10329>
- **UMI project page.** Reference for the published hardware BOM
  and software stack. <https://umi-gripper.github.io/>
- **Fu, Zhao, Finn — Mobile ALOHA: Learning Bimanual Mobile
  Manipulation with Low-Cost Whole-Body Teleoperation
  (CoRL 2024).** The paper. <https://arxiv.org/abs/2401.02117>
- **Mobile ALOHA project page.** Reference for hardware and demo
  videos. <https://mobile-aloha.github.io/>
- **LeRobot dataset format.** The downstream dataset spec used in
  Exercise 07 of this module.
  <https://github.com/huggingface/lerobot>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** Governance
  framework applied in Section 2.5.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning / ML05 Model Theft.**
  Operator + rig as trusted-input channels; mitigations in
  Section 2.5. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing for retargeted vs
  same-embodiment data. <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 Rig-selection matrix

| Dimension | UMI | Mobile ALOHA |
|---|---|---|
| Collection throughput (episodes/operator/hour) | ~20–40 (hand-held, no robot wait time) | ~8–15 (bounded by robot reset + teleop) |
| Hardware cost per rig | ~USD 400 (GoPro + 3D-printed gripper + fiducials) | ~USD 32 k (ALOHA + Tracer mobile base; per project page) |
| Operator onboarding time | ~2 h (handheld, intuitive) | ~1 day (teleop + walking synchrony) |
| Embodiment flexibility | High — same demo can retarget to multiple arms via policy input mismatch handling | None — demos are same-embodiment or not usable |
| Real-time control at collection | No (post-hoc retarget) | Yes (operator closes the loop) |
| Force/compliance in the demos | Absent at collection; approximated at retarget | Present, implicit in the teleop |
| Bimanual coordination | One hand, no shared-base coordination | Two arms + mobile base, fully coordinated |
| Mobile base / navigation data | None; UMI is hand-held | Yes, first-class |
| Visual observation | Stereo RGB from a GoPro with IMU-stabilized 6-DoF pose | 4× cameras (top, 2× wrist, overhead mobile) |
| Action label | Reconstructed 6-DoF pose + gripper width | Direct joint positions (14-D for arms + base vel) |
| Known failure modes | Retargeting error on contact-rich tasks; GoPro rolling shutter under fast motion; fiducial occlusion | Operator fatigue on long sessions; teleop latency; cabling / safety constraints |
| Operator safety risk | Low (no robot in the loop) | Medium (mobile base, cabling, teleop fatigue) |
| OWASP ML02 attack surface | Operator can forge a demo with an unaligned IMU | Operator rig is a networked station; OS integrity matters |

Chosen rig for the "shelf tidy-up" program: **Mobile ALOHA**.

Justification (the decision-forming paragraph):

> Shelf tidy-up requires the robot to navigate between the shelf and
> the bin, so demonstrations must include whole-body coordination
> between the base and the arms. UMI cannot capture base motion.
> The task is same-embodiment at deployment (we have one robot in
> the back room), and teleop fatigue is bounded by the session
> protocol in Section 2.3. The ~20 k USD rig cost amortizes over
> 18 months of continued collection. The scaling plan calls for
> 2 000 episodes, achievable at 10 eps/op-hour across 4 operators
> in ~5 weeks.

Design decisions the rubric grades:

- **Both columns populated with ≥10 rows.** A partial matrix is a
  biased choice.
- **Numbers carry a unit and a source.** "USD 32 k" references the
  Mobile ALOHA project page's hardware list; the GoPro cost
  references UMI's BOM.
- **Decision is a *paragraph*, not a vote.** The paragraph is what
  the program's governance review will quote.

### 2.2 Decision protocol — how to re-check this choice

The memo includes a one-page "when to re-visit" section:

- Re-visit if the task family grows to include an embodiment the
  program does not yet own (then UMI's retargeting flexibility
  becomes load-bearing).
- Re-visit if operator availability drops below the Mobile ALOHA
  session-cadence floor (UMI's asynchronous collection scales
  better off-hours).
- Re-visit if contact-rich tasks dominate and UMI's lack of force
  feedback produces a deployment gap too large to retarget.

The point is that rig selection is not a one-shot. Program directors
treat it as a first-order decision that is reviewed each quarter.

### 2.3 Collection protocol (Mobile ALOHA, worked)

The protocol is committed as `collection-protocol.md`. It specifies:

**Session structure**

- Operator-hours per day: 2× 90-minute sessions with 15-minute
  calibration + 60-minute collection + 15-minute debrief.
- Hard fatigue cap: 3 h of teleop per operator per day;
  automatically enforced by the session scheduler.
- Pair-up: a safety observer is present for every mobile session
  (per Mobile ALOHA hardware guidance that the operator does not
  teleop alone while the base is moving).

**Scene definition**

- 5 reference scenes, each photographed and labeled: items on
  shelf arranged per a committed scene card. Scene cards versioned
  with the dataset.
- Per-episode stochastic reset: rotate items within the scene by ±
  10 cm; swap 1 item between predefined options. Reset rules are
  explicit so eval episodes (Exercise 04) can mirror them.

**Per-session calibration**

- Calibrate leader-follower pairs at session start; log the mean
  joint-mapping error.
- Spot-check camera alignment with a 30 s reference trajectory.
- Record a reference episode (`tidy-reference`) to track operator
  drift across sessions.

**Logging schema**

Each episode is an HDF5 file with keys:

```
/observations/images/top          [T, H, W, 3]  uint8  @ 30 fps
/observations/images/left_wrist   [T, H, W, 3]  uint8  @ 30 fps
/observations/images/right_wrist  [T, H, W, 3]  uint8  @ 30 fps
/observations/images/base_front   [T, H, W, 3]  uint8  @ 30 fps
/observations/qpos                [T, 14]       float32  # 2 arms × 7 joints
/observations/base_vel            [T, 3]        float32  # lin_x, lin_y, ang_z
/action/arms                      [T, 14]       float32  # joint position targets
/action/base                      [T, 3]        float32  # commanded (lin_x, lin_y, ang_z)
```

File attributes:

```
operator_id, station_id, session_id, scene_id,
calibration_sha, dataset_version, episode_duration_s, success_label
```

A sidecar `annotation.wav` carries the operator's 5-second success
narration.

**QA loop**

- Daily: 20 % sample reviewed by a rotating labeler; flagged
  episodes quarantined.
- Weekly: `MANIFEST.sha256` published and signed; the trainer only
  consumes episodes from signed manifests (OWASP ML02 mitigation).
- Monthly: operator reference episode scored against baseline;
  operator drift above threshold triggers retraining session.

### 2.4 Data format bridge to LeRobotDataset

LeRobot (Exercise 07) uses a columnar Parquet dataset with
timestamped observations and actions. The mapping is:

| Mobile ALOHA HDF5 key | LeRobot column | Notes |
|---|---|---|
| `/observations/images/top` | `observation.image.top` | Stored as mp4 or encoded frames; LeRobot converts |
| `/observations/images/left_wrist` | `observation.image.left_wrist` | Same |
| `/observations/images/right_wrist` | `observation.image.right_wrist` | Same |
| `/observations/images/base_front` | `observation.image.base` | Same |
| `/observations/qpos` | `observation.state.arms` | Float32, [-π, π] |
| `/observations/base_vel` | `observation.state.base_vel` | Float32 m/s, rad/s |
| `/action/arms` | `action.arms` | Float32, same range as qpos |
| `/action/base` | `action.base` | Float32 |
| `attrs['operator_id']` | per-episode metadata | Used for per-operator eval splits |
| `attrs['success_label']` | per-episode metadata | Used for filtering during training |
| `attrs['calibration_sha']` | per-episode metadata | Lineage |

Design decisions:

- **Preserve operator_id as a column, not a filename.** Enables
  per-operator eval splits in a single pandas filter.
- **Store 30 fps, resample later if needed.** Original rate preserved;
  downstream training can subsample.
- **Keep base and arm action channels separate.** Prevents accidental
  concatenation into a single 17-D action when a model may only use
  one subspace.

### 2.5 Governance appendix

| RMF function | Risk | Mitigation (chosen-rig specific) |
|---|---|---|
| Map | Mobile-base motion in a shared lab is a physical-safety risk | Pair-up protocol (Section 2.3); software e-stop; cone-boundary for the collection area |
| Map | Operator teleop fatigue | 3 h/day cap, mandatory breaks, debrief at end of each session |
| Measure | Operator drift corrupts the dataset | Monthly reference episode; score published |
| Manage (ML02) | Rig is a networked station; compromise injects garbage | Station OS pinned, no third-party plug-ins, weekly image hash check |
| Manage (ML05) | Trained checkpoints exfiltrated via rig workstation | Checkpoints never stored on the rig; training offloaded to GPU hosts |
| Manage (ML09) | Teleop command stream mis-recorded due to latency spikes | Timestamps per message; dropped-frame alerts in the debrief log |
| ATLAS eval-under-shift | Policy trained on one back room may fail in another | Collection scenes include at least 2 different lighting conditions and a "stand-in" clutter set; eval reserves one scene not in training |

For a UMI-chosen program, the equivalent table would differ:
retargeting error becomes a top-tier Map/Measure item, and the
pair-up safety requirement drops, replaced by a retargeting-fidelity
audit ("compare retargeted pose on 20 demos against a same-robot
replay").

## 3. Validation steps

1. **Matrix completeness.** ≥ 10 rows in Section 2.1 populated for
   both rigs; every cell has a one-line source note.
2. **Chosen-rig justification paragraph** exists and references at
   least two rows of the matrix.
3. **Protocol numbers are internally consistent.** Operator × hours
   × sessions × throughput ≈ episode budget within ±15 %.
4. **Data schema is complete.** Every logged channel has a type,
   rate, and unit; every attribute is explained.
5. **LeRobot mapping is one-to-one.** Every HDF5 channel maps to
   exactly one LeRobot column; metadata attributes map to the
   per-episode metadata dict.
6. **Governance table has all 4 RMF functions** and at least 1
   OWASP-ML row.
7. **"When to re-visit" section committed** so the rig choice is
   known to be a reviewed decision.
8. **Operator safety protocol passes a dry-run.** Walk-through with
   an observer + operator; incident checklist executed and signed.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Matrix ≥ 10 rows, both rigs populated | Fewer than 10 or only one column | 10+ rows, cells missing | Full, every cell has a source note |
| Decision paragraph references matrix rows and names an explicit criterion | Vote or vibe | Mentions one criterion | Paragraph tied to task family + budget + embodiment |
| Collection protocol specifies session structure, scene definition, calibration, QA loop | Any missing | Most present, no QA loop | All four present + daily/weekly/monthly cadence |
| Data schema types/rates/units on every channel | Missing types or units | Most present | All fields typed + per-channel sample rate + unit |
| LeRobot mapping is one-to-one | Not provided | Partial | Full table, every HDF5 key mapped |
| Governance appendix has all four RMF functions | Missing a function | Partial | All four + ≥ 1 OWASP-ML row |
| Operator safety specifically addressed for the chosen rig | Not addressed | Mentioned | Protocol with roles and stop conditions |
| "When to re-visit" criteria explicit | Absent | One criterion | ≥ 3 criteria |
| Numbers are internally consistent (budget × throughput × roster) | Inconsistent | Approximately consistent | Within ±15 % and shown in the memo |

**Pass threshold:** 12 / 18, with **no 0** on the matrix, decision
paragraph, or data-schema rows.

## 5. Common mistakes

- **Treating the choice as a cost comparison.** UMI is cheaper,
  but a wrong rig at any cost is still wrong. The criterion is
  task fit first, cost second.
- **Matrix cells without sources.** "UMI is faster" with no number
  invites an argument you cannot win later; cite the paper's
  reported rate or declare it an assumption.
- **No throughput check.** The classic planning error is "we'll
  collect 10k demos in 2 weeks" against a rig that does 15/hour.
- **Ignoring operator safety on Mobile ALOHA.** The mobile base is
  a floor-level kinetic energy source; the pair-up rule is
  non-negotiable.
- **No retargeting audit for UMI.** If you pick UMI, you must
  verify that retargeted pose on a same-robot replay matches the
  UMI pose within an acceptable envelope. Skip the audit and the
  dataset is silently biased.
- **No calibration logging.** Teleop joint maps drift session to
  session; without a `calibration_sha` the dataset's lineage is
  broken.
- **One image channel.** Mobile ALOHA's value is the four-camera
  view; dropping to one undoes the rig's advantage.
- **No operator ID in the dataset.** Breaks the per-operator eval
  split from Exercise 04.
- **Session longer than the fatigue cap.** Degrades data quality
  and is a safety risk.
- **No dataset manifest signing.** Teleop data is a trusted-input
  channel; silent corruption is undetectable (OWASP ML02).
- **Bundled action channel (arms + base concatenated).** A model
  that only wants arm control has to carry a base-action head it
  does not use; keep them separate.
- **Scene reset rules vague.** "Shuffle the items" is not a
  protocol; specify translations/rotations + swap sets.
- **Treating UMI's retargeting error as zero.** The paper
  documents it; the memo must acknowledge the known
  contact-rich-task gap.
- **No weekly recipe audit.** Collection drifts if nobody is
  checking that all 4 operators are still following the written
  protocol.

## 6. References

- **Chi, Xu, Yang, Kapelyukh, Du, Shenfeld, Burchfiel, Song — UMI:
  In-The-Wild Robot Teaching Without In-The-Wild Robots (RSS 2024).**
  The UMI paper. <https://arxiv.org/abs/2402.10329>
- **UMI project page.** Hardware BOM, firmware, and retargeting
  pipeline. <https://umi-gripper.github.io/>
- **Fu, Zhao, Finn — Mobile ALOHA: Learning Bimanual Mobile
  Manipulation with Low-Cost Whole-Body Teleoperation (CoRL 2024).**
  The Mobile ALOHA paper. <https://arxiv.org/abs/2401.02117>
- **Mobile ALOHA project page.** Hardware list, teleop setup, demo
  videos. <https://mobile-aloha.github.io/>
- **Zhao et al. — ACT + ALOHA (RSS 2023).** Shared data-format
  conventions for the stationary-ALOHA parent rig; see Exercise 02
  of this module. <https://arxiv.org/abs/2304.13705>
- **LeRobot project.** Downstream dataset format used in Section 2.4.
  <https://github.com/huggingface/lerobot>
- **NIST AI Risk Management Framework (AI RMF 1.0).** Governance
  framework used in Section 2.5.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02, ML05, ML09.**
  Data-pipeline and deployment risk surface cited in Section 2.5.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing for retargeted vs
  same-embodiment data. <https://atlas.mitre.org/>
