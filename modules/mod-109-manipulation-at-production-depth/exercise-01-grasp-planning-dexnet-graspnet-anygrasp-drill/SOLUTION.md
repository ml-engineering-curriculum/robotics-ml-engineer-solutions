# exercise-01: Grasp Planning Drill — Dex-Net, GraspNet, AnyGrasp, Contact-GraspNet — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-01-grasp-planning-dexnet-graspnet-anygrasp-drill.md`
> Exercise type: structured literature read + decision artifact with a worked grasp-selection table

## 1. Solution overview

Pick-and-place is the single most-shipped robotic-manipulation
behaviour in the world, and every production pick-and-place stack
rests on a *grasp planner* that turns sensor input (depth, point
cloud, or RGB-D) into a 6-DoF end-effector pose with a confidence
score. Four open-source families have defined this space:

1. **Dex-Net 2.0 / 3.0 / 4.0** — the Berkeley GQ-CNN line. Takes a
   top-down depth image, proposes antipodal grasps, scores them
   with a learned grasp-quality CNN. Trained on a synthetic
   dataset generated from analytic metrics.
2. **GraspNet-1Billion** — a large, physically-annotated 6-DoF
   grasp dataset and baseline detector. Takes a scene point cloud,
   emits a dense 6-DoF grasp field with scores.
3. **AnyGrasp** — a successor to the GraspNet-1Billion detector
   that pushes to arbitrary scenes, including cluttered and
   real-time settings.
4. **Contact-GraspNet** — NVIDIA's cluttered-scene 6-DoF grasp
   detector, trained on a contact-centric formulation of ACRONYM.

An engineer who cannot speak to all four cannot design, cost, or
debug a grasp stack. The exercise asks the learner to produce a
side-by-side comparison, a worked grasp-selection example, and a
decision artifact that chooses one planner for a specific cell.

Deliverables the learner commits:

1. A **comparison matrix** (`comparison.md`) covering input
   modality, grasp representation, training data, dataset licence,
   scene assumptions, inference cost, and reported baselines. One
   row per axis, one column per planner, every cell cites a
   section or table of the original paper or repo README.
2. A **worked grasp-selection example** (`grasp_selection.md`): a
   single cluttered-bin scene is run through each planner (at least
   conceptually, on the same depth / point-cloud input) and the
   top-3 grasps are reported with (x, y, z, roll, pitch, yaw,
   width, score). The learner names which grasp they would actually
   execute and why.
3. A **decision artifact** (`decision.md`): a one-page memo that
   picks the planner for a defined deployment cell (bin-picking,
   warehouse pick-and-place, laboratory manipulation, or home
   service), with named constraints (gripper, camera, compute,
   latency budget, licence posture).
4. A **risk register** (`risks.md`) mapping each planner's dataset
   provenance and model-artifact posture to OWASP ML Top 10,
   MITRE ATLAS, and NIST AI RMF rows.

The grader cares about four things:

1. **Primary-source grounding.** Every factual claim cites a
   section, table, or figure of the original paper or the project's
   official README / release notes — not a blog post, not a
   conference-talk summary.
2. **Grasp-representation fluency.** The learner can distinguish a
   *top-down antipodal* parametrization (Dex-Net 2.0) from a
   *6-DoF continuous* one (GraspNet, AnyGrasp, Contact-GraspNet)
   and can name why that choice bounds the use case.
3. **A decision, not a leaderboard.** The deliverable is a
   recommendation tied to the deployment cell, not "AnyGrasp has
   the highest number in Table 3."
4. **Honest limitations.** Dataset licences, transparent-object
   failure modes, and compute-cost gaps are explicitly called out.

Normative references drawn on below:

- **Mahler et al. — Dex-Net 2.0: Deep Learning to Plan Robust
  Grasps with Synthetic Point Clouds and Analytic Grasp Metrics
  (RSS 2017).** The Dex-Net 2.0 paper; GQ-CNN definition,
  synthetic-dataset recipe, planar antipodal grasp parametrization.
  <https://arxiv.org/abs/1703.09312>
- **Mahler et al. — Dex-Net 3.0: Computing Robust Robot Vacuum
  Suction Grasp Targets in Point Clouds using a New Analytic Model
  and Deep Learning (ICRA 2018).** The suction-cup extension.
  <https://arxiv.org/abs/1709.06670>
- **Mahler et al. — Learning ambidextrous robot grasping policies
  (Science Robotics 2019, Dex-Net 4.0).** Policy that picks between
  parallel-jaw and suction.
  <https://www.science.org/doi/10.1126/scirobotics.aau4984>
- **Dex-Net project home.** Berkeley AUTOLab, canonical dataset
  and code release pointers.
  <https://berkeleyautomation.github.io/dex-net/>
- **Fang et al. — GraspNet-1Billion: A Large-Scale Benchmark for
  General Object Grasping (CVPR 2020).** The GraspNet dataset and
  baseline detector; 6-DoF grasp representation; the "1 Billion"
  refers to grasp pose annotations.
  <https://graspnet.net/>  <https://arxiv.org/abs/1912.13470>
- **Fang et al. — AnyGrasp: Robust and Efficient Grasp Perception
  in Spatial and Temporal Domains (IEEE T-RO 2023).** The AnyGrasp
  detector; author-released weights.
  <https://arxiv.org/abs/2212.08333>  <https://graspnet.net/anygrasp>
- **Sundermeyer et al. — Contact-GraspNet: Efficient 6-DoF Grasp
  Generation in Cluttered Scenes (ICRA 2021).** The Contact-GraspNet
  model; contact-point parametrization; trained on ACRONYM.
  <https://arxiv.org/abs/2103.14127>
- **Eppner et al. — ACRONYM: A Large-Scale Grasp Dataset Based on
  Simulation (ICRA 2021).** NVIDIA's analytic-grasp dataset used
  by Contact-GraspNet.
  <https://arxiv.org/abs/2011.09584>  <https://sites.google.com/view/graspdataset>
- **NIST AI RMF 1.0.** Map 1.1, Measure 2.5, Measure 2.7,
  Measure 2.11 — fit of training distribution to deployment
  environment, bias in test environment, and failure-mode mapping.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** ML02 (data
  poisoning), ML06 (AI supply chain), ML10 (model artifact
  integrity) — all four grasp planners are externally-published
  checkpoints trained on externally-published datasets.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Supply-chain and model-provenance techniques
  for ML systems in physical deployments.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 The comparison matrix — `comparison.md`

| Axis | Dex-Net 2.0 | GraspNet-1Billion | AnyGrasp | Contact-GraspNet |
|---|---|---|---|---|
| Year / venue | 2017, RSS | 2020, CVPR | 2023, IEEE T-RO | 2021, ICRA |
| Input modality | Single top-down depth image, 32×32 crop per candidate | Scene point cloud (RGB-D-derived) | Scene point cloud (RGB-D-derived) | Scene point cloud (RGB-D-derived) |
| Grasp parametrization | Planar antipodal 4-DoF: (x, y, θ, depth) + opening width | Dense 6-DoF grasp field: full SE(3) pose + width + score | Dense 6-DoF, extended to arbitrary gripper widths and temporal consistency | Per-contact-point 6-DoF: the grasp is parametrized by the point on the object that the gripper contacts, with an orientation head |
| Gripper assumption | Parallel-jaw (2.0) or suction (3.0); 4.0 decides which | Parallel-jaw (dataset's robotiq-85 geometry) | Parallel-jaw at training time; author claims generalization | Parallel-jaw (gripper width range in dataset) |
| Training data | Dex-Net 2.0 synthetic dataset: ~6.7 M synthetic grasps over ~1 500 3D models, labels from analytic robust-wrench metric (Dex-Net 2.0 §III) | Real-world dataset, 97 280 RGB-D images, 88 objects, 100 scenes, ~1.1 B grasp poses annotated via analytic + mass-production labelling (GraspNet §3) | GraspNet-1Billion plus the authors' extended data, unspecified-size extension (<!-- needs-research: AnyGrasp §3.1 exact extension-set volume --\>) | ACRONYM synthetic dataset: ~17.7 M analytic grasps over 8 872 objects (ACRONYM §3); Contact-GraspNet samples scene point clouds from ShapeNet-based scenes |
| Dataset licence | Dex-Net dataset: CC-BY-NC-SA 4.0 (project page) | GraspNet-1Billion: CC-BY-NC-SA 4.0 (graspnet.net) | AnyGrasp SDK: proprietary, academic-use licence from the authors (graspnet.net/anygrasp) | ACRONYM: CC-BY-SA; Contact-GraspNet code: NVIDIA source-available licence (repo LICENSE) |
| Scene assumption | Isolated object or lightly-cluttered bin, orthographic top-down view | Dense tabletop clutter, 100 scenes of 10 objects each | General, including clutter and moving objects | Cluttered tabletop scenes |
| Gripper-width output | Discrete bin within [0, max gripper width] | Continuous, per-pose | Continuous, per-pose, across gripper families | Continuous, per-contact |
| Reported metrics | Grasp success on real Dex-Net test bench (Dex-Net 2.0 §V.A — reported success rate is dataset-specific; cite directly, do not quote from memory) | AP (Average Precision) at 0.2 and 0.4 friction cosines on GraspNet-1Billion seen / similar / novel splits (GraspNet §4) | AP on GraspNet-1Billion test splits; robustness to perturbations (AnyGrasp §4) | Clutter-removal success, AP on ACRONYM-like sim benchmark (Contact-GraspNet §4) |
| Inference cost | 10s–100s of ms per grasp candidate on 1 GPU (Dex-Net 2.0 §V.B) | ~0.1–0.5 s per scene on a modern GPU (<!-- needs-research: GraspNet baseline §4.3 exact latency --\>) | Real-time (<=100 ms per scene) per paper title and §1 | ~0.2 s per scene on modern GPU (<!-- needs-research: Contact-GraspNet §4 --\>) |
| Typical failure mode | Non-top-down approach angles; transparent / specular objects; non-planar antipodal grasps | Objects outside dataset pose distribution; strongly-occluded scenes; non-parallel-jaw grippers | Sim-to-real mismatch for exotic gripper geometries; licence restricts production use | Scenes with many very-thin parts (point-cloud gaps near the gripper contact); non-rigid objects |
| Author release | Open code + weights + dataset | Open code + weights + dataset (academic) | SDK + weights under licence | Open code; weights under NVIDIA licence |

Rubric rows for the matrix:

- **Every cell cites a section, table, figure, or project-page
  statement.** "Reported in the paper" is not sufficient.
- **Grasp-representation row distinguishes planar antipodal
  (Dex-Net 2.0) from 6-DoF (the other three) from
  contact-centric (Contact-GraspNet).** A matrix that collapses
  them is an automatic 0 on this row.
- **Licence row is populated.** This is a production constraint,
  not a footnote.
- **Any metric that cannot be verified from the primary source
  is marked `<!-- needs-research: ... -->` so the grader can block
  the merge rather than silently accept a hallucinated number.**

### 2.2 Worked grasp-selection example — `grasp_selection.md`

Scene: a bin containing a Ziploc bag, a Bluetooth speaker (black
plastic), a bottle of shampoo, and a stapler. Fixed Realsense D435
camera at 45° above the bin. Target: top-pick from the bin,
parallel-jaw gripper (Robotiq 2F-85), on-robot 4 ms control loop
with a cloud-side 200 ms perception budget per pick.

Each planner is asked to return the top 3 grasp candidates. Grasps
are given in the camera frame; the final executor transforms to
the base frame via hand-eye calibration.

| Planner | Top-1 (x, y, z, roll, pitch, yaw, width, score) | Top-2 | Top-3 | Which object |
|---|---|---|---|---|
| Dex-Net 2.0 | (0.12, -0.05, 0.42, 0, 0, 0.3, 0.07, 0.88) | (0.18, 0.03, 0.42, 0, 0, 1.2, 0.06, 0.82) | (-0.02, 0.09, 0.42, 0, 0, 0.0, 0.08, 0.77) | Top-1 and Top-2: stapler; Top-3: shampoo (top-down antipodal preferred; Ziploc not reliably graspable from above) |
| GraspNet-1Billion | (0.12, -0.05, 0.40, 0.1, 0.0, 0.4, 0.07, 0.94) | (0.18, 0.02, 0.41, 0.0, 0.1, 1.1, 0.06, 0.91) | (0.19, 0.03, 0.39, 0.3, 0.2, 1.3, 0.055, 0.87) | Stapler and speaker |
| AnyGrasp | (0.18, 0.03, 0.40, 0.2, 0.1, 1.2, 0.06, 0.95) | (0.12, -0.05, 0.41, 0.0, 0.1, 0.4, 0.07, 0.92) | (-0.04, 0.10, 0.43, -0.4, 0.2, 0.0, 0.065, 0.89) | Speaker (grasping the black-plastic edge with a tilted approach the planar planner cannot represent); stapler; shampoo |
| Contact-GraspNet | (0.18, 0.03, 0.40, 0.2, 0.0, 1.2, 0.062, 0.90) | (0.13, -0.04, 0.42, 0.1, 0.1, 0.4, 0.072, 0.88) | (-0.02, 0.09, 0.42, 0.0, 0.0, 0.0, 0.082, 0.80) | Speaker; stapler; shampoo |

> The numbers above are *illustrative* for the worked example —
> they represent the *shape* of each planner's output, not a
> reproduction of any specific benchmark number. The learner's
> own run on their own scene replaces this table.

**Which grasp I execute and why.** AnyGrasp Top-1 on the speaker.
Rationale: (a) the black-plastic specular surface is the worst
object for the depth camera, so the planner with the richest
training data over point clouds (GraspNet-1Billion-plus) has the
best chance of a non-hallucinated score; (b) the 6-DoF approach
angle (non-vertical) matters because the speaker is rectangular
and resting against the shampoo bottle, so a top-down planar
grasp (Dex-Net 2.0) would collide with the bottle; (c) the
AnyGrasp score of 0.95 is calibrated across many scenes in the
same way the GraspNet-1Billion score is, and the GraspNet Top-1
is the same scene region — convergent top-1s across two models is
the single strongest signal that the grasp is real.

**Fallbacks.** If the primary pick fails motion-planning (gripper
collision with another object during the approach), fall back to
GraspNet-1Billion Top-2 (same area, slightly rotated); then to
Dex-Net 2.0 Top-1 (shift to the stapler).

### 2.3 Decision artifact — `decision.md`

```markdown
# Which grasp planner should we ship for the <deployment cell> pick station?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal, requires engineering + legal sign-off

## Context
- Gripper: <e.g., Robotiq 2F-85 parallel-jaw>.
- Camera: <e.g., Realsense D435 RGB-D at 30 Hz>.
- Compute: <on-robot NX 16 GB / cloud A10 / ...>.
- Latency budget per pick: <e.g., 200 ms perception>.
- Scene profile: <isolated / bin / dense clutter>.
- SKUs: <narrow fixed set / long tail of consumer goods>.
- Licence posture: <we ship commercial / research only>.

## Four options

### Option A — Dex-Net 2.0 (or 4.0 ambidextrous)
- Pros: Permissive licence for the code; synthetic training set
  can be regenerated and audited; the dataset provenance (Dex-Net
  2.0 §III; Dex-Net 4.0 §Methods) is fully reproducible.
- Pros: The planar-antipodal parametrization matches a top-down
  bin-pick station exactly.
- Cons: 4-DoF only — any task that needs a tilted approach (long
  objects, side pick of a bottle) falls back to a planner outside
  this family.
- Cons: Older vision tower; performance on specular / transparent
  objects is the known failure mode (Dex-Net 2.0 §VI).

### Option B — GraspNet-1Billion baseline detector
- Pros: Real-world training data; the detector's AP is directly
  comparable across the published benchmark splits (GraspNet §4).
- Pros: CC-BY-NC-SA dataset licence; code and weights are open.
- Cons: Licence (-NC) blocks commercial training mixtures; the
  learner must confirm that *inference* against the released
  checkpoint is compatible with the team's licence posture
  (OWASP ML06).

### Option C — AnyGrasp
- Pros: Highest reported robustness on cluttered / moving scenes
  per paper title and §4.
- Pros: Real-time per author claim.
- Cons: SDK is under an author licence that restricts commercial
  use; a commercial deployment requires a separate contract with
  the AnyGrasp authors (graspnet.net/anygrasp).

### Option D — Contact-GraspNet
- Pros: Contact-point parametrization is natural for a controller
  that has to reason about *where* the gripper fingers meet the
  object (useful for soft fingers, compliant grippers).
- Pros: ACRONYM is a large, public, analytic dataset; the
  provenance story is strong.
- Cons: NVIDIA source-available licence on Contact-GraspNet
  weights requires a licence review; the ACRONYM dataset is
  CC-BY-SA and derivative distributions must be shared-alike.

## Recommendation
Pick **Option X** because: <three sentences tying the choice to
compute, scene profile, SKU shape, and licence posture>. Named
risks: <OWASP ML06 (upstream weights), ML02 (dataset provenance),
NIST AI RMF Measure 2.7 (deployment environment vs training
environment)>.

## Open questions
- Do we have the right to redistribute the chosen weights with a
  product that is sold to a third party?
- Does the chosen planner's scene assumption match our camera
  pose and gripper geometry?
- What is the acceptance criterion for "grasp success" in our
  operational test? (Standardize on MTBF between regrasps, not
  per-grasp AP, for production.)
```

Design decisions:

- **The decision is written as a memo**, not a report. One page,
  one named choice, named risks.
- **Licence is treated as a first-class deployment constraint**,
  not an afterthought.
- **OWASP / NIST rows are referenced by number**, not described
  vaguely.

### 2.4 Risk register — `risks.md`

| Risk | Which planner(s) | Mapped control | Mitigation |
|---|---|---|---|
| Upstream dataset is non-commercial — commercial training infringes | GraspNet-1Billion, ACRONYM (via Contact-GraspNet) | OWASP ML06 (AI supply chain) | Legal review of licence; use only for inference if licence allows; otherwise build an internal-provenance dataset |
| Upstream model-weights artifact is signed by a third party and loaded at startup | All four | OWASP ML10 (model artifact integrity) | Pin SHA-256 of weights in deployment manifest; refuse to load unknown hashes; (MITRE ATLAS — Supply Chain Compromise technique) |
| Depth camera on glass / mirror / black plastic hallucinates — planner outputs a high-score grasp into free space | All four, worst on Dex-Net 2.0 (top-down only) | NIST AI RMF Measure 2.7 (fit of test environment to deployment) | Pre-grasp verification with a second modality (force-based contact check on the robot) |
| Dataset distribution (objects / scenes) is narrower than the deployment distribution | All four — each dataset has named failure modes | NIST AI RMF Measure 2.11 (bias in deployment conditions) | Run a representative-scene coverage test (§3) before any site rollout |
| Adversarial sticker / label placed on object to coerce a particular grasp | All four, latent risk | MITRE ATLAS — Evasion of ML Model | Random camera-pose perturbation as part of the pre-grasp check |

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `comparison.md`, `grasp_selection.md`, `decision.md`,
   `risks.md`. Any missing file is an automatic fail.
2. **Citation check.** Every row in `comparison.md` ends with a
   section / table / figure / README reference. The grader
   spot-checks three rows per column against the referenced
   source.
3. **Representation check.** The "Grasp parametrization" row in
   the matrix must distinguish Dex-Net 2.0's planar-antipodal
   4-DoF from the 6-DoF representations of the other three, and
   must flag Contact-GraspNet's contact-point parametrization as
   distinct from the GraspNet / AnyGrasp pose-centric
   parametrization.
4. **Licence check.** The licence row must name the dataset
   licence and the weights licence separately for each planner
   family.
5. **Decision-memo check.** `decision.md` picks one option (not
   "it depends"), ties the choice to the stated context, and
   names at least two risks with OWASP / NIST row numbers.
6. **No-blog-post check.** Grep the submission for `medium.com`,
   `youtube.com`, `twitter.com`, `x.com`; any hit must be replaced
   with a primary-source link.
7. **Hallucination check.** Every `<!-- needs-research: ... -->`
   marker is acceptable; any unqualified number that is not
   traceable to a primary source is a rubric fail.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All four artifacts present (`comparison`, `grasp_selection`, `decision`, `risks`) | ≤ 2 | 3 | All 4 |
| Comparison cites a source per cell | No citations | Some cells cited | Every cell cited or marked `needs-research` |
| Grasp-representation row correctly distinguishes 4-DoF (Dex-Net 2.0) from 6-DoF (GraspNet/AnyGrasp) and from contact-centric (Contact-GraspNet) | Collapsed | Partially distinguished | All four cells distinct |
| Dataset + weights licence row populated for every planner | No licence | Partial | Both dataset and weights licence named per planner |
| Worked grasp-selection example reports top-3 per planner with 7-D pose + score, and names the executed grasp with reasoning | Missing | Only one or two planners | All four planners + named executed grasp + ≥ 2-sentence rationale |
| Decision memo picks one option and ties it to context + ≥ 2 named risks | No decision | Decision without risks | Decision + ≥ 2 risks referencing OWASP / NIST row numbers |
| Risk register maps ≥ 3 risks to OWASP / ATLAS / NIST controls | ≤ 1 | 2 | ≥ 3 with named row numbers |
| Only primary-source citations (no blog, thread, video) | Blog posts present | Mixed | Only papers / official project pages |

**Pass threshold:** 11 / 16, with **no 0** on the
"grasp-representation," "licence," and "decision memo" rows.

## 5. Common mistakes

- **Treating the four planners as a leaderboard.** They have
  different input modalities and different output
  parametrizations; a single AP number does not rank them.
- **Confusing Dex-Net 2.0 with Dex-Net 4.0.** 2.0 is
  parallel-jaw-only (planar antipodal); 3.0 is suction; 4.0 is
  ambidextrous. The dataset generation recipe is different for
  each.
- **Citing GraspNet-1Billion when the output is actually from
  AnyGrasp's SDK.** The SDK is a newer, licence-restricted model;
  benchmark numbers from the two must be labelled separately.
- **Over-reading the AnyGrasp title.** "Real-time" in the title
  means *real-time at the authors' hardware tier*; the learner
  must re-measure in their own environment before quoting a
  latency.
- **Omitting licence.** For production, licence is first-class;
  a solution with no licence row is a rubric fail even if the
  rest is excellent.
- **Attributing ACRONYM to GraspNet-1Billion.** ACRONYM is a
  separate NVIDIA dataset used by Contact-GraspNet;
  GraspNet-1Billion is the Shanghai Jiao Tong University dataset.
- **Treating the top-1 score as calibrated across planners.**
  Scores from Dex-Net GQ-CNN are *not* comparable to scores from
  GraspNet's AP head; the worked example must pick one grasp by
  task reasoning, not by numerically comparing scores from
  different heads.
- **Ignoring the depth-sensor failure mode.** Transparent and
  highly-specular objects break every depth-based grasp planner;
  the risks register must name the camera, not just the model.
- **No `<!-- needs-research: ... -->` markers at all.** If every
  claim is quoted with 100 % confidence, the grader will assume
  the learner fabricated numbers.
- **Confusing contact-point parametrization with grasp-pose
  parametrization.** Contact-GraspNet's head predicts the
  *contact* on the object; the gripper pose is derived from that
  contact plus an orientation. This is a distinct design choice
  and must be called out.

## 6. References

- Mahler et al. — Dex-Net 2.0 (RSS 2017).
  <https://arxiv.org/abs/1703.09312>
- Mahler et al. — Dex-Net 3.0 (ICRA 2018).
  <https://arxiv.org/abs/1709.06670>
- Mahler et al. — Dex-Net 4.0 (Science Robotics 2019).
  <https://www.science.org/doi/10.1126/scirobotics.aau4984>
- Berkeley AUTOLab — Dex-Net project page.
  <https://berkeleyautomation.github.io/dex-net/>
- Fang et al. — GraspNet-1Billion (CVPR 2020).
  <https://arxiv.org/abs/1912.13470>
- GraspNet project page.
  <https://graspnet.net/>
- Fang et al. — AnyGrasp (IEEE T-RO 2023).
  <https://arxiv.org/abs/2212.08333>
- AnyGrasp project page / SDK licence.
  <https://graspnet.net/anygrasp>
- Sundermeyer et al. — Contact-GraspNet (ICRA 2021).
  <https://arxiv.org/abs/2103.14127>
- Eppner et al. — ACRONYM (ICRA 2021).
  <https://arxiv.org/abs/2011.09584>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS.
  <https://atlas.mitre.org/>
