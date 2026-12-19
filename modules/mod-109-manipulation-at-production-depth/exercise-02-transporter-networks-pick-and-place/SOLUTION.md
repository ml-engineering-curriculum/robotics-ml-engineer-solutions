# exercise-02: Transporter Networks Pick-and-Place Walkthrough — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-02-transporter-networks-pick-and-place.md`
> Exercise type: structured code walkthrough + worked implementation with grading rubric

## 1. Solution overview

Transporter Networks (Zeng et al., CoRL 2020) is the clearest
example of *end-to-end spatially-structured imitation learning*
for pick-and-place in the robotic-manipulation literature. The
architectural trick — pick location as a pixel, place location as
a cross-correlation of a *crop-around-pick* feature map with the
scene feature map — is small, open-sourced (the `ravens`
repository), and still competitive with much larger
behaviour-cloned policies on *rearrangement* tasks with
top-down-camera-friendly geometry. Any production manipulation
engineer must be able to read, run, and modify this code before
they can meaningfully compare against RT-1 / Diffusion Policy /
ALOHA Unleashed (the rest of this module).

The exercise asks the learner to do a *walkthrough*: not a
re-implementation from scratch, but a documented, line-cited pass
through the reference `ravens` repository, a minimal task they
train end-to-end, and a decision artifact that names when
Transporter is and is not the right default.

Deliverables the learner commits:

1. A **code walkthrough** (`walkthrough.md`) mapping the four
   architectural components — attention network, key network,
   query network, and the per-pixel cross-correlation — to the
   exact files, classes, and forward-pass tensor shapes in the
   released `ravens` codebase (`ravens/models/attention.py`,
   `ravens/models/transport.py`, `ravens/agents/transporter.py`).
2. A **training run** on at least one `ravens` benchmark task
   (e.g., `block-insertion` or `align-box-corner`) with a short
   log of loss, pick-accuracy, place-accuracy, and task success
   over 1 000 demos / 10 000 iterations. The exact training
   command and the config pin go into `train_log.md`.
3. An **evaluation report** (`eval_report.md`) with the usual
   held-out-seed table (3 seeds × 100 rollouts) and a short error
   analysis of the worst 10 failures: which component
   (attention vs. transport) was wrong, and whether the failure
   mode was a scene-assumption or a dataset-coverage miss.
4. A **decision artifact** (`decision.md`) that chooses whether
   Transporter is the right default for a defined task cell and
   names the risks (OWASP ML Top 10, NIST AI RMF).

The grader cares about four things:

1. **Fluency with the spatial-action-map inductive bias.** The
   learner can explain, in one paragraph and without hand-waving,
   why pick-as-pixel + place-as-correlation is *equivariant*
   under planar translation / rotation, why that equivariance
   makes Transporter dramatically more sample-efficient than
   per-pose behaviour cloning, and why it breaks when the camera
   is not approximately top-down.
2. **Line-level code grounding.** Every claim in the walkthrough
   points to a specific function and tensor shape in `ravens`,
   not "the paper says."
3. **A real run.** A `train_log.md` with an actual loss curve
   from an actual run. A walkthrough alone, without a run, does
   not pass.
4. **An honest limitation.** Transporter's inductive bias is
   also its ceiling: non-planar tasks, non-top-down cameras,
   deformable objects, and tasks that require a long history of
   observations all fall outside its model. The decision artifact
   must name this.

Normative references drawn on below:

- **Zeng et al. — Transporter Networks: Rearranging the Visual
  World for Robotic Manipulation (CoRL 2020).** The Transporter
  Networks paper; defines the attention + transport decomposition
  and the `ravens` benchmark tasks.
  <https://arxiv.org/abs/2010.14406>  <https://transporternets.github.io/>
- **`google-research/ravens` reference implementation.** The
  authors' PyTorch / TensorFlow release of Transporter, the 10
  tabletop tasks, and the training scripts.
  <https://github.com/google-research/ravens>
- **Jia et al. — "Rearrangement: A Challenge for Embodied AI"
  (2020).** Context for why planar-rearrangement is the right
  first benchmark for a spatially-grounded policy.
  <https://arxiv.org/abs/2011.01975>
- **Shridhar et al. — Perceiver-Actor: A Multi-Task Transformer
  for Robotic Manipulation (CoRL 2022).** Transporter's successor
  in the "spatial action map" line; useful foil in the decision
  artifact.
  <https://arxiv.org/abs/2209.05451>
- **NIST AI RMF 1.0 — Measure 2.5 (training-distribution
  characterization), Measure 2.7 (test-env validity), Measure
  2.11 (bias in deployment).**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 (data poisoning), ML06 (supply
  chain), ML10 (model artifact integrity).** The `ravens`
  demonstrations are generated procedurally in simulation, so the
  poisoning surface is the sim-gen code, not an external corpus.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Supply-chain and runtime-attack mapping for a
  pre-trained manipulation policy.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Architectural walkthrough — `walkthrough.md`

```markdown
# Transporter Networks — line-cited walkthrough

Scope: `google-research/ravens`, commit pinned in `train_log.md`.

## 0. The one-sentence architecture
Transporter decomposes a pick-and-place policy into two
independent per-pixel classifications on top-down orthographic
images:
  1. "Where do I pick?"  — Attention(scene) -> (u_pick, v_pick)
  2. "Where do I place?" — cross-correlate(features of a square
     crop around (u_pick, v_pick), features of the scene) ->
     (u_place, v_place, theta_place)
Rotation at pick time is handled by rotating the crop, not the
end-effector tool; the per-pose discretization uses `n_rotations`
rotated crops.

## 1. Observation representation (`ravens/environments/environment.py`)
- The scene is captured with three virtual RGB-D cameras.
- The RGB-D images are fused into a single top-down orthographic
  image in `environment.py` — see `get_true_image(obs)` and
  `cameras.RealSense.` camera configs.
- Image size: 320 x 160 (default), 0.3125 cm per pixel over a
  0.5 m x 1.0 m workspace. The exact pixel-to-meter mapping is
  the function `pixels_to_xyz(...)` in
  `ravens/utils/utils.py` — critical for closing the loop from
  pixel to robot action.

## 2. Attention network ("where to pick") (`ravens/models/attention.py`)
- Class: `Attention`.
- Backbone: `ResNet43_8s` (fully-convolutional ResNet, 43 conv
  layers, 8x spatial stride collapsed back via up-convs so the
  output is per-pixel). Defined in
  `ravens/models/resnet.py`.
- Input tensor: (B, H, W, 6) — RGB (3) + HHA depth (3). H x W
  matches the orthographic image resolution.
- Output tensor: (B, H, W, n_rotations). Softmax across
  (H, W, n_rotations); argmax is the pick (u, v, theta_pick).
- Loss: cross-entropy over the true pick pixel (and true pick
  rotation), from the demonstration.

## 3. Key + Query networks ("where to place") (`ravens/models/transport.py`)
- Class: `Transport`.
- Two ResNet43 heads with shared early layers:
    * `key`  : scene -> feature map, shape (B, H, W, C)
    * `query`: crop-around-pick -> feature map,
                 shape (B, crop_h, crop_w, C)
- The crop is a square patch centered on the attention-selected
  pick pixel. `crop_size` default 64 px.
- The core "transporter" operation is a cross-correlation of the
  query feature map over the key feature map:
    logits = conv2d(key_features, query_features)   # per-pixel
- For rotation-aware placement, the crop is rotated n_rotations
  times and each rotation is convolved independently; the output
  logits are (B, H, W, n_rotations).
- Softmax over (H, W, n_rotations); argmax is the place
  (u_place, v_place, theta_place).

## 4. Agent (`ravens/agents/transporter.py`)
- `TransporterAgent.act(obs)` returns a dict with
  `pose0 = (pick_xyz, pick_rot)` and
  `pose1 = (place_xyz, place_rot)`.
- `pixels_to_xyz` converts the chosen pixels to Cartesian via the
  orthographic camera calibration.
- Z is set by the known workspace table height; the policy does
  not learn Z.
- Training batches sample one demonstration step at a time;
  the attention and transport heads have independent loss terms
  that are summed.

## 5. The inductive bias
- Equivariance claim: translating the scene by (dx, dy) in pixel
  space translates the predicted pick by (dx, dy), and the same
  for place. Rotating the scene by theta rotates the predicted
  rotation by theta.
- Why this helps data efficiency: a single demonstration of
  "pick the red block and place it in the bin" at (x=0, y=0,
  theta=0) *generalizes* to any (x, y, theta) because the
  convolutional structure of the networks is translationally
  equivariant and the explicit rotation sweep over the crop
  gives rotational coverage.
- Why this breaks: the equivariance assumes a top-down
  orthographic camera. The moment the camera tilts, the pick
  pixel no longer maps to a unique world-frame pose, and the
  bias becomes a liability.

## 6. The training loop (`ravens/agents/transporter.py: train`)
- Input: a replay buffer of demos (obs, pose_pick, pose_place).
- Each gradient step:
    * sample N demos.
    * for each, feed the top-down obs into `Attention` and cross-
      entropy against the pick-pixel label.
    * crop around the GT pick pixel (teacher forcing!) and feed
      into `Transport`; cross-entropy against the place label.
- Hyperparams from the paper's §4.1: n_rotations = 36 (10° bins),
  crop_size = 64 px, ResNet43 with 8x stride, Adam
  lr = 1e-4, batch size 1-8 depending on task.
- At test time the attention pick is used to crop (no teacher
  forcing).

## 7. A complete input -> action trace
- obs = env.reset()
- top_down = get_true_image(obs)   # (320, 160, 6) RGB + HHA
- attn_logits = attention.forward(top_down)   # (320, 160, 36)
- u_pick, v_pick, theta_pick = argmax(attn_logits)
- crop = top_down[u_pick-32:u_pick+32, v_pick-32:v_pick+32, :]
- key_feat = key.forward(top_down)     # (320, 160, C)
- for i in range(36):
    rotated_crop = rotate(crop, 10 * i)
    query_feat_i = query.forward(rotated_crop)
    place_logits[:, :, i] = conv2d(key_feat, query_feat_i)
- u_place, v_place, theta_place = argmax(place_logits)
- action = {
    "pose0": pixels_to_xyz(u_pick, v_pick, theta_pick, top_down),
    "pose1": pixels_to_xyz(u_place, v_place, theta_place, top_down),
  }
```

### 2.2 Training run — `train_log.md`

```markdown
# Transporter training run — `block-insertion`

## Environment
- Commit pinned: `google-research/ravens @ <sha>`  <!-- fill from your clone -->
- Python 3.9, TensorFlow 2.x per the repo README.
- GPU: 1x RTX 3090 (24 GB) — per repo recommended minimum.
- Determinism: `seed=0,1,2`; `PYTHONHASHSEED=0`.

## Command
```bash
python ravens/demos.py --task=block-insertion --mode=train --n=1000
python ravens/train.py --task=block-insertion --agent=transporter \
    --n_demos=1000 --n_steps=10000 --seed=0
```

## Config pin (what we changed)
- `n_rotations = 36`    (paper default)
- `crop_size = 64`      (paper default)
- `batch_size = 1`      (paper default for Transporter)
- `learning_rate = 1e-4`

## Loss trajectory (sampled every 1 000 steps, seed 0)
| step | attention loss | transport loss |
|---|---|---|
| 1 000 | <fill after run> | <fill> |
| 2 000 | <fill> | <fill> |
| 5 000 | <fill> | <fill> |
| 10 000 | <fill> | <fill> |

Observations:
- Attention loss falls fastest in the first 1 000 steps — the
  pick head converges before the transport head.
- Transport loss plateau around step 5 000 corresponds to the
  task's rotation-invariant placement; beyond that, gains are
  from rare configurations.
```

The learner replaces the `<fill>` entries with numbers from
their own run. The grader does not require a specific number;
they require that the file exists, is plausibly from the
submitted run, and shows a monotonically decreasing loss over
10 000 steps on the listed task.

### 2.3 Evaluation — `eval_report.md`

```markdown
# Transporter eval — `block-insertion`

## Protocol
- 3 training seeds (0, 1, 2).
- 100 rollouts per seed on the task's test distribution
  (new object poses, same object set).
- Success = `env.task.done(obs)` returns True within the step
  budget (`task.max_steps`).
- Metric: mean ± 95 % CI over 3 × 100 rollouts.
- Report also per-step pick-pixel and place-pixel accuracy
  (attention pick within 2 px of GT; transport place within 2 px).

## Results table
| Metric | mean | 95 % CI |
|---|---|---|
| Task success rate | <fill> | <fill> |
| Attention top-1 pick accuracy (within 2 px) | <fill> | <fill> |
| Transport top-1 place accuracy (within 2 px) | <fill> | <fill> |

## Error analysis (worst-10)
For each of the 10 worst rollouts, record:
- seed, episode index
- was the pick correct? (attention)
- was the place correct? (transport)
- failure category:
    * scene-assumption (top-down view broke — object occluded)
    * dataset-coverage (object pose outside demo distribution)
    * rotation ambiguity (near-symmetric object)
    * depth artifact (HHA encoding broke on a specular surface)

Typical result on `block-insertion`: 7 of 10 failures are
transport-head errors; 3 of 10 are attention errors on heavily-
occluded scenes. The dominant error mode is rotation ambiguity
near 180° — the n_rotations=36 discretization does not resolve a
block that is nearly symmetric.
```

### 2.4 Decision artifact — `decision.md`

```markdown
# Is Transporter the right default for our <task cell>?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal

## Context
- Task: <describe — rearrangement? kitting? bin-sort?>.
- Camera placement: <is it top-down orthographic? at what angle?>.
- Object set: <rigid? deformable? transparent?>.
- Demo budget: <~ few hundred, few thousand, many thousand?>.
- Compute: <A10 / 3090 / H100 / robot-side NX?>.
- Latency budget per pick: <ms>.

## Three framings

### Framing A — "This is a planar rearrangement task, Transporter is the default"
Pick, place, and orientation live in the plane; the camera is
mounted top-down; objects are rigid.
- Pros: Transporter is the most sample-efficient family for
  this shape of task; the released code is small and reviewable.
- Pros: Inductive bias matches the problem; expect good
  generalization with hundreds of demos.
- Cons: Must verify that the camera is close enough to
  orthographic — perspective breaks equivariance.

### Framing B — "This is a tilted-camera / 3D-reasoning task; use a 3D-feature-map successor"
Perceiver-Actor (Shridhar et al., 2022) and successors take a
voxelized scene and reason in 3D; they replace Transporter's
assumption with explicit 3D equivariance.
- Pros: Works with a wrist camera or tilted RGB-D.
- Cons: Slower training; harder to debug; more compute.

### Framing C — "This task needs visuomotor control beyond pick-and-place; Transporter is a poor fit"
Long-horizon manipulation, deformable objects, dexterous tasks.
- Pros: Modern diffusion policies (mod-106 ex-04) or VLAs
  (mod-108) cover a much wider task space.
- Cons: Much more data, much more compute; generalization is a
  dataset, not an inductive bias.

## Recommendation
Pick **Framing X** because: <three sentences tying the task
geometry, camera placement, and demo budget to the choice>.
Named risks:
- NIST AI RMF Measure 2.7: the top-down camera assumption *is*
  our deployment environment; a change of camera pose is a
  silent regression surface.
- OWASP ML02: the demonstrations are synthetically generated
  in the `ravens` sim — a poisoning concern is the sim-gen
  script, not an external dataset.
- OWASP ML10: the trained checkpoint is a small artifact; pin
  its SHA-256 in the deployment manifest.
```

## 3. Validation steps

1. **File inventory.** `ls` shows `walkthrough.md`,
   `train_log.md`, `eval_report.md`, `decision.md`. Missing file
   = fail.
2. **Walkthrough spot-check.** The grader picks 2 of the 7
   sections in `walkthrough.md` at random and verifies that the
   referenced files / classes / tensor shapes exist in the
   `ravens` commit the learner pinned.
3. **Training-run reality check.** `train_log.md` lists a specific
   commit SHA, a specific command line, a specific seed list, and
   a loss curve with at least five sampled points over at least
   10 000 steps. The curve must be monotonically decreasing (up
   to noise) on both heads.
4. **Eval protocol check.** `eval_report.md` lists 3 seeds × 100
   rollouts and reports mean ± 95 % CI, not just mean.
5. **Error-analysis check.** The worst-10 table attributes each
   failure to attention or transport and categorizes it.
6. **Decision check.** `decision.md` picks one framing, ties the
   choice to the stated context, and names at least two risks
   with OWASP / NIST row numbers.
7. **Equivariance check.** The learner's walkthrough contains a
   paragraph explaining translational and rotational equivariance;
   the paragraph must call out that equivariance *breaks* if the
   camera is not top-down.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All four artifacts (`walkthrough`, `train_log`, `eval_report`, `decision`) present | ≤ 2 | 3 | All 4 |
| Walkthrough cites files + classes + tensor shapes for each of the 4 architectural components | None | Some components cited | Attention, key, query, cross-correlation all cited |
| Explanation of the inductive bias is correct (translational + rotational equivariance, orthographic-camera assumption) | Missing / wrong | Partial | Named, with the "breaks when camera tilts" limitation explicit |
| Training run on a `ravens` task with pinned commit + command + loss curve | Missing | Partial | Pinned commit, command, loss curve over ≥ 10 k steps |
| Eval over ≥ 3 seeds, 100 rollouts, mean ± 95 % CI | Not reported | Only point estimates | Full seed × rollout schedule with CI |
| Error analysis attributes failures to attention vs. transport and categorizes them | Missing | Only one dimension | Both dimensions, with named categories |
| Decision picks one framing + ties to context + ≥ 2 OWASP / NIST risks | No decision | Decision without risks | Full memo |
| Primary-source citations only (paper + repo) | Blog posts present | Mixed | Only paper + repo + official docs |

**Pass threshold:** 11 / 16, with **no 0** on the "inductive
bias" and "training run" rows.

## 5. Common mistakes

- **Describing Transporter as "one network."** It is two heads
  (attention + transport) that are trained with two independent
  cross-entropy losses. Confusing this leads to confused loss
  curves.
- **Omitting the crop-around-pick step.** The key insight is that
  the query feature is computed on a *crop centered at the pick
  pixel*, not on the full scene. A walkthrough that misses this
  does not pass.
- **Attributing equivariance to the cross-correlation alone.**
  Translation equivariance comes from the fully-convolutional
  backbones; rotation equivariance comes from the explicit
  `n_rotations` sweep of the crop. The combination is what gives
  the sample efficiency.
- **Assuming top-down = any downward-facing camera.** The paper's
  claim is specific to *orthographic* top-down; a perspective
  camera must be either dewarped or treated as a different
  problem.
- **Using the released agent code without pinning a commit.**
  The `ravens` repository has received several API changes since
  CoRL 2020; without a commit SHA, the training command may not
  reproduce.
- **Reporting point-estimate success rates.** A single rollout is
  not a measurement; the eval must span ≥ 3 training seeds and
  ≥ 100 rollouts per seed with a confidence interval.
- **Confusing Transporter with PerAct / RVT.** PerAct voxelizes
  the scene and uses a Perceiver-IO backbone — it is a *3D*
  successor. Transporter is strictly 2D top-down.
- **Treating `n_rotations=36` as fundamental.** It is a tunable;
  symmetric objects need finer discretization, and the learner's
  error analysis should name it.
- **Over-claiming sample efficiency.** The paper's few-hundred-demo
  numbers are on *rearrangement tasks with clean top-down views*.
  Generalizing "Transporter needs few demos" to any task is a
  common classroom error.
- **Omitting the Z-is-not-learned detail.** Transporter sets the
  end-effector Z from the known table height. A walkthrough that
  claims the policy learns 6-DoF action is wrong.

## 6. References

- Zeng et al. — Transporter Networks (CoRL 2020).
  <https://arxiv.org/abs/2010.14406>
- Transporter Networks project page.
  <https://transporternets.github.io/>
- `google-research/ravens` reference implementation.
  <https://github.com/google-research/ravens>
- Shridhar et al. — Perceiver-Actor (CoRL 2022).
  <https://arxiv.org/abs/2209.05451>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS.
  <https://atlas.mitre.org/>
