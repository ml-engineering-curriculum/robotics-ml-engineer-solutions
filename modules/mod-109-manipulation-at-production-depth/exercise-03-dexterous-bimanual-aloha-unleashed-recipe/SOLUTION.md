# exercise-03: Dexterous / Bimanual ALOHA Unleashed Recipe — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-03-dexterous-bimanual-aloha-unleashed-recipe.md`
> Exercise type: recipe walkthrough + implementation plan + decision artifact

## 1. Solution overview

The ALOHA family (Stanford + Google DeepMind, 2023–2024) is the
current open-source reference for *dexterous bimanual
manipulation from teleoperation*. The hardware is a leader–
follower bimanual gripper rig with 7-DoF arms (ViperX-300s on the
follower side), the original method is ACT (Action Chunking
Transformer), and the production-scale successor is **ALOHA
Unleashed** (Zhao et al., 2024) — a diffusion-policy training
recipe that *scales demos* and *scales the policy* to show that a
single diffusion policy can learn long-horizon dexterous tasks
(tying a shoelace, hanging a shirt, plugging an HDMI cable).

The exercise asks the learner to turn the ALOHA Unleashed paper
into a working *recipe*: a data-collection protocol, a training
recipe, an eval protocol, and a decision artifact about when a
team should pay the (large) data cost to run this recipe instead
of ACT or a VLA.

Deliverables the learner commits:

1. A **data-collection SOP** (`data_collection_sop.md`) — how to
   record demos on an ALOHA rig (hardware, cameras, demonstrator
   training, labelling standard), including the chunking and
   subsampling conventions.
2. A **training recipe** (`training_recipe.md`) — a complete
   training-script skeleton and hyperparameter table for a
   diffusion policy over action chunks, matching the ALOHA
   Unleashed configuration where published.
3. An **eval protocol** (`eval_protocol.md`) — task set, rollout
   budget, success predicate, and the hand-scoring rubric used
   in ALOHA Unleashed's reported results.
4. A **decision artifact** (`decision.md`) — ACT vs. ALOHA
   Unleashed vs. a VLA, with the trade-offs named against OWASP /
   NIST / ATLAS.

The grader cares about four things:

1. **Fluency with the hardware / data contract.** Which cameras
   go where, what the control rate is, what the action
   representation is, how many demos per task is the recipe's
   threshold — the learner must know these without paging in a
   reference.
2. **Diffusion-policy fluency.** The learner can describe the
   denoising objective, the action-chunking receptive field, and
   why DDIM sampling at test time is used.
3. **Honest cost accounting.** ALOHA Unleashed's whole point is
   that dexterity needs *more* demos than most academic data
   budgets allow. The decision artifact must name the demo count
   as the dominant cost.
4. **Primary-source grounding.** Claims cite the ALOHA paper,
   the ACT paper, the ALOHA Unleashed paper, and the
   `aloha` / `act` / `mobile-aloha` released code.

Normative references drawn on below:

- **Zhao et al. — Learning Fine-Grained Bimanual Manipulation
  with Low-Cost Hardware (RSS 2023).** The original ALOHA paper;
  hardware design, teleoperation protocol, and the ACT policy.
  <https://arxiv.org/abs/2304.13705>  <https://tonyzhaozh.github.io/aloha/>
- **Zhao et al. — ALOHA Unleashed: A Simple Recipe for Robot
  Dexterity (CoRL 2024).** The scaled recipe; diffusion-policy
  training on thousands of demos per task.
  <https://arxiv.org/abs/2410.13126>  <https://aloha-unleashed.github.io/>
- **Chi et al. — Diffusion Policy: Visuomotor Policy Learning via
  Action Diffusion (RSS 2023 / IJRR 2024).** The underlying
  diffusion-policy technique ALOHA Unleashed scales; action
  chunking, DDIM sampling.
  <https://diffusion-policy.cs.columbia.edu/>  <https://arxiv.org/abs/2303.04137>
- **`tonyzhaozh/act` reference implementation.** The ACT code
  base.
  <https://github.com/tonyzhaozh/act>
- **`tonyzhaozh/aloha` hardware recipe.** The teleoperation and
  rig schematics.
  <https://github.com/tonyzhaozh/aloha>
- **`columbia-ai-robotics/diffusion_policy` reference
  implementation.** Diffusion-policy training recipe.
  <https://github.com/columbia-ai-robotics/diffusion_policy>
- **NIST AI RMF 1.0 — Govern 1.4 (data-collection practices),
  Measure 2.5, Measure 2.11.** Characterization of a
  demonstration-driven training distribution.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** Teleoperation demos
  are an internal corpus; released weights are a supply-chain
  artifact.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Supply-chain + evasion controls for a
  production dexterous policy.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Data-collection SOP — `data_collection_sop.md`

```markdown
# ALOHA Unleashed — data-collection standard operating procedure

## Hardware baseline (`tonyzhaozh/aloha`)
- 2 leader + 2 follower ViperX-300s arms (6-DoF + gripper, 7-DoF
  action).
- Teleoperation at 50 Hz via leader-arm position mirroring on the
  follower (see `aloha/scripts/record_episodes.py`).
- 4 cameras: 2 on-wrist (one per arm), 1 fixed workspace-front,
  1 fixed workspace-top. All 480 × 640 RGB at 50 Hz.
- Action vector per step: (q_left[7], q_right[7]) = 14-D joint
  positions (leader joint targets echoed to follower).
- Observation per step: 4 × (H, W, 3) images + (14-D) proprio.

## Demonstrator training
- Each demonstrator practices the task 10 times before recording.
- Only *successful* episodes are recorded; failed attempts
  deleted immediately.
- Recording cadence: ~30–60 episodes per demonstrator per hour
  on short tasks (e.g. cube transfer); 5–15 per hour on long
  tasks (e.g. shoelace tie).

## Episode chunking
- An episode is a (T, obs, action) sequence with T up to several
  hundred frames at 50 Hz.
- The policy consumes *action chunks*: the training label at
  time t is the next k actions a_{t..t+k-1}. ALOHA Unleashed
  typically uses k=50 (1 s @ 50 Hz), matching the ACT default.
- At test time, the policy predicts k actions, executes some
  prefix (typically all k with temporal ensembling), then
  re-queries.

## Labelling standard
- Each episode is tagged with:
    * task_name (short canonical string, e.g. `tie_shoelace`)
    * success (always True for a recorded episode)
    * demonstrator_id (for data-attribution + per-demonstrator
      evaluation)
    * rig_id (which physical ALOHA)
    * calibration_hash (which hand-eye / camera calibration)
- These five labels are the *minimum* data contract. Downstream
  training and eval filter on them.

## Volume
- ACT paper default: ~50 demos per task (RSS 2023, §IV.B).
- ALOHA Unleashed scaling: substantially larger per-task demo
  counts (the paper calls out "thousands" in the abstract; see
  ALOHA Unleashed §3 for the specific per-task counts).
  <!-- needs-research: ALOHA Unleashed §3 exact per-task demo
       counts; fill from the paper table once confirmed --\>
- The *rate limiter* is demonstrator-hour, not disk; expect ~2
  weeks of 2 demonstrators per task to reach the ALOHA
  Unleashed data budget.

## Provenance + security (OWASP ML02, ML06)
- Store the raw HDF5 episodes in a WORM (write-once-read-many)
  bucket; refuse to overwrite.
- Record SHA-256 of each episode file in a manifest.
- Teleoperation logs are the ground truth; do not let a
  downstream "cleanup" script silently drop frames.

## Data-collection checkpoints
- 25 % of plan collected: run a smoke-train (1 000 steps on 50
  demos) and verify the policy learns anything.
- 50 % of plan: run a validation BC loss plot on a held-out 10 %
  of the episodes collected so far.
- 75 % of plan: run an *in-sim ablation* if applicable, or a
  per-demonstrator split — a policy trained on demonstrator A
  should perform within one SD of a policy trained on
  demonstrator B. Divergence here means the labelling standard is
  not being followed.
```

### 2.2 Training recipe — `training_recipe.md`

```markdown
# ALOHA Unleashed — training recipe (diffusion policy over action chunks)

## Architecture (follows Diffusion Policy; Chi et al., 2023 §4.1,
## plus the ALOHA Unleashed §4 scaling)
- Visual encoder per camera view: ResNet-18 pretrained on
  ImageNet, trained end-to-end on robot data.
- Encoder outputs: one feature vector per camera; concatenated
  with proprio to form the *conditioning* vector.
- Denoiser: 1D-convolutional UNet operating on a (k, A) sequence,
  where k is the chunk length and A is the action dimension.
- Noise schedule: DDPM 100-step for training; DDIM 10-step for
  inference.
- Conditioning: FiLM injection of the visual + proprio vector
  into every block of the UNet.

## Hyperparameters (defensible defaults; cite ALOHA Unleashed §4
## where the paper reports a specific choice, otherwise take
## Diffusion Policy §4 default)
| Hyperparameter | Value | Source |
|---|---|---|
| Action dim A | 14 | ALOHA hardware |
| Chunk length k | 50 (1 s @ 50 Hz) | ACT default; ALOHA Unleashed follows |
| Image resolution | 480 x 640 (native) | ALOHA hardware |
| Visual tower | ResNet-18, end-to-end | Diffusion Policy §4.1 |
| Denoiser | 1D UNet, 3 down + 3 up levels, channel mult 2 | Diffusion Policy §4.1 |
| DDPM train steps | 100 | Diffusion Policy §4.2 |
| DDIM inference steps | 10 | Diffusion Policy §4.2 |
| Optimizer | AdamW | Diffusion Policy §4.2 |
| Learning rate | 1e-4 | Diffusion Policy §4.2 |
| Weight decay | 1e-6 | Diffusion Policy §4.2 |
| Batch size | 64 | Diffusion Policy §4.2 |
| Training epochs | 1 000+ (long-horizon tasks in ALOHA Unleashed train for extended schedules) | ALOHA Unleashed §4 <!-- needs-research: exact epoch count per task --\> |
| EMA | yes, decay 0.9999 | Diffusion Policy §4.2 |
| Image augmentation | random crop + color jitter | ALOHA / ACT §IV.B |
| Mixed precision | bf16 | <!-- needs-research: ALOHA Unleashed precision setting --\> |

## Training-script skeleton (pseudo-code; map to
## `columbia-ai-robotics/diffusion_policy/diffusion_policy/policy/`)
```python
import torch, torch.nn as nn
from diffusers import DDPMScheduler, DDIMScheduler

class ALOHADiffusionPolicy(nn.Module):
    def __init__(self, action_dim=14, chunk_len=50):
        super().__init__()
        self.visual = ResNet18PerView(num_views=4)
        self.proprio = nn.Linear(14, 128)
        self.cond_fuse = nn.Linear(self.visual.out + 128, 512)
        self.denoiser = UNet1D(
            in_channels=action_dim,
            cond_channels=512,
            down_dims=[256, 512, 1024],
        )
        self.scheduler_train = DDPMScheduler(num_train_timesteps=100)
        self.scheduler_infer = DDIMScheduler(num_train_timesteps=100)

    def training_step(self, batch):
        obs, proprio, a_chunk = batch["obs"], batch["proprio"], batch["a_chunk"]
        c = self.cond_fuse(torch.cat([self.visual(obs), self.proprio(proprio)], dim=-1))
        noise = torch.randn_like(a_chunk)
        t = torch.randint(0, 100, (a_chunk.shape[0],))
        a_noisy = self.scheduler_train.add_noise(a_chunk, noise, t)
        noise_pred = self.denoiser(a_noisy, t, cond=c)
        return nn.functional.mse_loss(noise_pred, noise)

    @torch.inference_mode()
    def predict_chunk(self, obs, proprio):
        c = self.cond_fuse(torch.cat([self.visual(obs), self.proprio(proprio)], dim=-1))
        a = torch.randn((1, 50, 14), device=c.device)
        self.scheduler_infer.set_timesteps(10)
        for t in self.scheduler_infer.timesteps:
            noise_pred = self.denoiser(a, t, cond=c)
            a = self.scheduler_infer.step(noise_pred, t, a).prev_sample
        return a.squeeze(0)        # (50, 14) action chunk
```

## Cost sanity check
- Memory: a 480 × 640 × 3 × 4-camera batch at B=64 fits on a
  single A100-80GB with bf16 (≈30 GB activations). Reduce
  resolution to 240 × 320 if forced onto a 40 GB GPU.
- Wall clock: a long-horizon task at the published demo counts
  takes on the order of days on a single A100; train on multiple
  GPUs with DDP or scale to a cluster.
```

### 2.3 Eval protocol — `eval_protocol.md`

```markdown
# ALOHA Unleashed — evaluation protocol

## Task set
- Per paper (ALOHA Unleashed §5): 4+ long-horizon dexterous
  tasks including shoelace-tying, HDMI-plug-insertion, shirt-
  hanging, cable-routing.
  <!-- needs-research: ALOHA Unleashed §5 exact task list --\>

## Rollout budget
- ≥ 50 rollouts per task; initial-state randomization within
  the recorded distribution (see data-collection SOP).
- Hardware: the *same* ALOHA rig and camera calibration used for
  demo collection. Changing the rig is a different experiment.

## Success predicate
- Per task, success is a binary human judgement on the final rig
  state against a photographed reference (e.g. "shoelace is tied
  with a visible bow"). The paper uses a human scorer (§5).
- Two human scorers; disagreements adjudicated by a third.
- Scorers are *blind* to the training condition.

## Report
- Per-task success rate (mean over rollouts).
- 95 % Wilson confidence interval (not Gaussian — rollouts are
  Bernoulli, so a Wilson CI is the correct choice).
- Per-task failure typology:
    * precision miss (correct macro behaviour, wrong at contact)
    * macro-plan miss (policy did the wrong subtask)
    * contact-loss (correct macro, gripper slipped)
    * recovery (policy recovered from a near-miss)

## Comparison baselines (if the learner trains multiple)
- ACT on the same demos, same task.
- Diffusion Policy on the same demos (ALOHA Unleashed's core
  claim is scaling, not architecture; a matched-recipe
  comparison with and without the extra data is the correct
  ablation).
- Any pretrained VLA baseline (optional; place-holder for
  mod-108 fine-tune comparison).
```

### 2.4 Decision artifact — `decision.md`

```markdown
# Is ALOHA Unleashed the right default for <team X>'s dexterous task?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal, requires engineering + program sign-off

## Context
- Task: <define — single long-horizon task, or task family?>.
- Rig: <ALOHA? bimanual ALOHA? other 7-DoF bimanual?>.
- Demonstrator budget: <demonstrator-hours available>.
- Compute budget: <GPU-days>.
- Deployment: <lab only / factory floor / home>.

## Three options

### Option A — ACT (original ALOHA recipe)
- Pros: Lowest data cost (~50 demos per task); simpler training
  loop; well-understood codebase.
- Cons: Known failure modes on long-horizon tasks that require
  recovery from a near-miss (ALOHA Unleashed §1 motivates the
  scaled recipe exactly here).

### Option B — ALOHA Unleashed (diffusion policy + scaled demos)
- Pros: Published recipe for long-horizon dexterous tasks; the
  diffusion head handles multimodal action distributions
  (two valid ways to tie the shoelace).
- Cons: Demo cost is the dominant line item — the whole point
  of the paper is that *more demos* is the active ingredient.
- Cons: Inference latency is higher than ACT because of the
  iterative sampling; verify at the control rate you need.

### Option C — Fine-tune an existing VLA (mod-108)
- Pros: Lower per-task demo cost if the base VLA already knows
  the embodiment.
- Cons: Requires the VLA to cover the ALOHA bimanual embodiment
  — most released VLAs are single-arm.
- Cons: Inference cost of a 7 B VLA is significantly higher
  than a 100 M diffusion policy.

## Recommendation
Pick **Option X** because: <three sentences tying demo budget,
compute budget, and task horizon to the choice>.

## Named risks
- NIST AI RMF Measure 2.11: demos come from a small set of
  demonstrators on a specific rig — the policy over-fits the
  demonstrators' idiosyncrasies. Mitigate by diversifying
  demonstrators and by running the per-demonstrator ablation in
  the data-collection SOP.
- OWASP ML02: internal demo corpus is a poisoning surface — a
  single malicious demonstrator can shift the policy's
  behaviour. Mitigate with per-demonstrator signing and audit
  trails.
- OWASP ML10: ALOHA Unleashed does not (at time of writing)
  release weights — the team is the author of the artifact, so
  this risk is on the team's release process, not an upstream.
- MITRE ATLAS — Evasion of ML Model: at test time, an
  adversarial scene (obscured camera view) can push the policy
  into a failure mode; mitigate with camera-health checks.
```

## 3. Validation steps

1. **File inventory.** `data_collection_sop.md`,
   `training_recipe.md`, `eval_protocol.md`, `decision.md` — all
   four must exist.
2. **Hardware-contract check.** The SOP names 4 cameras, 14-D
   action, 50 Hz control, and 2 ViperX arms. Any deviation from
   the published ALOHA hardware contract must be flagged.
3. **Action-chunking check.** The training recipe names the
   chunk length (k) and explains that the test-time policy
   predicts a chunk and executes a prefix.
4. **DDPM/DDIM check.** The recipe correctly names DDPM at
   train time and DDIM at inference, with specific step counts
   (100 train, 10 inference by default).
5. **Scorer blinding check.** The eval protocol names *human*
   scoring with two blinded scorers and an adjudicator, per the
   paper's protocol.
6. **Demo-cost check.** The decision artifact names the demo
   count as the dominant cost of ALOHA Unleashed vs. ACT.
7. **Confidence-interval check.** The eval protocol uses Wilson
   CI (or an equivalent Bernoulli CI), not Gaussian, on success
   rates.
8. **`needs-research` markers.** Any number the learner cannot
   verify from the paper (per-task demo counts, exact epoch
   schedule, precision setting) is marked — and can block
   auto-merge until a reviewer confirms.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All four artifacts present | ≤ 2 | 3 | All 4 |
| SOP names hardware, cameras, control rate, and action dim correctly | Missing / wrong | Partial | Correct and cited |
| Training recipe includes architecture, noise schedule, chunking, EMA, and a runnable-skeleton code block | Missing | Partial | Complete, with both train and inference flows |
| Eval protocol specifies ≥ 50 rollouts per task, blinded human scorers, and Bernoulli CI | Missing | Partial | All three present |
| Decision artifact names demo cost as the dominant trade-off vs. ACT | Missing | Named without context | Named and tied to the team's demonstrator-hour budget |
| OWASP / NIST / ATLAS mapping has ≥ 2 rows with row numbers | None | 1 row | ≥ 2 |
| Primary-source citations only | Blog posts present | Mixed | Only paper + repo + official docs |
| `needs-research` used for unverified numbers | Hallucinated numbers | Mixed | Every unverified number marked |

**Pass threshold:** 11 / 16, with **no 0** on the "training
recipe" and "eval protocol" rows.

## 5. Common mistakes

- **Treating ALOHA and ALOHA Unleashed as the same paper.** ACT
  is the original ALOHA policy; ALOHA Unleashed is a different
  policy (diffusion) and a *scaled* data recipe. The two must be
  cited separately.
- **Confusing ALOHA with Mobile ALOHA.** Mobile ALOHA adds a
  wheeled base to the same bimanual rig; ALOHA Unleashed is
  stationary and dexterous.
- **Omitting action chunking.** The chunk length is the single
  largest hyperparameter of this family and must be in the
  training recipe.
- **Reporting a point-estimate success rate.** The paper reports
  per-task success with a confidence interval — a submission
  that reports only a mean fails the eval-protocol row.
- **Misdescribing diffusion as "the policy outputs noise."** The
  denoiser predicts the noise *in* the noisy action chunk; the
  action chunk is recovered iteratively. A walkthrough that
  gets this backwards is wrong.
- **Treating DDPM and DDIM as interchangeable.** DDPM is the
  training schedule; DDIM is the fast-inference schedule. The
  recipe must name both.
- **Undercounting demo cost.** The ALOHA Unleashed paper's
  headline is that dexterity needs *more* demos than ACT — the
  decision artifact that treats demo count as a minor line item
  has missed the paper's main message.
- **Over-reading the paper's results onto other rigs.** The
  recipe is for the specific ALOHA hardware; transferring to a
  different bimanual arm (e.g. YuMi) is a different experiment
  with a different hand-eye calibration and a different control
  rate.
- **Omitting human-scorer blinding.** The scorer protocol is
  the single-most-abuseable step of the eval; failing to blind
  invalidates the measurement.
- **Treating the released code as a drop-in.** `tonyzhaozh/act`
  predates the diffusion-policy change; `columbia-ai-robotics/diffusion_policy`
  is the canonical diffusion-policy code; the learner must
  decide which code base they are extending and pin a commit.

## 6. References

- Zhao et al. — Learning Fine-Grained Bimanual Manipulation with
  Low-Cost Hardware (RSS 2023).
  <https://arxiv.org/abs/2304.13705>
- ALOHA project page.
  <https://tonyzhaozh.github.io/aloha/>
- Zhao et al. — ALOHA Unleashed (CoRL 2024).
  <https://arxiv.org/abs/2410.13126>
- ALOHA Unleashed project page.
  <https://aloha-unleashed.github.io/>
- Chi et al. — Diffusion Policy (RSS 2023 / IJRR 2024).
  <https://arxiv.org/abs/2303.04137>
- Diffusion Policy project page.
  <https://diffusion-policy.cs.columbia.edu/>
- `tonyzhaozh/act`.  <https://github.com/tonyzhaozh/act>
- `tonyzhaozh/aloha`.  <https://github.com/tonyzhaozh/aloha>
- `columbia-ai-robotics/diffusion_policy`.
  <https://github.com/columbia-ai-robotics/diffusion_policy>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS.  <https://atlas.mitre.org/>
