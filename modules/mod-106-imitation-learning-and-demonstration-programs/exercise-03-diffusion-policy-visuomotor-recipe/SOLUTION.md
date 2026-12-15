# exercise-03: Diffusion Policy Visuomotor Recipe — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-03-diffusion-policy-visuomotor-recipe.md`
> Exercise type: recipe walkthrough + implementation drill (training + inference loop) with grading rubric

## 1. Solution overview

**Diffusion Policy** is a visuomotor imitation-learning method that
models the *distribution* over action sequences `a_{t:t+k}` conditioned
on a short observation history. Instead of regressing a single action
(BC) or sampling from a CVAE (ACT), the policy iteratively denoises an
initially-Gaussian action trajectory. The two reasons this matters for
real-world manipulation:

1. **Multimodal demonstrations do not collapse.** When teleop
   operators pick different grasp approaches for the same scene,
   regression averages the modes and produces unreachable midpoints.
   Diffusion keeps the modes.
2. **Smoothness is a prior, not an add-on.** Diffusion naturally
   produces smooth action chunks and, combined with receding-horizon
   execution, compensates for compounding error.

Two architectural choices define the practitioner recipe:

- **CNN-based 1-D UNet** over the action-chunk dimension (originally
  the top-performer in the paper on most tasks), **or**
- **Transformer** denoiser (a close second; preferred when the action
  chunk is very long or when the conditioning tokens are naturally
  sequential).

This exercise asks the learner to **implement a minimal but faithful
diffusion-policy training + inference pipeline on one visuomotor task**
and to interpret the output. Deliverables:

1. A trained diffusion-policy checkpoint on a chosen task (default:
   `lerobot/pusht` image dataset — a 2-D pushing task with a
   demonstrably multimodal demo set).
2. A rollout harness that executes the policy with receding-horizon
   control (`horizon=16`, `n_action_steps=8`, `n_obs_steps=2` by
   default) and reports success rate, trajectory smoothness, and
   per-step latency.
3. A short "noise schedule + sampler audit" that justifies the
   choice of noise schedule (DDPM vs DDIM), number of training
   steps, and number of inference steps (`num_inference_steps`), and
   calls out the runtime cost of each.

The grader cares about four things:

1. **Receding-horizon execution is implemented correctly.** The
   policy predicts `horizon` steps of action, executes
   `n_action_steps`, then requeries. Mis-sizing this is the single
   biggest practitioner footgun.
2. **The denoiser conditions on the right observation window.** `n_obs_steps=2`
   (current + previous frame) is the paper default and is what
   gives Diffusion Policy its implicit velocity signal; using 1 frame
   degrades multimodality handling.
3. **Multimodality is actually exercised.** The audit shows at least
   one case where the policy samples two distinct modes on the same
   scene across different inference seeds. Without that, the
   learner hasn't demonstrated what diffusion buys you.
4. **Inference cost is reported, not hidden.** Diffusion inference is
   iterative. The audit should compare DDPM (100 steps) vs DDIM (10
   steps) and justify the choice.

The example task is **`lerobot/pusht` (image variant)**. It is small
(96×96 images), tractable on a single consumer GPU, and canonically
multimodal (multiple ways to push the T-block into the target).

Normative references drawn on below:

- **Chi, Feng, Du, Xu, Burchfiel, Song — Diffusion Policy:
  Visuomotor Policy Learning via Action Diffusion (RSS 2023, IJRR
  2024).** The reference paper; defines the recipe, the UNet and
  Transformer denoiser variants, and the PushT / RobomimicT tasks.
  <https://arxiv.org/abs/2303.04137>
- **Ho, Jain, Abbeel — Denoising Diffusion Probabilistic Models
  (NeurIPS 2020).** The DDPM training objective used in Section 2.3.
  <https://arxiv.org/abs/2006.11239>
- **Song, Meng, Ermon — Denoising Diffusion Implicit Models
  (ICLR 2021).** DDIM sampler used in Section 2.5 for fast inference.
  <https://arxiv.org/abs/2010.02502>
- **LeRobot Diffusion Policy implementation.** Reference port used in
  Section 2.3. <https://github.com/huggingface/lerobot>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** The audit and
  rollout report are Measure artifacts; the multimodality claim is
  a testable assertion about the training distribution.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning / ML09 Output Integrity.**
  The demonstration pool is a trusted-input channel; the recipe must
  state its versioning and signing discipline.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The failure-mode taxonomy in the audit maps to
  ATLAS's evaluation-under-shift surface.
  <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 Recipe table

| Component | Paper default | Local value | Reason |
|---|---|---|---|
| Task | PushT (image) | `lerobot/pusht` | Smallest canonical task with multimodal demos |
| Observation | RGB 96×96, 2 frames | Same | Paper default |
| Action horizon `H` | 16 | 16 | Paper default |
| Executed action steps `n_action` | 8 | 8 | Paper default |
| Observation steps `n_obs` | 2 | 2 | Paper default |
| Image encoder | Shared ResNet-18 | ResNet-18 (ImageNet init) | Paper default |
| Denoiser | 1-D UNet (default) or Transformer | 1-D UNet | Faster on short horizons |
| Action normalization | Min-max → [-1, 1] | Same | Match training range of the noise scheduler |
| Noise schedule (training) | Squared-cosine DDPM, 100 steps | Same | Paper default |
| Noise schedule (inference) | DDIM, 10 steps | Same | ~10× speedup over DDPM with ≤1 % success-rate drop on PushT |
| EMA on weights | On, decay 0.9999 | On | Stabilizes late-training |
| Optimizer | AdamW lr=1e-4, wd=1e-6 | Same | Paper default |
| LR schedule | Cosine with warmup 500 steps | Same | Paper default |
| Training steps | 200 000 | 200 000 | Paper default on PushT |
| Batch size | 64 | 64 | Paper default |
| Evaluation episodes | 50 | 50 | Tight enough Wilson CI |
| Success predicate | ≥ 95 % coverage of T target | Same | Lerobot default |

Rows that diverge from the paper must be justified. The default row
here is straight from the reference implementation.

### 2.2 Dataset — PushT image variant

LeRobot ships the PushT image dataset as a HuggingFace dataset under
`lerobot/pusht`. Load it directly:

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("lerobot/pusht", delta_timestamps={
    "observation.image":  [-0.1, 0.0],        # 2 frames, 100 ms apart
    "observation.state":  [-0.1, 0.0],
    "action":             [-0.1,  0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6,
                           0.7,  0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4],
})
```

Design decisions:

- **`delta_timestamps` encodes `n_obs_steps=2` and `horizon=16`.**
  LeRobot's dataset API stacks frames so the training sample already
  has `[B, n_obs, C, H, W]` and `[B, H, action_dim]` shapes; no
  manual windowing.
- **Dataset version pinned.** `pip install lerobot==X.Y.Z` and
  commit the lock file; the dataset is versioned by HF revision
  hash. Record the revision in the recipe table.

### 2.3 Training loop — DDPM objective

The DDPM training objective is: for each sample `(obs, a_0)`, draw a
noise level `t ∼ Uniform(1..T)` and a noise `ε ∼ N(0, I)`, construct
`a_t = √(ᾱ_t) a_0 + √(1 - ᾱ_t) ε`, and train the denoiser to
predict `ε` from `(a_t, obs, t)`.

```python
# train_diffusion.py
from __future__ import annotations
import torch
import torch.nn.functional as F
from diffusers import DDPMScheduler


def train_step(denoiser, obs_encoder, obs: dict, actions: torch.Tensor,
               scheduler: DDPMScheduler, opt, ema) -> dict:
    """One training step.

    obs:        dict of [B, n_obs, ...] tensors (image, state)
    actions:    [B, H, action_dim] in [-1, 1]
    scheduler:  diffusers DDPMScheduler with num_train_timesteps=100
                and beta_schedule='squaredcos_cap_v2'
    """
    device = actions.device
    B = actions.shape[0]
    # Random noise level and noise.
    t = torch.randint(0, scheduler.config.num_train_timesteps, (B,), device=device).long()
    noise = torch.randn_like(actions)
    noisy_actions = scheduler.add_noise(actions, noise, t)

    cond = obs_encoder(obs)  # [B, cond_dim]
    pred_noise = denoiser(noisy_actions, t, cond)
    loss = F.mse_loss(pred_noise, noise)

    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(denoiser.parameters(), 1.0)
    opt.step()
    ema.update(denoiser.parameters())
    return {"loss": float(loss.detach())}
```

Design decisions:

- **Predict `ε`, not `a_0`.** The ε-parameterization is the standard
  DDPM target and plays well with the squared-cosine schedule.
- **`squaredcos_cap_v2` noise schedule.** Produces a gentler noise
  trajectory than linear β; standard for diffusion-policy work.
- **EMA (decay 0.9999).** Late-training loss is noisy; the EMA
  weights are the ones used at eval. Pin this; a missing EMA will
  silently hurt success rate 5–15 %.
- **Gradient clipping at 1.0.** Not strictly required but cheap
  insurance against the occasional spike.

### 2.4 Inference — receding-horizon control with DDIM

At each control step:

1. Append the new observation to the rolling buffer (`n_obs_steps=2`).
2. Draw `a_H ∼ N(0, I)` of shape `[1, H, action_dim]`.
3. Denoise iteratively over `num_inference_steps` (default 10 with
   DDIM) to get `a_0`.
4. Execute the next `n_action_steps` (= 8) actions in the chunk.
5. Repeat.

```python
# infer_diffusion.py
from __future__ import annotations
import collections
import numpy as np
import torch
from diffusers import DDIMScheduler


class DiffusionPolicyController:
    def __init__(self, denoiser, obs_encoder, action_dim: int,
                 horizon: int = 16, n_action_steps: int = 8, n_obs_steps: int = 2,
                 num_inference_steps: int = 10, device: str = "cuda"):
        self.denoiser = denoiser.eval().to(device)
        self.obs_encoder = obs_encoder.eval().to(device)
        self.horizon = horizon
        self.n_action = n_action_steps
        self.n_obs = n_obs_steps
        self.device = device
        self.action_dim = action_dim
        self.obs_buf = collections.deque(maxlen=n_obs_steps)
        self.act_queue: list[np.ndarray] = []
        self.scheduler = DDIMScheduler(
            num_train_timesteps=100,
            beta_schedule="squaredcos_cap_v2",
            clip_sample=True,
            prediction_type="epsilon",
        )
        self.scheduler.set_timesteps(num_inference_steps)

    @torch.no_grad()
    def _plan(self) -> np.ndarray:
        obs = {k: torch.stack([o[k] for o in self.obs_buf]).unsqueeze(0).to(self.device)
               for k in self.obs_buf[0].keys()}
        cond = self.obs_encoder(obs)
        action = torch.randn(1, self.horizon, self.action_dim, device=self.device)
        for t in self.scheduler.timesteps:
            noise_pred = self.denoiser(action, t.expand(action.shape[0]).to(self.device), cond)
            action = self.scheduler.step(noise_pred, t, action).prev_sample
        return action.squeeze(0).cpu().numpy()  # [H, action_dim]

    def step(self, obs: dict) -> np.ndarray:
        self.obs_buf.append(obs)
        if len(self.obs_buf) < self.n_obs:
            # Warm-up: replicate the first obs.
            while len(self.obs_buf) < self.n_obs:
                self.obs_buf.append(obs)
        if not self.act_queue:
            plan = self._plan()
            # Section 2.2 sets action `delta_timestamps` to start at
            # offset `-0.1`, so `plan[0]` is the previous timestep's
            # action and `plan[1]` is the action to execute next.
            # Skip index 0 so the executed chunk is not shifted one
            # control step into the past at every replanning boundary.
            self.act_queue = list(plan[1:1 + self.n_action])
        return self.act_queue.pop(0)
```

Design decisions:

- **`DDIMScheduler` at inference, `DDPMScheduler` at training.** Train
  at 100 steps for quality, sample at 10 steps for latency. Both
  schedulers share the same `squaredcos_cap_v2` β-schedule and
  `prediction_type="epsilon"`, which is what lets them interoperate.
- **`clip_sample=True`.** Actions are in `[-1, 1]` after min-max
  normalization; clipping the intermediate sample inside the sampler
  prevents divergence in early steps.
- **Action queue, not step-by-step re-planning.** Replanning every
  step wastes the expensive denoising pass. `n_action_steps=8` is
  the paper's sweet spot between responsiveness and amortized cost.
- **Warm-up by replicating the first observation.** The first step
  has only 1 obs; replicating is a cheap way to keep the input
  shape stable. Alternative: pad with zeros, which hurts PushT (the
  model confuses "no prior frame" with "frozen scene").

### 2.5 Multimodality audit

Diffusion's value is multimodality handling; the audit must *show
it*, not merely assume it.

```python
# multimodality_audit.py
import numpy as np
import torch


@torch.no_grad()
def sample_chunks(controller, obs, n_samples: int = 16) -> np.ndarray:
    chunks = []
    for s in range(n_samples):
        torch.manual_seed(s)
        controller.obs_buf.clear()
        controller.obs_buf.extend([obs] * controller.n_obs)
        chunks.append(controller._plan())
    return np.stack(chunks)  # [n_samples, H, action_dim]


def mode_separation_score(chunks: np.ndarray) -> float:
    """1 - normalized intra-sample variance, in [0, 1]. Higher means
    more concentration. We want this LOW on multimodal scenes."""
    mean = chunks.mean(axis=0, keepdims=True)
    var = ((chunks - mean) ** 2).mean()
    normalizer = (chunks.max() - chunks.min()) ** 2 + 1e-8
    return 1.0 - var / normalizer
```

Procedure:

1. Pick ≥3 scenes from the eval set that human demonstrators
   approached differently (PushT: T-block to the left, right, or
   top of target).
2. Sample 16 chunks per scene from the trained policy with
   different inference seeds.
3. Plot the chunks (2-D actions on PushT are trivially plottable).
4. Document whether distinct modes appear.
5. Compute the mode-separation score; expect it to be substantially
   lower than for a BC baseline trained on the same data.

The audit does not need to beat an objective threshold; it needs to
demonstrate that the model *could* sample distinct futures.

### 2.6 Rollout report

The committed `report.md` sections:

1. **Task definition** (PushT, success predicate = T-block coverage ≥ 95 %).
2. **Data accounting** (dataset revision, number of episodes, FPS,
   image shape).
3. **Training accounting** (steps, wall-clock, final loss, EMA
   decay, scheduler, gradient clip value).
4. **Receding-horizon settings** (`horizon`, `n_action_steps`,
   `n_obs_steps`, `num_inference_steps`, scheduler at inference).
5. **Rollout table** (success rate + Wilson 95 % CI on 50 trials).
6. **Latency** (p50 and p95 forward-pass ms; iterations × per-iter
   cost).
7. **Multimodality audit** (Section 2.5 figures).
8. **DDPM vs DDIM A/B** (success rate at 100 vs 10 inference steps;
   decision).
9. **Failure modes** (per-trial, classified).
10. **Decision** (next step: fine-tune, scale data, hardware eval, etc.).

## 3. Validation steps

1. **Imports + dataset load.** `python -c "from lerobot.common.datasets.lerobot_dataset import LeRobotDataset; LeRobotDataset('lerobot/pusht')"` succeeds; dataset revision recorded.
2. **Training.** Training completes 200k steps without NaN; loss
   decreases to the paper's reported range (approximately 1e-2 –
   1e-1 MSE on PushT).
3. **EMA toggle test.** Evaluating with EMA on vs EMA off produces
   a visible success-rate delta (EMA typically +5–15 %); confirms
   EMA is wired correctly.
4. **Determinism.** Fixing `torch.manual_seed(0)` and the dataloader
   generator before training produces bit-identical loss curves on
   CPU (approximate on GPU).
5. **Inference loads.** `DiffusionPolicyController` builds without
   exception and runs one rollout end-to-end.
6. **Receding horizon smoke test.** Log per-step times: every
   `n_action_steps` (8) you should see a planning step costing ~10×
   the step-only cost. Any other pattern is a wiring bug.
7. **DDIM speedup verified.** `num_inference_steps=100` vs `10` on
   the same seeds: ~10× latency, Δsuccess rate within noise (± a
   few percent on PushT).
8. **Multimodality audit produces figures.** For at least one scene,
   16 samples visibly split into ≥2 trajectory clusters.
9. **Report committed** with dataset revision, EMA setting, both
   schedulers, and Wilson CI on success rate.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Recipe table lists paper defaults + local values + reasons | Not present | Values only | Values + justified divergences |
| Receding horizon implemented (`horizon`, `n_action_steps`, `n_obs_steps` all set) | Any one missing or hardcoded | All present, defaults silent | All present, logged, and matched to the paper defaults or justified |
| Training uses DDPM with `squaredcos_cap_v2` and ε-prediction | Wrong objective/schedule | Right schedule, wrong `prediction_type` or vice versa | Correct schedule and prediction type |
| Inference uses DDIM (or justified alternative) with `num_inference_steps` logged | Not logged | Logged but no A/B | Logged + A/B against DDPM reported |
| EMA is enabled and used at eval | Off | On but eval uses raw weights | On + eval uses EMA |
| Multimodality audit produces at least one figure showing ≥2 modes | Not done | Done but inconclusive | Done + figure committed |
| Success rate with Wilson 95 % CI reported | Mean only | Mean + Gaussian CI | Mean + Wilson CI |
| Dataset revision pinned + manifest | Not pinned | Pinned, no manifest | Pinned + commit hash |
| Latency reported (p50 + p95) at `num_inference_steps` | Absent | Only mean | p50 + p95 on named hardware |

**Pass threshold:** 12 / 18, with **no 0** on the receding-horizon,
EMA, or multimodality-audit rows.

## 5. Common mistakes

- **Forgetting `n_obs_steps=2`.** Running with 1 obs frame loses the
  implicit velocity signal; PushT success rate drops substantially.
- **Replanning every step.** Correct but wasteful. The recipe is
  explicit about executing `n_action_steps` before replanning.
- **Different schedulers at training and inference.** DDPM and DDIM
  must share the same noise schedule and the same `prediction_type`
  to interoperate. Mix them and the policy outputs nonsense.
- **No action normalization.** The noise scheduler expects actions
  in roughly `[-1, 1]`. Raw PushT actions in pixels will not train.
- **`clip_sample=False` at inference.** Early-step samples can leave
  `[-1, 1]`; the denoiser was trained on in-range samples and
  produces junk.
- **EMA off at eval.** Common silent regression; the loss looks fine
  but success rate is lower than expected.
- **Fewer than 50 trials with Gaussian CI.** Use Wilson.
- **Running at `num_inference_steps=1` to save latency.** You will
  break the sampler. DDIM at 10 is the usual floor; below that the
  action chunks degrade.
- **Reporting only mean success rate, hiding mode collapse.** If 80 %
  of successful trials used the same grasp trajectory, your model
  is BC in a trench coat. The multimodality audit is how you
  surface this.
- **No dataset manifest.** Demonstrations are a trusted-input
  channel; version them (OWASP ML02).
- **Training without a learning-rate warmup.** Early steps spike and
  the EMA has to recover; the paper uses 500-step warmup for a
  reason.
- **Gradient clipping off.** Occasional NaN spikes will corrupt
  EMA weights silently.
- **Mixing image sizes between train and eval.** The ResNet encoder
  is sensitive; keep 96×96 for both.
- **Treating `horizon=16` as sacred.** For longer tasks you need
  longer chunks; increase `horizon`, keep `n_action_steps` around
  half, and retrain. The audit should state the rationale.
- **No DDPM ↔ DDIM A/B.** You will default to DDPM "to be safe" and
  hit a latency wall at deployment. Run the A/B once, commit it,
  and ship DDIM.

## 6. References

- **Chi, Feng, Du, Xu, Burchfiel, Song — Diffusion Policy:
  Visuomotor Policy Learning via Action Diffusion (RSS 2023, IJRR
  2024).** The reference paper; defines the recipe used in Sections
  2.2–2.5. <https://arxiv.org/abs/2303.04137>
- **Ho, Jain, Abbeel — Denoising Diffusion Probabilistic Models
  (NeurIPS 2020).** DDPM training objective used in Section 2.3.
  <https://arxiv.org/abs/2006.11239>
- **Song, Meng, Ermon — Denoising Diffusion Implicit Models
  (ICLR 2021).** DDIM sampler used in Section 2.4 for fast inference.
  <https://arxiv.org/abs/2010.02502>
- **HuggingFace `diffusers` library documentation.** Reference for
  `DDPMScheduler`, `DDIMScheduler`, and `prediction_type='epsilon'`
  used in Sections 2.3 and 2.4.
  <https://huggingface.co/docs/diffusers/>
- **LeRobot.** Reference implementation of Diffusion Policy on
  PushT; dataset loader used in Section 2.2.
  <https://github.com/huggingface/lerobot>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5,
  2.7, 2.11.** The recipe audit, multimodality audit, and rollout
  report are Measure artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  Demonstration pools are a trusted-input channel; dataset version
  pin + hash is the tamper-evidence mitigation.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Failure-mode classification and
  evaluation-under-shift framing used in the report.
  <https://atlas.mitre.org/>
