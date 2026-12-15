# exercise-02: ACT + ALOHA Recipe Walkthrough — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-02-act-and-aloha-recipe-walkthrough.md`
> Exercise type: recipe walkthrough (reading + reproducing the reference pipeline) with grading rubric

## 1. Solution overview

**ACT (Action Chunking with Transformers)** is an imitation-learning
architecture introduced with ALOHA that predicts a *chunk* of future
actions from a short visual context, trained end-to-end on
teleoperated demonstrations. It is the baseline recipe practitioners
reach for when they have a bimanual (or unimanual) teleop rig and a
few hundred demonstrations and need a repeatable "does this task work
at all?" answer before investing in anything larger.

The two moves that make ACT work on tiny datasets:

1. **Action chunking.** Predicting *k* future actions per step
   (typically k=100 on ALOHA at 50 Hz, ~2 s) regularizes the policy
   toward temporally consistent trajectories and compensates for
   compounding error without an interactive expert.
2. **CVAE wrapper.** A conditional VAE over the chunk, with the
   encoder conditioning on the full action sequence at training time,
   produces a latent `z` that captures demonstration style; at
   inference `z` is drawn from the prior. This turns a small,
   multimodal dataset into something a feedforward Transformer can
   fit without mode-averaging.

**ALOHA** is the open-source bimanual teleop rig (two 6-DOF follower
arms paired with two leader arms) that produced the original ACT
results. The "recipe" is the end-to-end pipeline: data collection on
ALOHA → data format → ACT training → on-robot deployment, all
reproducible from the public code base.

This exercise asks the learner to **walk the recipe end-to-end on at
least one simulated ALOHA task** (`sim_transfer_cube_scripted` or
equivalent) and to produce three artifacts:

1. A trained ACT checkpoint on the chosen task.
2. An evaluation report (success rate over N=50 seeded rollouts,
   per-step latency, memory footprint).
3. A short "recipe audit" that identifies which hyperparameters were
   taken verbatim from the paper and which were adapted to local
   constraints, with rationale.

The grader cares about four things:

1. **Fidelity to the recipe.** Chunk size, temporal ensembling, KL
   weight, image encoder, optimizer schedule are all at the published
   defaults or, where diverged, called out with a reason.
2. **Honest rollout reporting.** Success rate over at least 50 seeded
   trials; latency at the inference step; a replay-able trace for one
   success and one failure.
3. **Data accounting.** Number of demonstration episodes, per-episode
   length, number of camera streams, FPS. Deviations from the
   published setup must be reported.
4. **A failure-mode statement.** Which trials failed, and whether the
   failure is attributable to (a) policy, (b) teleop-data quality,
   (c) sim/environment setup, or (d) a known ACT limitation
   (occlusion, long horizon beyond chunk).

The example task is **`sim_transfer_cube`** from the ALOHA sim suite:
transfer a small cube from the right gripper to the left gripper.
It is a short-horizon bimanual coordination task that fits in one
chunk (~2 s at 50 Hz) and is tractable on a single consumer GPU.

Normative references drawn on below:

- **Zhao et al. — Learning Fine-Grained Bimanual Manipulation with
  Low-Cost Hardware (RSS 2023).** The ACT + ALOHA paper; defines the
  architecture, loss, and the reference recipe used here.
  <https://arxiv.org/abs/2304.13705>
- **ALOHA / ACT reference implementation on GitHub.** The repo whose
  scripts the learner should reproduce.
  <https://github.com/tonyzhaozh/aloha> and <https://github.com/tonyzhaozh/act>
- **LeRobot ACT implementation.** The port used in a lot of
  practitioner recipes; aligns with ALOHA's data format via LeRobot
  dataset conventions. <https://github.com/huggingface/lerobot>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** The recipe audit and
  rollout report are Measure artifacts; the deviation callouts are
  the Govern/Manage traceability layer.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **MITRE ATLAS.** The failure-mode taxonomy in the report maps to
  ATLAS's evaluation-under-shift surface. <https://atlas.mitre.org/>
- **OWASP ML Top 10 — ML02 Data Poisoning / ML09 Output Integrity.**
  Teleop data is a trusted-input channel; the recipe must say how
  demonstrations are versioned and signed.
  <https://owasp.org/www-project-machine-learning-security-top-10/>

## 2. Implementation (worked answer)

### 2.1 Recipe table — reference defaults and local deviations

The deliverable is a committed `recipe.md` whose core is the table
below. Every row names what the published paper uses and what the
local run uses; divergences carry a one-line reason.

| Component | Paper default | Local value | Reason for divergence |
|---|---|---|---|
| Task | ALOHA `sim_transfer_cube` | Same | — |
| Demonstrations | 50 scripted-teleop episodes | Same (regenerate via `aloha/scripted_policy.py`) | — |
| Image streams | 4 cameras (top, left_wrist, right_wrist, overhead) | 3 cameras (top, left_wrist, right_wrist) | Overhead unused in sim; drop to halve encoder params |
| Image resolution | 480 × 640 | 480 × 640 | — |
| Observation horizon | 1 step | 1 step | — |
| Chunk size k | 100 | 100 | — |
| Policy class | ACT (CVAE wrapper + Transformer) | Same | — |
| Image encoder | ResNet-18 (ImageNet-pretrained) | Same | — |
| Transformer | 4 encoder layers, 7 decoder layers, d=512, nhead=8 | Same | — |
| Latent dim | 32 | 32 | — |
| KL weight (β) | 10.0 | 10.0 | — |
| Optimizer | AdamW, lr=1e-4, wd=1e-4 | Same | — |
| LR schedule | Constant | Cosine over 100 k steps | Smooths late-training loss; does not change paper comparison on this task |
| Training steps | ~100 000 | 100 000 | — |
| Batch size | 8 | 8 | GPU-limited; same as paper |
| Temporal ensembling (at eval) | On, m=0.01 exponential weight | On, m=0.01 | — |
| Evaluation episodes | 50 | 50 | — |
| Success threshold | Cube ends in left gripper at episode end | Same | — |

Deliberate deviations are the only ones listed with a reason.
Everything else is verbatim from the paper or the reference repo.

### 2.2 Data — preparing the ALOHA dataset

ALOHA stores episodes as HDF5 with keys for each camera stream, the
qpos (joint positions), and the action sequence. The learner should
regenerate the scripted dataset locally rather than download pre-made
files, so the pipeline is reproducible end-to-end.

```bash
# From the aloha repo.
python scripts/record_sim_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --dataset_dir data/sim_transfer_cube \
  --num_episodes 50 \
  --onscreen_render  # Optional; drop in headless mode.
```

Each file is `episode_i.hdf5` with layout:

```
/observations/images/top          [T, H, W, 3]  uint8
/observations/images/left_wrist   [T, H, W, 3]  uint8
/observations/images/right_wrist  [T, H, W, 3]  uint8
/observations/qpos                [T, 14]       float32  # 14 = 2 arms × 7 joints
/action                           [T, 14]       float32
```

Design decisions:

- **Regenerate, don't download.** Cached datasets drift when the sim
  version changes. Regenerating under a pinned `gym-aloha` / `mujoco`
  version produces bit-reproducible episodes under a fixed seed.
- **14-D action vector matches the 14-D qpos.** ALOHA's action is a
  joint-position target; policy outputs are in the same space as the
  observation. No extra IK layer.
- **Images stored as uint8, not float.** Saves 4× disk; cast to float
  at load time.
- **Sign the dataset.** `sha256sum data/sim_transfer_cube/*.hdf5 >
  data/sim_transfer_cube/MANIFEST.sha256` and commit the manifest.
  Teleop data is a trusted-input channel (OWASP ML02); the manifest
  is the tamper-evidence layer.

### 2.3 Training — ACT recipe

ACT's loss has two terms: an L1 regression loss on the action chunk
and a KL term pushing the encoder's posterior toward a standard
normal prior. The paper reports L1 beats MSE on bimanual tasks
because action distributions are heavy-tailed near contact.

```python
# act_loss.py — a schematic of the loss; full code in the ACT repo.
import torch
import torch.nn.functional as F


def act_loss(pred_actions: torch.Tensor,   # [B, k, action_dim]
             gt_actions: torch.Tensor,     # [B, k, action_dim]
             is_pad: torch.Tensor,         # [B, k] bool, True for padding steps
             mu: torch.Tensor,             # [B, latent_dim]
             logvar: torch.Tensor,         # [B, latent_dim]
             kl_weight: float = 10.0) -> dict:
    # Mask padded timesteps so the regression loss is unbiased on
    # chunks that overrun the episode end. Expand the mask across
    # the action dimension so the denominator counts every scalar
    # entry that contributes to the numerator (otherwise unit error
    # in every coordinate yields `action_dim` instead of 1 and the
    # regression/KL balance drifts by that factor).
    mask = (~is_pad).float().unsqueeze(-1).expand_as(pred_actions)
    l1 = (F.l1_loss(pred_actions, gt_actions, reduction="none") * mask).sum() / mask.sum().clamp(min=1.0)
    kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=-1).mean()
    return {"loss": l1 + kl_weight * kl, "l1": l1, "kl": kl}
```

Training command:

```bash
python imitate_episodes.py \
  --task_name sim_transfer_cube_scripted \
  --ckpt_dir ckpts/act_sim_transfer_cube \
  --policy_class ACT \
  --kl_weight 10 \
  --chunk_size 100 \
  --hidden_dim 512 \
  --batch_size 8 \
  --dim_feedforward 3200 \
  --num_epochs 2000 \
  --lr 1e-4 \
  --seed 0
```

Design decisions:

- **`chunk_size 100` at 50 Hz = 2 s of lookahead.** Covers the entire
  transfer-cube maneuver; tasks with longer horizons must either
  increase `chunk_size` (more parameters, more compute) or accept
  mid-horizon handoff via temporal ensembling.
- **`kl_weight=10` is "high" by VAE standards.** Pushes the posterior
  to be sharply concentrated; the policy is nearly deterministic
  given the image. The learner should verify the KL is non-trivial
  (not posterior-collapsing) by logging `kl` over training.
- **No image augmentation.** ACT trains on raw frames and relies on
  the ResNet-18 pretraining for invariance. Adding augmentation
  changes the paper comparison and must be called out in the audit.
- **`seed=0` logged per run.** Enables apples-to-apples reruns.

### 2.4 Inference — temporal ensembling

At each timestep, the policy predicts `k` future actions. Naïvely
executing the first action of the newest chunk produces jittery
behavior as successive chunks disagree. Temporal ensembling (TE)
exponentially averages the predictions made for the *same* future
timestep across the recent `k` policy queries.

```python
# temporal_ensemble.py
import collections
import numpy as np


class TemporalEnsembler:
    """Exponential moving average of predictions for each future timestep.

    At time t, we have predictions made at times t, t-1, ..., t-k+1 for
    the action at time t. TE averages them with weights w_i = exp(-m * i).
    """

    def __init__(self, chunk_size: int, action_dim: int, m: float = 0.01):
        self.k = chunk_size
        self.m = m
        # Ring buffer: rows[i] holds the chunk predicted at step t-i.
        self.rows = collections.deque(maxlen=chunk_size)

    def step(self, new_chunk: np.ndarray) -> np.ndarray:
        """new_chunk: [k, action_dim] — fresh prediction from the policy."""
        self.rows.appendleft(new_chunk)
        # For current time t, index i of the i-th row is the prediction of t.
        preds = np.stack([row[i] for i, row in enumerate(self.rows)], axis=0)
        weights = np.exp(-self.m * np.arange(preds.shape[0]))
        weights = weights / weights.sum()
        return (weights[:, None] * preds).sum(axis=0)
```

Design decisions:

- **`m=0.01` produces a slow fade.** Larger `m` trusts recent
  predictions more; smaller `m` smooths harder. Paper default is a
  solid starting point.
- **Average predictions, not actions already executed.** TE is a
  consensus over *concurrent forecasts for the same future timestep*,
  not a low-pass filter on commanded actions.
- **Deque, not a growing list.** Fixed memory, safe for long
  episodes.

### 2.5 Evaluation — on-sim rollout

```python
# eval_act.py
import json
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
import gym_aloha  # noqa: F401 — registers ALOHA tasks
from policy import ACTPolicy          # reference impl
from temporal_ensemble import TemporalEnsembler


@torch.no_grad()
def rollout(policy, env_name: str, seed: int, chunk_size: int = 100,
            max_steps: int = 400, device: str = "cuda") -> dict:
    env = gym.make(env_name)
    obs, _ = env.reset(seed=seed)
    policy.eval()
    ens = TemporalEnsembler(chunk_size=chunk_size, action_dim=14)
    step = 0
    while step < max_steps:
        # Preprocess the ALOHA obs into the policy's expected format.
        qpos = torch.as_tensor(obs["qpos"], device=device).unsqueeze(0)
        images = {k: torch.as_tensor(v, device=device).unsqueeze(0).permute(0, 3, 1, 2).float() / 255.0
                  for k, v in obs["images"].items()}
        chunk = policy(qpos=qpos, image=images).squeeze(0).cpu().numpy()  # [k, 14]
        act = ens.step(chunk)
        obs, _, term, trunc, info = env.step(act)
        step += 1
        if term or trunc:
            break
    return {"success": bool(info.get("task_success", False)),
            "steps": step, "early_done": term or trunc}


def eval_policy(ckpt: Path, env_name: str, n_episodes: int = 50,
                seed_start: int = 1000) -> dict:
    policy = ACTPolicy.load(ckpt).cuda()
    rows = [rollout(policy, env_name, seed=seed_start + i) for i in range(n_episodes)]
    return {
        "n_episodes": n_episodes,
        "success_rate": float(np.mean([r["success"] for r in rows])),
        "median_steps": float(np.median([r["steps"] for r in rows])),
        "env_name": env_name,
        "ckpt": str(ckpt),
    }
```

Design decisions:

- **Fixed `seed_start` and `n_episodes`.** Reproducible success-rate
  reporting across reruns; change only via a dated protocol
  amendment.
- **Temporal ensembler is a per-episode object.** Resetting it each
  episode prevents the first few steps from averaging stale chunks
  from the previous episode.
- **Images converted to `[B, C, H, W] / 255.0`.** Standard torch
  convention; feeding uint8 silently to the encoder will produce
  gibberish outputs.
- **`task_success` from env info, not reward.** Reward is shaped on
  ALOHA tasks; task success is a boolean the sim sets.

### 2.6 Rollout report — the deliverable

The report is one page committed as `report.md`, with:

1. **Task definition.** Task name, success predicate, horizon.
2. **Data accounting.** Episode count, mean/median steps per
   episode, cameras used, FPS, dataset SHA-256.
3. **Training accounting.** Steps, wall-clock, final L1 and KL.
4. **Rollout table.** `success_rate`, `median_steps`, 95 % Wilson
   interval on the success rate (binomial, not Gaussian).
5. **Latency.** Policy forward pass ms (p50, p95) on target hardware;
   TE overhead is negligible but should be measured.
6. **Failure modes.** One row per failure class with trial IDs and
   a one-line description (e.g., "trial 1017: cube slipped from
   right gripper before handoff — teleop demo frequency gap").
7. **Recipe deviations.** Pointer to Section 2.1 of this doc.
8. **Decision.** Does the team take this policy to a next stage
   (hardware eval, larger task) or iterate (more data, chunk size,
   KL weight)?

A Wilson CI is the correct uncertainty for a 0/1 success-rate
estimate, not a Gaussian ±1.96 σ.

```python
# wilson.py — 95% Wilson CI for binomial success rate.
import math


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1 + z**2 / total
    center = p + z**2 / (2 * total)
    rad = z * math.sqrt(p * (1 - p) / total + z**2 / (4 * total**2))
    return (center - rad) / denom, (center + rad) / denom
```

## 3. Validation steps

1. **Repo clone + checkout pins.** The reference `aloha` and `act`
   repos pinned to the commits used; recorded in `pins.txt`.
2. **Data generation.** `data/sim_transfer_cube/episode_*.hdf5`
   produced; `MANIFEST.sha256` matches. Rerunning the recording
   script with the same seed produces identical hashes.
3. **Policy trains.** Training reaches stable L1 (does not NaN); KL
   is non-trivial (not collapsed to 0, not exploding).
4. **Inference loads.** `eval_act.py` loads the checkpoint on the
   target device and runs one rollout without exception.
5. **Rollout harness returns 50 trials.** `eval_policy(...)` produces
   a JSON with 50 trial outcomes, no exceptions.
6. **Success rate within paper range.** On
   `sim_transfer_cube_scripted` the paper reports a success rate on
   the order of 90+ % after ~2000 epochs. If the local number is
   under ~70 %, the recipe audit must identify the deviation (image
   count, batch size, training steps) responsible.
7. **Latency budget.** Policy forward pass is well under one control
   step (20 ms at 50 Hz). Report p50 and p95.
8. **Report committed.** `report.md` present and references the
   trained checkpoint by SHA-256.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Recipe table lists paper defaults + local values + reasons for divergence | Not present | Values only | Values + reasons for every divergence |
| Data regenerated locally under pinned versions with SHA-256 manifest | Downloaded unversioned | Regenerated, no manifest | Regenerated + manifest + versions pinned |
| Chunk size and KL weight at paper defaults, or deviation justified | Changed silently | Changed with weak justification | At paper defaults or divergence tied to a measurement |
| Temporal ensembling enabled at eval with `m` stated | Not used | Used, `m` silent | Used with `m` logged |
| Evaluation reports success rate + Wilson CI | Only mean, no CI | Success rate + Gaussian CI | Success rate + Wilson CI |
| Latency reported (p50, p95) | Absent | Mean only | p50 + p95 on named hardware |
| Failure-mode table classifies at least one failure | Not addressed | Failures listed but unclassified | Failures classified with trial IDs |
| Dataset is signed and committed (manifest + versions) | No manifest | Manifest without versions | Manifest + pinned sim/env versions |
| Decision stated in the report | Absent | Hedged | Clear next step with evidence |

**Pass threshold:** 12 / 18, with **no 0** on the recipe-table,
success-CI, or dataset-manifest rows.

## 5. Common mistakes

- **Downloading a prebuilt dataset and skipping regeneration.** When
  `gym-aloha` or `mujoco` bumps, the dataset drifts and the "paper
  defaults" row of the recipe table becomes a lie.
- **Chunk size 10 on a 2-second task "to speed up training".** Breaks
  the fundamental ACT assumption; compounding error returns.
- **KL weight 1.** The posterior collapses; the CVAE becomes a
  decoder-only model and multimodal demonstrations are averaged
  away.
- **Disabling temporal ensembling at eval.** Policy outputs will be
  jittery and success rate will be lower than expected. If you *do*
  disable it, say so and explain why.
- **Augmenting images with random crops / color jitter without
  reporting.** Can help or hurt; always a recipe deviation.
- **Dropping cameras silently.** Fewer cameras is OK but is a recipe
  change; put it in the table.
- **Reporting mean reward instead of task success.** ALOHA sim tasks
  have shaped rewards; `task_success` from `info` is the ground
  truth.
- **Gaussian CI on a binomial success rate.** With N=50 and p=0.9
  the Gaussian CI is already distorted; use Wilson.
- **Running 5 trials and reporting a percentage.** 5/5 ≠ 100 %. Report
  the CI, which with 5 trials is ~[48, 100] — not interesting.
- **Mixing paper default comparison across sim and hardware.** The
  paper reports sim and hardware separately; conflating them hides
  where the policy fails.
- **No dataset manifest.** Teleop data is a trusted-input channel;
  without a manifest, a silently-modified demo set cannot be
  distinguished from a legitimately regenerated one (OWASP ML02).
- **Reset-propagating temporal ensembler.** Forgetting to reset the
  deque between episodes carries stale chunks from the prior episode
  into the first few steps of the next.
- **No per-trial log.** When a failure happens, the engineer wants to
  replay the exact seed and image stream. Log them.
- **Scaling chunk size up without increasing training steps.** More
  parameters, less data per effective sample; slower convergence.
- **Expecting `sim_transfer_cube` numbers to port to a harder task.**
  The recipe generalizes; the numbers do not.

## 6. References

- **Zhao, Kumar, Levine, Finn — Learning Fine-Grained Bimanual
  Manipulation with Low-Cost Hardware (RSS 2023).** The ACT + ALOHA
  paper; defines the architecture, loss, and the recipe used
  verbatim in Sections 2.2–2.5.
  <https://arxiv.org/abs/2304.13705>
- **Tony Zhao's ALOHA repo.** Reference teleop stack, sim tasks, and
  data format (HDF5 layout) used in Section 2.2.
  <https://github.com/tonyzhaozh/aloha>
- **Tony Zhao's ACT repo.** Reference training script
  (`imitate_episodes.py`) and policy definition used in Section 2.3.
  <https://github.com/tonyzhaozh/act>
- **gym-aloha.** The Gymnasium wrapper used in the sim rollout in
  Section 2.5. <https://github.com/huggingface/gym-aloha>
- **LeRobot.** Practitioner reimplementation of ACT and ALOHA data
  conventions; useful cross-reference for the recipe.
  <https://github.com/huggingface/lerobot>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5,
  2.7, 2.11.** The recipe audit, dataset accounting, and rollout
  table are the Measure artifacts; divergences are the
  Govern/Manage traceability layer.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  Teleop data is a trusted-input channel; the dataset manifest in
  Section 2.2 is the tamper-evidence mitigation.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** The failure-mode taxonomy in the report maps to
  ATLAS's evaluation-under-shift surface, and the CI discipline on
  success rate is the ATLAS-aligned evaluation posture.
  <https://atlas.mitre.org/>
