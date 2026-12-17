# exercise-03: Octo Generalist Policy Walkthrough — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-03-octo-generalist-policy-walkthrough.md`
> Exercise type: architecture walkthrough with worked diagram, design-decision analysis, and grading rubric

## 1. Solution overview

Octo (Octo Model Team, 2024) is the open-source **generalist**
robot policy that runs comfortably on-robot without a server
round-trip. It occupies a different corner of the VLA design space
than OpenVLA: ~ **27 M to 93 M parameters** instead of 7 B, a
**diffusion** action head instead of discrete action tokens, and
**multi-modal task specification** (language, goal image, or both)
instead of language only. Reading Octo is how a practitioner
learns that "VLA" is not a single recipe — it is a family of
design patterns with different inference-cost / generalization
trade-offs.

The exercise asks the learner to **walk through Octo end-to-end**
and produce a design-level artifact that a peer team could use to
decide whether Octo is the right starting point for their
platform. The core deliverables are:

1. A **block diagram** (`diagram.md` with a committed ASCII or
   Mermaid figure) of Octo's data flow: observation tokenizers →
   task tokenizers → readout tokens → Transformer trunk →
   diffusion action head.
2. A **design-decision brief** (`design-decisions.md`) that
   explains, in one paragraph each, why Octo chose (a) a small
   model over a VLM, (b) a diffusion head over a discrete-token
   head, (c) multi-modal task tokens over language-only, (d)
   action chunking over single-step prediction, and (e) a
   ResNet-26 or ViT-S vision tower over a pretrained VLM tower.
3. A **comparison table** (`comparison.md`) with Octo, RT-2, and
   OpenVLA as columns, and parameter count, action head,
   inference rate, task modality, training mixture, and
   weakness as rows.
4. A **"would we pick Octo?" memo** (`decision.md`): a one-page
   recommendation keyed to a team's platform, compute, and
   generalization needs, with a named trade-off.

The grader cares about four things:

1. **Architectural fluency, not surface summarization.** The
   learner can distinguish Octo's *readout tokens* from the task
   tokens from the observation tokens; the diagram makes this
   obvious.
2. **Diffusion-head understanding.** The action head is a
   conditional denoising diffusion model — not a discrete token
   softmax. The learner can state that correctly and name why
   it matters (continuous outputs, no bin-boundary error, native
   action chunking).
3. **Honest comparison.** The comparison table does not treat
   "smaller" or "generalist" as unqualified wins. Octo's weakness
   relative to a VLM-backed policy is semantic reasoning over
   language instructions; the table names this.
4. **A decision, not a leaderboard.** The memo recommends Octo
   or does not, and the trade-off is explicit.

Normative references drawn on below:

- **Octo Model Team — Octo: An Open-Source Generalist Robot
  Policy (2024).** The Octo paper. <https://arxiv.org/abs/2405.12213>
- **Octo GitHub.** Reference implementation.
  <https://github.com/octo-models/octo>
- **Chi et al. — Diffusion Policy: Visuomotor Policy Learning
  via Action Diffusion (RSS 2023).** The diffusion-head
  convention Octo inherits. <https://arxiv.org/abs/2303.04137>
- **Zhao et al. — Action Chunking Transformer (RSS 2023).** The
  action-chunking convention Octo inherits.
  <https://arxiv.org/abs/2304.13705>
- **Open X-Embodiment Collaboration — Open X-Embodiment: Robotic
  Learning Datasets and RT-X Models (2023).** The pretraining
  corpus. <https://arxiv.org/abs/2310.08864>
- **Raffel et al. — T5: Text-to-Text Transfer Transformer (JMLR
  2020).** Octo's language encoder.
  <https://arxiv.org/abs/1910.10683>
- **Dosovitskiy et al. — Vision Transformer (ViT, ICLR 2021).**
  Octo's visual tokenizer for the ViT-S variant.
  <https://arxiv.org/abs/2010.11929>
- **Ho et al. — Denoising Diffusion Probabilistic Models (DDPM,
  NeurIPS 2020).** The denoising objective Octo's action head
  uses. <https://arxiv.org/abs/2006.11239>
- **NIST AI RMF 1.0 — Map 3 (context), Measure 2.5 (training
  distribution characterization), Measure 2.7 (test-env
  validity).** Used in the decision memo to frame the fit between
  Octo's generalist mix and the team's deployment target.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 (AI supply chain), ML10 (model
  artifact integrity).** The Octo weights are HF artifacts;
  provenance review applies.
  <https://owasp.org/www-project-machine-learning-security-top-10/>

## 2. Worked answer and implementation

### 2.1 Block diagram — `diagram.md`

```text
                       OCTO (base, 93M params)

          ┌─────────────── Observation tokens ────────────────┐
          │                                                  │
  Camera  │  Image0 ─── ViT-S/16 patch embed ── N visual toks │
  stream  │  Image1 ─── ViT-S/16 patch embed ── N visual toks │
          │  ...  (observation history, typically 2 frames)  │
          └──────────────────────────┬───────────────────────┘
                                     │
          ┌─────────────── Task tokens ───────────────────────┐
          │                                                  │
  Lang    │  "pick up the red cup" ── T5-Base ── M text toks │
  Goal    │  Goal image ──────────── ViT-S/16 ── N visual toks│
          │  (one or both can be absent)                     │
          └──────────────────────────┬───────────────────────┘
                                     │
                                     ▼
            ┌──────────────────────────────────────────┐
            │ Transformer trunk (12 layers, 93M total) │
            │   • causal across time                   │
            │   • full attention within a timestep     │
            │   • readout tokens inserted at each step │
            └───────────────┬──────────────────────────┘
                            │
                            ▼
            ┌─────── Readout token h_r (per timestep) ────────┐
            │ Diffusion action head (MLP denoiser, K steps)    │
            │   • conditions on h_r                            │
            │   • denoises an action chunk a_t … a_{t+H-1}     │
            │   • chunk length H = 4 (default)                 │
            └──────────────────────────┬───────────────────────┘
                                       │
                                       ▼
                   Action chunk (continuous), executed open-loop
                   for H steps or re-planned every step.
```

Design-decision labels on the diagram (every arrow deserves a
paragraph in `design-decisions.md`):

- **Multiple tokenizers feed one trunk.** The trunk doesn't know
  "language vs. image vs. goal"; everything is a token with a
  learned type embedding.
- **Readout tokens are trainable placeholders.** They are the
  Transformer's "action register" — they attend to the context
  but do not appear in the input. Their output is the diffusion
  head's conditioning.
- **Diffusion head emits a chunk, not a step.** Chunking is an
  ACT-style design; it is an explicit architectural choice, not
  an afterthought.

### 2.2 Design-decision brief — `design-decisions.md`

```markdown
# Why Octo made these five choices

## 1. Small model (93 M) over a VLM-backed policy
Octo is intentionally small enough to run on-robot at 7–50 Hz
without quantization or a server round-trip. The paper's claim is
not that Octo matches RT-2 on semantic generalization — it does
not. The claim is that **a small transformer trained on 800 K
cross-embodiment trajectories can be a useful generalist for
teams that cannot run a 7 B model on-robot** (Octo §4). This is
the inverse trade-off of OpenVLA: lose semantic reasoning, gain
latency and operational simplicity.

## 2. Diffusion action head over discrete-token head
RT-1, RT-2, and OpenVLA all tokenize actions into 256 bins per
dim and use a categorical cross-entropy head. That works, but it
(a) introduces bin-boundary quantization error on precise tasks,
(b) ties the action head to a vocabulary, (c) does not naturally
emit a *chunk* of future actions.
Octo instead uses a conditional denoising-diffusion head
(Chi et al. 2023; Ho et al. 2020). The head takes the readout
token h_r as the condition and denoises an H-step action chunk
from Gaussian noise. This lets Octo (a) emit continuous actions
without a vocabulary, (b) model multi-modal action distributions
natively (two plausible paths get two modes), and (c) emit a
chunk with no extra machinery. The cost is K diffusion steps per
inference (K = 50 at train, usually K = 10 at deploy with
DDIM-style sampling).

## 3. Multi-modal task tokens over language-only
Octo accepts the task as any combination of:
- a natural-language instruction (encoded by T5-Base),
- a goal image (encoded by the same ViT as observations),
- both.
This is important in practice because many OXE datasets are
language-sparse (motion capture, play data) but goal-image-rich.
A language-only policy cannot be pretrained on those; Octo can.
At inference, the team picks the modality that fits the UX — a
language box, a photo of the desired end-state, or both.

## 4. Action chunking over single-step prediction
Zhao et al.'s ACT paper (2023) showed that predicting a fixed-
length chunk of future actions, then executing some prefix of it
open-loop, is both easier to train and more robust at deploy.
Octo adopts H = 4 by default. The policy still re-plans every
step at inference; the chunk is there to regularize training
(the model has to predict a *coherent* short trajectory, not a
single step that might be noise-dominated).

## 5. Small vision tower (ResNet-26 or ViT-S/16) over a pretrained
   VLM tower
A VLM tower (as in OpenVLA's SigLIP+DINOv2 fusion) is powerful
but large and slow. Octo's generalist claim rests on *data scale*
(800 K trajectories), not visual representation scale. The small
vision tower is co-trained with the trunk from scratch for the
small variant, or initialized from a public ViT-S for the base
variant. This keeps the whole model on a single ≤ 24 GB GPU for
training and inference.
```

### 2.3 Comparison table — `comparison.md`

| Axis | RT-2 (2023) | OpenVLA (2024) | Octo-Base (2024) |
|---|---|---|---|
| Parameter count | 12–55 B (PaLM-E / PaLI-X) | 7 B (Llama-2 + fused vision) | 93 M |
| Action head | Discrete token, 256 bins / dim, categorical CE | Discrete token, 256 bins / dim, categorical CE | Conditional diffusion, continuous action chunk |
| Action chunk? | No (single step) | No (single step; can be stacked externally) | Yes, H = 4 steps by default |
| Task modality | Language | Language | Language or goal-image or both |
| Vision tower | VLM's native vision | Fused SigLIP + DINOv2 | ViT-S/16 or ResNet-26 |
| Inference rate (bf16) | 1–3 Hz (server) | ~ 6 Hz on A100 | 10–50 Hz on-robot |
| Pretraining data | VLM web + RT-1 robot | OXE (970 K eps) + Prismatic VLM data | OXE (800 K eps) |
| Fine-tunable on 1 GPU? | No | LoRA yes, full no | Full fine-tune on a single 24 GB GPU |
| Semantic-generalization claim | Yes, emergent (RT-2 §5.2) | Inherited from VLM | No strong claim; Octo is a motor-skill generalist |
| Named weakness | Inference cost | OOD language robustness regresses under LoRA | No semantic reasoning; language-sparse regime |
| License (model weights) | Not released | Apache 2.0 | MIT |

### 2.4 Decision memo — `decision.md`

```markdown
# Would we pick Octo for the next platform?

## Context
Team has:
- One robot platform (<arm, gripper, DoF>).
- Compute budget: <on-robot Orin NX / on-server GPU / etc.>.
- Demos on hand: <N> teleop episodes on the platform.
- Language-flexibility requirement: <low / medium / high>.

## Three options revisited
- Option A: OpenVLA + LoRA fine-tune (exercise-02).
- Option B: Octo base + full fine-tune on the platform data.
- Option C: train a Diffusion Policy from scratch on the
  platform data alone (no generalist pretraining).

## Recommendation
Pick **Octo + full fine-tune** when all four are true:
1. The platform cannot host a 7 B model at interactive rates.
2. Demos on the platform are < 50 K episodes — Octo's generalist
   pretraining gives a useful init.
3. Language-flexibility is low-to-medium (the UX does not require
   chain-of-thought over natural-language instructions).
4. The action space is close to one of OXE's common embodiment
   families (single-arm 6-DoF + gripper, bimanual 7+7-DoF).

Pick OpenVLA + LoRA when language flexibility is the product
requirement and the team can accept server-side inference.
Pick Diffusion Policy from scratch when demos are task-specific
and plentiful (≥ 1 K episodes on the platform for a single task)
and no language conditioning is needed.

## Risks named
- OWASP ML06: Octo checkpoint is an HF artifact; pin the sha.
- OWASP ML10: when fine-tuning, re-run action-stats
  computation; the released Octo stats will not match the
  platform's action semantics.
- NIST AI RMF Measure 2.7: Octo was pretrained on OXE, which is
  biased toward single-arm manipulation; validate the
  deployment task's embodiment matches before relying on
  zero-shot performance.
- NIST AI RMF Measure 2.11: the generalist prior makes Octo
  "confidently wrong" on tasks far from OXE (dynamic locomotion,
  dexterous in-hand manipulation). Flag these in the eval plan.
```

### 2.5 Worked rollout pattern — pseudocode

```python
# pseudocode for an Octo inference step
# (full reference implementation lives in github.com/octo-models/octo)

def act(policy, obs_window, task_tokens, chunk_len=4, k_denoise=10):
    """
    obs_window: dict { "image_primary": (T, H, W, 3), "proprio": (T, D) }
    task_tokens: dict with "language_instruction" OR "image_goal" OR both
    """
    # 1. Tokenize observations and task.
    obs_toks = policy.tokenize_observations(obs_window)
    task_toks = policy.tokenize_task(task_tokens)
    readout_toks = policy.make_readout_tokens(n=chunk_len)

    # 2. Concatenate and run the trunk once.
    toks = concat([obs_toks, task_toks, readout_toks])
    hidden = policy.trunk(toks)  # (N_toks, d_model)

    # 3. Pull out the readout-token hidden states.
    h_readout = hidden[-chunk_len:]  # (chunk_len, d_model)

    # 4. Diffusion-denoise an action chunk conditioned on h_readout.
    a = randn((chunk_len, action_dim))  # noise
    for k in reversed(range(k_denoise)):
        a = policy.diffusion_head.denoise_step(a, h_readout, k)
    return a  # (chunk_len, action_dim), execute a[0] now
```

Design decisions visible in the pseudocode:

- **One trunk pass per inference step.** The K diffusion steps
  are *outside* the trunk and much cheaper. This is why Octo can
  hit 10–50 Hz where a 7 B VLM cannot.
- **Readout tokens are the only thing the diffusion head sees.**
  Everything else — vision, language, goal image, proprio —
  influences the policy only through h_readout. Debugging a
  bad Octo policy almost always starts by logging h_readout.
- **Execute `a[0]`, keep `a[1:]` for warm-start.** Re-running
  diffusion every step is the standard inference mode; execute-
  chunk-then-re-plan is a cheaper alternative with slightly
  worse robustness.

## 3. Validation steps

1. **Diagram check.** `diagram.md` contains a block diagram with
   at least five labelled blocks: observation tokenizer, task
   tokenizer, trunk, readout tokens, diffusion head.
2. **Design-decisions check.** Five paragraphs, one per design
   choice listed in §2.2; each paragraph names the paper section
   or figure that supports the claim.
3. **Comparison check.** The comparison table has three columns
   (RT-2, OpenVLA, Octo) and ≥ 8 rows; the "action head" row
   correctly identifies Octo's head as diffusion, not discrete
   tokens.
4. **Decision-memo check.** `decision.md` names one option (not
   "it depends"), gives four conditions under which that option
   is right, and lists ≥ 2 risks mapped to OWASP / NIST rows.
5. **Pseudocode check.** The rollout pseudocode shows the trunk
   running **once** per inference step and the diffusion head
   running K times; this is the single most common conceptual
   confusion about Octo and is explicitly graded.
6. **Primary-source check.** Every claim in the comparison table
   cites either the Octo paper, the OpenVLA paper, or the RT-2
   paper; blog-post citations fail.
7. **Weight-provenance check.** The decision memo names OWASP
   ML06 as the Octo checkpoint risk and specifies "pin the sha"
   as the mitigation.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Diagram with ≥ 5 labelled blocks | Missing | Fewer than 5 | Full data flow with readout tokens called out |
| Readout tokens distinguished from task and observation tokens | Collapsed | Named but not explained | Named and explained in design-decisions.md |
| Action head correctly identified as diffusion | Called "discrete tokens" | Named but not explained | Named with Chi et al. 2023 citation and chunk length |
| Multi-modal task spec called out | Missing | Named but only language | Named with language + goal-image, each with a tokenizer |
| Comparison table has RT-2 / OpenVLA / Octo columns | ≤ 1 column | 2 columns | All 3 with ≥ 8 rows |
| Comparison table includes inference rate | Missing | Only Octo | All three |
| Decision memo names a condition set | Missing | Decision only | Decision + ≥ 4 conditions |
| Risks mapped to OWASP / NIST / ATLAS codes | Generic risk prose | 1 code named | ≥ 2 codes named and matched to a specific surface |
| Pseudocode shows single trunk pass per inference step | Trunk per diffusion step | Not shown | Explicit; comment stating chunk re-use |
| Primary-source citations only | Blog posts | Mixed | Only papers / official docs |

**Pass threshold:** 14 / 20, with **no 0** on "action head
correctly identified" and "decision memo names a condition set."

## 5. Common mistakes

- **Calling Octo's action head "discrete tokens."** It is not.
  This is the single most common conceptual error; the paper is
  explicit (§3.2).
- **Running the trunk K times per inference step.** The trunk
  runs *once*; the diffusion head runs K times. Mixing this up
  makes Octo look much slower than it is.
- **Collapsing task tokens and observation tokens.** They are
  different token groups with different type embeddings; the
  diagram must separate them.
- **Treating Octo as a direct competitor to RT-2.** It is not —
  Octo trades semantic reasoning for latency and open-source
  weights. The comparison table should show this as a trade-off,
  not a loss.
- **Omitting the "no strong semantic-generalization claim" row.**
  Octo's paper does not claim RT-2-level emergent reasoning. A
  learner who writes "Octo also has emergent capabilities" has
  not read §4.
- **Ignoring action chunking.** The chunk length (H = 4 default)
  is an architectural choice; dropping it changes Octo's
  training dynamics.
- **Forgetting the T5 language encoder.** Octo does not use a
  Llama-style decoder for language — it uses T5-Base as an
  *encoder*. The language tokens are *encoder* outputs attended
  to by the trunk.
- **Running Octo at default diffusion-step count at inference.**
  The paper uses 50 denoise steps at training; deploying at 10
  (DDIM-style) is standard. 50 at deploy is slow and wastes
  compute.
- **Using the released action normalization on a new platform.**
  Like OpenVLA, Octo ships with per-dataset action stats baked
  in. Fine-tuning on a new embodiment requires recomputing
  these stats (OWASP ML10: model artifact integrity — the
  "model" includes the normalizer).
- **Treating Octo-Small and Octo-Base as interchangeable.**
  Small is ~27 M, Base is ~93 M; they have different vision
  towers (ResNet-26 vs. ViT-S/16) and different inference
  rates. The decision memo should not confuse them.

## 6. References

- Octo Model Team — Octo: An Open-Source Generalist Robot Policy
  (2024). <https://arxiv.org/abs/2405.12213>
- Octo GitHub. <https://github.com/octo-models/octo>
- Chi et al. — Diffusion Policy (RSS 2023).
  <https://arxiv.org/abs/2303.04137>
- Zhao et al. — Action Chunking Transformer (RSS 2023).
  <https://arxiv.org/abs/2304.13705>
- Ho et al. — DDPM (NeurIPS 2020).
  <https://arxiv.org/abs/2006.11239>
- Raffel et al. — T5 (JMLR 2020).
  <https://arxiv.org/abs/1910.10683>
- Dosovitskiy et al. — ViT (ICLR 2021).
  <https://arxiv.org/abs/2010.11929>
- Open X-Embodiment Collaboration (2023).
  <https://arxiv.org/abs/2310.08864>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
