# exercise-04: π₀ Flow-Matching VLA Walkthrough — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-04-pi-zero-flow-matching-vla-walkthrough.md`
> Exercise type: architecture walkthrough with worked diagram, flow-matching math primer, and grading rubric

## 1. Solution overview

π₀ (Physical Intelligence, 2024) is the first *production-oriented*
open-weights VLA that pairs a pretrained vision-language model
with a **flow-matching** action head and treats on-robot control
at 50 Hz as a first-class requirement. The design is adjacent to
Octo (continuous action head, chunked output) but trades Octo's
small co-trained trunk for PaliGemma-3B's inherited language and
visual understanding. Reading π₀ is how a practitioner learns
that "discrete action tokens vs. diffusion vs. flow matching" is
a real design axis, not an aesthetic preference.

The exercise asks the learner to **walk through π₀ end-to-end**
and build the mental model a peer team would need to decide
whether to build a π₀-shaped stack. The core deliverables are:

1. A **block diagram** (`diagram.md`) of π₀'s data flow:
   observation and language into the PaliGemma trunk, trunk's
   hidden states into the **action expert**, flow-matching
   integration over an action chunk.
2. A **flow-matching primer** (`flow-matching.md`) explaining
   the one-paragraph difference between flow matching and
   diffusion, with the exact training objective and the
   inference-time ODE integrator.
3. A **design-decision brief** (`design-decisions.md`) covering
   why π₀ chose (a) flow matching over diffusion, (b) a
   separate action expert over a shared trunk, (c) 50 Hz / 50-
   step chunk over 3 Hz single-step, (d) PaliGemma over Llama,
   and (e) a mixture-of-embodiments dataset over single-platform
   fine-tune.
4. A **comparison table** (`comparison.md`) with Octo, OpenVLA,
   and π₀ as columns and ≥ 8 design axes as rows.
5. A **decision memo** (`decision.md`) naming when π₀ is the
   right base and when it is not, with risks mapped to OWASP /
   NIST / ATLAS.

The grader cares about four things:

1. **Flow-matching understanding, not vibe.** The learner can
   write the one-line flow-matching objective and state why it
   is simpler than diffusion's noise-prediction objective.
2. **Action-expert architecture.** The action expert is a
   *second transformer* that reads the VLM's hidden states; it
   is not a head on top of the VLM. The diagram and brief make
   this unambiguous.
3. **50 Hz as a design driver.** The learner can explain why
   flow matching + chunking makes 50 Hz feasible and why RT-2's
   discrete-token head cannot.
4. **Honest limits.** π₀'s open weights are PaliGemma-based and
   inherit its licensing; its training mixture is proprietary
   in part. The brief acknowledges both.

Normative references drawn on below:

- **Black et al. (Physical Intelligence) — π₀: A Vision-Language-
  Action Flow Model for General Robot Control (2024).** The π₀
  paper. <https://arxiv.org/abs/2410.24164>
- **openpi GitHub (Physical Intelligence).** Reference
  implementation and released checkpoints.
  <https://github.com/Physical-Intelligence/openpi>
- **Lipman et al. — Flow Matching for Generative Modeling (ICLR
  2023).** The flow-matching objective π₀ uses.
  <https://arxiv.org/abs/2210.02747>
- **Beyer et al. — PaliGemma: A Versatile 3B VLM for Transfer
  (2024).** π₀'s base VLM.
  <https://arxiv.org/abs/2407.07726>
- **Zhai et al. — SigLIP: Sigmoid Loss for Language Image Pre-
  Training (2023).** PaliGemma's vision tower.
  <https://arxiv.org/abs/2303.15343>
- **Gemma Team — Gemma: Open Models Based on Gemini Research
  (2024).** PaliGemma's language trunk.
  <https://arxiv.org/abs/2403.08295>
- **Ho et al. — DDPM (NeurIPS 2020).** Diffusion-baseline
  comparison. <https://arxiv.org/abs/2006.11239>
- **Chi et al. — Diffusion Policy (RSS 2023).** Prior art the
  paper positions against. <https://arxiv.org/abs/2303.04137>
- **Open X-Embodiment Collaboration (2023).** Cross-embodiment
  corpus analogue. <https://arxiv.org/abs/2310.08864>
- **NIST AI RMF 1.0 — Map 3, Measure 2.5, 2.7, 2.11.**
  Deployment-context framing for the decision memo.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 (AI supply chain), ML10 (artifact
  integrity).** PaliGemma and openpi are HF artifacts; license
  and provenance matter.
  <https://owasp.org/www-project-machine-learning-security-top-10/>

## 2. Worked answer and implementation

### 2.1 Block diagram — `diagram.md`

```text
                      π₀ (PaliGemma-3B + action expert)

   Camera(s) ─── SigLIP ViT ──┐
                              │
   Language ─── Gemma tokenizer ───┐
                                  │
                                  ▼
                 ┌────────────────────────────────┐
                 │ PaliGemma trunk (3B params,    │
                 │   SigLIP + Gemma-2B decoder)   │
                 │                                │
                 │  Hidden states h_t ∈ R^d       │
                 │  (one per text / image token)  │
                 └───────────────┬────────────────┘
                                 │
                                 │ (cross-attend as context)
                                 ▼
      ┌────────────────────────────────────────────────┐
      │ Action expert (≈ 300 M params, separate Tx)   │
      │                                                │
      │ Input tokens:                                  │
      │   • noise-conditioned action chunk a_τ         │
      │   • proprioception                             │
      │   • flow-time embedding τ ∈ [0, 1]             │
      │                                                │
      │ Cross-attention to PaliGemma hidden states     │
      │                                                │
      │ Output: velocity field v_θ(a_τ, τ, context)    │
      └──────────────────────────┬─────────────────────┘
                                 │
                                 ▼
             ODE integrator (K Euler steps, τ: 0 → 1)
                                 │
                                 ▼
             Action chunk a_1 ∈ R^{H × A}
             (H = 50 steps × A = 14 DoF at 50 Hz)
```

Design-decision labels on the diagram:

- **Separate action expert.** The expert is its own transformer
  stack. It reads PaliGemma's hidden states but does not share
  parameters with them. This is the single most consequential
  architectural choice vs. OpenVLA (where the LLM *is* the
  action head).
- **Flow-time embedding.** The action expert is conditioned on
  the integration time τ ∈ [0, 1]; the same expert handles the
  whole denoising trajectory. There is no per-step head.
- **Action chunk, not single step.** The expert outputs 50
  actions × 14 DoF, executed at 50 Hz = 1 s of control, then
  re-planned. This matches Octo's chunking philosophy and is
  the reason π₀ can hit high-frequency control with a VLM in
  the loop.

### 2.2 Flow-matching primer — `flow-matching.md`

```markdown
# Flow matching, for a diffusion-trained practitioner

## Diffusion in one line (Ho et al. 2020)
Given a data point a_0 (e.g., an action chunk), sample Gaussian
noise ε ~ N(0, I) and a noise level t. Train a network ε_θ to
predict ε from the noised sample a_t = α_t · a_0 + σ_t · ε:
  L_diff = E_{t, a_0, ε}  ||ε − ε_θ(a_t, t)||²
At inference, run the reverse SDE / DDIM for K steps.

## Flow matching in one line (Lipman et al. 2023)
Given a data point a_1 (your target action chunk) and a sample
from a simple prior a_0 ~ N(0, I), linearly interpolate:
  a_τ = (1 − τ) · a_0 + τ · a_1,  τ ∈ [0, 1]
The exact conditional velocity field is:
  u(a_τ, τ | a_0, a_1) = a_1 − a_0
Train a network v_θ to match this velocity, conditioned on τ and
the task context c:
  L_FM = E_{τ, a_0, a_1, c}  ||v_θ(a_τ, τ, c) − (a_1 − a_0)||²

## Why π₀ picks flow matching over diffusion
1. **Simpler loss.** No α_t / σ_t schedule to pick; the velocity
   field for the straight-line interpolant is known in closed
   form.
2. **Straight-line paths are easy to integrate.** At inference,
   solve the ODE
     da/dτ = v_θ(a_τ, τ, c)
   with 10 Euler steps (empirically), vs. 50+ for DDPM.
3. **Continuous actions, native chunking.** Same advantage as
   diffusion policy; neither suffers quantization error or needs
   a token vocabulary.

## What this costs
Flow matching requires the same forward-pass count at inference
as DDIM (≈ 10 steps). The dominant inference cost is the action
expert's forward pass per integration step; see §2.4 for how π₀
amortizes this.

## References
- Lipman et al., Flow Matching for Generative Modeling (ICLR
  2023). <https://arxiv.org/abs/2210.02747>
- Ho et al., DDPM (NeurIPS 2020).
  <https://arxiv.org/abs/2006.11239>
```

### 2.3 Design-decision brief — `design-decisions.md`

```markdown
# Why π₀ made these five choices

## 1. Flow matching over diffusion
Flow matching is empirically simpler and competitive with
diffusion on continuous-action generation at matched step count.
π₀'s paper reports stable training and 10-step inference with
Euler integration (§3). The design rationale is engineering, not
theory: fewer knobs (no noise schedule), fewer inference steps,
same expressivity.

## 2. Separate action expert over shared trunk
OpenVLA treats the LLM as both language model and action head —
the LLM produces action tokens from the same weights it uses to
answer VQA. π₀ instead introduces a *separate* 300 M parameter
action expert that reads PaliGemma's hidden states via
cross-attention. Why:
  • The expert can be sized for inference latency independent of
    the VLM.
  • The VLM is pretrained for language; cross-attending to its
    hidden states preserves that representation instead of
    perturbing it with action-regression gradients.
  • The expert can be finetuned (or replaced) per embodiment
    without re-training the 3 B VLM.

## 3. 50 Hz / 50-step chunk over 3 Hz single-step
Legacy RT-2-style VLAs operate at 1–3 Hz because each inference
is a VLM forward pass that emits a single action. π₀ amortizes
VLM compute by:
  • running PaliGemma **once per chunk** (every 50 motor steps
    at 50 Hz = 1 s),
  • running the action expert **K ≈ 10 times per chunk** inside
    the ODE integrator.
This yields 50 Hz motor control with a 3 B VLM in the loop — the
design driver, not an afterthought (§4).

## 4. PaliGemma over Llama
PaliGemma (SigLIP vision + Gemma 2B) is a 3 B parameter VLM.
Choosing it over Llama-2 7B (OpenVLA's base) trades modest
linguistic capacity for:
  • Better inference latency (3 B vs. 7 B).
  • A built-in vision tower (SigLIP) that is already
    co-tokenized with the language trunk — no fusion recipe
    needed.
  • Open weights with a clear license.

## 5. Mixture-of-embodiments dataset over single-platform
Like OXE / RT-X and Octo, π₀ pools data across many robot
platforms. The mix is partly proprietary (Physical Intelligence's
own fleet) and partly public (OXE-adjacent). The mixture
weighting is hand-tuned (as in RT-X). A deployer who cares about
the mix must consult the paper's §5 and openpi's data card.
```

### 2.4 Inference pseudocode

```python
# pseudocode for a π₀ inference step
# (full reference implementation lives in github.com/Physical-Intelligence/openpi)

def act_chunk(policy, image, instruction, proprio,
              chunk_len=50, k_integrate=10):
    """
    Returns a 50-step action chunk; execute at 50 Hz.
    """
    # 1. Run the VLM trunk ONCE per chunk.
    vlm_hidden = policy.paligemma.encode(image=image, text=instruction)

    # 2. Initialize from prior; integrate the flow ODE.
    a = randn((chunk_len, action_dim))  # a_0 ~ N(0, I)
    tau_grid = linspace(0.0, 1.0, k_integrate + 1)
    for i in range(k_integrate):
        tau = tau_grid[i]
        dtau = tau_grid[i + 1] - tau
        v = policy.action_expert(a, tau, proprio, context=vlm_hidden)
        a = a + dtau * v  # Euler step along v_θ
    return a  # execute at 50 Hz, re-plan at the end


# On-robot control loop
while running:
    chunk = act_chunk(policy, cam_image, instruction, proprio)
    for step in chunk:
        send_to_motors(step)
        sleep(1 / 50)  # 50 Hz
```

Design decisions visible in the pseudocode:

- **VLM runs once per chunk.** The expensive forward pass is
  paid 1× per 50 motor steps, not every step.
- **Euler integration, not RK4.** Straight-line interpolants
  justify Euler; empirically K = 10 Euler steps is sufficient.
- **Context is cached.** `vlm_hidden` is computed once and
  cross-attended to K times by the action expert. The expert's
  forward pass is cheap because the context tokens are
  precomputed.

### 2.5 Comparison table — `comparison.md`

| Axis | OpenVLA (2024) | Octo-Base (2024) | π₀ (2024) |
|---|---|---|---|
| Parameter count | 7 B | 93 M | ≈ 3.3 B (PaliGemma 3 B + action expert 300 M) |
| Base VLM | Llama-2 7B + fused SigLIP + DINOv2 | None (trained from scratch) | PaliGemma 3 B (SigLIP + Gemma-2B) |
| Action head | Discrete tokens, 256 bins / dim | Conditional diffusion, continuous | **Flow matching**, continuous |
| Action-head location | Inside the LLM (same weights) | Small MLP conditioned on readout tokens | **Separate action expert** (300 M, cross-attends to VLM) |
| Chunk length (H) | 1 | 4 | 50 |
| Control rate | 6 Hz (A100, bf16) | 10–50 Hz | 50 Hz |
| Inference steps / chunk | 1 LLM forward | 1 trunk + 10 diffusion steps | 1 VLM + 10 flow steps |
| Task modality | Language | Language + goal image | Language (openpi variants add goal-image) |
| Pretraining data | OXE 970 K + Prismatic | OXE 800 K | OXE + PI proprietary fleet (≈ 10 K hours) |
| Open weights? | Yes, Apache 2.0 | Yes, MIT | Yes, Apache 2.0 (via openpi) |
| License on inherited base | Llama community license | None | PaliGemma / Gemma license (check) |
| Named weakness | OOD language under LoRA | No strong semantic generalization | Mix is partly proprietary; public data card partial |

### 2.6 Decision memo — `decision.md`

```markdown
# Would we pick π₀ for the next platform?

## Context
Team has:
- One robot platform, control rate requirement: <50 Hz? 10 Hz?>.
- Compute: <on-robot GPU / on-server GPU / hybrid>.
- Demos: <N> teleop episodes on the platform.
- Language-flexibility requirement: <low / medium / high>.
- Licensing posture: <permissive / restrictive> for PaliGemma.

## Recommendation
Pick **π₀** as the base when all four are true:
1. Required control rate is ≥ 30 Hz (OpenVLA cannot meet this;
   Octo can but gives up linguistic reasoning).
2. Natural-language instruction flexibility matters (Octo is
   weaker here; π₀'s PaliGemma base is competitive).
3. Team can accept the PaliGemma / Gemma license terms and sha-
   pin the openpi checkpoint release.
4. Team has enough GPU memory for a 3 B VLM + 300 M expert
   (practically ≥ 24 GB at bf16 inference).

Fall back to Octo when the team cannot host a 3 B VLM at all.
Fall back to OpenVLA when the control-rate requirement is met by
server-side 6 Hz inference (short-horizon pick-and-place is a
common example).

## Risks
- OWASP ML06 (supply chain): openpi + PaliGemma checkpoints
  must be sha-pinned; both are HF artifacts.
- OWASP ML10 (artifact integrity): action-normalization stats
  ship as part of the model; do not swap them without recomputing.
- OWASP ML02 (poisoning): a fraction of π₀'s training mix is
  proprietary and not auditable; treat the base checkpoint as a
  trusted-but-opaque upstream, not as a well-documented corpus.
- NIST AI RMF Measure 2.5 / 2.7: π₀'s generalist mix skews
  manipulation-heavy; locomotion and dexterous in-hand tasks
  require own-data fine-tuning and own-eval.
- NIST AI RMF Measure 2.11: the 50 Hz chunk is **open-loop for
  1 s between re-plans**; a chunk that becomes stale under
  contact disturbance can fail silently. The deployment plan
  must include either (a) sensor-based chunk abort or (b)
  shorter chunks under contact.
```

## 3. Validation steps

1. **Diagram check.** `diagram.md` shows the PaliGemma trunk,
   the separate action expert, cross-attention between them,
   the flow-time embedding, and the ODE integrator.
2. **Flow-matching primer check.** `flow-matching.md` contains
   the exact velocity field for the straight-line interpolant
   (`u = a_1 − a_0`) and the loss (`||v_θ − (a_1 − a_0)||²`).
3. **Design-decisions check.** Five paragraphs, one per design
   choice, each citing the paper's section or figure.
4. **Comparison table check.** Three columns, ≥ 10 rows, with
   the "action head location" row correctly showing π₀'s
   *separate action expert* vs. OpenVLA's *shared LLM*.
5. **Pseudocode check.** The pseudocode runs the VLM **once per
   chunk** and the action expert **K times per chunk**. Grader
   fails any implementation that runs the VLM K times.
6. **Chunk-length check.** The chunk length in the comparison
   table and the diagram agree (H = 50 by default).
7. **Risks check.** The decision memo names ≥ 3 risks mapped to
   specific OWASP / NIST rows, including the 1-second open-loop
   chunk and the partial proprietary mix.
8. **Primary-source check.** All citations are papers or
   official project repos; no blog posts.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Diagram shows separate action expert | Collapsed into the VLM | Named but not wired | Fully wired with cross-attention |
| Action head correctly identified as flow matching | Called "diffusion" or "tokens" | Named but not explained | Named with Lipman et al. 2023 citation and loss |
| Flow-matching loss stated with the straight-line velocity | Missing | Partial | Exact `L_FM` and `u = a_1 − a_0` |
| Chunk length and control rate stated (50 / 50 Hz) | Missing | One of two | Both named |
| VLM runs once per chunk (pseudocode) | VLM in the integration loop | Ambiguous | Explicitly outside |
| Comparison table has 3 columns and ≥ 8 rows | ≤ 1 column | 2 columns | 3 columns, ≥ 10 rows |
| Decision memo names a condition set | Missing | Decision only | Decision + ≥ 4 conditions |
| Risks named and mapped | Generic risk prose | 1 mapped risk | ≥ 3 mapped (including 1 s open-loop chunk) |
| License of inherited base (PaliGemma / Gemma) noted | Missing | Named | Named with "sha-pin before use" mitigation |
| Primary-source citations only | Blog posts | Mixed | Papers + official repos only |

**Pass threshold:** 14 / 20, with **no 0** on "action head
identified as flow matching" and "VLM runs once per chunk."

## 5. Common mistakes

- **Calling π₀'s head "diffusion."** It is flow matching. The
  objective and the integrator are different; this is a
  factual error, not a stylistic one.
- **Treating the action expert as a head on top of the VLM.**
  It is a *separate transformer* that cross-attends to the VLM;
  this is the single most important architectural difference
  vs. OpenVLA.
- **Running the VLM once per flow-integration step.** This
  destroys π₀'s 50 Hz guarantee and misrepresents the compute
  profile. In π₀, the VLM is amortized across the whole chunk.
- **Omitting chunk length (H = 50) from the diagram.** The
  chunk size is what makes 50 Hz feasible; dropping it hides
  the design driver.
- **Writing the flow-matching loss with the diffusion
  parametrization.** `||ε − ε_θ||²` is diffusion; flow matching
  uses `||v_θ − (a_1 − a_0)||²` for the straight-line
  interpolant. The two are related but not interchangeable.
- **Ignoring the open-loop-chunk risk.** A 1-second chunk is
  wonderful for latency and terrifying for safety under contact.
  The decision memo must call this out.
- **Skipping the PaliGemma license step.** π₀'s open weights
  inherit PaliGemma's license terms. A deployer who does not
  check this is accepting unknown license risk (OWASP ML06).
- **Treating the proprietary mix as insignificant.** Part of
  π₀'s training data is Physical Intelligence's own fleet data
  and is not released. The decision memo must name this.
- **Using Octo-style action chunking without Octo's assumptions.**
  Octo chunks H = 4 because it re-plans every step; π₀ chunks
  H = 50 because it re-plans every second. These are different
  operating points, not the same recipe.
- **Writing "π₀ is RT-2 but open."** No. π₀'s action head is
  flow-matching-continuous; RT-2's is discrete-tokenized. The
  inference trajectory is different.

## 6. References

- Black et al. — π₀: A Vision-Language-Action Flow Model for
  General Robot Control (2024). <https://arxiv.org/abs/2410.24164>
- openpi GitHub (Physical Intelligence).
  <https://github.com/Physical-Intelligence/openpi>
- Lipman et al. — Flow Matching for Generative Modeling (ICLR
  2023). <https://arxiv.org/abs/2210.02747>
- Beyer et al. — PaliGemma (2024).
  <https://arxiv.org/abs/2407.07726>
- Zhai et al. — SigLIP (2023).
  <https://arxiv.org/abs/2303.15343>
- Gemma Team — Gemma (2024).
  <https://arxiv.org/abs/2403.08295>
- Ho et al. — DDPM (NeurIPS 2020).
  <https://arxiv.org/abs/2006.11239>
- Chi et al. — Diffusion Policy (RSS 2023).
  <https://arxiv.org/abs/2303.04137>
- Open X-Embodiment (2023). <https://arxiv.org/abs/2310.08864>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
