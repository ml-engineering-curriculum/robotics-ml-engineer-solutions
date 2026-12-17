# exercise-05: Isaac GR00T Humanoid Foundation Model Walkthrough — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-05-isaac-groot-humanoid-foundation-model-walkthrough.md`
> Exercise type: architecture walkthrough with worked diagram, dual-system design analysis, and grading rubric

## 1. Solution overview

Isaac GR00T N1 (NVIDIA, March 2025) is the first open-weights
foundation model that was *explicitly designed for humanoid*
whole-body control. Unlike RT-*, OpenVLA, Octo, or π₀ — which
target table-top single-arm manipulation and were retrofitted to
humanoids where possible — GR00T N1's architecture, data mix, and
action space are built around the humanoid end state from day one.
Reading GR00T is how a practitioner learns that "robot foundation
model" is a body-plan-dependent abstraction, and that the
humanoid stack is a different product from the manipulation stack.

The exercise asks the learner to **walk through GR00T N1** —
architecture, data, embodiment-projector pattern, training recipe
— and produce a design artifact that a humanoid-robot team could
use to decide whether to adopt it. The core deliverables are:

1. A **block diagram** (`diagram.md`) of GR00T N1's dual-system
   architecture: System 2 (VLM, "slow thinking") and System 1
   (Diffusion Transformer, "fast thinking"), with the connection
   between them explicitly drawn.
2. A **dual-system brief** (`dual-system.md`) explaining why
   NVIDIA picked a Kahneman-style split, what each system
   contributes, and how the training objective is distributed
   between them.
3. A **data mix brief** (`data-mix.md`) covering the three data
   families GR00T N1 is trained on (real humanoid demos, human
   egocentric video, synthetic Isaac Sim rollouts) and the
   embodiment-projector pattern that lets one checkpoint serve
   multiple humanoids.
4. A **comparison table** (`comparison.md`) with RT-2, OpenVLA,
   π₀, and GR00T N1 as columns, and body plan, action space,
   training-data families, control rate, and known limits as
   rows.
5. A **decision memo** (`decision.md`) naming when GR00T N1 is
   the right base, with named risks mapped to OWASP / NIST /
   ATLAS.

The grader cares about four things:

1. **Humanoid-specific design awareness.** The learner can
   state that single-arm manipulation VLAs do not generalize to
   humanoids for-free; whole-body dynamics, bimanual
   coordination, locomotion coupling, and higher action
   dimensionality are different problems.
2. **Dual-system understanding.** The learner can explain which
   system reasons about *what to do* vs. *how to move* and why
   splitting them helps inference latency and data efficiency.
3. **Embodiment projection.** The learner can state that GR00T
   N1 maps a per-embodiment action vector through a learned
   projector into a shared latent space, and why that matters
   for cross-humanoid training.
4. **An honest decision.** GR00T N1 is new, data-hungry,
   NVIDIA-stack-coupled, and licensed under NVIDIA's terms. The
   memo must call these out.

Normative references drawn on below:

- **NVIDIA — GR00T N1: An Open Foundation Model for Generalist
  Humanoid Robots (2025).** The GR00T N1 paper.
  <https://arxiv.org/abs/2503.14734>
- **NVIDIA Isaac GR00T N1 project page.**
  <https://developer.nvidia.com/isaac/gr00t>
- **NVIDIA Isaac Sim / Isaac Lab documentation.** The simulator
  the synthetic data is generated in.
  <https://docs.isaacsim.omniverse.nvidia.com/>
  <https://isaac-sim.github.io/IsaacLab/>
- **Kahneman — Thinking, Fast and Slow (2011).** The System 1 /
  System 2 metaphor the architecture takes its name from.
- **Peebles & Xie — Scalable Diffusion Models with Transformers
  (ICCV 2023).** The Diffusion Transformer (DiT) backbone the
  action head reuses. <https://arxiv.org/abs/2212.09748>
- **NVIDIA Eagle / NVLM — Vision-Language Models.** The System-2
  VLM family GR00T N1 derives from.
  <https://arxiv.org/abs/2409.11402>
- **Grauman et al. — Ego4D: Around the World in 3,000 Hours of
  Egocentric Video (CVPR 2022).** Ego4D is one of the three
  training-data families. <https://arxiv.org/abs/2110.07058>
- **Open X-Embodiment Collaboration (2023).** The manipulation
  comparator. <https://arxiv.org/abs/2310.08864>
- **NIST AI RMF 1.0 — Govern 2, Map 3, Measure 2.5, 2.7, 2.11.**
  Humanoid deployment is a higher-risk product than table-top
  manipulation; the memo uses the Govern surface, not just the
  Measure surface. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML08, ML10.** Synthetic-data
  mix + proprietary-fleet contributions + NVIDIA license + HF
  artifact are all supply-chain surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Deployment-shift evaluation for humanoids —
  gait, terrain, payload. <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Block diagram — `diagram.md`

```text
                 GR00T N1 (2.2 B params, dual-system)

   Camera(s) ────┐
                 │
   Language ─────┤
                 ▼
   ┌────────────────────────────────────────────┐
   │       SYSTEM 2 — VLM (Eagle-family)        │
   │        "Slow": semantic understanding      │
   │                                            │
   │  Runs at 10 Hz (or on-demand per subgoal) │
   │  Output: latent "intent" tokens z_t        │
   └────────────────────────┬───────────────────┘
                            │ (latent intent z_t, cross-attend)
                            ▼
   Proprioception ──┐
                    ▼
   ┌────────────────────────────────────────────┐
   │   SYSTEM 1 — Diffusion Transformer (DiT)   │
   │   "Fast": motor-level action synthesis     │
   │                                            │
   │  Runs at motor control rate (≈ 50–120 Hz)  │
   │  Input: z_t, proprio, noisy action chunk   │
   │  Output: denoised action chunk (chunk H)   │
   └────────────────────────┬───────────────────┘
                            │
                            ▼
   ┌────────────────────────────────────────────┐
   │   Per-embodiment action projector          │
   │   (one learned MLP per humanoid body plan) │
   │                                            │
   │   Maps shared action latent → platform     │
   │   joint commands for Fourier GR1 / 1X Neo  │
   │   / <custom platform>                      │
   └────────────────────────┬───────────────────┘
                            │
                            ▼
                      Joint commands
```

Design-decision labels on the diagram:

- **System 2 runs at a slower cadence than System 1.** This is
  the single most important latency-shaping decision: a VLM
  cannot run at humanoid motor rates, so it is called less often
  and its output is reused across many fast-system steps.
- **System 1 is a Diffusion Transformer (DiT), not an MLP.**
  Humanoid action chunks are high-dim (two arms × 7 DoF + two
  legs × 6 DoF + torso + head + two grippers) and multi-modal;
  a DiT handles the modality well.
- **Embodiment projector is at the output.** The trunk emits a
  *shared* latent action; per-embodiment projection to joints
  lives in a small downstream MLP. Training a new humanoid is
  "fine-tune the projector + a few DiT layers," not "retrain
  the model from scratch."

### 2.2 Dual-system brief — `dual-system.md`

```markdown
# Why GR00T N1 splits into System 2 and System 1

## The abstraction
Kahneman's split from cognitive science:
  • System 2 — slow, deliberate, symbolic: "what should I do?"
  • System 1 — fast, implicit, pattern-matched: "how do I move?"

GR00T N1 maps these to:
  • System 2 = VLM (Eagle-family, ~ 2 B params) → emits a
    compact "intent" latent z_t that encodes the goal, scene
    semantics, and high-level subgoal.
  • System 1 = Diffusion Transformer (≈ 200 M params) →
    conditions on z_t and proprioception to emit a motor-rate
    action chunk.

## Why this helps

1. **Latency.** A humanoid needs motor commands at 50–120 Hz.
   Running a 2 B VLM at that rate is impossible on-robot. The
   split lets System 2 run at 5–10 Hz while System 1 runs at
   motor rate, with System 1's conditioning (z_t) updated once
   per System 2 cycle.
2. **Data efficiency.** System 2 can be pretrained from
   internet-scale image-text data (no robot data needed).
   System 1 is the only module that must see robot motion.
   This mirrors the RT-2 co-finetune argument but with a
   cleaner architectural split.
3. **Embodiment portability.** System 2's intent latent is body-
   agnostic. Fine-tuning for a new humanoid is a System 1
   update, not a System 2 one.

## Training objective, distributed
- System 2 is initialized from the Eagle VLM pretrain and then
  co-finetuned with System 1 on robot and human-video data.
- System 1 is trained with a diffusion loss on action chunks,
  conditioned on z_t. The training objective is standard DDPM
  noise-prediction (Ho et al. 2020) applied to the chunk.

## What the split does not buy
- No safety story — the split is latency/data-efficiency, not a
  safety filter. Shutdown, torque limits, and joint-limit
  enforcement remain downstream (see the per-embodiment
  projector + the control-layer runtime; this is exercise-08's
  deployment-safety contract).
- No automatic locomotion generalization — training data must
  cover locomotion for System 1 to produce locomotion commands.
```

### 2.3 Data-mix brief — `data-mix.md`

```markdown
# GR00T N1's three training-data families

## 1. Real humanoid teleoperation demonstrations
- Platforms: Fourier GR1 (24-DoF humanoid), 1X Neo, and NVIDIA-
  partner humanoids (see paper Table 1 for the current list).
- Collection: teleoperation of manipulation and short locomotion
  tasks in NVIDIA labs and partner labs.
- Volume: per paper §3.1, the real-demo pool is the smallest of
  the three — bottleneck for scaling.

## 2. Human egocentric video (Ego4D-class)
- Why: humans are humanoids. First-person video captures gaze-
  guided hand manipulation at human-scale kinematics.
- How it is used: pseudo-labelled with language annotations and
  consumed by System 2 as a VLM pretrain source. System 1 does
  *not* learn from human video directly (no joint commands).

## 3. Synthetic data from Isaac Sim / Isaac Lab
- Why: real humanoid data is expensive to collect; simulation
  can scale.
- How: domain-randomized rollouts in Isaac Sim with the GR00T-
  Dreams and GR00T-Teleop pipelines; the paper calls out
  multiple synthetic data sources with randomization budgets.
- Sim-to-real policy: the paper reports that sim data is
  "additive" to real data but cannot replace it; see §4.3.

## Embodiment-projector pattern
- Shared across embodiments: System 1's action latent is in a
  common space.
- Per-embodiment: a small MLP maps the latent to the actual
  joint commands for that robot, respecting its DoF count,
  joint limits, and action parameterization (position, velocity,
  torque).
- Training: projectors are trained with the DiT on each
  embodiment's demos; adding a new humanoid is "collect demos,
  freeze most of the model, train a new projector."

## Supply-chain surface
- ML02 — synthetic-data pipeline can embed bias toward the
  simulator's dynamics; sim-to-real shift is a Measure 2.7 row.
- ML06 — HF checkpoint + NVIDIA license; read before mirror.
- ML08 — the three-way mix is weighted; unexamined weights can
  silently over-fit to one data family (typically synthetic).
- ML10 — projectors and the DiT share state; any partial
  extraction must preserve both.
```

### 2.4 Comparison table — `comparison.md`

| Axis | RT-2 (2023) | OpenVLA (2024) | π₀ (2024) | GR00T N1 (2025) |
|---|---|---|---|---|
| Target body plan | Mobile manipulator | Single-arm manipulator | Single/bimanual arm | **Humanoid** (full-body) |
| Action space (typical) | 8 DoF | 7 DoF | 14 DoF (bimanual) | 20–30+ DoF including legs |
| Parameter count | 12–55 B | 7 B | 3.3 B | 2.2 B |
| Action head | Discrete tokens | Discrete tokens | Flow matching | Diffusion Transformer (DiT) |
| System split | Single trunk | Single trunk | VLM + separate action expert | **System 2 (VLM) + System 1 (DiT)**, explicit |
| Control rate | 1–3 Hz | ~ 6 Hz | 50 Hz | Motor-rate System 1 (50–120 Hz); System 2 at 5–10 Hz |
| Chunk length | 1 | 1 | 50 | Humanoid chunk (paper §3.3; dozens of steps) |
| Training data | VLM web + RT-1 demos | OXE 970 K eps | OXE + PI fleet | Real humanoid demos + Ego4D-class human video + Isaac Sim synthetic |
| Embodiment portability | Platform-specific | Platform-specific | Mix of OXE | **Per-embodiment projector** on a shared latent |
| Open weights | No | Yes, Apache 2.0 | Yes, Apache 2.0 | Yes, NVIDIA license (check) |
| Named weakness | Inference cost | OOD language regress | Partial-proprietary mix; open-loop chunk risk | New, humanoid data scarce, NVIDIA-stack coupling |

### 2.5 Decision memo — `decision.md`

```markdown
# Would we pick GR00T N1 for our humanoid program?

## Context
Team has:
- Humanoid platform: <Fourier GR1 / 1X Neo / Agility Digit / custom>.
- DoF: <count>.
- Compute: <on-robot GPU / tethered GPU>.
- Demos on hand: <teleop hours> on the platform.
- Simulation budget: <yes, Isaac Sim / Isaac Lab / none>.

## Recommendation
Pick **GR00T N1** as the base when all five are true:
1. The target robot is a *humanoid* (24+ DoF, bimanual, with
   or without leg motion). Single-arm platforms get no benefit
   from GR00T's body-plan design.
2. The team can accept NVIDIA's model license and HF
   checkpoint provenance.
3. The team runs Isaac Sim / Isaac Lab (or can adopt it) for
   synthetic data generation; the GR00T stack assumes this is
   available.
4. The team has either demos on the platform or an existing
   NVIDIA-supported platform (Fourier GR1, 1X Neo) — the
   per-embodiment projector needs some target-platform data.
5. Required System 1 control rate is 50–120 Hz; lower rates
   leave the design margin unused.

Fall back to Octo + task-specific diffusion policy when the
platform is a single-arm manipulator.
Fall back to π₀ when the platform is bimanual tabletop and does
not need locomotion.
Build a custom whole-body control stack when humanoid demos are
both scarce and the platform is not NVIDIA-supported.

## Risks
- **Humanoid safety first-order.** NIST AI RMF Govern 2: a
  humanoid can fall onto a person. Shutdown, torque limits, and
  joint-limit enforcement live *below* GR00T and must be
  independently certified; GR00T N1 does not replace them.
- OWASP ML06 (supply chain): HF checkpoint + NVIDIA license
  must be sha-pinned and reviewed by counsel before mirror.
- OWASP ML02 (poisoning): the synthetic-data mix can embed
  simulator-dynamics bias; sim-to-real validation per module
  mod-105 must be run before any on-robot deployment.
- OWASP ML08 (skewing): the real-demo pool skews to NVIDIA-
  partner platforms; expect degraded performance on
  under-represented humanoid designs.
- OWASP ML10 (artifact integrity): projectors and the DiT are
  coupled; a partial checkpoint that contains the trunk but
  not the matching projector is nonfunctional.
- NIST AI RMF Measure 2.7, 2.11: deployment shift (new terrain,
  new payload, new user) applies with full force to humanoids.
  MITRE ATLAS: enumerate the shift axes in the eval plan.
```

### 2.6 Inference pseudocode

```python
# pseudocode for a GR00T N1 control step
# (full reference implementation lives in github.com/NVIDIA/Isaac-GR00T)

class GR00TRuntime:
    def __init__(self, s2_vlm, s1_dit, projectors, embodiment: str):
        self.s2 = s2_vlm
        self.s1 = s1_dit
        self.projector = projectors[embodiment]
        self.z_t = None
        self.s2_cadence = 10        # Hz
        self.s1_cadence = 100       # Hz
        self._step_counter = 0

    def act(self, image, instruction, proprio):
        # Update System 2 at its own slower cadence.
        if self._step_counter % (self.s1_cadence // self.s2_cadence) == 0:
            self.z_t = self.s2.encode_intent(image, instruction)
        # System 1 runs every control step.
        noise = randn(self.s1.action_chunk_shape)
        action_latent = self.s1.denoise(
            noise=noise, condition=(self.z_t, proprio), steps=10
        )
        # Project the shared latent into per-embodiment joints.
        joint_commands = self.projector(action_latent)
        self._step_counter += 1
        return joint_commands
```

Design decisions visible in the pseudocode:

- **System 2 is called on a cadence, not every step.** The if-
  branch is the latency-shaping mechanism.
- **System 1 produces a shared latent, projector produces joint
  commands.** Changing humanoid = swap the projector; trunk is
  unchanged.
- **Denoising budget is a knob.** 10 DDIM steps is the typical
  inference regime; more steps trade latency for smoothness.
- **No safety layer in this pseudocode.** Deployment must wrap
  this with joint-limit and torque-limit enforcement. The
  module-wide deployment contract (exercise-08 of this module,
  and mod-111 throughout) codifies the wrapping.

## 3. Validation steps

1. **Diagram check.** `diagram.md` contains two labelled boxes
   (System 2 and System 1), a shared latent z_t between them,
   and a per-embodiment action projector at the output.
2. **Dual-system brief check.** The brief states which system is
   slow / symbolic / semantic (System 2 = VLM) and which is
   fast / implicit / motor-rate (System 1 = DiT), with the
   inference-rate split.
3. **Data-mix brief check.** The three families (real humanoid
   demos, human egocentric video, Isaac Sim synthetic) are
   named; the embodiment-projector pattern is explained.
4. **Comparison table check.** Four columns, ≥ 10 rows, with
   the "target body plan" row correctly showing GR00T N1's
   humanoid specialization vs. the others' manipulation
   specialization.
5. **Decision memo check.** Five "all five must be true"
   conditions; ≥ 5 risks mapped to specific OWASP / NIST / ATLAS
   rows; the humanoid safety first-order concern is called out.
6. **Pseudocode check.** System 2 runs on a *cadence* (if-
   branch), not every control step. System 1 runs every step.
   Projector is a separate call.
7. **License check.** The decision memo names NVIDIA's model
   license as a review surface (OWASP ML06) with a "counsel
   review before mirror" mitigation.
8. **Safety-layer absence noted.** The pseudocode explicitly
   does not include torque or joint-limit enforcement; the
   memo flags that this layer is required downstream.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Diagram shows System 2 + System 1 with distinct rates | Collapsed into one block | Named but no rate split | Two boxes + rate split + projector |
| Dual-system brief names which is fast / which is slow | Reversed or missing | Named | Named + justified + rate split |
| Data mix names the three families | ≤ 1 family | 2 families | All 3 + projector pattern |
| Comparison table shows body-plan as a design axis | Missing | Mentioned without differentiation | Humanoid vs. manipulator differentiated per column |
| Decision memo names a five-condition set for picking GR00T | ≤ 2 conditions | 3–4 conditions | ≥ 5, all substantive |
| Humanoid safety (fall-onto-person) named as first-order risk | Absent | Mentioned | Mentioned with NIST AI RMF Govern 2 citation |
| Supply-chain risks mapped to OWASP ML02 / ML06 / ML08 / ML10 | 0–1 mapped | 2 mapped | ≥ 3 mapped |
| Pseudocode shows System 2 on a cadence | Every step | Ambiguous | Cadence explicit; projector call separate |
| Isaac Sim stack dependency acknowledged | Missing | Mentioned | Named as a prerequisite in the decision memo |
| Primary-source citations only | Blog posts | Mixed | Paper + NVIDIA docs + Kahneman + Peebles & Xie |

**Pass threshold:** 14 / 20, with **no 0** on "diagram shows
System 2 + System 1 with distinct rates," "humanoid safety as
first-order risk," and "data mix names the three families."

## 5. Common mistakes

- **Collapsing System 1 and System 2 into one block.** They
  are explicitly separate modules trained together. Grading on
  this axis is strict.
- **Running System 2 every control step.** The whole point of
  the split is that System 2 runs at 5–10 Hz while System 1
  runs at 50–120 Hz. Pseudocode that calls the VLM every
  motor step fails this rubric row.
- **Treating GR00T as "OpenVLA for humanoids."** The
  architecture is different (dual system, DiT action head,
  embodiment projector). The data mix is different (human
  egocentric video, synthetic Isaac Sim data). The licensing
  is different (NVIDIA model terms).
- **Omitting the humanoid-safety first-order risk.** A humanoid
  that falls onto a person is a product-ending event; a memo
  that does not name this is unfit for purpose.
- **Treating synthetic data as "free."** Sim-to-real shift is a
  first-class concern per mod-105 and shows up in GR00T's
  paper; a memo that treats Isaac Sim data as unconditional
  training signal has not done the reading.
- **Skipping the embodiment-projector pattern.** The projector
  is the entire story of how one checkpoint serves multiple
  humanoids. Dropping it hides the architectural selling point.
- **Citing the GR00T announce press release instead of the
  paper.** The paper is the primary source; PR copy is not.
- **Ignoring NVIDIA stack coupling.** GR00T's synthetic data
  pipeline assumes Isaac Sim / Isaac Lab. A team that will not
  adopt the NVIDIA stack is accepting a fine-tune-only posture;
  the memo must name this.
- **Confusing GR00T N1 with the GR00T project umbrella.** GR00T
  N1 is the model; "Project GR00T" also includes GR00T-Teleop,
  GR00T-Mimic, GR00T-Dreams, and other data-generation tools.
  The exercise is about the model; name the tools only where
  they contribute to the data mix.
- **Writing "GR00T is the future."** No decision. The grader
  wants "we would adopt it because … under these conditions and
  with these named risks."

## 6. References

- NVIDIA — GR00T N1: An Open Foundation Model for Generalist
  Humanoid Robots (2025). <https://arxiv.org/abs/2503.14734>
- NVIDIA Isaac GR00T project page.
  <https://developer.nvidia.com/isaac/gr00t>
- NVIDIA Isaac Sim documentation.
  <https://docs.isaacsim.omniverse.nvidia.com/>
- NVIDIA Isaac Lab documentation.
  <https://isaac-sim.github.io/IsaacLab/>
- Peebles & Xie — DiT (ICCV 2023).
  <https://arxiv.org/abs/2212.09748>
- Ho et al. — DDPM (NeurIPS 2020).
  <https://arxiv.org/abs/2006.11239>
- Grauman et al. — Ego4D (CVPR 2022).
  <https://arxiv.org/abs/2110.07058>
- NVIDIA — NVLM / Eagle (2024).
  <https://arxiv.org/abs/2409.11402>
- Open X-Embodiment Collaboration (2023).
  <https://arxiv.org/abs/2310.08864>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
