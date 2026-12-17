# exercise-01: RT-1 / RT-2 / RT-X Foundational Read — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-01-rt-1-rt-2-rt-x-foundational-read.md`
> Exercise type: structured literature read with worked notes, decision artifact, and grading rubric

## 1. Solution overview

The RT-1 → RT-2 → RT-X arc from Google Brain / Google DeepMind
(2022–2023) is the shortest path from "robot behaviour cloning" to
"vision-language-action (VLA) foundation model trained on
cross-embodiment data." A VLA practitioner who cannot speak to this
trilogy cannot read a design doc that references OpenVLA, Octo, π₀
or GR00T without constant paging-in of context. This exercise is a
*structured read*: not a book report, but a specification of what
every learner on the module must be able to answer, cite, and
defend before moving on to the implementation exercises (02–05).

Deliverables the learner commits:

1. A **side-by-side comparison matrix** (`comparison.md`) covering
   architecture, data, action representation, inference cost, and
   scaling behaviour of RT-1, RT-2, and RT-X. One row per axis;
   one column per paper; every cell cites a section or figure.
2. A **worked notes file per paper** (`notes/rt1.md`,
   `notes/rt2.md`, `notes/rtx.md`) with the same five-section
   skeleton (problem, data, model, training, result + limitation).
3. A **decision artifact** (`decision.md`): a one-page memo that
   recommends which of the three design patterns the team's next
   internal VLA experiment should imitate, and why, given the
   team's compute, embodiment, and data shape.
4. A **glossary of VLA terms** (`glossary.md`) that becomes the
   shared vocabulary for the rest of the module (action
   tokenization, co-fine-tuning, cross-embodiment positive
   transfer, emergent capabilities, discrete-vs-continuous action
   heads).

The grader cares about four things:

1. **Primary-source grounding.** Every factual claim cites a
   section, table, or figure of the original paper — not a blog
   post, not a social-media summary, not another learner's notes.
2. **Design-pattern fluency.** The learner can name the three
   design patterns (vision-only transformer → VLM-as-policy →
   VLM-as-policy trained on cross-embodiment corpus) and state
   the trade-off each one buys.
3. **A decision, not a leaderboard.** The deliverable is a
   recommendation tied to the team's constraints, not a scoreboard
   of "RT-2-X wins."
4. **Honest limitations.** Each paper's known failure modes
   (inference latency, embodiment-specific brittleness, data-mix
   confounds) are called out in the notes and carried into the
   decision.

Normative references drawn on below:

- **Brohan et al. — RT-1: Robotics Transformer for Real-World
  Control at Scale (2022).** The RT-1 paper; everything in the
  RT-1 column of the matrix traces back to this document.
  <https://arxiv.org/abs/2212.06817>
- **Brohan et al. — RT-2: Vision-Language-Action Models Transfer
  Web Knowledge to Robotic Control (2023).** The RT-2 paper.
  <https://arxiv.org/abs/2307.15818>
- **Open X-Embodiment Collaboration — Open X-Embodiment: Robotic
  Learning Datasets and RT-X Models (2023).** The RT-X paper and
  its companion dataset.
  <https://arxiv.org/abs/2310.08864>
- **Driess et al. — PaLM-E: An Embodied Multimodal Language Model
  (2023).** Referenced by RT-2 as one of the two base VLMs
  (PaLI-X is the other). <https://arxiv.org/abs/2303.03378>
- **Chen et al. — PaLI-X: On Scaling up a Multilingual Vision and
  Language Model (2023).** The other RT-2 base VLM.
  <https://arxiv.org/abs/2305.18565>
- **NIST AI RMF 1.0 — Map 3 (context), Measure 2.7 (test-env
  validity), Measure 2.11 (bias in deployment conditions).** Used
  in the decision artifact to frame "does this recipe fit our
  context." <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 (data poisoning), ML06 (AI supply
  chain), ML08 (model skewing).** Used in the limitations section
  of each paper's notes: public pretraining corpora and
  cross-institution demonstrations are a supply-chain surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation posture under shifted conditions —
  the "new scene / new object / new embodiment" generalization
  axes RT-1/RT-2/RT-X all claim to test. <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 The comparison matrix — `comparison.md`

| Axis | RT-1 (2022) | RT-2 (2023) | RT-X / Open X-Embodiment (2023) |
|---|---|---|---|
| Base family | Vision-only Transformer | Vision-Language Model (VLM) with action tokens | RT-1 and RT-2 recipes re-trained on cross-embodiment data |
| Base model | EfficientNet-B3 + FiLM language conditioning + TokenLearner + decoder-only Transformer | PaLI-X (55B) or PaLM-E (12B), co-fine-tuned on web VLM data and robot data | Same architecture classes (RT-1 and RT-2); new mixture-of-datasets training recipe |
| Parameter count | ~35 M (RT-1 paper §4) | 12 B (PaLM-E) or 55 B (PaLI-X) with action-token head | Same as base (RT-1: ~35 M; RT-2: 55 B) |
| Language encoder | Universal Sentence Encoder, text → fixed embedding, fed to FiLM | VLM tokenizer; language and action live in the same token vocabulary | Same as the chosen base |
| Visual encoder | EfficientNet-B3 pretrained on ImageNet, then co-trained with FiLM | VLM's native vision tower (PaLI-X / PaLM-E) | Same as the chosen base |
| Action representation | 11-D discrete action: 7-D arm pose delta + gripper, 2-D base, 1 mode switch (arm / base / terminate), 1 terminate; 256-bin tokenization per dim | 8-D continuous arm action, each dim mapped to one integer in [0..255]; integers reuse the VLM's existing least-used tokens | Per-embodiment action spaces; RT-1-X / RT-2-X co-train across them with dataset-weighting (OXE §4) |
| Action-head loss | Categorical cross-entropy on bin indices | Standard VLM language-modeling loss over the action-token suffix | Same as base, with a dataset-weighted mix |
| Observation window | History of 6 images | Single image + language instruction | Base-dependent (RT-1 keeps the 6-image history; RT-2 keeps the single-image setup) |
| Training data (volume) | 130 K episodes collected over 17 months by 13 robots over 744 task instructions (RT-1 §4.1) | RT-1's 130 K + web-scale VLM pretraining; co-fine-tune only on the robot set after VLM pretraining | ~1.1 M trajectories pooled from 22 embodiments across 21 institutions after cleaning (OXE Table 1) |
| Training data (provenance) | One research lab, one robot platform (mobile manipulator) | RT-1 data + public-image-text web corpora used for VLM pretraining | 60+ public datasets curated by the OXE collaboration; see OXE Appendix for license list |
| Control rate | 3 Hz asynchronous (RT-1 §5) | 1–3 Hz (quantized; RT-2 §4.3) | Base-dependent |
| Headline generalization | New scene, new object, new distractor layouts within the RT-1 robot platform | Semantic and spatial reasoning that is **absent** in RT-1: category, numerical, symbol grounding (RT-2 §5.2 emergent-capability eval) | Positive transfer across embodiments: RT-1-X outperforms RT-1 on five low-data embodiments (OXE §5.1) |
| Headline weakness | Does not generalize to unseen *semantic* concepts (RT-1 §5.4, discussion) | Inference cost of a 55 B model on a robot; cannot run on-robot without a server | Per-embodiment data mixing; domain-weighting choices are not learned (OXE §4.2) |

Rubric rows for the matrix:

- **Every cell cites a section, table, or figure.** Not "the
  paper says."
- **No row collapses the three columns.** If a row is truly the
  same across all three, the row is uninteresting — delete it.
- **Trade-offs are named in the weakness row.** "The weakness of
  RT-2 is inference cost" is more useful than "RT-2 is big."

### 2.2 Worked notes — `notes/rt1.md`

```markdown
# RT-1 — Brohan et al. 2022

## Problem (§1, §3)
Scale robot imitation learning: a *single* policy that executes 700+
natural-language-instructed manipulation and navigation tasks on a
mobile manipulator, in real kitchens and offices, at 3 Hz, trained
only on teleoperated demonstrations.

## Data (§4.1)
- 130 K episodes collected by 13 robots over 17 months.
- 744 task instructions, each a short natural-language string.
- Teleoperated expert demonstrations; no RL, no model-based
  augmentation, no simulation.
- Scenes: real kitchens, counters, drawers; manipulation targets
  are everyday objects (bottles, chips, apples, drawers).

## Model (§3, Figure 2)
- Image encoder: EfficientNet-B3 (ImageNet-pretrained) with FiLM
  conditioning on language.
- Language encoder: Universal Sentence Encoder (frozen), outputs a
  fixed-size embedding used as the FiLM conditioner.
- TokenLearner module: compresses the visual feature map to 8
  learned tokens.
- Core: Transformer decoder, 8 self-attention layers, 19 M params
  before vision/language; ~35 M total.
- Action head: tokenizes 11-D action (7-D arm end-effector delta +
  gripper, 2-D base, 1 arm/base/terminate mode, 1 terminate flag)
  into 256 bins per dim; categorical cross-entropy.

## Training (§4)
- Behaviour cloning on the 130 K episodes.
- 6-image history; single-step action prediction (autoregressive
  rollout at deploy).
- Loss: sum of per-dim categorical cross-entropies.

## Result and limitation (§5)
- Headline: 97 % success on seen tasks; 76 % on unseen tasks
  within distribution; strong *scene* generalization.
- Limitation: No *semantic* generalization — "pick the blue block"
  fails if blue blocks were not represented. Emergent reasoning is
  absent. This is the gap RT-2 attacks directly.
- Supply chain (OWASP ML06): training data came from one
  institution and one platform — no provenance review across
  sources is needed, but there is no cross-embodiment transfer.
```

### 2.3 Worked notes — `notes/rt2.md`

```markdown
# RT-2 — Brohan et al. 2023

## Problem (§1, §3)
Carry over the semantic knowledge of web-scale vision-language
models to robot control. Hypothesis: if a VLM already knows what
"apple" means, we should not have to teach it apples again from
130 K robot demos.

## Data (§4.1)
- RT-1's 130 K robot episodes, unchanged.
- Web-scale vision-language pretraining data of the base VLM
  (PaLI-X or PaLM-E) is **not** re-released; it is the VLM's
  original pretraining corpus.
- Co-fine-tuning mix: every batch contains both robot action
  prediction and standard VLM VQA/caption tasks, with mixing
  ratios chosen so the VLM capability is not catastrophically
  forgotten (RT-2 §4.2).

## Model (§3, Figure 3)
- Base: PaLI-X (55 B) or PaLM-E (12 B).
- Action tokenization: 8-D continuous arm action, each dim mapped
  to an integer in [0..255], then represented by one token from
  the VLM's integer-token range. The VLM's vocabulary already
  contains many integer tokens; action tokens *reuse* the 256
  least-frequent ones.
- Output format: the model emits an 8-token action string suffix
  after a "action:" prefix.
- Training objective: the VLM's native next-token prediction loss.

## Training (§4)
- Co-fine-tune on robot + VLM mix; learning rate and batch size
  from the VLM pretraining recipe.
- No new architecture; the only change is the vocabulary / output
  format.

## Result and limitation (§5)
- Headline: RT-2 substantially outperforms RT-1 on **emergent**
  generalization axes: new object categories ("pick something
  Rick-and-Morty-themed"), relative size ("the larger one"),
  symbol grounding ("put X on Y"), and multi-step chain-of-thought
  on rare phrasing (RT-2 §5.2).
- Numerical: on unseen symbol / unseen reasoning splits, RT-2
  roughly **triples** RT-1's success rate. On seen RT-1 tasks they
  are comparable.
- Limitation: inference cost. The 55 B PaLI-X variant cannot run
  on-robot; it is served from a cloud TPU, quantized, at 1–3 Hz.
  This is a product-shaping constraint and shows up again in
  OpenVLA's smaller recipe (exercise-02).
- Supply chain: the web pretraining data is public-web-scale and
  inherits all ML02 (poisoning) / ML05 (output integrity)
  concerns. The paper does not red-team the action head.
```

### 2.4 Worked notes — `notes/rtx.md`

```markdown
# Open X-Embodiment / RT-X — OXE Collaboration 2023

## Problem (§1, §3)
Cross-embodiment generalization: can a single policy, trained on
robot demonstrations from *many different robots* (arms, bimanual
rigs, mobile manipulators, quadrupeds with arms), beat per-robot
specialists on their own tasks?

## Data (§3, Table 1, Appendix)
- 60+ datasets contributed by 21 institutions.
- 22 distinct robot embodiments.
- ~1.1 M trajectories after cleaning.
- Standardized to the RLDS (Reinforcement Learning Datasets)
  TFDS schema so all trajectories have `steps.observation.image`,
  `steps.action`, `steps.language_instruction` fields.
- Per-embodiment action spaces survive — the model must generalize
  across them.

## Model (§4)
- RT-1-X: the RT-1 recipe trained on a weighted mixture of OXE.
- RT-2-X: the RT-2 recipe fine-tuned on the same mixture.
- Dataset weighting: per-dataset temperature mixing (§4.2) that
  is hand-tuned, not learned; one of the paper's named limitations.

## Training (§4)
- Loss: same per-model recipe (RT-1 or RT-2) but every minibatch
  is drawn from the weighted pool.
- Evaluation: on five low-data embodiments, zero-shot and after
  short fine-tune, measured against the per-embodiment specialist
  trained on only that embodiment's data.

## Result and limitation (§5)
- Headline: RT-1-X beats the per-embodiment specialist on **5 of
  5** evaluated small-data embodiments (§5.1). Positive cross-
  embodiment transfer is demonstrable.
- RT-2-X carries RT-2's emergent-reasoning edge forward.
- Limitation: data-mix weighting is hand-tuned; the paper openly
  flags this.
- Limitation: embodiment coverage is biased toward single-arm
  grippers; bimanual and legged data are thin. ML08 (model
  skewing): a policy that generalizes well on the common
  embodiment class may silently under-serve the long tail.
- Supply chain: 60+ datasets, multiple licenses, multiple
  consenting institutions. The OXE dataset release includes a
  license/attribution appendix; a serious deployer MUST read it
  before training (OWASP ML06).
```

### 2.5 Decision artifact — `decision.md`

```markdown
# Which RT-* recipe should we imitate next?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal, requires manager sign-off

## Context
Team has:
- One robot platform (<arm make/model, DoF, gripper>).
- <N> demonstrations collected over <M> months by <K> teleops.
- Compute: <GPU/TPU budget>.
- Inference target: <on-robot NX / on-server + 5G / ...>.

## Three options

### Option A — "RT-1 shape" (small transformer, action-token head)
- Pros: Fits on-robot inference; no VLM license; code replicable
  from the paper and from the OpenVLA / Octo open-source
  implementations.
- Cons: Will not generalize to unseen *semantic* concepts; gates
  team's ability to ship natural-language-flexible demos.

### Option B — "RT-2 shape" (VLM + action tokens, co-fine-tune)
- Pros: Semantic generalization is in-the-box; the base VLM
  already understands language, objects, relations.
- Cons: Inference cost; needs a server round-trip or an aggressive
  quantization; licensing on the base VLM must be vetted; team
  must own a non-trivial VLM fine-tuning capability.

### Option C — "RT-X shape" (co-train on a public multi-embodiment corpus)
- Pros: Positive cross-embodiment transfer; useful when the team
  has only a few thousand demos on its own platform.
- Cons: Must consume OXE licensing; must own data-mix weighting;
  action-space mapping between OXE embodiments and the team's
  platform is manual.

## Recommendation
Pick **Option X** because: <three sentences tying the choice to
compute, demos-on-hand, and the product's language-flexibility
requirement>. Named risks: <two or three, naming OWASP ML02/ML06/ML08
and NIST AI RMF Measure 2.7 as the review surfaces>.

## Open questions
- Do we have license to redistribute the chosen base model's
  weights?
- Does our action space map cleanly into OXE's RLDS schema?
- What is our acceptance test for "generalization" — scene, object,
  semantic, embodiment?
```

Design decisions:

- **The decision is written as a memo, not a report.** The grader
  should be able to approve or reject it in one page.
- **Risks reference OWASP / NIST / ATLAS rows by name.** Vague
  risk phrasing is a reliable rubric fail.

### 2.6 Glossary — `glossary.md`

```markdown
# VLA glossary (module-wide)

- **Action tokenization.** Representing a continuous robot action
  as a sequence of discrete tokens over a shared vocabulary. Used
  by RT-1 (per-dim 256-bin categorical), RT-2 (per-dim integer
  tokens drawn from the VLM's existing vocabulary), OpenVLA (same
  RT-2 scheme).
- **Co-fine-tuning.** Fine-tuning a VLM on robot action data while
  keeping a fraction of its original VLM-pretraining distribution
  in the batch, to prevent catastrophic forgetting of language /
  vision capability (RT-2 §4.2).
- **Cross-embodiment positive transfer.** A policy trained on
  pooled data from many robot platforms outperforms a per-platform
  specialist on that platform. Demonstrated by RT-1-X on 5 of 5
  low-data embodiments (OXE §5.1).
- **Emergent capabilities.** Reasoning abilities (category,
  spatial, numerical) that appear after scaling the base model and
  are **absent** from the smaller RT-1 recipe (RT-2 §5.2).
- **RLDS schema.** The Reinforcement Learning Datasets schema used
  by OXE; every trajectory has `observation`, `action`,
  `language_instruction`, `reward`, `is_terminal`, etc.
- **Dataset-mixing temperature.** The hyperparameter that controls
  how aggressively OXE's RT-X recipes oversample low-volume
  embodiments. Hand-tuned in the OXE paper (§4.2).
- **Discrete vs. continuous action head.** RT-1 and RT-2 both use
  a discrete (tokenized) head; OpenVLA inherits this; π₀
  (exercise-04) uses a *flow-matching* continuous head instead.
  This split is the single largest architectural design choice in
  the module.
- **Chain-of-thought for control.** Letting the VLA emit short
  reasoning tokens before the action tokens to improve
  semantic-reasoning tasks (RT-2 §5.3).
```

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `comparison.md`, `notes/rt1.md`, `notes/rt2.md`, `notes/rtx.md`,
   `decision.md`, `glossary.md`. Any missing file = automatic fail.
2. **Citation check.** Every row in `comparison.md` ends with a
   parenthetical section / table / figure reference. Grader
   spot-checks three rows per paper against the PDFs.
3. **Five-section skeleton check.** Each `notes/*.md` has
   Problem / Data / Model / Training / Result-and-limitation
   sections, in that order, with no section empty.
4. **Decision-memo check.** `decision.md` names one option (not
   "it depends"), ties the choice to the team's context, and
   names at least two risks.
5. **No-blog-post check.** Grep the submission for `medium.com`,
   `youtube.com`, `twitter.com`, `x.com`; any hit must be removed
   or replaced with a primary-source link.
6. **Factual spot-check (grader).** Verify ≥ 3 cell values per
   paper against the referenced section. A single wrong fact is
   a partial credit deduction; two wrong facts in one row is a 0.
7. **Glossary coverage check.** The glossary contains at least
   the eight terms above; the learner may add more, but may not
   drop any.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts present (`comparison`, 3× `notes`, `decision`, `glossary`) | ≤ 3 | 4 | All 5 |
| Comparison matrix cites a §/Table/Figure per cell | No citations | Some cells cited | Every cell cited |
| Notes follow the five-section skeleton | Skeleton missing | Skeleton partial | All three notes conform |
| Action-representation row correctly distinguishes RT-1 (256-bin discrete) from RT-2 (VLM-token integer) | Collapsed | Partially distinguished | Both schemes stated with their §/Figure |
| Emergent-capabilities axis attributed only to RT-2 | Claimed for all three | Claimed for RT-2 and RT-X undifferentiated | Scoped to RT-2 (and inherited by RT-2-X) with §5 citation |
| Positive cross-embodiment transfer attributed to RT-X | Attributed to RT-1 or RT-2 | Attributed to RT-X without numbers | Attributed to RT-X with the "5 of 5 small-data embodiments" number and §5.1 citation |
| Limitations row for each paper is non-trivial | "No limitation stated" | One limitation named | ≥ 2 limitations tied to OWASP / NIST / ATLAS where applicable |
| Decision memo names one option and its trade-off | No decision | Decision without trade-off | Decision + ≥ 2 named risks + team-context tie |
| Glossary covers the eight required terms | ≤ 4 | 5–7 | All 8 |
| Only primary-source citations | Blog posts present | Mixed | Only papers / official docs |

**Pass threshold:** 14 / 20, with **no 0** on the "action
representation," "emergent capabilities," and "decision memo"
rows.

## 5. Common mistakes

- **Treating the three papers as one continuous story.** They
  share authors and a thesis, but RT-2's VLM-integer-token
  representation is a *different* action head than RT-1's 256-bin
  categorical — grading on this axis is strict.
- **Confusing RT-X with RT-2-X.** Open X-Embodiment is a dataset
  and a collaboration; RT-1-X and RT-2-X are *models* trained on
  that dataset using the RT-1 or RT-2 recipe respectively.
- **Citing OpenVLA or Octo for RT-* claims.** Those are separate
  papers (exercises 02 and 03). They reuse the recipes but should
  not be used to justify RT-1/RT-2/RT-X design claims.
- **Attributing emergent capabilities to RT-1.** The RT-1 paper
  explicitly flags the absence of semantic generalization in
  §5.4; RT-2's §5.2 is the first place to see it.
- **Attributing cross-embodiment transfer to RT-1 or RT-2.**
  Neither demonstrated this; the OXE paper is where the 5-of-5
  number lives.
- **Omitting the 3 Hz / 1–3 Hz control-rate numbers.** These are
  product-shaping constraints and show up again in every later
  exercise in the module.
- **Over-crediting the base VLM.** RT-2's emergent generalization
  is not a free lunch — the *action* head is still a bottleneck,
  and inference cost is real.
- **No limitations.** "RT-2 is great" is a tell that the learner
  only skimmed the results tables.
- **No decision.** A matrix is not a product recommendation; a
  learner who cannot pick a recipe for their own team's context
  has not done the exercise.
- **Treating the OWASP / NIST / ATLAS mapping as decoration.**
  "Data poisoning is a risk" without saying *which* corpus (web
  pretraining vs. teleop demos vs. OXE cross-institution pool)
  is the surface fails the limitations rubric row.
- **Blog posts and threads.** Any citation that is not a paper
  or official site fails the primary-source check.

## 6. References

- Brohan et al. — RT-1: Robotics Transformer for Real-World Control
  at Scale (2022). <https://arxiv.org/abs/2212.06817>
- Brohan et al. — RT-2: Vision-Language-Action Models Transfer Web
  Knowledge to Robotic Control (2023).
  <https://arxiv.org/abs/2307.15818>
- Open X-Embodiment Collaboration — Open X-Embodiment: Robotic
  Learning Datasets and RT-X Models (2023).
  <https://arxiv.org/abs/2310.08864>
- Driess et al. — PaLM-E: An Embodied Multimodal Language Model
  (2023). <https://arxiv.org/abs/2303.03378>
- Chen et al. — PaLI-X: On Scaling up a Multilingual Vision and
  Language Model (2023). <https://arxiv.org/abs/2305.18565>
- Ryoo et al. — TokenLearner: What Can 8 Learned Tokens Do for
  Images and Videos? (NeurIPS 2021). RT-1 cites this as the
  image-token compressor. <https://arxiv.org/abs/2106.11297>
- Cer et al. — Universal Sentence Encoder (2018). The RT-1
  language embedder. <https://arxiv.org/abs/1803.11175>
- Open X-Embodiment GitHub + dataset.
  <https://github.com/google-deepmind/open_x_embodiment>
- NIST AI RMF 1.0 — Map, Measure.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
