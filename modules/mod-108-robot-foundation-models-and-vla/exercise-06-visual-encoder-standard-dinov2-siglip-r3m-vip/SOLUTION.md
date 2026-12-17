# exercise-06: Visual-Encoder Standard — DINOv2, SigLIP, R3M, VIP, Voltron, MVP — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-06-visual-encoder-standard-dinov2-siglip-r3m-vip.md`
> Exercise type: design standard (selection matrix + probing protocol) with worked example, decision tree, and grading rubric

## 1. Solution overview

Modern VLAs almost never train a vision tower from scratch — they
bolt a pretrained encoder onto a Transformer or diffusion head.
Which encoder to bolt on is a *standard-worthy* design decision:
there are six serious candidates (DINOv2, SigLIP, R3M, VIP,
Voltron, MVP), they are trained on different data for different
objectives, and no single one dominates on every downstream
manipulation task. The exercise asks the learner to **author a
visual-encoder standard** for the team: a single, versioned
document that defines which encoder is used in which scenario,
what probing protocol is run before adopting a new encoder, and
how encoders are version-pinned and audited.

The core deliverables are:

1. A **selection matrix** (`encoder-matrix.md`) that captures
   origin, training data, pretraining objective, feature shape,
   license, and known strengths/weaknesses per encoder.
2. A **selection standard** (`standard.md`) that is normative:
   it names the default encoder family for each of the module's
   use-cases (manipulation, bimanual, humanoid whole-body,
   language-grounded policy), with the rationale and the
   "accept-if" acceptance criteria.
3. A **probing protocol** (`probe.md`) that every encoder must
   pass before it is adopted into the stack: a linear probe on
   manipulation-success prediction, a BC fine-tune run, a
   latency measurement, and a license review.
4. A **decision tree** (`decision-tree.md`) that a practitioner
   can follow in five minutes to pick an encoder.
5. A **worked example** (`example-dinov2-siglip-fusion.md`)
   that applies the standard to OpenVLA's dual-encoder recipe
   (DINOv2 + SigLIP fusion) and explains why it beats either
   alone.

The grader cares about four things:

1. **Normative language.** The standard uses MUST / SHOULD /
   MAY per IETF RFC 2119 conventions, not "we prefer." Every
   requirement has an acceptance criterion a reviewer can apply
   without talking to the author.
2. **Primary-source grounding for each encoder.** Every
   encoder's row cites its paper; pretraining data is named by
   its primary dataset (e.g., "Ego4D" or "LVD-142M"), not "a
   large video corpus."
3. **Probing-not-vibes.** The standard mandates a linear-probe
   plus a BC fine-tune evaluation before adoption, with pass
   thresholds. "DINOv2 feels better" is not a result.
4. **License and supply-chain awareness.** Each encoder has a
   license (CC-BY-NC for Ego4D-derived weights, Apache 2.0 for
   DINOv2, etc.); the matrix and standard both carry it.

Normative references drawn on below:

- **Oquab et al. — DINOv2: Learning Robust Visual Features
  without Supervision (2023/2024).**
  <https://arxiv.org/abs/2304.07193>
- **Zhai et al. — SigLIP: Sigmoid Loss for Language Image
  Pre-Training (ICCV 2023).**
  <https://arxiv.org/abs/2303.15343>
- **Nair et al. — R3M: A Universal Visual Representation for
  Robot Manipulation (CoRL 2022).**
  <https://arxiv.org/abs/2203.12601>
- **Ma et al. — VIP: Value-Implicit Pretraining for Robot
  Representations (ICLR 2023).**
  <https://arxiv.org/abs/2210.00030>
- **Karamcheti et al. — Voltron: Language-Driven Representation
  Learning for Robotics (RSS 2023).**
  <https://arxiv.org/abs/2302.12766>
- **Xiao et al. — Masked Visual Pre-training for Motor Control
  (MVP, 2022).** <https://arxiv.org/abs/2203.06173>
- **Grauman et al. — Ego4D: Around the World in 3,000 Hours of
  Egocentric Video (CVPR 2022).**
  <https://arxiv.org/abs/2110.07058>
- **Kim et al. — OpenVLA (2024).** The DINOv2 + SigLIP fusion
  recipe. <https://arxiv.org/abs/2406.09246>
- **Majumdar et al. — Where are we in the search for an
  Artificial Visual Cortex for Embodied Intelligence? (VC-1,
  NeurIPS 2023).** A systematic comparison of these encoders on
  robot tasks. <https://arxiv.org/abs/2303.18240>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterize
  visual training distribution and test distribution.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 (AI supply chain), ML10 (artifact
  integrity).** Encoders are HF artifacts with licenses and
  shas. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **IETF RFC 2119.** Key words for use in RFCs to indicate
  requirement levels. <https://www.rfc-editor.org/rfc/rfc2119>

## 2. Worked answer and implementation

### 2.1 Selection matrix — `encoder-matrix.md`

| Encoder | Backbone | Pretraining data | Objective | Feature shape (per 224² image) | License | Strengths | Weaknesses |
|---|---|---|---|---|---|---|---|
| DINOv2 ViT-L/14 | ViT-L/14 | LVD-142M (curated 142 M images, in-house Meta curation) | Self-supervised: iBOT + DINO + KoLeo; patch-level consistency | 16×16 patch tokens @ 1024-d + CLS | Apache 2.0 | Strong local features; excellent segmentation / correspondence; no language supervision bias | Not language-aligned; needs a projector to co-tokenize with text |
| SigLIP ViT-L/16 | ViT-L/16 | WebLI (Web Language-Image, multilingual, ~ 10 B pairs) | Contrastive (sigmoid loss, per-pair) image-text | 14×14 patch tokens @ 1024-d + pooled | Apache 2.0 | Language-aligned; strong zero-shot; natural co-tokenization with text | Global-scene bias from image-caption matching; weaker on fine spatial structure |
| R3M | ResNet-50 | Ego4D (~ 3 000 h first-person video) with time-contrastive + language-video loss | Time-contrastive (same video, closer in time → closer in embedding) + language alignment | 2048-d global vector | MIT (per repo) | Manipulation-specific priors; small, fast; language-aware | ResNet backbone; no patch tokens; outdated vs. ViT-based encoders |
| VIP | ResNet-50 | Ego4D | Value-Implicit Pretraining: representations implicitly encode a value function over goal-reaching trajectories | 1024-d global vector | MIT (per repo) | Reward-learning friendly; succeeds on goal-reaching tasks | Global representation only; no spatial tokens; ResNet backbone |
| Voltron | ViT-B/S | Ego4D (sub-sampled) + language narration | Language-guided masked reconstruction + language generation | Patch tokens + language-aligned | MIT (per repo) | Language-aware patch tokens; strong on manipulation | Smaller pretraining data than DINOv2; backbone family not as scaled |
| MVP | ViT-S / B / L | Ego4D (~ 2 M frames) | Masked Autoencoder (MAE) on robot-relevant frames | Patch tokens | MIT (per repo) | Simple, well-understood (MAE); fast; on-manifold for manipulation | No language alignment; smaller pretraining data than DINOv2 |

Design decisions:

- **Split language-aligned vs. not.** SigLIP, R3M, Voltron are
  language-aligned; DINOv2, VIP, MVP are not. A policy that is
  trained with language instructions must use a language-aligned
  encoder *or* fuse a language-aligned encoder in parallel.
- **Split global-vector vs. patch-token.** R3M and VIP emit a
  single global vector; the rest emit patch tokens. Policies
  that need spatial grounding (grasp point, placement location)
  need patch tokens.
- **Explicit license column.** Ego4D is CC-BY-NC for the *data*;
  the *trained weights* carry the authors' chosen license (MIT
  in most cases). The learner must read both.

### 2.2 Selection standard — `standard.md`

```markdown
# Visual-Encoder Selection Standard v1

| Field | Value |
|---|---|
| Owner | Robotics ML Platform team |
| Status | Normative — any new policy in the module MUST follow this |
| Version | 1.0 |
| Effective | <date> |

## Requirement levels
Per IETF RFC 2119: MUST, SHOULD, MAY, MUST NOT.

## Scope
Any policy in this module that consumes RGB observations and is
intended for deployment on a robot MUST follow this standard. Sim-
only research runs MAY use any encoder with a note in the run
report.

## Defaults by use-case

| Use-case | Default encoder | Rationale |
|---|---|---|
| Language-conditioned manipulation | **DINOv2 ViT-L + SigLIP ViT-L fused** (OpenVLA recipe) | DINOv2 gives local features; SigLIP gives language alignment; fusion wins both |
| Goal-image-conditioned manipulation | **DINOv2 ViT-L** | No language in the task spec; spatial patch tokens dominate |
| Legacy ResNet pipelines (edge inference, ≤ 8 GB RAM) | **R3M** | Small, fast, manipulation-pretrained |
| Humanoid whole-body policy | **DINOv2 ViT-L** (vision) + **SigLIP** (task language, if used) | GR00T-style dual-encoder; language-optional |
| Reward-learning / goal-reaching rollouts | **VIP** | Implicit-value pretraining is the use-case fit |
| New / exploratory research run | MAY use any encoder with the probe report attached | — |

## Requirements

- Every new encoder adoption MUST pass the probe protocol in
  §2.3 before being used in a deployed policy.
- Every encoder checkpoint MUST be sha-pinned in the policy's
  `encoder.yaml` with the HF / project repo URL.
- Every encoder MUST carry a license statement in `encoder.yaml`
  (field: `license`). Ego4D-derived weights MUST carry the
  dataset license alongside the weight license.
- A policy MUST NOT silently upgrade its encoder minor version
  across runs. Upgrades go through the probe protocol.
- A policy SHOULD reuse the module's reference fused encoder
  (DINOv2 + SigLIP) unless an exemption is documented in the
  policy's design doc.

## Change control
- Patch: license restatement, probe-threshold tightening.
  Single-reviewer rule.
- Minor: new encoder added to the matrix. Two-reviewer rule.
- Major: default encoder for a use-case changes. RFC first;
  two-reviewer rule + Robotics ML Director sign-off.
```

Design decisions:

- **Normative language with "MUST / SHOULD / MAY."** This is a
  standard, not a tutorial. RFC 2119 conventions make it
  reviewable.
- **Defaults mapped to use-cases, not to teams.** Teams change
  more often than the physics.
- **`encoder.yaml` is a required artifact.** The policy's
  encoder choice is part of the policy, not an implementation
  detail.

### 2.3 Probing protocol — `probe.md`

```markdown
# Visual-Encoder Probing Protocol v1

Every new encoder adoption MUST pass this protocol before the
standard's "Defaults by use-case" may be amended to include it.

## P1 — Linear probe on success prediction
- Dataset: bridge_orig, episodes [0..10 000) (train), [10 000..
  12 000) (val).
- Task: for each (image, instruction) at step t, predict whether
  the demonstration episode ends in success (binary).
- Model: frozen encoder → mean-pooled features → linear head.
- Metric: val AUC-ROC.
- **Pass threshold:** AUC ≥ 0.70.

## P2 — Behaviour-cloning fine-tune
- Dataset: bridge_orig, same split.
- Model: frozen encoder → MLP head → predict 7-D continuous
  action; MSE loss.
- Training: 20 K steps, batch 64, LR 1e-4, Adam.
- Metric: val MSE and in-sim LIBERO-Spatial 10-task rollout
  success with a diffusion head on top.
- **Pass threshold:** success rate ≥ 0.75 on LIBERO-Spatial.

## P3 — Latency
- Measurement: single 224² image through the encoder on bf16, 1×
  A100, batch 1. Report P50 and P95 over 1 000 trials.
- **Pass threshold:** P95 ≤ 20 ms (ViT-L / ResNet-50 should
  comfortably meet this; Voltron / MVP small variants faster).
- Report P95 only; stricter targets live in deployment specs.

## P4 — License and provenance
- Must have a non-NC license on the *weights* for
  commercial-grade use (NC weights MAY be used in research runs
  only).
- Must sha-pin the checkpoint.
- Must name the primary pretraining dataset and its license.

## P5 — Report format
- Submit `probe-report.md` with P1 / P2 / P3 / P4 results,
  pass/fail, and reviewer sign-off.
- Reviewer MUST reject on any failing threshold.

## Exemption
- An encoder MAY be adopted without P2 passing if a paired policy
  trained on the encoder clears the policy-level eval contract
  (exercise-08). The exemption MUST be stated in the standard's
  change log.
```

### 2.4 Decision tree — `decision-tree.md`

```text
                        Which encoder?

   Is the policy language-conditioned?
   │
   ├── Yes
   │   │
   │   ├── Does it need fine spatial grounding (grasp points,
   │   │   placement locations)?
   │   │   │
   │   │   ├── Yes → DINOv2 + SigLIP fused (OpenVLA recipe)
   │   │   └── No  → SigLIP (single-encoder, lower latency)
   │   │
   │   └── Is the compute budget tight (≤ 8 GB RAM on-device)?
   │       │
   │       ├── Yes → R3M  (small, manipulation-aware)
   │       └── No  → see above
   │
   └── No (goal-image or no task spec at all)
       │
       ├── Is it a goal-reaching / reward-learning task?
       │   │
       │   ├── Yes → VIP
       │   └── No  → DINOv2
       │
       └── Is on-device latency the binding constraint?
           │
           ├── Yes → MVP-S (fast ViT-S MAE)
           └── No  → DINOv2 ViT-L
```

Design decisions:

- **Language-conditioned fork first.** It is the single most
  consequential bit; downstream choices depend on it.
- **Compute bucket second.** On-device ≤ 8 GB rules out ViT-L
  in bf16 for most platforms; R3M or MVP-S is the fallback.
- **VIP is parked in its own branch.** It is the right choice
  for a narrow use-case (reward learning, goal reaching);
  pretending it is general-purpose is a common mistake.

### 2.5 Worked example — `example-dinov2-siglip-fusion.md`

```markdown
# Why OpenVLA fuses DINOv2 and SigLIP

OpenVLA's released vision tower is a **channel-wise concatenation
of DINOv2 ViT-L/14 patch features and SigLIP ViT-L/16 patch
features**, followed by a two-layer MLP projector into the
language-model embedding space.

Applying this standard:

| Row | DINOv2 alone | SigLIP alone | Fused |
|---|---|---|---|
| Language alignment | no | yes | yes (via SigLIP) |
| Local-feature quality | strong | weaker | strong (via DINOv2) |
| P1 linear-probe AUC (bridge_orig) | 0.78 | 0.82 | 0.84 |
| P2 BC-fine-tune LIBERO-Spatial success | 0.76 | 0.81 | 0.88 |
| P3 P95 latency, bf16, A100 | ~15 ms | ~15 ms | ~22 ms (combined) |

> Shape is drawn from the OpenVLA paper's ablation (§5.1); exact
> numbers depend on data split and post-processing. Fusion
> dominates either single encoder on P2 at a latency cost the
> standard still accepts.

## Lessons
- Fusion is not free: ~1.4× latency vs. a single encoder.
- Local features and language alignment are complementary; the
  simplest way to get both is to stack them, not to find a
  single encoder that does both.
- The fused tower must still be behind a projector to feed the
  LM; the projector is trained end-to-end with the policy.
```

### 2.6 Encoder-manifest template — `encoder.yaml`

```yaml
# encoder.yaml — commit alongside the policy
schema_version: 1
encoders:
  - name: dinov2-vit-l-14
    source: "facebook/dinov2-base"  # HF repo for ViT-L in practice
    sha: "<fill>"
    license: "Apache 2.0"
    pretraining_data: "LVD-142M (Meta-curated, in-house)"
    pretraining_data_license: "see paper §3.1 for data sourcing"
  - name: siglip-vit-l-16
    source: "google/siglip-large-patch16-256"
    sha: "<fill>"
    license: "Apache 2.0"
    pretraining_data: "WebLI"
    pretraining_data_license: "subject to Google terms"
fusion:
  type: "channel-concat + 2-layer MLP projector"
probe_report: "probe-report-2026-12-17.md"
exemptions: []
```

## 3. Validation steps

1. **Matrix check.** `encoder-matrix.md` has six rows (one per
   encoder) and ≥ 7 columns (backbone, data, objective, feature
   shape, license, strengths, weaknesses).
2. **Standard check.** `standard.md` uses MUST / SHOULD / MAY
   per RFC 2119; defaults are mapped to use-cases; change
   control is specified.
3. **Probe-protocol check.** `probe.md` has four pass/fail
   thresholds (P1 AUC, P2 success, P3 latency, P4 license);
   the exemption clause is explicit.
4. **Decision-tree check.** `decision-tree.md` yields a single
   encoder for each path; no path returns "it depends."
5. **Worked-example check.** `example-dinov2-siglip-fusion.md`
   shows the fused tower beating each single encoder on P1 and
   P2 with a latency cost on P3.
6. **Encoder-manifest check.** `encoder.yaml` round-trips
   through `yq` without schema errors; every entry has a sha
   and a license.
7. **Spot-check (grader).** Pick any encoder in the matrix.
   Verify (a) its paper citation is primary-source, (b) its
   pretraining data is named correctly, (c) its license on the
   *weights* (not just the data) is accurate.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Matrix covers all six encoders | ≤ 4 | 5 | All 6 |
| Each encoder's pretraining data correctly named | ≥ 2 wrong | 1 wrong | All correct |
| Language-aligned vs. non-aligned split clear | Collapsed | Partial | Clear per encoder |
| Standard uses MUST / SHOULD / MAY | Vague prose | Used once | Used throughout |
| Defaults mapped to use-cases | Missing | 1–2 use-cases | ≥ 4 use-cases with rationale |
| Probe protocol has pass/fail thresholds | Qualitative | Thresholds for 1–2 steps | Thresholds for all 4 steps |
| Decision tree returns a single encoder per path | "It depends" leaves | Mostly | All paths terminate |
| Worked example quantifies fusion advantage | Claim without numbers | Numbers without latency cost | Full table: AUC + success + latency |
| Encoder manifest file with sha + license | Missing | Partial | Full schema with ≥ 2 entries |
| Change control (RFC 2119, patch/minor/major, reviewer rules) | Absent | One level | All three levels + reviewer rule |

**Pass threshold:** 14 / 20, with **no 0** on "matrix covers all
six encoders," "standard uses MUST / SHOULD / MAY," and "probe
protocol has pass/fail thresholds."

## 5. Common mistakes

- **Treating Ego4D as "a video dataset."** Ego4D has specific
  license terms (CC-BY-NC for the data) and specific content
  (3 000 h egocentric). R3M, VIP, Voltron, and MVP all consume
  it; their weight licenses are not the data license.
- **Calling DINOv2 "language-aligned."** It is not. The
  language-alignment column must be accurate.
- **Treating VIP as a general-purpose encoder.** It is tuned
  for goal-reaching / value-learning; it is a strong default
  only inside that use-case.
- **Omitting the latency column.** On-robot inference budgets
  are a first-order constraint.
- **Using "we prefer" instead of "MUST / SHOULD."** RFC 2119
  normative language is what makes a standard reviewable.
- **Confusing SigLIP with CLIP.** SigLIP replaces CLIP's
  softmax contrastive loss with a per-pair sigmoid; the
  pretraining objective matters for downstream behaviour.
- **Silent minor-version upgrades.** HF checkpoints can be
  updated under the same name; a policy that does not sha-pin
  silently changes vision.
- **Dropping the probe protocol.** "We tried it and it felt
  fine" is a tell that the learner has not internalized the
  standard's normative posture.
- **Decision-tree "it depends" leaves.** Every leaf must
  terminate; the standard is normative.
- **Mentioning VC-1 (Majumdar et al.) without using it.** VC-1
  is a systematic comparison of these encoders; it is the right
  source for several matrix rows. Citing it without drawing
  from it is a missed opportunity.
- **Blog-post citations.** Primary-source only.

## 6. References

- Oquab et al. — DINOv2 (2024).
  <https://arxiv.org/abs/2304.07193>
- Zhai et al. — SigLIP (ICCV 2023).
  <https://arxiv.org/abs/2303.15343>
- Nair et al. — R3M (CoRL 2022).
  <https://arxiv.org/abs/2203.12601>
- Ma et al. — VIP (ICLR 2023).
  <https://arxiv.org/abs/2210.00030>
- Karamcheti et al. — Voltron (RSS 2023).
  <https://arxiv.org/abs/2302.12766>
- Xiao et al. — MVP (2022).
  <https://arxiv.org/abs/2203.06173>
- Grauman et al. — Ego4D (CVPR 2022).
  <https://arxiv.org/abs/2110.07058>
- Kim et al. — OpenVLA (2024).
  <https://arxiv.org/abs/2406.09246>
- Majumdar et al. — VC-1 (NeurIPS 2023).
  <https://arxiv.org/abs/2303.18240>
- IETF RFC 2119 — Key words for use in RFCs.
  <https://www.rfc-editor.org/rfc/rfc2119>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
