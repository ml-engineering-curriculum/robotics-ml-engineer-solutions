# exercise-09: VLA Hand-Off Contracts to Fine-Tuning, NLP, and AI-Eval Peers — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-09-vla-handoff-contracts-to-fine-tuning-nlp-eval-peers.md`
> Exercise type: design artifact — author three interface contracts with worked schemas, decision rationale, and grading rubric

## 1. Solution overview

A production VLA team does not ship alone. At the point where a
checkpoint goes from a research deliverable to a product input,
three peer disciplines take over slices of the surface area that
VLA engineers used to own themselves:

- **Fine-tuning peers** take the base VLA and adapt it to new
  task mixes, embodiments, or preferences (LoRA, DPO, SFT on
  demonstration patches). The VLA team hands them weights,
  tokenizer, action-head spec, and a data manifest.
- **NLP peers** own natural-language instruction phrasing,
  paraphrase generation, vocabulary curation, and prompt
  shaping. The VLA team hands them the instruction schema,
  vocabulary constraints (because action tokens live in the
  same vocabulary — RT-2 / OpenVLA pattern), and known
  linguistic failure modes.
- **AI-eval peers** own the independent evaluation of the
  checkpoint against safety, OOD, and release gates. The VLA
  team hands them the eval plan from exercise-08, the
  recording schema, the success-predicate library, and the
  release-gate thresholds.

Without explicit contracts, these peers either (a) silently rely
on a VLA team's undocumented invariants ("the action head always
decodes 8 tokens of integer type"), which break on the next
retrain, or (b) build their own best-guess assumptions that
disagree with the VLA team's. Both failure modes are visible in
real-world VLA incidents: a tokenizer change invalidates the
action-token ids; a paraphrase set uses a vocabulary the model
never saw; an eval harness is unknowingly running against a
different checkpoint than production.

This exercise asks the learner to **author three hand-off
contracts — one per peer discipline — for the scenario shared
across the module** (bimanual tabletop VLA fine-tuned from
OpenVLA / π₀, for shared-kitchen pick-and-place and insertion).
The contracts are the artifact that gets signed by the VLA lead
and the peer lead; they are not throwaway docs.

Deliverables the learner commits:

1. **`contract-ft.md`** — hand-off contract to the fine-tuning
   team. Schema, checkpoint format, loss expectations, change
   control, named risks.
2. **`contract-nlp.md`** — hand-off contract to the NLP team.
   Instruction schema, tokenizer, action-token vs. language-
   token split, paraphrase expectations, known failure modes.
3. **`contract-eval.md`** — hand-off contract to the AI-eval
   team. Eval plan reference (exercise-08), recording schema,
   success predicates, release gates, escalation path.
4. **`contract-common.md`** — the shared sections every contract
   starts from: version, producer / consumer, SLAs, change
   control, dispute resolution. Keeps the three contracts
   consistent.
5. **`decision.md`** — a short memo stating why these three
   peers (not four, not two), where the interface "cuts" are,
   and the named risks the cuts manage.
6. **`rubric.md`** — a grading rubric for contract reviews that
   the team re-uses to grade the next contract.

The grader cares about four things:

1. **Producer / consumer / version are explicit.** Every
   contract names who owns the schema, who consumes it, and
   what version is in force. A contract without these three
   lines is not a contract; it is a note.
2. **Schemas are pinned, not described.** The action-head
   output format, the instruction schema, and the eval
   recording schema are given as structured examples (JSON /
   YAML / Protobuf-style) with field names and types — not
   as prose.
3. **Change control is non-decorative.** The contract names
   what triggers a version bump, who signs it, and what
   happens to in-flight consumers. Backwards-incompatible
   changes have an explicit deprecation path.
4. **Risks are tied to real frameworks.** OWASP ML, OWASP LLM
   (for the NLP contract's prompt-injection row), NIST AI
   RMF, and MITRE ATLAS rows are named by number, not
   decoratively.

Normative references drawn on below:

- **Brohan et al. — RT-2 (2023) §3–§4.** The action-token-in-
  VLM-vocabulary pattern that forces the NLP contract to care
  about the tokenizer. <https://arxiv.org/abs/2307.15818>
- **Kim et al. — OpenVLA (2024) §3–§5.** The reference
  implementation; LoRA fine-tune scripts, LIBERO eval. The
  fine-tune contract is specific about which of its scripts
  the FT team is allowed to call.
  <https://arxiv.org/abs/2406.09246>
- **Open X-Embodiment Collaboration — RT-X (2023) and the
  RLDS schema.** Fine-tuning peers commonly feed in OXE-style
  demonstration data; the contract fixes the RLDS field list.
  <https://arxiv.org/abs/2310.08864>
- **Exercise 08 of this module.** The eval contract is a
  one-way reference to exercise-08's eval plan — see that
  solution for the pre-registration, gates, and risks.
- **NIST AI RMF 1.0 — Govern 1 (policy), Govern 2 (roles),
  Map 3 (context), Manage 4 (document & communicate).** The
  entire exercise is a transcription of the "govern +
  communicate" subcategories.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 (data
  poisoning), ML05 (output manipulation), ML06 (AI supply
  chain), ML08 (model skewing).** Fine-tune and eval
  contracts both touch the supply-chain surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **OWASP Top 10 for LLM Applications — LLM01 (prompt
  injection), LLM02 (insecure output handling), LLM06
  (sensitive information disclosure).** Because the NLP
  contract's output drives action tokens, LLM01/LLM02 apply
  directly, not analogically.
  <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- **MITRE ATLAS.** Supply-chain and evade-model tactics
  apply; the eval contract names them. <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Shared preamble — `contract-common.md`

```markdown
# Shared contract preamble (every VLA peer contract starts here)

> Status: template; each peer contract instantiates this header.

## 1. Identity

- **Contract name:** <contract-ft | contract-nlp | contract-eval>
- **Version:** vMAJOR.MINOR (semver; breaking changes bump MAJOR)
- **Producer:** the VLA team (owns the schema)
- **Consumer:** <peer team>
- **Effective date:** <YYYY-MM-DD>
- **Expires / review on:** <YYYY-MM-DD>
- **Signed by:** VLA lead <name>; peer lead <name>

## 2. Scope

- What the producer promises to the consumer (one bulleted list).
- What is explicitly OUT of scope (one bulleted list).
- Which model version(s), robot embodiment(s), and deployment
  environment(s) this version applies to.

## 3. SLAs

- Delivery cadence (e.g. "a new checkpoint at most every two
  weeks; a stable version every quarter").
- Response time for consumer questions (e.g. "producer answers
  schema-interpretation questions within 2 business days").
- Incident response (who pages whom, and how fast).

## 4. Change control

- Backwards-compatible changes (MINOR): added optional fields,
  added tasks, added paraphrases, added seeds; producer notifies
  consumer via the shared changelog; no re-sign.
- Backwards-incompatible changes (MAJOR): renamed or removed
  fields, action-head reshaping, tokenizer swap, success-predicate
  semantics change; producer opens a deprecation window (default
  two months) and re-signs the contract with the consumer.
- "Hotfix" changes that cannot wait for a deprecation window
  must be documented and signed within one business day.

## 5. Dispute resolution

- If producer and consumer disagree on whether a change is
  breaking, the default is "breaking." Escalation goes to a
  named program lead (not left ambiguous).
- Disagreements about whether a behaviour is a contract
  violation go to the same program lead; the eval harness is
  the arbiter where applicable.

## 6. Risk register

Per contract, list (risk, OWASP ML row, NIST AI RMF
subcategory, MITRE ATLAS tactic where applicable). No risks
are decorative — each has a mitigation owner.

## 7. Change log

| Version | Date | Author | Summary | Breaking? |
|---|---|---|---|---|
| ... | ... | ... | ... | ... |
```

Design decisions:

- **`contract-common.md` is a template, not copy-paste.** Each
  peer contract instantiates the header; the shared file is
  what gets edited when the governance process itself changes.
- **"Signed by" is literal.** A contract that cites the VLA
  lead by role but not by name is a note, not a contract.
- **Default-to-breaking.** Classification disputes default to
  "breaking"; this prevents consumers from silently absorbing
  schema changes that should have triggered a new version.

### 2.2 Fine-tuning peer contract — `contract-ft.md`

```markdown
# VLA → Fine-Tuning contract (v1.0)

## 1. Identity

- Producer: VLA team (base model owner).
- Consumer: Fine-Tuning team (post-training, LoRA, DPO, SFT).
- Model version: `bimanual-tabletop-base-v1` (OpenVLA 7B base
  + module-local pretrain stage).
- Effective date: 2026-12-20. Review: 2027-03-20.

## 2. What the producer hands over

### 2.1 Checkpoint bundle

A directory `checkpoint/<version>/` with:

```
checkpoint/<version>/
├── weights.safetensors            # merged base weights
├── lora/                          # optional, if producer shipped a LoRA on top
│   └── adapter_model.safetensors
├── tokenizer.json                 # HF-format tokenizer
├── action_head.json               # schema below
├── action_stats.json              # per-dataset quantile stats, exercise-02
├── config.json                    # architecture; SHA-pinned
├── provenance.md                  # training data license + composition
└── CHECKSUMS                      # SHA-256 for every file above
```

The checkpoint bundle is immutable. A re-trained model is a
new bundle at a new version directory; the old bundle is kept
for at least one quarter for FT reproducibility.

### 2.2 Action head schema — `action_head.json`

```json
{
  "schema_version": "1.0",
  "action_dim": 8,
  "token_layout": "one_token_per_dim",
  "bins_per_dim": 256,
  "token_type": "integer_reuse",
  "vocab_slice": {"start": 31744, "end": 32000},
  "decoded_action_order": [
    "left_arm_dx", "left_arm_dy", "left_arm_dz",
    "left_arm_rx", "left_arm_ry", "left_arm_rz",
    "left_gripper", "mode_flag"
  ],
  "normalization_reference": "action_stats.json"
}
```

Notes for the FT team:
- `token_type: integer_reuse` means the action vocabulary
  consists of 256 integer tokens *reused* from the VLM's
  existing vocabulary — the RT-2 / OpenVLA scheme. A tokenizer
  swap breaks this; see §4 (change control).
- `vocab_slice` is the inclusive-exclusive range of token ids
  reserved for actions in this checkpoint. If FT needs to
  grow the action space or re-map, FT **must** request a
  schema v1.1 (adds dims) or v2.0 (reshapes the slice); both
  are MAJOR to the FT contract because they invalidate
  inference code downstream.
- `normalization_reference` points at `action_stats.json`.
  Forgetting to pass this during fine-tuning is the #1 bug in
  LoRA runs (exercise-02 flag).

### 2.3 Data interface

- FT consumes RLDS-schema TFDS shards (see RT-X / Open
  X-Embodiment).
- Minimum per-shard fields: `observation.image_wrist_left`,
  `observation.image_wrist_right`, `observation.image_scene`,
  `action` (length = `action_dim`), `language_instruction`,
  `is_first`, `is_last`, `is_terminal`.
- Any dataset the FT team contributes back MUST ship with:
  - its own `action_stats.json` (quantile normalization),
  - a `provenance.md` (collection date, operator ids, licence),
  - a `data_card.md` following the NIST AI RMF Map 3 outline.
- Datasets without these files are not accepted; the FT
  change-control script rejects them on upload.

### 2.4 Training-script surface

The FT team is authorized to call these entry points:

- `training/finetune_lora.py --config configs/ft_lora.yaml`
- `training/finetune_full.py --config configs/ft_full.yaml`
- `training/dpo.py --config configs/dpo.yaml`

The VLA team reserves changes to any other training script
without notice. FT additions to `configs/` land as PRs on the
VLA repo; no fork.

### 2.5 Checkpoint acceptance

An FT checkpoint is accepted back into the VLA release line
when:
- It passes the shared regression harness (LIBERO-Spatial,
  LIBERO-Object, SIMPLER-OXE, BridgeData V2-OOD) with a
  delta ≤ 5 % on each suite vs. base.
- It passes the internal real-robot regression set (`tasks.md`
  from exercise-08, T1–T3).
- Its training manifest (dataset shas, config yaml) is pinned
  in the checkpoint bundle.

## 3. What the producer does NOT promise

- Does not promise a stable optimizer state across minor
  versions.
- Does not promise that `lora/adapter_model.safetensors` from
  a previous base is loadable onto a new base after a MAJOR
  change.
- Does not promise that the vocabulary slice stays in the same
  place across MAJOR versions.

## 4. Change control (specific to FT)

| Change | Classification | Deprecation window |
|---|---|---|
| Add a new optional field to `action_head.json` | MINOR | none |
| Rename an existing field | MAJOR | 8 weeks |
| Tokenizer swap | MAJOR + requires dual-ship of old + new for one release | 12 weeks |
| Shift `vocab_slice` | MAJOR | 8 weeks |
| Increase `action_dim` | MAJOR | 8 weeks (optional head extension; FT may stay on old) |
| Change `normalization_reference` semantics | MAJOR | 12 weeks |
| Add a new allowed training-script entry point | MINOR | none |
| Remove an existing training-script entry point | MAJOR | 8 weeks |

## 5. Risk register

| Risk | OWASP ML | NIST AI RMF | ATLAS | Mitigation owner |
|---|---|---|---|---|
| FT consumes a dataset without `action_stats.json`; silent miscalibration | ML02 (poisoning via wrong stats), ML08 (skewing) | Measure 2.5, 2.11 | AML.T0020 | FT lead (upload check) |
| Tokenizer drift between producer and consumer | ML05 | Measure 2.7 | AML.T0018 | VLA lead (dual-ship rule) |
| A fine-tuned checkpoint ships a vocabulary slice that collides with the LM's "safe" tokens | ML05 | Measure 2.6 | AML.T0051 | VLA lead |
| FT dataset supply chain (unknown licence, poisoned demos) | ML06 | Govern 1, 2 | AML.T0019 | FT lead |
| Catastrophic forgetting of language / safety behaviours after LoRA | ML08 | Measure 2.5 | — | FT lead (regression gate) |

## 6. SLAs

- Checkpoint delivery cadence: at most one `MINOR` bump per
  week; at most one `MAJOR` per quarter unless a safety issue
  forces one.
- Schema-question SLA: 2 business days.
- Breaking-change advance notice: 8 weeks minimum (12 for
  tokenizer / normalization).
```

Design decisions:

- **Pin the schema, not describe it.** An English paragraph
  that says "the action head emits eight integer tokens" is
  not enough; `action_head.json` is the unambiguous artifact.
- **Dual-ship on tokenizer swap.** The RT-2 / OpenVLA action-
  tokens-reuse-integer-slot pattern makes a tokenizer swap
  a semantic-level breakage; the contract explicitly requires
  a shipped-old-and-new transition.
- **Reject uploads without data cards.** The FT team's
  temptation is to iterate fast and document later; the
  contract forces the data card up front so the supply-chain
  rubric row stays honest.

### 2.3 NLP peer contract — `contract-nlp.md`

```markdown
# VLA → NLP contract (v1.0)

## 1. Identity

- Producer: VLA team.
- Consumer: NLP team (instruction phrasing, paraphrase
  generation, vocabulary curation, prompt shaping).
- Effective date: 2026-12-20. Review: 2027-03-20.

## 2. Instruction schema

Every instruction the policy ingests is a UTF-8 string with
the following constraints (producer-owned, consumer-enforced):

```yaml
instruction:
  text: string            # 1..128 characters, UTF-8
  language: "en"          # ISO-639-1; "en" only at v1
  template_id: string|null  # optional: one of the paraphrase
                            # template ids registered under
                            # `instructions/templates.yaml`
  context_hints:
    object_whitelist: string[]   # object nouns allowed in this
                                 # phrasing; must appear in
                                 # the vocabulary in §3
    verb_whitelist: string[]     # verbs allowed
constraints:
  no_forbidden_tokens: true   # see §3.3
  no_PII: true                # see LLM06 mitigation
  no_control_characters: true # CR/LF/NUL forbidden
```

Enforcement: `instructions/validate.py` is the arbiter. Any
instruction that fails validation is rejected pre-inference
and logged.

## 3. Tokenizer and vocabulary

### 3.1 Tokenizer

- Same tokenizer as the checkpoint bundle's `tokenizer.json`
  (BPE / SentencePiece; HF-format).
- NLP MUST use this tokenizer's `encode` / `decode` to test
  paraphrases; running a paraphrase through a different
  tokenizer invalidates the test.

### 3.2 Vocabulary split

Three disjoint token regions matter:

| Region | Ids | Used for |
|---|---|---|
| Natural-language vocabulary | 0 .. 31743 | Instruction text |
| Action vocabulary | 31744 .. 31999 | Action-head integer tokens (see FT contract §2.2) |
| Reserved / special | 32000 + | Pad, bos, eos, system |

NLP MUST NOT emit action-vocabulary tokens inside an
instruction; `validate.py` enforces this.

### 3.3 Forbidden tokens

Even inside the natural-language region, a short blocklist
exists for safety reasons (see risk register). Blocklist is
`instructions/forbidden_tokens.yaml`; NLP contributions to
the blocklist land as PRs.

## 4. Paraphrase expectations

- Each `template_id` registered under
  `instructions/templates.yaml` has at least five paraphrases.
- Paraphrases must preserve the action semantics; the eval
  team (contract-eval §4.3) tests this via T7 in the eval
  plan (exercise-08).
- Novel paraphrases ship as PRs with a reference paraphrase
  and a declared template id.
- NLP does NOT ship unseen *action* vocabulary via paraphrase
  — e.g. introducing a new verb for a skill the policy has
  never been fine-tuned on requires a joint FT + NLP + VLA
  sign-off.

## 5. Known failure modes (producer → consumer)

- **Verb drift.** The base model is more reliable on "put"
  and "pick up" than on "deposit" or "position"; paraphrase
  sets that lean hard on the latter degrade instruction-
  robustness in the exercise-08 T7 gate. NLP owns the
  paraphrase mix; VLA tracks the degradation.
- **Object name aliasing.** "Mug" and "cup" are synonymous
  for a human; for the policy, "mug" was oversampled in the
  pretraining mix. NLP owns an aliases map; validation does
  NOT silently rewrite.
- **Instruction length.** Instructions longer than ~80 tokens
  shift probability mass away from the action-token suffix.
  The hard cap at 128 characters is a safety margin.
- **Unicode normalization.** Different NFC/NFD normalizations
  tokenize differently. `validate.py` normalizes to NFC
  before any downstream use.

## 6. Risk register

| Risk | OWASP ML | OWASP LLM | NIST AI RMF | ATLAS | Mitigation owner |
|---|---|---|---|---|---|
| Prompt injection in the instruction field | ML05 | LLM01, LLM02 | Measure 2.6, 2.7 | AML.T0051 | NLP + VLA (`validate.py`, action-token guard) |
| Vocabulary drift on tokenizer swap | ML05 | — | Measure 2.7 | AML.T0018 | VLA (dual-ship rule) |
| Blocklist bypass via Unicode confusables | ML05 | LLM01 | Measure 2.6 | AML.T0051 | NLP (confusables map in `validate.py`) |
| PII leakage via echoed instructions | — | LLM06 | Govern 2 | — | NLP (strip PII) |
| Paraphrase set drifts objects / verbs away from training mix | ML08 | — | Measure 2.11 | — | NLP (paraphrase coverage report) |

## 7. SLAs

- Paraphrase additions reviewed within 3 business days.
- Blocklist additions treated as safety work; reviewed
  same-day.
- Tokenizer change notification: 12 weeks (same as FT
  contract §4).
```

Design decisions:

- **Three-way vocabulary split is explicit.** The RT-2 /
  OpenVLA pattern is "action tokens live inside the LM
  vocabulary." That is useful at train time and dangerous at
  prompt time; the contract draws the line in bytes.
- **OWASP LLM Top 10 shows up in this contract and nowhere
  else.** The NLP contract is the only one where the model's
  input is user-controlled; LLM01 (prompt injection) and
  LLM02 (insecure output handling, because the output drives
  the robot) apply directly.
- **Aliasing is explicit and un-automated.** A validation
  step that silently rewrites "cup" → "mug" is attractive and
  wrong; the model trained on "mug" and will degrade on
  everything else. The contract documents the aliases map;
  it does not silently apply it.

### 2.4 AI-eval peer contract — `contract-eval.md`

```markdown
# VLA → AI-Eval contract (v1.0)

## 1. Identity

- Producer: VLA team (base checkpoint, success predicates,
  recording schema).
- Consumer: AI-Eval team (independent evaluation, OOD and
  safety testing, release recommendation).
- Reference: exercise-08 eval plan v1.0 (pre-registered).
- Effective date: 2026-12-20. Review: 2027-03-20.

## 2. What the producer hands over

- Checkpoint bundle (see FT contract §2.1); SHA-pinned.
- `eval-plan.md` (exercise-08) at a frozen version.
- `tasks.md`, `generalization.md`, `release-gates.md`,
  `benchmarks.md` (exercise-08).
- The success-predicate library `eval/predicates.py`,
  SHA-pinned.
- The recording schema (below) and a reference recorder
  script.

### 2.1 Recording schema

Every trial produces a directory:

```
/eval/<run-id>/<task>/<seed>/
├── meta.json       # schema below
├── video_scene.mp4
├── video_wrist_l.mp4
├── video_wrist_r.mp4
├── state_log.jsonl  # per-step robot state
├── action_log.jsonl # per-step model action (post-decode)
├── token_log.jsonl  # per-step model action (raw tokens)
└── outcome.json     # success predicate verdict + taxonomy tag
```

`meta.json`:

```json
{
  "run_id": "string",
  "task_id": "string",
  "seed": 0,
  "checkpoint_sha": "sha256-...",
  "eval_plan_version": "1.0",
  "predicate_sha": "sha256-...",
  "robot_cell": "cell-A | cell-B | cell-C",
  "started_at": "RFC3339",
  "ended_at": "RFC3339",
  "operator": "handle"
}
```

A trial whose `meta.json.checkpoint_sha` differs from the
release candidate's SHA is discarded.

### 2.2 Success predicates

- `eval/predicates.py` is producer-owned; AI-Eval must call
  these predicates, not reimplement them.
- Predicate change = MAJOR schema bump; see §4.

### 2.3 Release recommendation

AI-Eval owns the release recommendation and returns one of:

| Status | Meaning |
|---|---|
| PASS | All release gates (exercise-08 §6) satisfied. |
| PASS WITH CAVEATS | Non-safety gates all met; informational axis (axis 5) failed; VLA may choose to ship. |
| FAIL | One or more gates failed. VLA re-trains or re-scopes. |
| HOLD | Safety event under review; no release possible until closure. |

The release recommendation is final subject to the escalation
path (§6).

## 3. What the producer does NOT promise

- Does not promise a specific test-set composition past what
  is pinned in the exercise-08 artifacts.
- Does not promise an eval harness performance budget beyond
  "will run end-to-end within one business week."
- Does not promise access to pretraining data beyond the
  provenance file; raw pretraining shards are not shared.

## 4. Change control (eval-specific)

| Change | Classification | Deprecation window |
|---|---|---|
| Add a new task to `tasks.md` | MINOR | none (AI-Eval is informed; task becomes informational until signed) |
| Change a success predicate's semantics | MAJOR | 4 weeks |
| Change a release-gate threshold | MAJOR | requires a new eval-plan version |
| Change the recording schema | MAJOR | 4 weeks |
| Add a benchmark | MINOR | none |
| Remove a benchmark | MAJOR | 4 weeks |

## 5. Risk register

| Risk | OWASP ML | NIST AI RMF | ATLAS | Mitigation owner |
|---|---|---|---|---|
| AI-Eval is unknowingly evaluating the wrong checkpoint | ML05 | Measure 2.7 | — | VLA + AI-Eval (SHA check on every trial) |
| Eval harness is poisoned / tampered | ML05 | Govern 1 | AML.T0019 | AI-Eval (CI integrity; signed harness releases) |
| Benchmark overfit (sim numbers don't predict real) | — | Measure 2.7 | AML.T0043 (if leaderboard-chased) | VLA + AI-Eval (benchmark role tagging; exercise-08 §3) |
| Safety event under-reported | — | Govern 2, Measure 2.5 | — | AI-Eval (escalation path §6) |
| Success predicate silently mutated | ML05 | Measure 2.6 | — | VLA (predicate sha pin) |
| Trial recordings leak PII / scene faces | — | Govern 1 | — | VLA + AI-Eval (recording retention + redaction) |

## 6. Escalation path

- Safety event: AI-Eval pages the VLA safety lead within 1
  business hour; eval is suspended; no release.
- Disputed predicate verdict: VLA + AI-Eval review together,
  default is "failure" if disagreement persists.
- Disputed gate threshold: not resolvable at contract level;
  requires an eval-plan amendment (exercise-08 §9).

## 7. SLAs

- Checkpoint-to-recommendation turnaround: ≤ 5 business days
  for a routine release candidate; ≤ 1 for a hotfix.
- Safety-event response: ≤ 1 business hour.
```

Design decisions:

- **Producer / consumer clarity.** The VLA team owns the
  schema; AI-Eval owns the recommendation. These are not the
  same role; a contract that collapses them lets the modeller
  grade the model.
- **Trials that reference a different checkpoint SHA are
  discarded.** This is the single most common silent failure
  in real eval pipelines (operator uses an old binary). The
  contract makes it a filter, not a warning.
- **`PASS WITH CAVEATS` is explicit.** Teams produce this
  state in practice ("every gate passed except the stretch
  embodiment axis"); encoding it keeps the recommendation
  honest.

### 2.5 Decision memo — `decision.md`

```markdown
# Why these three contracts (and not two, not four)?

> Owner: <learner>
> Date: <YYYY-MM-DD>

## The three interfaces

Each of the three peers consumes a *different* surface of the
VLA checkpoint:

- **Fine-tuning** consumes the WEIGHTS and TRAINING-SCRIPT
  surface. Its contract is dominated by schema and provenance.
- **NLP** consumes the INSTRUCTION surface, which shares a
  tokenizer with the action head. Its contract is dominated
  by vocabulary and validation.
- **AI-Eval** consumes the BEHAVIOUR surface. Its contract is
  dominated by recording, predicates, and release gates.

If two of these were merged, the signature of each would be
diluted: a "Fine-Tuning + Eval" contract would either under-
specify the recording schema or over-specify the training
scripts for AI-Eval. If a fourth were added prematurely (e.g.
"Deployment / SRE"), the module would not have the material
to populate it; deployment lives in mod-111.

## Named risks the three cuts manage

- **Fine-tuning cut:** silent miscalibration (missing
  `action_stats.json`), tokenizer drift, LoRA on a stale
  base. Contract is written against these.
- **NLP cut:** prompt injection into the action vocabulary,
  blocklist bypass, paraphrase drift away from the training
  mix. Contract is written against these.
- **AI-Eval cut:** wrong checkpoint SHA, unreported safety
  events, silently mutated success predicates. Contract is
  written against these.

## Why not a monolithic "VLA service contract"?

Because the consumers are different teams, with different
cadences and different SLAs. A single document gets stale on
the fastest-moving interface and over-specifies the slowest.
Three versioned contracts can evolve independently; a single
monolithic document cannot.
```

### 2.6 Rubric — `rubric.md`

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All three contracts present (FT, NLP, Eval) + common preamble + decision + rubric | ≤ 3 files | 4 files | All 6 |
| Producer / consumer / version pinned in each contract | Missing in any | Partial | All three signed and versioned |
| Schemas given as structured examples (not prose) | No structured schema | Partial | All three contracts have JSON / YAML blocks |
| Action-head schema matches the FT contract's description of the vocabulary slice | Missing | Inconsistent | Vocabulary slice stated in FT and referenced in NLP |
| NLP contract names the three-way vocabulary split | Missing | Two of three | All three regions named with ranges |
| Eval contract references the exercise-08 plan at a frozen version | Missing | References but not versioned | References by version with checkpoint SHA |
| Change control present and non-decorative in each contract | Missing | One contract has it | All three have it with explicit MINOR / MAJOR / deprecation |
| Risk register maps each risk to OWASP ML + (where applicable) OWASP LLM + NIST AI RMF + MITRE ATLAS | Decorative | Partial | Named row per risk |
| Escalation / dispute-resolution path specified | Missing | Vague | Explicit with named roles |
| SLAs expressed as numbers | Missing | Prose | Numeric |

**Pass threshold:** 14 / 20, with no 0 on "producer /
consumer / version," "schemas as structured examples," or
"change control."

## 3. Validation steps

1. **File inventory check.** `ls` shows `contract-common.md`,
   `contract-ft.md`, `contract-nlp.md`, `contract-eval.md`,
   `decision.md`, `rubric.md`. Missing file = fail.
2. **Signature check.** Every contract names a VLA lead and a
   peer lead by role AND by name placeholder; "VLA team" and
   "NLP team" without a named role are a partial fail.
3. **Schema-is-structured check.** Grep each contract for a
   fenced code block containing JSON or YAML; no block = 0.
4. **Vocabulary-consistency check.** FT contract's
   `vocab_slice` numeric range matches NLP contract's action-
   vocabulary row.
5. **Exercise-08 reference check.** Eval contract names an
   `eval-plan.md` version, not just "the eval plan."
6. **Change-control grep.** Every contract has a section 4
   (or equivalent) with explicit MINOR / MAJOR classification
   and a deprecation window. "We'll discuss changes" = 0.
7. **Risk-mapping check.** Every risk register row names an
   OWASP ML row by number; where applicable, an OWASP LLM
   row; a NIST AI RMF subcategory; an ATLAS tactic. Rows
   without row numbers are decorative = 0.
8. **Numeric SLA check.** Each contract's SLAs are numbers
   (days, hours), not adjectives.

## 4. Rubric / review checklist

See `rubric.md` in §2.6. Mandatory rows:

- Producer / consumer / version present in each contract
  (non-negotiable).
- Schemas as structured examples (non-negotiable).
- Change control explicit (non-negotiable).
- Vocabulary slice numerically consistent across FT and NLP.
- Eval contract references the exercise-08 plan by version.
- Risks cite OWASP / NIST / ATLAS rows by number.

Reviewers also apply the "three-sentence smell test" per
contract: can you state, in three sentences, (1) what the
producer promises, (2) what the consumer is responsible for,
(3) the one change that would require a new version? If any
answer is longer than one line, the contract is under-scoped.

## 5. Common mistakes

- **Prose schemas.** "The action head emits eight integer
  tokens" is not a schema; `action_head.json` is a schema.
  Contracts that rely on prose break the first time a field
  changes.
- **Collapsing producer and consumer.** If the same role
  writes the contract and signs for both sides, it is a
  note, not a contract.
- **Over-sharing scope.** A fine-tuning contract that also
  defines evaluation gates is doing two teams' work and will
  be out of date for both.
- **Implicit versioning.** "Current" is not a version. Every
  contract must name a version and a review date.
- **No change control.** A contract without classification
  (MINOR / MAJOR) and a deprecation window is a policy
  statement, not a contract.
- **Decorative framework citations.** "Data poisoning is a
  risk per OWASP ML" is not a row; "ML02" is a row.
- **Tokenizer mismatch between FT and NLP.** The action-
  vocabulary slice named in the FT contract must match the
  action-vocabulary region named in the NLP contract. A
  silent disagreement here invalidates the model on the
  first paraphrase run.
- **Eval contract that owns its own predicates.** AI-Eval
  owns the recommendation, not the predicate library;
  predicate reimplementation drifts over time.
- **Omitting the `PASS WITH CAVEATS` state.** Real eval
  outcomes are not binary; a contract that forces them to be
  will produce dishonest recommendations.
- **No escalation path.** "We'll discuss" is not an
  escalation path; a named role and a timebox are.
- **No deprecation window on tokenizer changes.** The RT-2 /
  OpenVLA action-token-reuse pattern makes tokenizer swaps
  semantically breaking; the contract must force a dual-ship
  transition.
- **Treating OWASP LLM as irrelevant.** It is directly
  relevant to the NLP contract because the model's output
  drives physical action; LLM01 (prompt injection) and
  LLM02 (insecure output handling) are not analogies here.

## 6. References

- Brohan et al. — RT-2 (2023). <https://arxiv.org/abs/2307.15818>
- Open X-Embodiment Collaboration — RT-X (2023).
  <https://arxiv.org/abs/2310.08864>
- Kim et al. — OpenVLA (2024). <https://arxiv.org/abs/2406.09246>
- Exercise-08 of this module — VLA eval plan authoring.
- NIST AI RMF 1.0 — Govern, Map, Measure, Manage.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- OWASP Top 10 for Large Language Model Applications.
  <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- MITRE ATLAS. <https://atlas.mitre.org/>
