# exercise-08: Training-Job Contract to `training-pipeline-engineer` — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-08-training-job-contract-to-training-pipeline-engineer.md`
> Exercise type: design exercise (cross-role contract authoring) with grading rubric

## 1. Solution overview

Exercises 01–07 produced the RL artifacts a Robotics ML Engineer
(RMLE) owns: baseline algorithms (ex-01), offline-RL walkthroughs
(ex-02), a world-model recipe (ex-03), an LLM reward-shaping loop
(ex-04), locomotion and manipulation benchmark sweeps (ex-05, ex-06),
and the reporting standard that every run publishes against (ex-07).
Everything up to ex-07 presumes a single developer runs a training
job on their laptop or on a single GPU box.

Production RL for robots does not live on a laptop. Each run is
hours-to-days on a multi-GPU or multi-node cluster, consumes signed
datasets and container images, and emits signed checkpoints that
downstream deployment gates will trust. At that altitude, **the
training platform is a different role** — typically titled
`training-pipeline-engineer`, `ML platform engineer`, or
`MLOps engineer` — and that role owns scheduler integration, cluster
queues, retries, resumability, artifact storage, lineage, and cost
accounting.

This exercise asks the learner to **author a Training-Job Contract
v1** (`contract.md`) that is the formal handoff from the RMLE
(submitter) to the `training-pipeline-engineer` (platform owner).
It is the counterpart on the training side of the RL-Reporting
Standard authored in ex-07. The deliverables are:

1. A **Training-Job Contract v1** document that defines the
   job-submission schema, shared SLOs, provenance requirements, and
   the failure/retry taxonomy.
2. A **job-spec template** (`templates/rl-training-job.yaml`) that a
   submitter fills in to request a run.
3. A **worked example** (`examples/sac-ant-v4-job.yaml`) that
   instantiates the template for the ex-01 PPO/SAC/TD3 drill so the
   grader can see the contract populated against a run they
   recognize.
4. A **reviewer checklist** (`review-checklist.md`) the platform
   on-call uses to accept, reject, or request changes to a submitted
   job spec PR.

The grader cares about four things:

1. **Two named parties with non-overlapping ownership.** The
   contract lists exactly what the RMLE provides and exactly what
   the `training-pipeline-engineer` owns. If a decision is in both
   columns, the contract has failed.
2. **Every input and every output is versioned and signed.** Dataset
   SHA256, demo manifest SHA256, container image digest, code SHA,
   config hash — in; checkpoint URI with digest, training-log URI,
   eval-log URI, run manifest — out. Unsigned artifacts fail the
   contract.
3. **The SLO section is specific and measurable.** Wall-clock
   budget, resource envelope (GPUs, CPU, RAM, disk, network),
   preemption behavior, checkpoint cadence, acceptable-failure
   fraction, and the escalation path are named. "Best effort" fails.
4. **The contract is wired to the three listed governance sources.**
   NIST AI RMF (Govern / Map / Measure / Manage) maps to the owner
   and evidence fields; OWASP ML Top 10 shows up on the input-
   provenance and artifact-tamper surfaces; MITRE ATLAS shows up on
   the evaluation-under-shift field that the handed-off checkpoint
   must still satisfy.

Normative references drawn on below:

- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** The
  governance framework the contract embeds; in particular Govern
  1.4 (roles and responsibilities), Map 3.5 (third-party inputs
  tracked and versioned), and Measure 2.11 (evaluation in
  deployment-relevant conditions). <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** ML02 Data Poisoning
  and ML06 AI Supply-Chain Vulnerabilities apply to every input
  listed in the contract (datasets, demos, pretrained critics,
  container images); ML10 Model Poisoning applies on the output
  side (signed checkpoints). <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Adversarial Threat Landscape for AI Systems.**
  The contract's eval-under-shift field cites ATLAS tactics so the
  downstream deployment reviewer uses the same vocabulary as
  security review. <https://atlas.mitre.org/>
- **Google SRE Workbook — Service Level Objectives.** Reference for
  the SLO language used in the contract's platform-side obligations
  (indicators, objectives, error budgets). <https://sre.google/workbook/implementing-slos/>
- **SLSA (Supply-chain Levels for Software Artifacts).** Reference
  for build provenance language used in the artifact-signing
  section; applies equally to container images and model
  checkpoints treated as build outputs. <https://slsa.dev/>
- **Sigstore / cosign.** Concrete signing technology referenced by
  the contract for container images and checkpoint artifacts.
  <https://www.sigstore.dev/>
- **Kubeflow Training Operator / KubeRay / SkyPilot / Slurm.**
  Representative schedulers the contract abstracts over; the
  contract is scheduler-agnostic by design.
- **Model Cards for Model Reporting (Mitchell et al., FAccT 2019).**
  The run-manifest output bundle is shaped by the model-card
  convention; the contract requires the submitter populate the
  model-card stub before a checkpoint is promoted.
  <https://arxiv.org/abs/1810.03993>

## 2. Worked answer and implementation

### 2.1 Contract structure — top of `contract.md`

```markdown
# Training-Job Contract v1

| Field | Value |
|---|---|
| Owner (submitter side) | Robotics ML Engineer, RMLE training guild |
| Owner (platform side) | `training-pipeline-engineer` on-call |
| Status | **Normative** for any RL training run submitted to the shared cluster |
| Version | 1.0 |
| Effective | 2026-12-15 |
| Supersedes | n/a |
| Change control | GitHub PR against this file; two-reviewer rule, one per side |
| Reviewers | `.CODEOWNERS`: `robotics-ml-training-guild`, `ml-platform` |

## Scope

This contract governs every RL training job the RMLE submits to the
shared cluster. It does **not** govern:
- offline / laptop experimentation runs that never touch the cluster;
- deployment gates (owned by robot-safety engineering, see
  mod-111); the contract hands off a signed checkpoint, deployment
  decides whether to ship it;
- downstream fleet inference (owned by field engineering).
```

The scope paragraph is deliberately tight. Anything in scope is in
the spec table; anything not in scope is named so neither party
accidentally picks it up.

### 2.2 Ownership split — the two-party table

| Row | RMLE owns (submitter) | `training-pipeline-engineer` owns (platform) |
|---|---|---|
| Task definition | Environment ID, obs/action spec, success predicate, horizon | — |
| Algorithm & hyperparameters | PPO/SAC/TD3/IQL/DreamerV3 + all hyperparameters; config hash | — |
| Training code | Pinned `code_sha`, entrypoint, CLI contract | — |
| Container image | Image **content** (requirements.txt, system deps) | Image **build + signing** (SLSA provenance, cosign signature) |
| Input datasets / demos | Content and curation; manifest with per-file SHA256 | Immutable storage; integrity-verify-on-pull |
| Compute envelope | *Request*: GPUs, CPU, RAM, disk, network | *Allocation*: queue, nodes, preemption class |
| Scheduling | *Preference*: single-node vs multi-node, prio class | *Decision*: queue + scheduler + retries |
| Checkpoint cadence | Steps between checkpoints; eval cadence | Checkpoint upload, retention, lifecycle |
| Resumability | Code supports `--resume-from <uri>` | Preemption → resume with the last checkpoint |
| Logging | Metric schema, log level, sampling | Log transport, index, retention |
| Artifact signing | Model-card stub, run manifest | Checkpoint signing (cosign) + lineage DB write |
| SLO on run | *Expectation*: finishes in budget on green inputs | *Obligation*: scheduler gives ≥ 95 % goodput on green inputs |
| Failure taxonomy | Classifies RMLE-side failure (NaN, exploded return, data bug) | Classifies platform-side failure (OOM, preempt, driver) |
| Escalation | File issue with run manifest attached | Page on cluster-wide failure; reply on platform-side issue in business hours |
| Cost accounting | Carries project tag, cost center, owner | Emits per-run $$$ + GPU-hours with the right tag |
| Deprecation | Owns the sunset of a training entrypoint | Owns the sunset of an image, runtime, or driver |

Two durability rules:

- **No shared cells.** Every row has one owner per side; an empty
  cell is deliberate. `Container image → content` is the RMLE; the
  image's build system and signature are the platform. A collision
  like "both own image signing" means the contract failed.
- **Spec vs decision.** The RMLE *requests* compute and scheduling;
  the platform *decides*. Queue admission, preemption class, and
  node selection are platform decisions. This stops the RMLE from
  hard-coding node names into training configs.

### 2.3 Job-spec template — `templates/rl-training-job.yaml`

```yaml
apiVersion: robotics-ml.org/v1
kind: RLTrainingJob
metadata:
  name: ""                    # ${project}-${algo}-${task}-${run_id}
  labels:
    project: ""               # cost-center tag; required
    module: ""                # e.g., mod-107-ex-01
    owner: ""                 # team handle (not a person); required
    algo: ""                  # ppo | sac | td3 | iql | cql | bcq | dreamer | sacfd
    severity: ""              # experiment | release-blocking | regression-sweep
spec:
  # ---------------- RMLE-side (submitter) ----------------
  task:
    env_id: ""                # e.g., "Ant-v4" | "FetchPickAndPlace-v2" | "CubeStack-v1"
    env_sha: ""               # SHA of the env/task definition (if versioned)
    obs_space: {}             # {type: Box, shape: [27], dtype: float32}
    action_space: {}          # {type: Box, shape: [8], low: -1, high: 1}
    horizon: 0
    success_predicate: ""     # natural-language + YAML threshold: "episode_return >= 5000"
  code:
    repo: ""                  # git URL
    code_sha: ""              # pinned commit SHA; required
    entrypoint: ""            # e.g., "python -m rl.ppo"
    args: []                  # ["--env-id", "Ant-v4", "--total-steps", "1000000"]
    config_hash: ""           # sha256(normalized_yaml(config)); required
  image:
    digest: ""                # oci digest, e.g., sha256:deadbeef…; required, not a tag
    cosign_signed: true       # the platform rejects unsigned images
  inputs:
    datasets: []              # [{role: "demos", uri: "s3://…", sha256: "…", license: "CC-BY-4.0", size_mb: 0}]
    pretrained: []            # [{role: "warmstart_critic", uri: "…", sha256: "…"}]
    seed: 0
  resources:
    gpus: 1                   # count
    gpu_type: ""              # e.g., "A100-80GB" | "H100-80GB" | ""
    cpu: ""                   # kubernetes quantity, e.g., "16"
    memory: ""                # "64Gi"
    disk: ""                  # "200Gi" ephemeral; checkpoint bucket is separate
    network: {}               # {inter_node_gbps: 100} for multi-node; else omit
    nodes: 1                  # multi-node training if > 1
    preemption: "allowed"     # allowed | forbidden
  schedule:
    priority: "normal"        # low | normal | high (high requires approver listed)
    priority_approver: ""
    queue_hint: ""            # e.g., "gpu-shared" | "gpu-large" | ""; platform may override
    deadline: ""              # ISO-8601 wall-clock deadline; optional
  checkpointing:
    every_steps: 50000        # ≤ wall_clock_budget / 10 by rule
    retain_last_n: 3
    always_retain: ["best_by_eval_return", "last"]
    checkpoint_bucket: ""     # platform may rewrite
  logging:
    metrics_sink: "mlflow"    # mlflow | wandb | stdout-tee
    log_level: "info"
    metric_schema_uri: ""     # pointer to the RL-Reporting Standard schema
  slo:
    wall_clock_budget: ""     # ISO-8601 duration, e.g., "PT8H"
    acceptable_preempts: 2
    goodput_floor: 0.90       # fraction of wall-clock budget that must be productive
  outputs:
    checkpoint_uri: ""        # platform writes; signed
    training_log_uri: ""
    eval_log_uri: ""
    run_manifest_uri: ""
    model_card_stub: {}       # populated by RMLE post-run; required for promotion
  governance:
    nist_ai_rmf:
      map_3_5_inputs_versioned: true
      measure_2_11_shift_eval: ""   # "performed" | "not-applicable, reason: …"
      govern_1_4_role_table_uri: ""
    owasp_ml_top10: []              # [{id: "ML02", evidence: "all input SHA256 verified"}]
    atlas:                           # relevant ATLAS tactics acknowledged
      acknowledged_tactics: []       # e.g., ["AML.TA0003 Resource Development"]
```

Design decisions:

- **Container image pinned by digest, not tag.** `latest` or a
  tag can move; the digest is immutable. This closes OWASP ML06
  (supply-chain) on the image surface.
- **Dataset manifest is `[{sha256, size, license}]`, not a bucket
  path.** A bucket path can mutate out from under the run; the
  per-file SHA256 fingerprint cannot. This closes ML02 (poisoning)
  at submission time.
- **`cosign_signed: true` is a hard platform precondition.** The
  platform rejects the job if the image is unsigned. The RMLE does
  not get to flip this flag false; it is advisory only for
  documentation — see 2.5.
- **`config_hash` is `sha256(normalized_yaml(config))`.** Any
  hyperparameter drift between "the config I meant" and "the
  config the cluster saw" is auditable without reading YAML.
- **`preemption: allowed | forbidden`.** Most RL runs should
  allow preemption (resumable checkpoints). `forbidden` is a
  deliberate escape hatch that the platform may price higher.
- **`goodput_floor`.** Not wall-clock utilization; *productive*
  time (post-preemption-recovery, post-OOM-recovery). The platform
  SLO is defined against this number.
- **`model_card_stub` is on the submitter.** The platform cannot
  write a model card; the RMLE can.

### 2.4 Worked example — `examples/sac-ant-v4-job.yaml`

```yaml
apiVersion: robotics-ml.org/v1
kind: RLTrainingJob
metadata:
  name: mod107-ex01-sac-ant-v4-seed0
  labels:
    project: robotics-ml-training
    module: mod-107-ex-01
    owner: robotics-ml-training-guild
    algo: sac
    severity: experiment
spec:
  task:
    env_id: "Ant-v4"
    env_sha: "gymnasium==0.29.1"
    obs_space: {type: Box, shape: [27], dtype: float32}
    action_space: {type: Box, shape: [8], low: -1.0, high: 1.0}
    horizon: 1000
    success_predicate: "episode_return >= 5000"
  code:
    repo: "https://github.com/example-org/robotics-ml-training.git"
    code_sha: "0f3a2b1c8e4d5f6a7b8c9d0e1f2a3b4c5d6e7f80"
    entrypoint: "python -m rl.sac"
    args:
      - "--env-id"
      - "Ant-v4"
      - "--seed"
      - "0"
      - "--total-steps"
      - "1000000"
      - "--start-steps"
      - "10000"
      - "--eval-every"
      - "10000"
      - "--out"
      - "/outputs/sac-seed0.pt"
    config_hash: "sha256:3a8e…c91d"
  image:
    digest: "sha256:4c2b8e1f9a5d0c7e3f6b2a1d8c9e4f0b7d6a3c2f1e8b5d4c0a9f6e3b7d2c1a0"
    cosign_signed: true
  inputs:
    datasets: []              # pure online RL; no offline inputs
    pretrained: []
    seed: 0
  resources:
    gpus: 1
    gpu_type: "A100-40GB"
    cpu: "16"
    memory: "64Gi"
    disk: "100Gi"
    nodes: 1
    preemption: "allowed"
  schedule:
    priority: "normal"
    queue_hint: "gpu-shared"
    deadline: "2026-12-18T00:00:00Z"
  checkpointing:
    every_steps: 50000
    retain_last_n: 3
    always_retain: ["best_by_eval_return", "last"]
    checkpoint_bucket: "s3://rml-ckpt/mod107-ex01/"
  logging:
    metrics_sink: "mlflow"
    log_level: "info"
    metric_schema_uri: "mod-107/ex-07/standard.md#metric-schema-v1"
  slo:
    wall_clock_budget: "PT8H"
    acceptable_preempts: 2
    goodput_floor: 0.90
  outputs:
    checkpoint_uri: ""        # filled by platform on completion
    training_log_uri: ""      # filled by platform
    eval_log_uri: ""          # filled by platform
    run_manifest_uri: ""      # filled by platform
    model_card_stub:
      model_name: "sac-ant-v4"
      model_version: "v1"
      intended_use: "mod-107-ex-01 reference baseline; not for deployment"
      limitations: "simulation only; no sim-to-real evidence"
      metrics_source: "mod-107/ex-07/standard.md"
  governance:
    nist_ai_rmf:
      map_3_5_inputs_versioned: true
      measure_2_11_shift_eval: "not-applicable, reason: baseline on canonical env"
      govern_1_4_role_table_uri: "mod-101/ex-01/scope.md"
    owasp_ml_top10:
      - {id: "ML02", evidence: "no offline inputs; replay buffer initialized from env"}
      - {id: "ML06", evidence: "image pinned by digest, cosign-verified; code pinned by SHA"}
      - {id: "ML10", evidence: "output checkpoint will be cosign-signed by platform"}
    atlas:
      acknowledged_tactics:
        - "AML.TA0003 Resource Development (image, code, dataset provenance)"
```

Design decisions worth calling out in the worked example:

- **No offline inputs → OWASP ML02 collapses to a one-line
  statement.** The right answer is often "not applicable, here is
  why" rather than inventing evidence.
- **The model-card stub says "not for deployment" explicitly.**
  Baselines leak into deployment conversations. An explicit
  intended-use statement is a hard brake.
- **`shift_eval = not-applicable`** is permitted *if* the reason
  is named. A canonical Gym benchmark has no shift surface; a
  HumanoidBench or MetaWorld run does and `not-applicable` would
  be a reject.

### 2.5 Platform-side SLO definitions

The contract's platform obligations have to be measurable, otherwise
the submitter has no recourse when a run fails. The SRE-style SLO
table:

| Indicator | Objective (steady state) | Measurement | Error budget |
|---|---|---|---|
| Job-admission latency (submission → first scheduled pod) | p95 ≤ 15 min, normal queue | queue-admission log timestamps | 2 h/month aggregate over violations |
| Goodput | ≥ 90 % of wall-clock budget, per run | checkpoint timestamps + preempt log | per-run error budget = `(1 - 0.90) × wall_clock_budget` |
| Preemption count | ≤ `spec.slo.acceptable_preempts` per run | preempt events on the pod | breach triggers automatic queue-tier upgrade for retry |
| Artifact durability | 11 9s on checkpoint bucket | object-store SLA | not negotiable; platform provides storage |
| Image-signature verification | 100 % of admitted jobs | cosign verify in admission webhook | breach is a release incident, not a run incident |
| Log retention | 30 days raw, 365 days aggregated | log index | breach triggers an audit |
| Failure-mode telemetry | Every terminated job has a classified failure row | platform writes `failure_class` on terminal state | breach triggers reviewer-checklist item |

The `failure_class` enumeration is co-defined in the contract so
submitter and platform agree on what each means:

| Class | Side | Meaning | Platform retry behavior |
|---|---|---|---|
| `OK` | — | Completed, checkpoint emitted | — |
| `OOM` | platform | Out-of-memory killed by kernel/cgroup | retry once on larger tier |
| `PREEMPT` | platform | Preempted by scheduler | retry with resume if `preemption: allowed` |
| `DRIVER` | platform | NVIDIA driver / NCCL error | retry once, cordon the node |
| `IMAGE_PULL` | platform | Image pull or signature failure | hard fail; page platform |
| `STORAGE` | platform | Checkpoint upload failed | retry upload; hard fail after N |
| `NAN` | RMLE | Loss / gradient NaN | hard fail; attach run manifest |
| `DIVERGED` | RMLE | Returns collapsed below trained baseline for K evals | hard fail; attach run manifest |
| `CFG` | RMLE | Config validation failed at startup | hard fail; return config diff |
| `DATA` | RMLE | Input manifest SHA256 mismatch | hard fail; do not retry; page security |
| `BUDGET` | shared | Wall-clock budget exceeded | hard fail; attach checkpoint + log |

Design decisions:

- **Retry policy is in the contract, not in a tribal doc.** A
  submitter can predict how the platform will react to each failure
  class without filing a ticket.
- **`DATA` classification pages security.** Checksum mismatch on an
  input is an OWASP ML02 red flag; the platform does not silently
  reload and try again.
- **`BUDGET` is shared.** Either the submitter under-budgeted or
  the platform under-performed on goodput. The SLO row for goodput
  decides which side absorbs the cost.

### 2.6 Governance mapping — how the contract satisfies the three listed sources

| Governance source | Contract section that fulfills it |
|---|---|
| NIST AI RMF **Govern 1.4** (roles and responsibilities documented) | The two-party ownership table in §2.2 |
| NIST AI RMF **Map 3.5** (third-party inputs tracked and versioned) | `inputs.datasets[*].sha256`, `inputs.pretrained[*].sha256`, `image.digest`, `code.code_sha`, `code.config_hash` |
| NIST AI RMF **Measure 2.11** (evaluation under deployment-relevant conditions) | `governance.nist_ai_rmf.measure_2_11_shift_eval`, mandatory `not-applicable, reason: …` escape |
| NIST AI RMF **Manage 4.1** (incident response) | `failure_class` + escalation rows in §2.5 |
| OWASP ML Top 10 **ML02 Data Poisoning** | Per-input SHA256 + the `DATA` failure class that pages security on mismatch |
| OWASP ML Top 10 **ML06 AI Supply Chain** | Image-digest pinning, cosign signature check as an admission precondition |
| OWASP ML Top 10 **ML10 Model Poisoning** | Platform signs the output checkpoint; unsigned checkpoints cannot be promoted |
| MITRE ATLAS **AML.TA0003 (Resource Development)** | Acknowledged tactics list in the job spec; downstream security review uses the same IDs |
| MITRE ATLAS **evaluation posture** | Linked from the RL-Reporting Standard (ex-07); contract carries a pointer, not a duplicate |

### 2.7 Reviewer checklist — `review-checklist.md`

Platform on-call uses this on every submitted job-spec PR. It is
the operationalization of §§2.2–2.6.

```markdown
# Training-Job Spec Review Checklist

## Hard preconditions (any `NO` = reject)

- [ ] `code.code_sha` is a 40-char hex SHA; not a branch, not a tag.
- [ ] `image.digest` is a `sha256:` OCI digest; not a tag.
- [ ] `image.cosign_signed: true` AND the image verifies against the
      org's cosign key set in the admission webhook.
- [ ] Every entry in `inputs.datasets` and `inputs.pretrained` has
      a `sha256`, `size_mb`, and `license`.
- [ ] `code.config_hash` is present and matches the normalized
      config bundled with the entrypoint.
- [ ] `resources.gpus` × `resources.gpu_type` × `spec.slo.wall_clock_budget`
      fits within the submitter's project quota.
- [ ] `checkpointing.every_steps ≤ total_steps / 10`.
- [ ] `metadata.labels.owner` is a team handle; a personal handle
      is rejected.
- [ ] `governance.nist_ai_rmf.map_3_5_inputs_versioned: true`.
- [ ] `governance.nist_ai_rmf.measure_2_11_shift_eval` is either
      `performed` (with eval URI) or `not-applicable, reason: …`.
- [ ] `governance.owasp_ml_top10` contains at least ML02 and ML06
      rows with evidence strings, not blanks.
- [ ] `outputs.model_card_stub.intended_use` and `limitations`
      are non-empty at submission time.

## Soft preconditions (reviewer may negotiate)

- [ ] `schedule.priority: high` has a named `priority_approver`.
- [ ] `resources.preemption: forbidden` is justified in the PR
      description (otherwise flip to `allowed`).
- [ ] `slo.wall_clock_budget` is within the historical p95 for
      this algo×task; large jumps warrant explanation.
- [ ] `slo.goodput_floor` ≥ 0.80. Below is tolerated only for
      debugging runs with `severity: experiment`.
- [ ] `logging.metric_schema_uri` points at the current version
      of the RL-Reporting Standard.
- [ ] `inputs.datasets[*].license` is on the org-approved list.

## Post-run acceptance (platform writes)

- [ ] `outputs.checkpoint_uri` is populated and cosign-signed by
      the platform signer.
- [ ] `outputs.run_manifest_uri` contains `failure_class: OK` and
      links `training_log_uri`, `eval_log_uri`, submitted spec,
      resolved resource allocation, and goodput measurement.
- [ ] Submitter has filled in the model-card stub to full model
      card before promotion; otherwise the checkpoint stays in
      `status: unpromoted`.
```

## 3. Validation steps

1. **Static validation — contract loads.** `yq eval
   templates/rl-training-job.yaml` parses; required fields
   enumerated.
2. **Schema test.** A JSON Schema derived from `templates/
   rl-training-job.yaml` validates the worked example in §2.4;
   `check-jsonschema --schemafile schema.json examples/sac-ant-v4-job.yaml`
   passes.
3. **Negative tests.** Four mutations of the worked example fail
   the schema or the reviewer checklist, each for a different
   reason:
   (a) replace `image.digest` with a tag — fails hard precondition;
   (b) delete `sha256` from an input dataset — fails hard
   precondition;
   (c) set `priority: high` without `priority_approver` — fails
   soft precondition;
   (d) leave `measure_2_11_shift_eval` empty — fails hard
   precondition.
4. **Dry-run against the scheduler.** The contract's `resources`
   block round-trips through the cluster's admission webhook in
   `--dry-run` mode without being admitted; the webhook returns
   the resolved allocation.
5. **Coverage check against mod-107 exercises.** The template can
   be filled in for ex-01 (PPO/SAC/TD3), ex-02 (offline IQL/CQL/
   BCQ), ex-03 (DreamerV3), and ex-06 (MetaWorld/ManiSkill)
   without adding new fields. If a new field is needed, the
   contract is at v1.1, not v1.0.
6. **Governance round-trip.** `grep -R "ML02\|ML06\|ML10"
   examples/` finds the rows; `grep -R "AML\.TA" examples/` finds
   the ATLAS acknowledgements.
7. **Role-table reachability.** `governance.nist_ai_rmf.
   govern_1_4_role_table_uri` resolves (link check).
8. **Handshake with ex-07.** `logging.metric_schema_uri` points at
   an anchor that exists in `mod-107/ex-07/standard.md`.
9. **Decision stated.** `contract.md` names one owner per side,
   one named approver for `priority: high`, and one on-call path
   for each `failure_class`. A grader can read the ownership table
   and tell who to talk to without opening another file.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Two named parties with one owner per row | Not split, or overlaps on 3+ rows | Split but 1–2 ambiguous rows | Full table, no shared cells |
| Spec vs decision framing (RMLE requests, platform decides) | Not addressed | Mentioned in prose | Encoded in the schema (`queue_hint` vs allocated queue, `priority` vs admission) |
| Container image pinned by digest, not tag | Tag | Digest but unsigned | Digest + cosign-signature precondition |
| Dataset / demo inputs pinned by SHA256 + size + license | None | SHA256 only | SHA256 + size + license on every input |
| `config_hash` and `code_sha` required | Neither | One | Both, with the hash normalization rule stated |
| `failure_class` enumeration shared between submitter and platform | Not defined | Partial list | Full taxonomy with per-class retry policy |
| SLO section (admission latency, goodput, retention) measurable | Prose only | Objectives named, no measurement | Indicator, objective, measurement, error budget on every row |
| NIST AI RMF Govern/Map/Measure/Manage mapping explicit | Absent | Mentioned | Each row of the mapping table points at a concrete contract field |
| OWASP ML Top 10 rows (ML02, ML06, ML10 at minimum) | Absent | Referenced generically | Per-ID evidence strings, blanks rejected |
| MITRE ATLAS acknowledged tactics field | Absent | Mentioned | Field in the schema + checklist row |
| Handoff to ex-07 reporting standard | Not referenced | Referenced in prose | Schema link (`metric_schema_uri`) + anchor validated |
| Worked example populated | Absent or synthetic | Partial | Full example wired to a mod-107 run the grader recognizes |
| Reviewer checklist is actionable | Prose only | Checklist, not grouped by hard/soft | Hard/soft split; every hard row has an automatic test |

**Pass threshold:** 18 / 26, with **no 0** on the ownership
table, input-provenance, SLO measurability, and worked-example
rows.

## 5. Common mistakes

- **Shared cells in the ownership table.** "Both own the image"
  reads as cooperative; in practice, no one owns it. Force
  exactly one owner per row per side.
- **Container pinned by tag.** `my-image:latest` moves. `my-image:
  v1.4.2` can be re-pushed. Only the OCI digest is immutable; the
  contract must enforce digest and the platform must verify cosign.
- **Dataset path as a bucket URI, not a manifest.** `s3://bucket/
  dataset/` can mutate out from under the run. The right unit is a
  per-file SHA256 manifest; mutation is detected at startup and the
  job fails with `failure_class: DATA`.
- **Submitter names the queue.** `queue: gpu-super` in the spec
  leaks platform internals into every repo that submits. Submitter
  provides `queue_hint`; platform decides.
- **No `goodput_floor`.** Without it, "the platform failed us"
  arguments go nowhere. With it, a goodput measurement under 0.90
  is a quantitative platform breach, not a feeling.
- **Retry policy not written down.** If the platform retries on
  `NAN`, the submitter burns budget chasing a bug; if the platform
  retries on `OOM` once with a bigger tier, the submitter does not
  babysit the queue. Write it down.
- **"Best effort" wall-clock budget.** Every run needs a wall-clock
  deadline. "Until the metric stops improving" is not a scheduler
  input.
- **Model-card stub left for post-run.** It is one minute of work
  at submission, ten minutes at promotion. More importantly,
  `intended_use` acts as a brake: a baseline marked "not for
  deployment" cannot be confused with a release candidate later.
- **Governance section as a free-text essay.** Governance only
  works if it maps to fields. The OWASP row for ML02 is
  `{id: "ML02", evidence: "all input SHA256 verified"}`, not a
  paragraph.
- **Dropping MITRE ATLAS because "it's for security review, not
  training".** The acknowledged-tactics field is a one-line
  acknowledgement, not a full threat model; keeping it means
  security review has a hook to walk back into the training-side
  contract.
- **Treating the failure taxonomy as platform-only or
  submitter-only.** `BUDGET` is shared; `NAN` is submitter;
  `OOM` is platform. A one-sided taxonomy forces every failure
  to be re-litigated.
- **Letting `priority: high` be self-service.** Without a named
  approver, every run becomes high-priority within a quarter.
  Make it a hard precondition with a named role.
- **Skipping the handoff to ex-07.** The contract ends when the
  checkpoint is signed. The *report* on that checkpoint is ex-07's
  job. The two documents link; neither duplicates the other.
- **Promoting a checkpoint before the model card is filled.** The
  unpromoted gate exists so an unsigned or unlabeled checkpoint
  cannot slip into a deployment conversation.

## 6. References

- **NIST AI Risk Management Framework (AI RMF 1.0).** Govern 1.4,
  Map 3.5, Measure 2.11, Manage 4.1.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** ML02 Data Poisoning,
  ML06 AI Supply-Chain Vulnerabilities, ML10 Model Poisoning.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** <https://atlas.mitre.org/>
- **Google SRE Workbook — Implementing SLOs.**
  <https://sre.google/workbook/implementing-slos/>
- **SLSA (Supply-chain Levels for Software Artifacts).**
  <https://slsa.dev/>
- **Sigstore / cosign.** <https://www.sigstore.dev/>
- **Mitchell et al., Model Cards for Model Reporting (FAccT 2019).**
  <https://arxiv.org/abs/1810.03993>
- **Companion exercise — `mod-107/exercise-07-rl-reporting-standard-authoring/SOLUTION.md`.**
  The metric schema the contract points at via
  `logging.metric_schema_uri`.
- **Companion exercise — `mod-101/exercise-01-role-scope-and-deferral-contract/SOLUTION.md`.**
  The RMLE role scope and deferral contract pattern this
  training-job contract instantiates for the training-platform
  surface.
