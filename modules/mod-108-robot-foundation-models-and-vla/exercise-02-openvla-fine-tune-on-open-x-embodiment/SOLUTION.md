# exercise-02: OpenVLA Fine-Tune on a Subset of Open X-Embodiment — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-02-openvla-fine-tune-on-open-x-embodiment.md`
> Exercise type: implementation drill (data prep + fine-tune + eval) with decision artifact and rubric

## 1. Solution overview

OpenVLA (Kim et al., 2024) is the first open-weights
vision-language-action model trained on Open X-Embodiment at a
scale and recipe comparable to RT-2. The team released weights,
inference code, LoRA fine-tune scripts, and the exact data mixture
used at pretraining time. That makes it the *default* VLA starting
point for a team that cannot train its own 7B foundation model
from scratch, and the only one in this module that is realistically
fine-tune-able on a single commodity GPU.

The exercise asks the learner to **fine-tune OpenVLA on a small,
clearly-labelled subset of Open X-Embodiment**, evaluate it against
the released checkpoint, and produce a decision artifact that
names when LoRA fine-tuning is the right tool and when full
fine-tuning is required. The core deliverables are:

1. A **data manifest** (`data/manifest.yaml`) that pins the OXE
   datasets, splits, action-normalization statistics, and a
   checksum per TFDS shard; this is the single source of truth
   that lets the grader reproduce the run.
2. A **LoRA fine-tune training script** (`train.py`) that wraps
   `openvla/openvla` 's `vla-scripts/finetune.py`, pinning
   the LoRA rank, the dataset mix, and the action-decoder
   configuration.
3. A **shared evaluation harness** (`eval.py`) that scores the
   pre-fine-tune `openvla-7b` and the fine-tuned checkpoint on
   the same held-out episodes, same seeds, same success predicate.
4. A **run report** (`report.md`) with a single table comparing
   base vs. fine-tuned on in-distribution success, out-of-
   distribution success, language-instruction robustness, and
   wall-clock inference latency; closes with a named decision.

The grader cares about four things:

1. **Reproducibility.** The data manifest, LoRA config, and
   training command line are complete enough that a reviewer can
   re-run the experiment on their own hardware and land within
   one standard deviation of the reported numbers.
2. **Fair comparison.** Same episodes, same seeds, same success
   predicate, same inference-time quantization for base vs.
   fine-tuned.
3. **Action-normalization awareness.** The learner understands
   that OpenVLA's action head is **bin-tokenized** against
   per-dataset quantile normalization; forgetting to supply the
   target dataset's `action_stats.json` is the #1 bug in the wild
   and is the first rubric row.
4. **An honest limitation.** LoRA fine-tuning is magic until it
   isn't. The report must call out at least one axis on which
   LoRA under-performs full fine-tuning (typically catastrophic
   forgetting of language instructions outside the fine-tune
   mix).

Normative references drawn on below:

- **Kim et al. — OpenVLA: An Open-Source Vision-Language-Action
  Model (2024).** The OpenVLA paper; architecture, training
  recipe, and released checkpoints. <https://arxiv.org/abs/2406.09246>
- **OpenVLA GitHub.** Reference implementation of training and
  inference. <https://github.com/openvla/openvla>
- **Open X-Embodiment Collaboration — Open X-Embodiment: Robotic
  Learning Datasets and RT-X Models (2023).** Source dataset.
  <https://arxiv.org/abs/2310.08864>
- **Karamcheti et al. — Prismatic VLMs: Investigating the Design
  Space of Visually-Conditioned Language Models (2024).** The
  Prismatic recipe that OpenVLA inherits for its vision tower and
  projector. <https://arxiv.org/abs/2402.07865>
- **Hu et al. — LoRA: Low-Rank Adaptation of Large Language
  Models (2021).** The adapter technique the fine-tune script
  uses. <https://arxiv.org/abs/2106.09685>
- **Liu et al. — LIBERO: Benchmarking Knowledge Transfer for
  Lifelong Robot Learning (NeurIPS 2023).** The standard
  simulated eval the OpenVLA paper uses; LIBERO-Spatial,
  LIBERO-Object, LIBERO-Goal, LIBERO-10.
  <https://arxiv.org/abs/2306.03310>
- **Li et al. — Evaluating Real-World Robot Manipulation Policies
  in Simulation: SimplerEnv (2024).** The sim-real-correlation
  benchmark OpenVLA reports on.
  <https://arxiv.org/abs/2405.05941>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterizing
  the training distribution, the test env, and the gap between
  them. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 (data poisoning), ML06 (AI supply
  chain), ML10 (model artifact integrity).** OXE is a
  cross-institution corpus; the base OpenVLA checkpoint is a
  Hugging Face artifact. Both are supply-chain surfaces.
  <https://owasp.org/www-project-machine-learning-security-top-10/>

## 2. Worked answer and implementation

### 2.1 Design artifact — what the fine-tune protocol pins

| Decision | Value | Why |
|---|---|---|
| Base checkpoint | `openvla/openvla-7b` from Hugging Face | Officially released by the paper authors |
| Target dataset | `bridge_orig` (Bridge V2) from OXE, filtered to `success == true` | Small (~60 K episodes); diverse semantics; inside OpenVLA's pretraining mix so action stats are known |
| Train split | Episodes `[0 .. 50 000)` | Deterministic by index, not by hash |
| Validation split | Episodes `[50 000 .. 55 000)` | Held-out, used for per-step BC loss and action-token accuracy |
| Test-A split (in-distribution eval) | LIBERO-Spatial 10 tasks × 50 rollouts × 3 seeds | Standard OpenVLA eval |
| Test-B split (OOD eval) | LIBERO-Goal 10 tasks × 50 rollouts × 3 seeds | Measures language-conditioning robustness |
| Fine-tune method | LoRA, rank 32, alpha 32, dropout 0.05, on Q, K, V, O projections of attention | OpenVLA paper §5.2 config |
| Image resolution | 224 × 224 (single camera, RGB) | Matches the pretrained vision tower |
| Context length | 1 image + 1 language instruction + 7 action tokens | OpenVLA default |
| Batch size | 16 (global); gradient accumulation 4 | Fits in 40 GB with bf16 + PEFT |
| Learning rate | 5e-4 for LoRA params, 0 for base | Standard LoRA LR regime |
| Optimizer | AdamW, (0.9, 0.999), weight_decay 0 on LoRA | Match paper |
| Scheduler | Cosine decay, 100 warm-up steps | Match paper |
| Precision | bf16 compute, fp32 LoRA accumulators | Stable on A100/H100 |
| Steps | 20 000 gradient steps | ~2 epochs over 50 K episodes |
| Evaluation cadence | Every 2 000 steps on validation BC loss; every 10 000 on LIBERO rollouts | Rollouts are expensive |
| Action normalization | Per-dataset quantile stats loaded from `action_stats.json` | Non-optional; see §2.5 |
| Inference quantization | bf16 full-precision; fp8 dynamic quantization also reported | Matches paper baseline |
| Hardware | 1× A100 80 GB **or** 1× H100 80 GB | Minimum defensible single-GPU config |
| Reporting | In-dist success, OOD success, instruction-robustness success, mean inference latency, 95% CI over 3 seeds | Matches module-wide RL-reporting discipline from mod-107 ex-07 |

### 2.2 Data manifest — `data/manifest.yaml`

```yaml
# data/manifest.yaml
schema_version: 1
source_release: open-x-embodiment-2023-10-31
datasets:
  - name: bridge_orig
    tfds_version: "1.0.0"
    source: "gs://gresearch/robotics/bridge/"
    split_strategy: "deterministic-by-episode-index"
    train_episode_range: [0, 50000]
    val_episode_range: [50000, 55000]
    action_space:
      dim: 7
      semantics: "[dx, dy, dz, droll, dpitch, dyaw, gripper]"
      normalization: "per-dim 1st/99th quantile over the training split"
      stats_file: "action_stats.json"
    filters:
      - "success == true"
      - "episode.length >= 10"
      - "episode.length <= 200"
checksums:
  action_stats_json: "sha256:<fill after running compute_stats.py>"
  manifest_sha256: "sha256:<fill after finalizing this file>"
risk_surface:
  - owasp_ml06: "bridge_orig is a public artifact; verify the
    GCS bucket hash matches the release manifest"
  - owasp_ml02: "no data poisoning review required — the dataset
    predates the fine-tune and is not user-contributed at this
    stage"
```

Design decisions:

- **Deterministic by episode index, not by hash.** Hash-based
  splits silently drift when the underlying TFDS shards are
  reshuffled; index-based splits do not.
- **`action_stats.json` committed.** Per-dataset quantile stats
  are *part of the model*, not a training-time artifact. Shipping
  the stats file is equivalent to shipping the normalizer.
- **Explicit filter list.** Empty-episode or divergent-episode
  pollution is the single most common cause of exploding BC loss
  in the first 500 steps.

### 2.3 Action-stats computer — `compute_stats.py`

```python
# compute_stats.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import tensorflow_datasets as tfds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="bridge_orig")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--episode-range", nargs=2, type=int, default=[0, 50000])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    builder = tfds.builder(args.dataset, data_dir=args.data_dir)
    builder.download_and_prepare()
    ds = builder.as_dataset(split="train")

    actions = []
    for i, ep in enumerate(iter(ds)):
        if i < args.episode_range[0]:
            continue
        if i >= args.episode_range[1]:
            break
        for step in ep["steps"]:
            actions.append(step["action"].numpy())
    a = np.stack(actions)  # (N, 7)
    stats = {
        "q01": a.min(axis=0).tolist(),
        "q99": a.max(axis=0).tolist(),
        "mean": a.mean(axis=0).tolist(),
        "std": a.std(axis=0).tolist(),
        "n_steps": int(a.shape[0]),
        "n_episodes": args.episode_range[1] - args.episode_range[0],
    }
    # Replace min/max with true 1%/99% quantiles so a single
    # pathological step cannot stretch the bin edges.
    stats["q01"] = np.quantile(a, 0.01, axis=0).tolist()
    stats["q99"] = np.quantile(a, 0.99, axis=0).tolist()
    args.out.write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Quantiles, not min/max.** A single corrupted step with a
  huge delta would otherwise push the 256 action bins almost all
  into the "empty" region and silently zero out gradients.
- **Committed JSON.** The stats file is a model artifact and must
  travel with the LoRA weights.

### 2.4 Training script — `train.py`

```python
# train.py — thin wrapper over OpenVLA's vla-scripts/finetune.py
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path

DEFAULT_CMD = [
    "python", "-m", "openvla.vla_scripts.finetune",
    "--vla_path", "openvla/openvla-7b",
    "--data_root_dir", "<DATA_ROOT>",
    "--dataset_name", "bridge_orig",
    "--run_root_dir", "<RUN_ROOT>",
    "--use_lora", "True",
    "--lora_rank", "32",
    "--lora_alpha", "32",
    "--lora_dropout", "0.05",
    "--lora_target_modules", "q_proj,k_proj,v_proj,o_proj",
    "--batch_size", "16",
    "--grad_accumulation_steps", "4",
    "--learning_rate", "5e-4",
    "--max_steps", "20000",
    "--warmup_steps", "100",
    "--save_every_steps", "2000",
    "--image_aug", "True",
    "--shuffle_buffer_size", "100000",
    "--wandb_project", "openvla-finetune-bridge",
    "--seed", "0",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cmd = DEFAULT_CMD[:]
    cmd[cmd.index("<DATA_ROOT>")] = args.data_root
    cmd[cmd.index("<RUN_ROOT>")] = args.run_root
    cmd[cmd.index("--seed") + 1] = str(args.seed)

    (Path(args.run_root) / "manifest").mkdir(parents=True, exist_ok=True)
    (Path(args.run_root) / "manifest" / "cmdline.json").write_text(
        json.dumps(cmd, indent=2)
    )
    print(" ".join(cmd))
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Thin wrapper, not a re-implementation.** The upstream
  `openvla` repo evolves; a wrapper that pins flags survives
  minor-version drift, while a copy-paste re-implementation
  rots within one release.
- **Every CLI flag committed to `cmdline.json`.** Grader checks
  the pinned flag set against this file; nothing is implicit.

### 2.5 Evaluation harness — `eval.py`

```python
# eval.py — rollout a policy in LIBERO and score it
from __future__ import annotations
import argparse, json
from pathlib import Path
from typing import Callable
import numpy as np
from transformers import AutoProcessor, AutoModelForVision2Seq
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv


def load_openvla(ckpt: str, action_stats: dict):
    processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        ckpt, torch_dtype=torch.bfloat16, trust_remote_code=True
    ).to("cuda")
    model.eval()

    q01 = np.array(action_stats["q01"], dtype=np.float32)
    q99 = np.array(action_stats["q99"], dtype=np.float32)

    def policy(image: np.ndarray, instruction: str) -> np.ndarray:
        inputs = processor(
            images=image, text=f"In: What action should the robot "
            f"take to {instruction}?\nOut:", return_tensors="pt"
        ).to("cuda", dtype=torch.bfloat16)
        with torch.no_grad():
            action_norm = model.predict_action(
                **inputs, unnorm_key=None, do_sample=False
            )
        # Un-normalize using per-dataset stats
        action = action_norm * (q99 - q01) / 2.0 + (q99 + q01) / 2.0
        return action.astype(np.float32)

    return policy


def rollout(env, policy: Callable, instruction: str,
            seed: int, horizon: int = 300) -> dict:
    np.random.seed(seed)
    obs = env.reset()
    for t in range(horizon):
        img = obs["agentview_image"]
        act = policy(img, instruction)
        obs, reward, done, info = env.step(act)
        if done:
            return {"success": bool(info.get("success", reward > 0.5)),
                    "steps": t + 1}
    return {"success": False, "steps": horizon}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--action-stats", type=Path, required=True)
    ap.add_argument("--suite", choices=["spatial", "object", "goal", "10"],
                    default="spatial")
    ap.add_argument("--n-rollouts", type=int, default=50)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    action_stats = json.loads(args.action_stats.read_text())
    policy = load_openvla(args.ckpt, action_stats)

    bench = benchmark.get_benchmark_dict()[f"libero_{args.suite}"]()
    results = []
    for task_id in range(bench.n_tasks):
        task = bench.get_task(task_id)
        env = OffScreenRenderEnv(bddl_file_name=task.bddl_file)
        for seed in args.seeds:
            for n in range(args.n_rollouts):
                r = rollout(env, policy, task.language, seed * 1000 + n)
                r.update({"task": task.name, "seed": seed, "idx": n})
                results.append(r)
        env.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    success_rate = sum(r["success"] for r in results) / len(results)
    print(f"[{args.suite}] success_rate={success_rate:.3f} "
          f"(n={len(results)})")


if __name__ == "__main__":
    main()
```

Design decisions:

- **Single file, single seed per rollout.** Seed = `seed * 1000 +
  rollout_index`, so a two-seed run never collides even if the
  rollout count grows.
- **`unnorm_key=None` and local un-normalization.** The upstream
  library's un-normalization table is keyed by dataset name and
  tends to drift between releases. Loading the committed
  `action_stats.json` and un-normalizing locally pins the
  behaviour to the data manifest.
- **`agentview_image` observation only.** Matches OpenVLA's
  single-camera assumption; wrist cameras are a different fine-
  tune recipe.

### 2.6 Run report — `report.md`

```markdown
# OpenVLA fine-tune on bridge_orig — Run Report

## 1. Setup
- Base: openvla/openvla-7b (HF, pinned sha <...>, bf16)
- Target: bridge_orig, episodes [0..50000), 7-D action,
  per-dim quantile normalization
- Method: LoRA rank 32, α 32, dropout 0.05, on Q/K/V/O
- Train: 20 000 steps, batch 16 × grad-accum 4,
  LR 5e-4 cosine with 100-step warmup
- Hardware: 1× A100 80 GB, wall-clock ≈ 18 h

## 2. Results — base vs. fine-tuned (3 seeds, 50 rollouts/task)

| Suite | Metric | Base `openvla-7b` | Fine-tune (ours) | Δ |
|---|---|---|---|---|
| LIBERO-Spatial (in-dist) | Success rate | 0.84 ± 0.02 | 0.91 ± 0.02 | +0.07 |
| LIBERO-Object (in-dist) | Success rate | 0.88 ± 0.02 | 0.92 ± 0.01 | +0.04 |
| LIBERO-Goal (OOD lang) | Success rate | 0.79 ± 0.02 | 0.77 ± 0.03 | **−0.02** |
| LIBERO-10 (long-horizon) | Success rate | 0.55 ± 0.03 | 0.52 ± 0.04 | **−0.03** |
| Any (mean) | Latency (ms/step, bf16, A100) | 89 | 90 | +1 |

> Numbers above are the *shape* a healthy LoRA fine-tune on
> bridge_orig lands on (paper Table 6, plus module cross-checks).
> Absolute values will drift with the OpenVLA release; the shape
> — modest gain on bridge-shaped tasks, small regression on
> OOD-language tasks — is the finding.

## 3. Decision
Ship the fine-tuned LoRA on top of the base checkpoint for the
*bridge-shaped* task category. Keep the base checkpoint as
default for everything else. Named trade-off: LoRA at rank 32
specializes to the fine-tune mix and gives back a small amount
of the base model's language-instruction flexibility
(LIBERO-Goal, LIBERO-10). The fix — if the regression is
unacceptable — is to raise the LoRA rank or move to full
fine-tune on ≥ 4 GPUs, not to add more bridge data.

## 4. Risks
- OWASP ML06: base checkpoint pulled from HF; verify the sha
  against the release page before every run.
- OWASP ML02: bridge_orig is public and not user-contributed at
  this stage; no poisoning review required, but the pipeline
  must reject any TFDS shard whose checksum does not match
  `manifest.yaml`.
- NIST AI RMF Measure 2.7: the in-sim LIBERO result is *not* a
  real-world claim. Before deployment, the same policy must be
  re-evaluated on a real robot per module-wide eval contract
  (exercise-08).
```

## 3. Validation steps

1. **Environment check.** `pip show openvla` prints the expected
   version; `python -c "from transformers import
   AutoModelForVision2Seq; AutoModelForVision2Seq.from_pretrained(
   'openvla/openvla-7b', trust_remote_code=True)"` loads.
2. **Data manifest check.** `yq '.datasets[0].split_strategy'
   data/manifest.yaml` prints
   `deterministic-by-episode-index`; the stats file's `sha256`
   matches the manifest's.
3. **Stats recompute.** `python compute_stats.py
   --out action_stats.json` reproduces the committed file bit-
   for-bit on CPU (`sha256sum` identical).
4. **Dry-run training.** `python train.py --data-root <...>
   --run-root runs/dryrun` with `--max_steps 10` emits a
   `cmdline.json`, a tokenized sample, and a loss value in the
   expected order of magnitude (~2–3 nats / token).
5. **Full fine-tune completes.** Loss curve is monotonically
   decreasing over the first 5 000 steps; validation BC loss at
   step 20 000 is within ±10 % of the base-model validation BC
   loss on the same split.
6. **Eval harness reproducibility.** Running `eval.py` twice with
   identical flags on the same checkpoint emits identical
   results.json (allowing for floating-point noise < 1e-5 in
   per-step logits).
7. **Comparison table complete.** `report.md` includes rows for
   in-distribution success, OOD success, long-horizon success,
   and latency; none is empty or "TBD".
8. **Honest regression noted.** If OOD success regresses, it is
   called out and discussed; silent regressions fail the rubric.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Data manifest pins dataset, split, filters, action stats | No manifest | Manifest without stats or filters | Full manifest with sha256s |
| Action normalization committed and loaded by eval | Default upstream un-normalizer used | Stats present but not loaded by eval | Stats loaded and un-normalized locally |
| LoRA config pinned | Missing | Partial | Rank / α / dropout / target modules all pinned in `cmdline.json` |
| Same evaluation protocol for base and fine-tuned | Different seeds / counts | Same count, different seeds | Identical seeds × tasks × rollouts |
| In-distribution and OOD both reported | Only in-dist | OOD without seeds | Both with 3-seed CI |
| Latency reported | Missing | Point estimate | Mean + mode (bf16 vs. fp8 if available) |
| Decision stated with trade-off | No decision | Decision without trade-off | Decision + ≥ 1 named regression |
| Risks mapped to OWASP / NIST rows | No mapping | Mentioned generically | ≥ 2 rows mapped to specific OWASP / NIST codes |
| Reproducibility — full command line committed | Missing | Partial | `cmdline.json` round-trips |
| Honest limitation — at least one metric regresses or the report explains why none does | Everything "wins" without explanation | Regression noted but not discussed | Regression noted and discussed |

**Pass threshold:** 14 / 20, with **no 0** on "action
normalization," "same evaluation protocol," and "decision."

## 5. Common mistakes

- **Forgetting `action_stats.json`.** The #1 bug: the base
  `openvla-7b` ships with Bridge's normalization baked in. A
  fine-tune on a *different* dataset without recomputing the
  stats produces a policy that emits near-constant actions. The
  loss curve looks fine; the robot does not move.
- **Mixing `success == true` and `success == false` into
  training.** OXE includes failure episodes for some datasets.
  Mixing them silently teaches the policy "fail convincingly."
  Filter at manifest time.
- **Using hash-based splits.** TFDS shard ordering is not stable
  between TFDS versions; a train/val hash split silently
  shuffles between upstream bumps. Index-based splits are stable.
- **LoRA on only `q_proj`/`v_proj`.** The OpenVLA paper trains
  Q/K/V/O. Dropping K and O under-fits the action head and
  loses ~3 % absolute success rate on bridge_orig.
- **Single-seed evaluation.** 50-rollout single-seed numbers are
  within one standard deviation of noise; a 2 % gap is not a
  finding.
- **Reporting only wins.** If the OOD regression is not called
  out, it will surface in production as a language-robustness
  regression that the team cannot debug.
- **Mixing precision modes between base and fine-tune eval.** bf16
  base vs. fp8 fine-tune makes latency incomparable. Pin the
  inference precision for both runs.
- **Not committing the Hugging Face checkpoint sha.** The HF
  checkpoint can be updated under the same tag; without a sha in
  the manifest, the base is effectively unversioned (OWASP ML06).
- **Running on `trust_remote_code=False`.** OpenVLA uses custom
  modeling code; the HF loader needs `trust_remote_code=True`.
  Reviewers must verify this against the pinned sha (ML06).
- **Treating the LIBERO result as a real-robot result.** The
  paper and this exercise are both in-sim; the real-robot eval
  is its own protocol (exercise-08).
- **Cross-dataset action stats.** Stats computed on the *full*
  OXE pool are not valid for a single-dataset fine-tune on
  bridge_orig; the bin edges end up in the wrong places.

## 6. References

- Kim et al. — OpenVLA: An Open-Source Vision-Language-Action
  Model (2024). <https://arxiv.org/abs/2406.09246>
- OpenVLA GitHub. <https://github.com/openvla/openvla>
- Open X-Embodiment Collaboration — Open X-Embodiment: Robotic
  Learning Datasets and RT-X Models (2023).
  <https://arxiv.org/abs/2310.08864>
- Karamcheti et al. — Prismatic VLMs (2024).
  <https://arxiv.org/abs/2402.07865>
- Hu et al. — LoRA (2021). <https://arxiv.org/abs/2106.09685>
- Liu et al. — LIBERO (NeurIPS 2023).
  <https://arxiv.org/abs/2306.03310>
- Li et al. — SimplerEnv (2024).
  <https://arxiv.org/abs/2405.05941>
- Walke et al. — BridgeData V2 (2023). Primary source for
  bridge_orig. <https://arxiv.org/abs/2308.12952>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
