# exercise-07: LeRobot + HF Hub Dataset Publishing — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-07-lerobot-hf-hub-dataset-publishing.md`
> Exercise type: implementation drill (publish a LeRobot dataset) + governance checklist

## 1. Solution overview

**LeRobot** is HuggingFace's open-source robotics framework: a
library, a set of reference policy implementations (ACT, Diffusion
Policy, VQ-BeT, Pi0 adapters), and — most importantly for this
exercise — a *dataset format* (`LeRobotDataset`) that interoperates
with the HuggingFace Hub, HuggingFace Datasets, and the LeRobot
training scripts out of the box.

Publishing a dataset to the Hub is the practitioner's canonical step
between "we have a pile of episodes" and "the team can train, share,
and reproduce experiments on this data". The exercise asks the
learner to:

1. Build a `LeRobotDataset` from a local collection of episodes
   (output of Exercise 05 or 06).
2. Validate it locally against the LeRobot schema.
3. Publish it to the HF Hub with a complete dataset card, licence,
   and pinned revision.
4. Verify that `LeRobotDataset.from_hub(...)` loads it on a fresh
   machine without local caches.

Deliverables:

- A `build_dataset.py` script that converts the local episodes into
  the LeRobot columnar format with the correct `features`, `fps`,
  `robot_type`, and video-encoding settings.
- A dataset card (`README.md`) at the dataset root with the
  mandatory metadata for the Hub, including licence, task
  description, operator diversity notes, and intended uses.
- A `publish.sh` (or equivalent CI step) that pushes to the Hub with
  the correct repository visibility, tag, and dataset version.
- A `verify.py` that loads the dataset from the Hub into a fresh
  LeRobot `DataLoader` and runs a schema + sanity check.

The grader cares about four things:

1. **The dataset conforms to the LeRobot schema.** `features` is
   declared; `fps` is correct; episode and frame indices are
   consistent; videos are encoded in a format the LeRobot loader
   can read.
2. **The dataset card is honest.** Task description, collection
   method, operator roster size, known-issue list, licence, and
   recommended-use statement are all present and align with the
   data.
3. **The publication is reproducible.** `revision` (a Hub tag or
   commit SHA) is pinned; `verify.py` works against that
   revision on a fresh machine.
4. **Governance is tracked.** AI-RMF-aligned risk register, OWASP
   ML02/ML06 supply-chain posture, licence audit, and PII review.

The example dataset used throughout is **`<org>/shelf-tidy-v1`**, a
500-episode subset of a Mobile ALOHA collection program (Exercise
05).

Normative references drawn on below:

- **LeRobot project — `LeRobotDataset` format reference.** The
  schema and the push-to-hub API this exercise targets.
  <https://github.com/huggingface/lerobot>
- **HuggingFace Datasets documentation.** `push_to_hub`, dataset
  cards, revisions. <https://huggingface.co/docs/datasets>
- **HuggingFace Hub dataset-card specification.** YAML frontmatter
  schema for dataset cards.
  <https://huggingface.co/docs/hub/datasets-cards>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** Governance
  framework. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML05, ML06, ML09.** Data-pipeline and
  supply-chain risk surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Downstream evaluation-under-shift framing.
  <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 Schema — `features` declaration

LeRobot datasets carry a `features` dict that maps column names to
(dtype, shape, source) tuples. For a 2-arm + base rig with top /
wrist / base cameras at 30 fps:

```python
# features.py — the authoritative schema.
features = {
    "observation.images.top": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": ["channel", "height", "width"],
    },
    "observation.images.left_wrist": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": ["channel", "height", "width"],
    },
    "observation.images.right_wrist": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": ["channel", "height", "width"],
    },
    "observation.images.base": {
        "dtype": "video",
        "shape": (3, 480, 640),
        "names": ["channel", "height", "width"],
    },
    "observation.state.arms": {
        "dtype": "float32",
        "shape": (14,),
        "names": ["arm_joint_0..13"],
    },
    "observation.state.base_vel": {
        "dtype": "float32",
        "shape": (3,),
        "names": ["lin_x", "lin_y", "ang_z"],
    },
    "action.arms": {
        "dtype": "float32",
        "shape": (14,),
        "names": ["arm_joint_0..13"],
    },
    "action.base": {
        "dtype": "float32",
        "shape": (3,),
        "names": ["lin_x", "lin_y", "ang_z"],
    },
    "language.task": {
        "dtype": "string",
        "shape": (1,),
        "names": ["task"],
    },
    "metadata.operator_id": {
        "dtype": "string",
        "shape": (1,),
        "names": ["operator_id"],
    },
}
```

Design decisions:

- **`dtype="video"` for images.** LeRobot encodes video tracks per
  camera (mp4/h264 by default) and serves frames via a lazy decoder.
  Decoded uint8 frames in Parquet produce a dataset ~10× larger.
- **Observation state and action state in the same joint order.**
  The downstream trainer can use `action - obs` as a residual
  channel; ordering mismatches silently break it.
- **`language.task` is a single string per episode, repeated per
  frame.** LeRobot stores the task-level string in the episode
  metadata and the per-frame column is a convenience join.
- **`metadata.operator_id` is a column, not an episode attr.**
  Enables single-filter per-operator eval splits.

### 2.2 `build_dataset.py`

```python
# build_dataset.py
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import h5py
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from features import features


FPS = 30
ROBOT_TYPE = "mobile_aloha"


def iterate_episode(h5: h5py.File):
    T = h5["action/arms"].shape[0]
    for t in range(T):
        yield {
            "observation.images.top": h5["observations/images/top"][t],
            "observation.images.left_wrist": h5["observations/images/left_wrist"][t],
            "observation.images.right_wrist": h5["observations/images/right_wrist"][t],
            "observation.images.base": h5["observations/images/base_front"][t],
            "observation.state.arms": h5["observations/qpos"][t].astype(np.float32),
            "observation.state.base_vel": h5["observations/base_vel"][t].astype(np.float32),
            "action.arms": h5["action/arms"][t].astype(np.float32),
            "action.base": h5["action/base"][t].astype(np.float32),
        }


def build(root: Path, raw_dir: Path, repo_id: str) -> None:
    ds = LeRobotDataset.create(
        repo_id=repo_id,
        fps=FPS,
        robot_type=ROBOT_TYPE,
        features=features,
        root=root,
        use_videos=True,
    )
    for ep_path in sorted(raw_dir.glob("*.hdf5")):
        with h5py.File(ep_path, "r") as h5:
            task = h5.attrs.get("task_text", b"shelf tidy").decode("utf-8", "replace")
            operator_id = h5.attrs.get("operator_id", b"unknown").decode("utf-8", "replace")
            for frame in iterate_episode(h5):
                ds.add_frame({**frame, "task": task})
            ds.save_episode(
                task=task,
                episode_data={"metadata.operator_id": operator_id},
            )
    ds.consolidate(run_compute_stats=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--raw-dir", type=Path, required=True)
    ap.add_argument("--repo-id", required=True, help="e.g. my-org/shelf-tidy-v1")
    args = ap.parse_args()
    build(args.root, args.raw_dir, args.repo_id)
```

Design decisions:

- **`LeRobotDataset.create(...)` then `add_frame` per step then
  `save_episode`.** This is the canonical build pattern; it
  enforces per-episode boundaries and computes `episode_index`
  and `frame_index` automatically.
- **`use_videos=True`.** Videos are h264-encoded; image dtype is
  `video` in the feature spec; LeRobot writes per-camera mp4
  tracks.
- **`consolidate(run_compute_stats=True)` at the end.** Builds the
  train/val splits, writes dataset statistics (per-channel mean /
  std), and materializes the index Parquet.
- **Task text + operator_id carried to `save_episode`.** Episode
  metadata is first-class; downstream filters use it.

### 2.3 Dataset card — `README.md`

The dataset card is YAML frontmatter + markdown body. The Hub
requires the frontmatter; the body is what engineers read before
downloading. Minimum card:

```markdown
---
license: cc-by-4.0
task_categories:
  - robotics
tags:
  - lerobot
  - mobile-aloha
  - bimanual-mobile-manipulation
  - shelf-tidy
pretty_name: Shelf Tidy v1 (Mobile ALOHA)
size_categories:
  - 100K<n<1M
---

# Shelf Tidy v1 (Mobile ALOHA)

## Dataset summary

500 teleoperated episodes of a bimanual mobile manipulator (Mobile
ALOHA on an AgileX Tracer base) performing a retail-back-room shelf
tidy-up task.

- Robot: Mobile ALOHA (2× 6-DOF ViperX + AgileX Tracer base).
- Sampling rate: 30 fps per camera.
- Episodes: 500; mean 22 s per episode.
- Operators: 4 (A, B, C, D).
- Collection location: Lab — Building X, Room Y.
- Collection dates: 2026-10-14 – 2026-11-25.

## Task

> "Pick items from the back-room shelf and place them in the
> labeled bin. Items are a rotating subset of 12 retail SKUs."

The full scene-card set and item SKUs are in `assets/scene-cards/`.

## Splits

- `train/`: 450 episodes.
- `validation/`: 50 episodes; one scene held out from training.

## Cameras

- `top`: Overhead, 480×640, h264.
- `left_wrist`, `right_wrist`: Wrist-mounted, 480×640, h264.
- `base`: Forward-facing base cam, 480×640, h264.

## Action / observation

- `observation.state.arms`: 14-D joint position (rad).
- `observation.state.base_vel`: 3-D base velocity (m/s, m/s, rad/s).
- `action.arms`: 14-D joint-position *target* (rad).
- `action.base`: 3-D base velocity command.
- `metadata.operator_id`: one of `{A, B, C, D}`.

## Known issues

- Episodes 102 and 274 have a 2-frame drop in the `base` camera;
  these are flagged in `quarantine.yaml` and are excluded from the
  default train split.
- The lighting between morning and afternoon sessions differs; a
  future revision will add `metadata.session_time`.

## Intended use

Research and development of imitation-learning policies for
bimanual mobile manipulation. Not intended as a benchmark; not
intended for deployment on untested robots.

## Collection ethics

All operators were paid staff, consented to recording, and are
pseudonymized by `operator_id`. No bystanders or identifying
imagery were captured; see `BYSTANDER_REVIEW.md`.

## Licence

CC BY 4.0 — attribute "LeRobot Shelf Tidy v1".

## Citation

```
@dataset{shelf_tidy_v1,
  title  = {Shelf Tidy v1 (Mobile ALOHA)},
  year   = {2026},
  author = {<team>},
  url    = {https://huggingface.co/datasets/my-org/shelf-tidy-v1},
}
```

## Revision

This card refers to `v1.0`. Downstream training should pin the
revision when loading.
```

Design decisions:

- **Licence is explicit in the frontmatter.** The HF Hub surfaces
  it to users and to crawlers.
- **"Not intended as a benchmark; not intended for deployment on
  untested robots".** The dataset card is also a governance
  surface (NIST AI RMF Map/Govern); state the intended use.
- **Known issues section is required.** A "clean" dataset card
  with no known issues is almost always lying; be specific.
- **Collection ethics + bystander review.** An auditable claim,
  not boilerplate.
- **Citation block.** Lets the downstream community cite the
  dataset without reverse-engineering what to include.

### 2.4 Publishing — `publish.sh`

```bash
#!/usr/bin/env bash
set -euo pipefail

: "${HF_TOKEN:?HF_TOKEN must be set}"
: "${REPO_ID:?REPO_ID must be set, e.g. my-org/shelf-tidy-v1}"
: "${DATASET_ROOT:?DATASET_ROOT must be set, e.g. /data/shelf-tidy-v1}"

# Verify dataset before publishing.
python verify_local.py --root "$DATASET_ROOT"

# Push to the Hub.
huggingface-cli login --token "$HF_TOKEN" --add-to-git-credential
python - <<PY
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
ds = LeRobotDataset("$REPO_ID", root="$DATASET_ROOT")
ds.push_to_hub(
    tags=["lerobot", "mobile-aloha", "bimanual-mobile-manipulation"],
    private=False,
    revision="v1.0",
)
PY

# Tag the release commit for reproducibility.
huggingface-cli repo tag "$REPO_ID" v1.0 --repo-type dataset
echo "Published $REPO_ID at revision v1.0."
```

Design decisions:

- **Verify before publish.** `verify_local.py` runs the schema
  check and the stats sanity check against the local build. A
  broken dataset on the Hub is a supply-chain footgun for
  downstream users.
- **Explicit `revision="v1.0"`.** Gives downstream users a stable
  handle.
- **`private=False` by choice, not by default.** Publishing to a
  public repo must be an explicit decision; the script requires
  it in code.
- **HF token via env.** Never checked in; the CI job supplies it
  from the secret store.

### 2.5 Verification — `verify.py`

```python
# verify.py — runs after publish, on a fresh machine.
from __future__ import annotations
import argparse
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--revision", default="v1.0")
    args = ap.parse_args()

    ds = LeRobotDataset(args.repo_id, revision=args.revision)
    # Expected fields are present and non-empty.
    sample = ds[0]
    assert "observation.images.top" in sample, "missing top image"
    assert "observation.state.arms" in sample, "missing arm state"
    assert sample["observation.state.arms"].shape == (14,), "arm state wrong shape"
    assert "action.arms" in sample, "missing arm action"
    assert "task" in sample, "missing task string (per-frame join)"
    # Dataset stats surface.
    stats = ds.meta.stats
    assert "action.arms" in stats and "mean" in stats["action.arms"], "stats missing"
    # Episode and frame indices are consistent.
    first = ds.meta.episode_data_index["from"][0]
    last = ds.meta.episode_data_index["to"][-1]
    assert first == 0 and last == len(ds), "episode/frame index inconsistent"
    print(f"OK: {args.repo_id}@{args.revision} — {len(ds)} frames across "
          f"{len(ds.meta.episode_data_index['from'])} episodes.")


if __name__ == "__main__":
    main()
```

Design decisions:

- **Loads by `revision=`.** Confirms the tag was created and the
  Hub serves the tagged version.
- **Checks dataset-level stats are populated.** Without
  `run_compute_stats=True` at build time, trainers depending on
  normalization will silently load zeros.
- **Checks episode/frame index consistency.** A common off-by-one
  from incomplete `save_episode` calls.
- **Runs on a fresh machine (no local cache).** `LeRobotDataset`
  cold-loads from the Hub; a success here is a real
  reproducibility signal.

### 2.6 Governance appendix

| RMF function | Risk | Mitigation |
|---|---|---|
| Govern | Publishing a dataset the team cannot legally share | Licence audit at build time; `cc-by-4.0` in frontmatter and body |
| Govern | Hub revisions silently mutate ("force push" to main) | Immutable tag `v1.0`; downstream pins |
| Map | PII (bystander faces, voice annotations with names) | `BYSTANDER_REVIEW.md` committed; audio annotations transcribed and scrubbed; audit sign-off before publish |
| Map | Operator-level de-identification | `operator_id` is a UUID; a mapping to real names is held offline; audit trail documented |
| Map | Publishing the Mobile ALOHA calibration might leak workcell geometry | Calibration SHAs committed; full calibration YAMLs kept in a private companion repo |
| Measure | Downstream users consume unpinned revision | Verify script pins the revision; card tells users to pin |
| Measure | Stats computed over the wrong set | `run_compute_stats=True` at consolidate; verified in `verify.py` |
| Manage (ML02) | Someone with repo write access replaces an episode silently | Hub commit history is append-only; revision tag is immutable; post-publish SHA recorded in the team's governance log |
| Manage (ML06) | Dependencies of the published dataset (encoder version, LeRobot version) change | `requirements.lock.txt` committed alongside the build script |
| Manage (ML05) | A sensitive policy is trained on this data and leaked via Hub | Dataset card states "intended for research"; model-publishing guidance in the companion repo |
| Manage (ML09) | Dataset is later found to have a label bug | `v1.1` published with a changelog; old revision retained |
| ATLAS eval-under-shift | Policies trained on the published data are brittle to lighting / clutter shifts | Card calls out the lighting-variance known issue so downstream users can plan their eval |

## 3. Validation steps

1. **Local build runs cleanly.** `python build_dataset.py --root /data/shelf-tidy-v1 --raw-dir raw/ --repo-id my-org/shelf-tidy-v1` produces `data/`, `videos/`, `meta/`, and `dataset_info.json`.
2. **`verify_local.py` passes** on the local build (same assertions as `verify.py` but against the local root).
3. **Dataset card validates.** `huggingface-cli` card lint (or
   equivalent) accepts the frontmatter; licence tag is a known
   HF-recognized licence.
4. **Publish dry-run.** With a sandbox org on the Hub,
   `publish.sh` runs end-to-end and the tag is visible.
5. **`verify.py` passes on a fresh machine.** Container with no
   HF cache loads and asserts.
6. **Pinned revision works.** `verify.py --revision v1.0` succeeds
   after the tag is created; a non-existent revision fails
   cleanly with a Hub error, not a silent fallback to main.
7. **Licence is enforced in code.** Attempting to build a dataset
   without `licence:` in the card raises during build.
8. **Governance checklist signed.** Table in Section 2.6 checked
   off; PII review attached as `BYSTANDER_REVIEW.md`.
9. **Reproducibility.** Re-running `build_dataset.py` on the same
   raw directory with the same LeRobot pin produces an identical
   `data/*.parquet` SHA set (video encoding is intentionally
   deterministic with `preset=slow`; call it out if not).

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| `features` dict is complete (dtype, shape, names) | Missing fields | Fields present, names missing | Complete with names |
| Build script runs `consolidate(run_compute_stats=True)` | Not run | Run without stats | Run with stats and stats checked |
| Dataset card frontmatter has licence, task_categories, tags, pretty_name, size_categories | Missing fields | Most present | All present + schema-valid |
| Dataset card body has task, splits, cameras, state/action, known issues, intended use, ethics, licence, citation | Missing sections | Most present | All present |
| Published to the Hub with an immutable revision tag | Published to main only | Tag exists but mutable | Immutable tag + verify on tag |
| Revision pinned in verify script and card | Not pinned | Pinned but unused | Pinned and verified |
| Governance table has all RMF functions + ≥ 1 OWASP-ML row | Absent | Partial | All four + ≥ 1 OWASP |
| PII / bystander review completed and attached | Not addressed | Mentioned | Completed with artifact |
| Reproducible build (deterministic SHA) | Not checked | Checked, non-deterministic | Deterministic within the pinned env |

**Pass threshold:** 12 / 18, with **no 0** on the schema, dataset
card, or governance rows.

## 5. Common mistakes

- **Images stored as uint8 Parquet columns, not as video.** 10×
  disk, slower load. Use `dtype="video"` and let LeRobot encode.
- **Skipping `consolidate(run_compute_stats=True)`.** Downstream
  trainers that use dataset-level normalization will load zeros
  and silently train on unnormalized inputs.
- **Pushing to `main` with no tag.** `main` is mutable; downstream
  reproducibility collapses.
- **Licence missing from the card frontmatter.** HF surfaces it
  everywhere; a card without it is not Hub-validated.
- **"We cleaned up the known issues section" — i.e., deleted it.**
  Known issues are a feature. Keep them.
- **Operator IDs that are first names.** PII leak. UUID or
  letter-code only; keep the mapping offline.
- **No PII review.** Bystander faces, audible names, lab wall
  posters — all show up in cameras and all require review.
- **`private=False` by default without an explicit decision.**
  Easy to publish the wrong org's data accidentally.
- **Builds that depend on HF cache from the dev machine.**
  `verify.py` on a fresh machine is the actual check.
- **Non-deterministic video encoding.** `preset=veryfast` can
  produce differing byte streams on different hardware. Use
  `preset=slow` or similar deterministic settings.
- **No immutable tag.** Even with best intentions the next
  dataset update rewrites `main`.
- **Dataset card says "training data" but the dataset is small
  and specific.** Over-promise; the card's "intended use" must be
  honest.
- **Not pinning the LeRobot library version in a lock file.** The
  dataset format evolves; a build with `lerobot==1.2.3` may not
  load on `lerobot==1.3.0`.
- **Pushing before verifying locally.** The verify-then-publish
  order is in the script for a reason.
- **Mixing public and private metadata in the same card.**
  Workcell calibration and operator-roster detail belong in a
  companion private repo, not on the Hub.

## 6. References

- **LeRobot project.** `LeRobotDataset.create`, `add_frame`,
  `save_episode`, `consolidate`, and `push_to_hub` APIs used in
  Section 2.2 and 2.4. <https://github.com/huggingface/lerobot>
- **HuggingFace Datasets documentation.** `push_to_hub` and
  revisions. <https://huggingface.co/docs/datasets>
- **HuggingFace Hub — dataset-card specification.** YAML
  frontmatter schema used in Section 2.3.
  <https://huggingface.co/docs/hub/datasets-cards>
- **HuggingFace Hub — CLI reference.** `huggingface-cli login`
  and `repo tag` used in Section 2.4.
  <https://huggingface.co/docs/huggingface_hub/main/en/guides/cli>
- **NIST AI Risk Management Framework (AI RMF 1.0).** Governance
  framework used in Section 2.6.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02, ML05, ML06, ML09.**
  Mitigations cited row-by-row in Section 2.6.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing in the governance
  table. <https://atlas.mitre.org/>
