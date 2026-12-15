# exercise-06: DROID / BridgeData / RoboSet Dataset Ingest — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-06-droid-bridgedata-roboset-dataset-ingest.md`
> Exercise type: implementation drill (ingest pipeline) + review checklist

## 1. Solution overview

Three of the largest openly-released robotic manipulation datasets
practitioners pull from in 2026 are:

- **DROID** — ~76k teleop episodes across 564 scenes collected by 50
  data collectors over 13 institutions on a Franka Panda; RGB
  (3 cams) + depth + language task strings. Released in 2024.
- **BridgeData V2** — ~60k episodes across 24 environments on a
  WidowX arm; strong coverage of kitchen and tabletop tasks; RGB
  and language.
- **RoboSet** — ~98k episodes across 12 skills × 38 objects on a
  Franka Panda, collected with a mix of teleop and kinesthetic
  demonstration.

Each ships in a different format, with different conventions for
action spaces, camera topology, timestamp semantics, and licence
terms. The practitioner's job is to **ingest them into one unified
on-disk format** that downstream training (LeRobot, Diffusion Policy,
ACT, VLAs) can consume without re-parsing each raw format.

This exercise asks the learner to produce **an ingest pipeline that
normalizes a subset of each dataset into a common schema**, with
these deliverables:

1. A written `ingest-spec.md` that lists the common schema and the
   per-dataset mapping decisions (resolution, action space, camera
   choice, episode trim).
2. A Python ingest script per dataset that produces files in the
   common schema and emits a `MANIFEST.sha256`.
3. A validation harness that samples the normalized output, checks
   shape/range invariants, and writes a dataset QA report
   (`qa-report.json`).
4. A governance appendix covering licence tracking, lineage, and
   data-poisoning posture.

The grader cares about four things:

1. **The common schema is well-defined.** Fixed field names, dtypes,
   units, time base, and the policy for "missing" (e.g., missing
   depth or missing language) must be explicit.
2. **The per-dataset mapping is honest.** Where a dataset has a
   convention that *does not match* the common schema (e.g.,
   BridgeData's delta-action vs DROID's joint-position targets), the
   mapping decision is written out, not silently converted.
3. **Validation is run and recorded.** Shape, range, fps,
   nan-sanity, and language-label coverage checks have evidence.
4. **Licences and lineage are tracked.** Each dataset has a logged
   licence, source URL, revision, and per-episode source ID.

The example schema used throughout is based on the **LeRobot
columnar v2 format** (compatible with HuggingFace datasets), chosen
because it is the de facto practitioner lingua franca in 2026.

Normative references drawn on below:

- **DROID project page + paper (Khazatsky et al., 2024).** Dataset
  description, action space, licence. <https://droid-dataset.github.io/>
- **BridgeData V2 paper (Walke et al., CoRL 2023) + project page.**
  Dataset description, action space. <https://rail-berkeley.github.io/bridgedata/>
- **RoboSet paper (Bharadhwaj et al., 2023) + project page.**
  Dataset description, skills, objects.
  <https://robopen.github.io/roboset/>
- **Open X-Embodiment collaboration (Padalkar et al., 2023).**
  Reference for the shared RLDS-style schema. <https://robotics-transformer-x.github.io/>
- **LeRobot dataset format reference.** Target format.
  <https://github.com/huggingface/lerobot>
- **NIST AI RMF 1.0 — Govern, Map, Measure, Manage.** Governance
  framework used in Section 2.5.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning / ML06 AI Supply-Chain
  Attacks / ML09 Output Integrity.** Third-party dataset ingest is
  a supply-chain surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing for mixed-dataset
  training. <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 The common schema

The learner's ingest pipeline produces a directory per episode with a
single Parquet file plus (optional) video sidecars:

```
root/
  <dataset>/<split>/<episode_id>/
    frames.parquet
    video.mp4              # Optional; encoded primary camera
    language.json          # Optional; task string + annotations
  manifest.sha256
  licence.txt
  source.yaml              # Dataset identity, revision, URL
```

`frames.parquet` columns:

| Column | Dtype | Units | Required? | Notes |
|---|---|---|---|---|
| `t_s` | float64 | seconds | yes | Monotonic, zero-based within episode |
| `step_index` | int32 | — | yes | 0-based within episode |
| `observation.image.primary` | binary (PNG/JPEG) | sRGB uint8 | yes | Preferred resolution 224×224 after downsample |
| `observation.image.wrist` | binary | sRGB uint8 | optional | Null when the source dataset has no wrist camera |
| `observation.image.secondary` | binary | sRGB uint8 | optional | Null when absent |
| `observation.depth.primary` | binary (PNG16) | mm, uint16 | optional | Present only for DROID |
| `observation.state.joint_position` | list<float32>[7] | rad | yes | 7-DoF Franka / WidowX convention |
| `observation.state.ee_pose` | list<float32>[7] | m, quat | yes | (x, y, z, qx, qy, qz, qw) |
| `observation.state.gripper_width` | float32 | m | yes | 0 = closed, 0.08 = fully open on Franka |
| `action.joint_position` | list<float32>[7] | rad | optional | Present when native space is joint targets |
| `action.ee_delta_pose` | list<float32>[6] | m / rad | optional | Present when native is cartesian delta |
| `action.gripper_target` | float32 | m or 0–1 | yes | Normalized to [0, 1] |
| `language.task` | string | — | yes | Task text; empty-string when absent |
| `metadata.source_dataset` | string | — | yes | `droid`, `bridge_v2`, `roboset` |
| `metadata.source_episode_id` | string | — | yes | Dataset-native ID; lineage |
| `metadata.operator_id` | string | — | optional | Present when recorded |

Design decisions:

- **Native action spaces preserved side-by-side.** Keep
  `action.joint_position` and `action.ee_delta_pose` as separate
  nullable columns rather than forcing one. Trainers pick the
  column they consume; a mis-converted action is worse than a
  present one.
- **Images stored as encoded bytes, not float tensors.** Parquet
  rows carry PNG/JPEG blobs. 4–10× smaller on disk than raw uint8
  and 10× smaller than float32.
- **Gripper width normalized to `[0, 1]`.** Robot-agnostic;
  downstream code multiplies by the robot's max width at
  deployment.
- **`t_s` plus `step_index`.** Redundant, but each covers a
  different downstream query (temporal windowing vs. index
  slicing).
- **Language string, not token IDs.** Tokenizer-independent; VLAs
  tokenize at load time with their own tokenizer.
- **Null is first-class.** `observation.image.wrist = null` is a
  legal value; schema does not force a dataset to invent a wrist
  stream it does not have.

### 2.2 DROID — ingest

DROID ships as RLDS (TensorFlow Datasets). Each episode has 3 RGB
streams (`exterior_image_1_left`, `exterior_image_2_left`,
`wrist_image_left`), a depth stream, joint positions, cartesian
pose, gripper width, and a language string.

```python
# ingest_droid.py
from __future__ import annotations
import io
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow_datasets as tfds
import yaml


COMMON_FPS = 15.0  # DROID native is 15 Hz on primary cameras.


def _encode_png(img_np: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_np).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def ingest_episode(episode, out_dir: Path, source_episode_id: str) -> None:
    rows = []
    for step_idx, step in enumerate(episode["steps"]):
        obs = step["observation"]
        act = step["action"]
        rows.append({
            "t_s": float(step_idx) / COMMON_FPS,
            "step_index": step_idx,
            "observation.image.primary": _encode_png(obs["exterior_image_1_left"].numpy()),
            "observation.image.secondary": _encode_png(obs["exterior_image_2_left"].numpy()),
            "observation.image.wrist": _encode_png(obs["wrist_image_left"].numpy()),
            "observation.depth.primary": _encode_png(obs["exterior_image_1_depth"].numpy().astype(np.uint16)),
            "observation.state.joint_position": obs["joint_position"].numpy().astype(np.float32).tolist(),
            "observation.state.ee_pose": obs["cartesian_position"].numpy().astype(np.float32).tolist(),
            "observation.state.gripper_width": float(obs["gripper_position"].numpy()),
            "action.joint_position": act["joint_position"].numpy().astype(np.float32).tolist()
                if "joint_position" in act else None,
            "action.ee_delta_pose": act.get("cartesian_delta", None),
            "action.gripper_target": float(act["gripper_position"].numpy()),
            "language.task": step["observation"]["language_instruction"].numpy().decode("utf-8", "replace"),
            "metadata.source_dataset": "droid",
            "metadata.source_episode_id": source_episode_id,
            "metadata.operator_id": step["observation"].get("collector_id", b"").numpy().decode("utf-8", "replace"),
        })
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "frames.parquet")
    (out_dir.parent / "source.yaml").write_text(yaml.safe_dump({
        "source_dataset": "droid",
        "source_url": "https://droid-dataset.github.io/",
        "revision": "2024-01",  # Record the TFDS version actually consumed.
        "licence": "CC BY 4.0",  # Verify at ingest time against the DROID site.
    }))
```

Design decisions:

- **Native 15 Hz preserved.** Do not resample at ingest; downstream
  code subsamples.
- **Depth stored as PNG16.** Preserves millimetre precision; cheap
  to decode.
- **`language_instruction` decoded as UTF-8 with `replace` on
  error.** A rare episode has non-UTF-8 bytes; replace rather than
  crash.
- **Action-space columns are nullable.** DROID exposes multiple
  action parameterizations; map each native one to its own
  column.
- **`source.yaml` committed per dataset, not per episode.** Licence
  and revision are dataset-level; per-episode lineage is captured
  in `metadata.source_episode_id`.

### 2.3 BridgeData V2 — ingest

BridgeData V2 ships as a WebDataset-style tar archive (and an RLDS
TFDS variant). Native action space is cartesian delta pose;
observations include a single primary RGB stream and a wrist stream.

```python
# ingest_bridge.py
from __future__ import annotations
from pathlib import Path
import io
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow_datasets as tfds
import yaml

BRIDGE_FPS = 5.0  # Native sampling rate on BridgeData V2.


def _encode(img: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def ingest_episode(episode, out_dir: Path, source_episode_id: str) -> None:
    rows = []
    for step_idx, step in enumerate(episode["steps"]):
        obs = step["observation"]
        act = step["action"]  # [7]: cartesian delta xyzrpy + gripper
        rows.append({
            "t_s": float(step_idx) / BRIDGE_FPS,
            "step_index": step_idx,
            "observation.image.primary": _encode(obs["image_0"].numpy()),
            "observation.image.secondary": None,
            "observation.image.wrist": _encode(obs["image_wrist"].numpy())
                if "image_wrist" in obs else None,
            "observation.depth.primary": None,
            "observation.state.joint_position": obs["state"].numpy()[:7].astype(np.float32).tolist(),
            "observation.state.ee_pose": obs.get("ee_pose", np.zeros(7)).numpy().astype(np.float32).tolist(),
            "observation.state.gripper_width": float(obs["state"].numpy()[-1]),
            "action.joint_position": None,  # Not native.
            "action.ee_delta_pose": act.numpy()[:6].astype(np.float32).tolist(),
            "action.gripper_target": float(act.numpy()[6]),
            "language.task": step["language_instruction"].numpy().decode("utf-8", "replace"),
            "metadata.source_dataset": "bridge_v2",
            "metadata.source_episode_id": source_episode_id,
            "metadata.operator_id": None,
        })
    df = pd.DataFrame(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "frames.parquet")
    (out_dir.parent / "source.yaml").write_text(yaml.safe_dump({
        "source_dataset": "bridge_v2",
        "source_url": "https://rail-berkeley.github.io/bridgedata/",
        "revision": "v2",
        "licence": "CC BY 4.0",  # Verify at ingest; licence terms can change.
    }))
```

Design decisions:

- **`action.joint_position = None` because BridgeData is cartesian
  delta.** Do not fake a joint-position target by inverse
  kinematics at ingest; retargeting is a downstream decision with
  its own audit.
- **Depth = None.** BridgeData's primary stream is RGB-only.
- **5 Hz native.** Preserve; the frequency gap with DROID is
  important for the training-time combining rule.
- **Fields like `operator_id` left as None when absent.** The
  schema permits missing; downstream analytics can filter.

### 2.4 RoboSet — ingest

RoboSet ships as HDF5 with per-skill folders. Native action space
is joint-position targets; observations include 4 RGB cameras
(top, left, right, wrist). No depth. Mix of teleop and
kinesthetic-teaching episodes; mode is logged.

```python
# ingest_roboset.py
from __future__ import annotations
from pathlib import Path
import io
import h5py
import numpy as np
import pandas as pd
from PIL import Image
import yaml

ROBOSET_FPS = 10.0  # Native.


def _encode(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", compress_level=3)
    return buf.getvalue()


def ingest_file(h5_path: Path, out_root: Path) -> None:
    with h5py.File(h5_path, "r") as f:
        T = f["actions"].shape[0]
        rows = []
        # RoboSet images in the reference loader are [T, H, W, 3] uint8.
        for t in range(T):
            rows.append({
                "t_s": float(t) / ROBOSET_FPS,
                "step_index": t,
                "observation.image.primary": _encode(f["images_top"][t]),
                "observation.image.secondary": _encode(f["images_left"][t]),
                "observation.image.wrist": _encode(f["images_wrist"][t]),
                "observation.depth.primary": None,
                "observation.state.joint_position": f["qpos"][t].astype(np.float32).tolist(),
                "observation.state.ee_pose": f["ee_pose"][t].astype(np.float32).tolist(),
                "observation.state.gripper_width": float(f["gripper_width"][t]),
                "action.joint_position": f["actions"][t].astype(np.float32).tolist(),
                "action.ee_delta_pose": None,
                "action.gripper_target": float(f["gripper_cmd"][t]),
                "language.task": f.attrs.get("task_text", b"").decode("utf-8", "replace"),
                "metadata.source_dataset": "roboset",
                "metadata.source_episode_id": f.attrs.get("episode_id", h5_path.stem).decode()
                    if isinstance(f.attrs.get("episode_id"), bytes) else h5_path.stem,
                "metadata.operator_id": f.attrs.get("operator_id", b"").decode("utf-8", "replace"),
                "metadata.collection_mode": f.attrs.get("mode", b"teleop").decode("utf-8", "replace"),
            })
    df = pd.DataFrame(rows)
    out_dir = out_root / h5_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_dir / "frames.parquet")
    (out_root / "source.yaml").write_text(yaml.safe_dump({
        "source_dataset": "roboset",
        "source_url": "https://robopen.github.io/roboset/",
        "revision": "v1",
        "licence": "CC BY 4.0",
    }))
```

Design decisions:

- **Preserve `collection_mode`.** RoboSet mixes teleop and
  kinesthetic demonstrations; a downstream trainer may filter
  for one or the other. Mode is metadata, not a train/val split.
- **No depth, no secondary cartesian action.** Both null.
- **File-level HDF5 model.** RoboSet is one episode per HDF5;
  iterate the directory.

### 2.5 Validation harness

```python
# validate.py
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import pandas as pd


SCHEMA_REQUIRED = [
    "t_s", "step_index",
    "observation.image.primary",
    "observation.state.joint_position",
    "observation.state.ee_pose",
    "observation.state.gripper_width",
    "action.gripper_target",
    "language.task",
    "metadata.source_dataset",
    "metadata.source_episode_id",
]


def validate_parquet(path: Path) -> dict:
    df = pd.read_parquet(path)
    issues = []
    for col in SCHEMA_REQUIRED:
        if col not in df.columns:
            issues.append(f"missing column: {col}")
    if (df["t_s"].diff().dropna() <= 0).any():
        issues.append("t_s not strictly increasing")
    if df["step_index"].min() != 0:
        issues.append("step_index does not start at 0")
    if df["observation.state.gripper_width"].min() < -1e-3:
        issues.append("gripper_width negative")
    if df["observation.state.gripper_width"].max() > 1.0:
        issues.append("gripper_width exceeds 1.0 (normalization check)")
    img_ok = (df["observation.image.primary"].map(lambda b: isinstance(b, (bytes, bytearray)) and len(b) > 0)).all()
    if not img_ok:
        issues.append("observation.image.primary has empty or non-bytes entries")
    has_action = (df["action.joint_position"].notna() | df["action.ee_delta_pose"].notna()).all()
    if not has_action:
        issues.append("some rows have neither joint nor delta action")
    return {
        "episode": str(path),
        "n_rows": int(df.shape[0]),
        "issues": issues,
        "ok": len(issues) == 0,
    }


def _hash_parquets(root: Path) -> dict:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*.parquet"))
    }


def write_manifest(root: Path) -> dict:
    """Create the trusted manifest. Call once after a clean ingest.

    Refuses to overwrite an existing manifest so a later byte edit
    cannot launder itself into the baseline — rotate the manifest
    explicitly (delete + rewrite) when a legitimate re-ingest occurs.
    """
    mani_path = root / "MANIFEST.sha256"
    if mani_path.exists():
        raise FileExistsError(
            f"{mani_path} already exists; refusing to overwrite the "
            "trusted baseline. Delete it explicitly to re-bless."
        )
    mani = _hash_parquets(root)
    mani_path.write_text(json.dumps(mani, indent=2))
    return mani


def verify_manifest(root: Path) -> list[str]:
    """Compare current SHA-256s against the committed manifest.

    Returns one issue per added / removed / mismatched file. The
    manifest on disk is never rewritten here — tampered bytes must
    surface as a diff, not be silently re-blessed.
    """
    mani_path = root / "MANIFEST.sha256"
    if not mani_path.exists():
        return [f"missing manifest: {mani_path}"]
    expected = json.loads(mani_path.read_text())
    actual = _hash_parquets(root)
    issues = []
    for rel, sha in expected.items():
        if rel not in actual:
            issues.append(f"missing file vs manifest: {rel}")
        elif actual[rel] != sha:
            issues.append(f"sha mismatch vs manifest: {rel}")
    for rel in actual.keys() - expected.keys():
        issues.append(f"extra file not in manifest: {rel}")
    return issues


def qa_report(root: Path, out: Path) -> None:
    rows = [validate_parquet(p) for p in sorted(root.rglob("frames.parquet"))]
    manifest_issues = verify_manifest(root)
    out.write_text(json.dumps({
        "root": str(root),
        "n_episodes": len(rows),
        "n_ok": sum(1 for r in rows if r["ok"]),
        "issues_per_episode": rows,
        "manifest_issues": manifest_issues,
        "manifest_ok": not manifest_issues,
    }, indent=2))
```

Design decisions:

- **Required-column check is an explicit list.** Not derived at
  runtime; schema drift surfaces loudly.
- **`t_s` monotonicity.** Catches off-by-one and merge errors.
- **`gripper_width` range check.** Catches un-normalized units
  silently slipping through.
- **At-least-one-action rule.** The downstream trainer needs one
  of the two action columns; a row with neither is unusable.
- **Manifest + QA report are deterministic artifacts.** Committed
  alongside the ingested data.
- **Write once, verify thereafter.** `write_manifest` is the only
  path that writes `MANIFEST.sha256`, and it refuses to overwrite
  an existing baseline; `qa_report` calls `verify_manifest`, which
  only compares. A byte edit therefore surfaces as a QA diff
  instead of being silently re-blessed as the new baseline.

### 2.6 Governance appendix

| RMF function | Risk | Mitigation |
|---|---|---|
| Govern | Mixing datasets with incompatible licences | `licence` tag in `source.yaml`; refuse non-approved licences in the ingest script |
| Govern | Third-party dataset silently updates and changes semantics (OWASP ML06 supply-chain) | `revision` pinned in `source.yaml`; re-ingest triggers an audit, not a silent overwrite |
| Map | Dataset provenance unclear downstream | Per-row `metadata.source_episode_id` preserved |
| Map | Operator ID absent in some datasets | Nullable field; downstream analytics fall back to dataset-level stratification |
| Measure | Shape/range/null-handling bugs at ingest silently corrupt training | Validation harness (Section 2.5) run on 100 % of episodes; failing ones quarantined |
| Measure | Action-space mismatch between joint-position and cartesian-delta datasets | Side-by-side columns; downstream trainer picks |
| Manage (ML02) | Tampered episode slips into training | MANIFEST.sha256 committed; training scripts refuse to consume episodes not in the manifest |
| Manage (ML06) | Compromised dataset host swaps bytes in a revision | SHA-256 recorded on first ingest; re-pull compared; mismatch triggers review |
| Manage (ML09) | Language-label drift (task strings changing between revisions) | `language.task` stored verbatim per episode; downstream re-labeling creates a new column, not an overwrite |

## 3. Validation steps

1. **Schema document committed** (`ingest-spec.md`) with every column
   dtype, unit, and required/nullable status.
2. **Per-dataset ingest script runs on a sample** (≥ 10 episodes each)
   and produces Parquet files + `source.yaml` + `MANIFEST.sha256`.
3. **Validation harness passes on the sample.** `qa-report.json`
   shows `n_ok / n_episodes = 1.0` for each dataset.
4. **Deterministic re-ingest.** Running the ingest script twice on
   the same raw input produces bit-identical Parquet SHA-256s
   (PNG encoder settings deterministic; row order deterministic).
5. **Mixed-dataset load smoke test.**
   `pd.concat([pd.read_parquet(e) for e in ...])` across all three
   datasets works without schema conflicts.
6. **Licence audit.** Every `source.yaml` has a non-empty `licence`
   field; a list of approved licences is committed and the ingest
   script enforces it.
7. **Revision pin.** Each `source.yaml` has a non-empty `revision`
   string; ingest refuses to run with revision left as `TODO`.
8. **Null-handling smoke test.** A downstream dataloader that only
   consumes `action.joint_position` correctly drops BridgeData rows
   (which have `null` there) with an explicit skip count.
9. **Per-episode SHA in manifest.** A manually edited byte in a
   Parquet file causes validation to fail at the next manifest
   check.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Common schema specified (dtype, unit, required/nullable for every field) | Absent | Partial | Complete + committed as `ingest-spec.md` |
| Ingest scripts exist for all three datasets | One or more missing | All present but inconsistent | All present + conform to the schema |
| Native action spaces preserved side-by-side (not silently converted) | Converted silently | Mixed | Side-by-side with null for absent |
| Validation harness checks shape, range, null, monotonicity | Absent | Shape only | Shape + range + null + monotonicity |
| MANIFEST.sha256 committed per dataset | Absent | Present but partial | Committed + used by training to refuse untrusted episodes |
| `source.yaml` pinned with revision + licence | Not pinned | Pinned, licence missing | Both present + approved-licence enforcement |
| Lineage preserved (per-row source_episode_id) | Absent | Partial | Every row carries the native episode ID |
| Governance table has Govern/Map/Measure/Manage rows | Absent | Partial | All four + ≥ 1 OWASP-ML row |
| Deterministic re-ingest (bit-identical SHAs) | Not checked | Checked, not deterministic | Checked and deterministic |

**Pass threshold:** 12 / 18, with **no 0** on schema, validation,
or manifest rows.

## 5. Common mistakes

- **Silently converting BridgeData's delta actions to joint
  positions via inverse kinematics.** You have fabricated data. Leave
  `action.joint_position = null` and let the trainer decide.
- **Normalizing gripper widths differently per dataset.** DROID's
  gripper is in metres, BridgeData's in meters-of-stroke, RoboSet's
  in [0, 1]. Pick one convention in the schema and normalize at
  ingest.
- **Storing images as raw uint8 tensors in Parquet.** 10× disk,
  slower I/O.
- **Resampling to a common FPS at ingest.** Destroys native-rate
  signals that some algorithms want. Preserve native; resample
  downstream.
- **Flattening operator_id to a dataset-level tag.** Breaks
  per-operator eval splits.
- **Overwriting language.task with a cleaned version.** The
  original string is the dataset's lineage; create a new column
  if cleaning is needed.
- **Running the ingest without a revision pin.** When the upstream
  dataset bumps, you cannot reproduce the earlier training.
- **No manifest signing.** Third-party data is a supply-chain
  surface (OWASP ML06).
- **No deterministic re-ingest check.** When a PNG encoder bumps
  compression defaults, the re-run produces a different artifact
  and the manifest breaks silently.
- **No null policy.** Downstream dataloaders crash on the first
  BridgeData row without a wrist camera.
- **"Approved licence" implicit.** Track it in code; refuse
  non-approved licences explicitly.
- **Missing depth in the schema.** Not having depth is fine; not
  *documenting* that fact invites a downstream trainer to try to
  load it.
- **Concatenating all three datasets at train time without
  dataset-ID conditioning.** The three robots differ; train
  without a `dataset_id` token or eval split and you cannot debug
  cross-dataset transfer failures.
- **Mixed-mode datasets not tagged.** RoboSet's teleop vs
  kinesthetic distinction becomes invisible.
- **Per-episode Parquet in the wrong directory layout.** Downstream
  loaders expect a stable pattern; commit the layout and keep it.

## 6. References

- **Khazatsky et al. — DROID: A Large-Scale In-The-Wild Robot
  Manipulation Dataset (2024).** Reference for the DROID action
  space, action parameterizations, and release licence used in
  Section 2.2. <https://droid-dataset.github.io/>
- **Walke et al. — BridgeData V2: A Dataset for Robot Learning at
  Scale (CoRL 2023).** Reference for BridgeData's delta-action
  convention used in Section 2.3.
  <https://rail-berkeley.github.io/bridgedata/>
- **Bharadhwaj et al. — RoboAgent: Towards Sample-Efficient Robot
  Manipulation with Semantic Augmentations (2023), RoboSet
  project.** Reference for RoboSet's skill layout and
  teleop/kinesthetic modes used in Section 2.4.
  <https://robopen.github.io/roboset/>
- **Padalkar et al. — Open X-Embodiment Collaboration.** Reference
  for the shared RLDS-style schema the common schema in Section
  2.1 is compatible with. <https://robotics-transformer-x.github.io/>
- **LeRobot project.** Reference for the LeRobot columnar v2
  format that the common schema aligns with.
  <https://github.com/huggingface/lerobot>
- **TensorFlow Datasets (TFDS) RLDS loader.** Reference loader for
  DROID and BridgeData used in Sections 2.2 and 2.3.
  <https://www.tensorflow.org/datasets/robotics>
- **NIST AI Risk Management Framework (AI RMF 1.0).** Governance
  framework used in Section 2.6.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02, ML06, ML09.**
  Data-poisoning, supply-chain, and output-integrity mitigations
  cited in Section 2.6.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Eval-under-shift framing for mixed-dataset
  training. <https://atlas.mitre.org/>
