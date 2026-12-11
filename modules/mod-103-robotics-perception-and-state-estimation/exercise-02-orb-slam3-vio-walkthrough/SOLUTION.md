# exercise-02: ORB-SLAM3 VIO Walkthrough (and a Kimera Scene-Graph Peek) — Solution

> Module: `mod-103-robotics-perception-and-state-estimation`
> Paired learning file: `lessons/mod-103-robotics-perception-and-state-estimation/exercises/exercise-02-orb-slam3-vio-walkthrough.md`
> Exercise type: recipe (reproducible benchmark run) + architectural analysis

## 1. Solution overview

The exercise asks you to stand up **ORB-SLAM3 in visual-inertial (VIO) mode**
against a public dataset, record a trajectory, align it to the dataset
ground truth, compute absolute/relative pose errors, and explain *which
pieces of the ORB-SLAM3 architecture produce which part of the result*.
A short "peek" at **Kimera** then shows what changes when the output is a
**3-D metric-semantic scene graph** rather than a trajectory.

Why those two systems specifically:

- **ORB-SLAM3** (Campos *et al.*, 2021) is the reference open-source VIO /
  visual SLAM system that supports monocular, stereo, RGB-D, and
  monocular/stereo-inertial modes in a single codebase. It is the
  standard baseline a paper or a product has to beat.
- **Kimera** (Rosinol *et al.*) builds *on top of* a VIO front-end (its
  own stereo-inertial front-end) and adds dense mesh reconstruction and a
  3-D dynamic scene-graph. It is the easiest path to "what does
  perception look like when it has to feed a VLA?".

The worked solution below is a recipe — no in-situ reimplementation of
ORB-SLAM3. The grading signal is whether a reviewer can run the recipe
and reproduce the reported numbers, and whether the architectural
analysis correctly identifies what each subsystem contributes.

Two choices to call out early:

1. **Dataset: EuRoC MAV.** EuRoC is the canonical VIO benchmark, shipped
   with sub-millimetre Vicon ground truth, time-synchronised stereo + IMU,
   and the sequences `MH_01`…`V2_03` that every VIO paper reports on.
   Use `MH_01_easy` for the walkthrough and one hard sequence
   (`MH_05_difficult` or `V2_03_difficult`) to see failure modes.
2. **Evaluation: `evo`** (Grupp). `evo_traj` / `evo_ape` / `evo_rpe` are
   the standard tools for Umeyama alignment and APE/RPE computation,
   used by essentially every modern SLAM paper. Do not hand-roll
   alignment — the Umeyama Sim(3) alignment has subtleties that trip up
   first-time implementations.

## 2. Implementation (worked answer)

### 2.1 Prerequisites

- Linux (Ubuntu 22.04 recommended) or a Docker container on any host.
- CMake ≥ 3.10, GCC/Clang supporting C++14, OpenCV 4.x, Eigen 3,
  Pangolin (for the viewer), Boost.
- Python 3.10+ for `evo`.

```bash
# evo for evaluation (official repo)
pip install evo --upgrade

# ORB-SLAM3 (official repo)
git clone https://github.com/UZ-SLAMLab/ORB_SLAM3.git
cd ORB_SLAM3
./build.sh         # pulls DBoW2 and g2o thirdparty, builds everything
```

If `build.sh` fails on modern OpenCV, apply the patches linked from the
ORB-SLAM3 `Issues` tab (OpenCV 4 API shifts) — this is the single most
common onboarding snag; do not hand-patch across OpenCV versions, use
the maintained forks referenced in the project's issue tracker.

### 2.2 Dataset

- Download EuRoC MAV sequences from the ETHZ ASL dataset page (official
  source — see References). Use the **ASL dataset format** zip that
  includes the raw sensor streams and the `state_groundtruth_estimate0`
  CSV.
- Layout expected by the ORB-SLAM3 EuRoC example:

```
~/datasets/EuRoC/
├── MH_01_easy/
│   └── mav0/
│       ├── cam0/data/   # left images (timestamp-named PNGs)
│       ├── cam1/data/   # right images
│       ├── imu0/data.csv
│       └── state_groundtruth_estimate0/data.csv
└── MH_05_difficult/
    └── mav0/...
```

### 2.3 Running ORB-SLAM3 in stereo-inertial mode

```bash
cd ORB_SLAM3
./Examples/Stereo-Inertial/stereo_inertial_euroc \
    Vocabulary/ORBvoc.txt \
    Examples/Stereo-Inertial/EuRoC.yaml \
    ~/datasets/EuRoC/MH_01_easy \
    Examples/Stereo-Inertial/EuRoC_TimeStamps/MH01.txt \
    dataset-MH01_stereoi
```

Outputs:

- `f_dataset-MH01_stereoi.txt` — frame trajectory, TUM format
  (`timestamp tx ty tz qx qy qz qw`), **this is what you align to GT**.
- `kf_dataset-MH01_stereoi.txt` — keyframe-only trajectory.
- The Pangolin viewer renders map points, trajectory, keyframes.

### 2.4 Aligning to ground truth and computing APE/RPE

EuRoC ground truth is in a non-TUM CSV. One-time conversion:

```bash
# Column 0 is nanosecond timestamp; columns 1..7 are tx ty tz qw qx qy qz.
# Convert to TUM (qx qy qz qw order) and seconds:
python3 - <<'PY'
import csv, sys
path = "~/datasets/EuRoC/MH_01_easy/mav0/state_groundtruth_estimate0/data.csv"
with open(path.replace("~", __import__("os").path.expanduser("~"))) as f:
    reader = csv.reader(f)
    next(reader)   # header
    for row in reader:
        t = int(row[0]) * 1e-9
        tx, ty, tz, qw, qx, qy, qz = map(float, row[1:8])
        print(f"{t:.9f} {tx} {ty} {tz} {qx} {qy} {qz} {qw}")
PY
# Redirect that to gt_MH01_tum.txt
```

Then:

```bash
# Absolute Pose Error (APE), Sim(3)-align so that monocular scale ambiguity
# does not dominate the number for stereo-inertial (-s is scale alignment).
evo_ape tum gt_MH01_tum.txt f_dataset-MH01_stereoi.txt \
    -va --align --correct_scale --plot --plot_mode xyz

# Relative Pose Error (RPE) over 1-second windows
evo_rpe tum gt_MH01_tum.txt f_dataset-MH01_stereoi.txt \
    --delta 1 --delta_unit s -va --align --correct_scale
```

Record from the `evo_ape` summary: `rmse`, `mean`, `std`, `max`, number
of poses aligned. On `MH_01_easy`, stereo-inertial ORB-SLAM3 typically
reports APE RMSE **well under 10 cm** on consumer hardware; the Campos
*et al.* paper reports sub-5-cm numbers in a controlled build (see
References — reproduce from the primary source, do not quote from
this document).

### 2.5 What produced which part of the number — architecture walk

ORB-SLAM3 is three cooperating threads plus a map-merging/re-localisation
subsystem. For the EuRoC run above:

| Subsystem | What it does | What goes wrong if it fails |
|---|---|---|
| **Tracking thread** | For each new frame: ORB feature extraction, guided matching against the last keyframe and the local map, motion-only BA that includes IMU pre-integration residuals since the last keyframe | Lost frames; the system falls back to re-localisation. Lightning-flash exposures and fast yaw rate trigger this. |
| **Local mapping thread** | Decides whether the new frame becomes a keyframe, triangulates new map points, runs **local bundle adjustment** on the covisible keyframes, culls bad keyframes and map points | Growing scale drift or inconsistent map; APE grows roughly linearly with traversed path. |
| **Loop closing & map merging** | DBoW2-based place recognition, loop-closure Sim(3) optimisation, and in ORB-SLAM3 specifically **multi-map merging** across lost-tracking Atlas sub-maps | Trajectory does not close on known places; obvious in the Pangolin viewer. |
| **IMU pre-integration** | Pre-integrates IMU readings between keyframes on-manifold ($SO(3)$ increments + velocity + position + bias); provides a residual term in motion-only and local BA | Scale ambiguity remains (as in monocular visual-only) or scale collapses; bias estimates drift. |
| **IMU initialisation** | Three-step IMU initialisation (vision-only → inertial-only → joint) typically in the first ~15 s | A slow / stationary start is catastrophic — the system never initialises scale/gravity properly and you see APE much larger than expected. |

The number `evo_ape` reports is mostly set by the local-BA quality and
the quality of loop closures — not by feature tracking alone. The
single largest single-run improvement usually comes from making sure
**the robot moves enough during IMU initialisation** (translate ≥ 50 cm,
rotate ≥ 15°), because otherwise gravity direction is under-constrained.

### 2.6 Hard-sequence failure: run and explain

```bash
./Examples/Stereo-Inertial/stereo_inertial_euroc \
    Vocabulary/ORBvoc.txt \
    Examples/Stereo-Inertial/EuRoC.yaml \
    ~/datasets/EuRoC/MH_05_difficult \
    Examples/Stereo-Inertial/EuRoC_TimeStamps/MH05.txt \
    dataset-MH05_stereoi
```

Expected failure modes (observe them, do not pre-empt them):

- Motion blur during aggressive yaw loses tracking → Atlas opens a new
  sub-map → loop closure merges them later.
- Low-feature-count regions (dark corners) degrade local BA; APE in
  that segment dominates the RMSE.
- IMU bias estimates visibly drift during the dark segment, visible by
  comparing `imu_bias` in the kf trajectory vs. the GT trajectory with
  `evo_traj` plots.

Record these in the submission; the goal is explanation, not a hack
that gets the number down.

### 2.7 Kimera peek (what changes for VLA / policy consumption)

Kimera's pipeline (per the Rosinol *et al.* papers) is:

```
Kimera-VIO  (stereo-inertial VIO + mesh front-end, outputs pose + IMU biases + 3-D mesh of visible surfaces)
      │
      ▼
Kimera-Semantics  (volumetric semantic labels fused into the mesh)
      │
      ▼
Kimera-DSG / Hydra  (3-D dynamic scene-graph: places, objects, agents, rooms, buildings)
```

- Install path: `https://github.com/MIT-SPARK/Kimera-VIO` and
  `https://github.com/MIT-SPARK/Hydra` (the actively maintained scene-graph
  system is now **Hydra** — Kimera-DSG was the research prototype). Follow
  the project READMEs; both use Catkin/ROS 1 or ROS 2 depending on branch.
- Run Kimera-VIO on the same EuRoC `MH_01_easy` for a direct
  trajectory-level comparison. The point of the peek is architectural,
  not a horse race: Kimera's front-end produces per-keyframe meshes and
  Hydra builds the scene graph on top — a *consumer* of perception (a
  VLA policy, a task planner) can query "where is the chair relative to
  me" without re-querying raw point clouds.
- Grading artifact: include a 1-paragraph note that answers "what does
  the policy layer see if it subscribes to a Hydra scene-graph instead
  of a bare pose stream?" — the answer is a hierarchical graph of
  places → objects → agents with canonical IDs and bounded-confidence
  attributes, not a geometric map.

### 2.8 Required artifact: submission report (fill in your numbers)

```
Dataset: EuRoC MH_01_easy
System:  ORB-SLAM3 stereo-inertial, commit <hash>
Build:   Ubuntu 22.04, OpenCV 4.x, Eigen 3.x

APE (Sim(3)-aligned):
    rmse  = ___ m
    mean  = ___ m
    median = ___ m
    max   = ___ m

RPE (1 s delta, translation part):
    rmse  = ___ m

IMU initialisation converged at t ≈ ___ s
Loop closures triggered: ___
Atlas sub-maps opened:   ___

Hardest segment (MH_05_difficult):
    APE rmse rose from ___ → ___ m during timestamps [___, ___]
    Likely cause: ___ (motion blur / feature starvation / IMU bias drift)

Kimera-VIO on MH_01_easy (optional run):
    APE rmse = ___ m
    Mesh density at end of run = ___ triangles (from Pangolin or evo plot)
    Hydra scene-graph produced: ___ places, ___ objects
```

## 3. Validation steps

1. **Build sanity.** `./build.sh` completes without errors; every example
   binary under `Examples/` is present.
2. **Reproducibility.** Run `MH_01_easy` three times; APE RMSE should
   repeat to within a few millimetres. Large run-to-run variance means
   threading-induced nondeterminism in local BA — ORB-SLAM3 has this to
   a small degree; don't claim deterministic numbers you cannot
   reproduce.
3. **Alignment sanity.** `evo_ape` without `--align` should give a much
   larger number than with `--align --correct_scale`. If they are equal,
   you probably mis-wrote the ground truth file (TUM format uses
   `qx qy qz qw` order, not `qw qx qy qz`).
4. **IMU-init check.** Watch the console; ORB-SLAM3 prints when each
   IMU initialisation stage completes. All three must complete before
   the APE RMSE assertion holds — otherwise scale is wrong and the
   number is meaningless.
5. **Negative test: monocular-only.** Re-run with
   `Examples/Monocular/mono_euroc` on the same sequence. Confirm the
   trajectory has an unresolved scale (apply `--align` *without*
   `--correct_scale` and the numbers should blow up). This is the
   expected behaviour and confirms you understand what the IMU adds.
6. **Kimera smoke test (optional).** Run Kimera-VIO on the same
   sequence; confirm it finishes and emits a trajectory TUM file. A
   failure here almost always comes from ROS-distribution mismatches,
   not from Kimera itself — pin to the ROS version the README names.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Builds ORB-SLAM3 from the official repo and runs stereo-inertial on EuRoC | Does not build / does not run | Runs monocular only, or crashes partway | Stereo-inertial `MH_01_easy` completes end-to-end |
| Reports APE **and** RPE with Sim(3) alignment via `evo` | Hand-rolled metric or APE only | APE via `evo` but RPE missing or no alignment | APE + RPE, Sim(3)-aligned, numbers in TUM format |
| Correct ground-truth quaternion order | Wrong order (not noticed) | Wrong order but alignment catches it | TUM `qx qy qz qw` with a comment calling out the swap from EuRoC's `qw qx qy qz` |
| Architectural map: tracking / local BA / loop + IMU | Not discussed | Mentioned but not tied to numbers | Each component tied to a specific observed effect |
| IMU initialisation discussed | Absent | Mentioned | Shows "wait for all three init stages before trusting APE" |
| Hard-sequence failure analysed | Not run | Run but not explained | Run, segment of failure identified, cause named |
| Kimera peek produces an architectural note (not a horse race) | Absent | One sentence | Diagram or paragraph tying Kimera-VIO → Semantics → Hydra and naming what a VLA consumes |
| Submission report has all fields filled | Many blanks | A few blanks | All fields completed with real numbers |

**Pass threshold:** 12 / 16 and no 0 on the APE/RPE row or the
architectural-map row.

## 5. Common mistakes

- **Reporting APE without alignment.** The first-frame reference is
  arbitrary; APE without alignment is dominated by that pose offset.
  Always align, and use `--correct_scale` for monocular (and often
  stereo-inertial, though the scale factor should come out close to 1).
- **Wrong quaternion order.** EuRoC ground truth is `qw qx qy qz`; TUM
  trajectory format is `qx qy qz qw`. Getting this wrong produces
  trajectories that look alignment-plausible but whose rotations are
  silently garbage. Always smoke-test with a trajectory plot.
- **Treating ORB-SLAM3 as deterministic.** Local BA runs across threads
  and is not bit-exact across runs; small variance is normal. Don't
  tune to a single run's digits.
- **Running on a stationary start.** EuRoC sequences include an initial
  stationary segment on some takes; IMU initialisation can take longer
  than the stationary period lasts. If you truncate the leading
  motion, scale will not initialise. Either keep the full sequence or
  verify that initialisation completed before trimming.
- **Comparing Kimera and ORB-SLAM3 on APE alone.** Their output
  contracts differ; reducing both to one APE number hides the whole
  point of Kimera. The submission should discuss *what downstream
  consumers get*, not just RMSE.
- **Treating Pangolin visualisation as evaluation.** Pangolin is a
  debugging tool. The quantitative signal is `evo` output, reproducible
  and version-controlled.
- **Hand-rolling Umeyama alignment.** The alignment has well-known
  sign-of-determinant corner cases. Use `evo`.
- **Missing OpenCV patches.** The most time-expensive mistake: silently
  running on an ORB-SLAM3 fork or with ad-hoc patches that drift from
  the paper's behaviour. Pin to a tagged commit and record it in the
  report.

## 6. References

- Campos, C., Elvira, R., Gómez Rodríguez, J. J., Montiel, J. M. M.,
  Tardós, J. D. "ORB-SLAM3: An Accurate Open-Source Library for Visual,
  Visual-Inertial and Multi-Map SLAM." *IEEE Transactions on Robotics*,
  2021. Primary citation for the system.
  <https://doi.org/10.1109/TRO.2021.3075644>
- ORB-SLAM3 source (official UZ-SLAMLab repository).
  <https://github.com/UZ-SLAMLab/ORB_SLAM3>
- Burri, M. *et al.* "The EuRoC micro aerial vehicle datasets."
  *IJRR*, 2016. Primary citation for the dataset.
  <https://doi.org/10.1177/0278364915620033>
- EuRoC MAV dataset (ETHZ ASL, official host).
  <https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets>
- Grupp, M. *evo* — Python package for evaluation of odometry and SLAM.
  <https://github.com/MichaelGrupp/evo>
- Umeyama, S. "Least-Squares Estimation of Transformation Parameters
  Between Two Point Patterns." *IEEE PAMI*, 1991. The paper `evo`
  implements for Sim(3) alignment.
  <https://doi.org/10.1109/34.88573>
- Rosinol, A., Abate, M., Chang, Y., Carlone, L. "Kimera: an Open-Source
  Library for Real-Time Metric-Semantic Localization and Mapping."
  *ICRA 2020*. Primary citation for the Kimera stack.
  <https://doi.org/10.1109/ICRA40945.2020.9196885>
- Hydra — MIT SPARK Lab's actively maintained 3-D scene-graph system
  (successor to Kimera-DSG).
  <https://github.com/MIT-SPARK/Hydra>
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Measure*
  function. `evo`-based APE/RPE reporting is the specific *Measure*
  practice required of an RMLE handing SLAM output downstream.
  <https://www.nist.gov/itl/ai-risk-management-framework>
