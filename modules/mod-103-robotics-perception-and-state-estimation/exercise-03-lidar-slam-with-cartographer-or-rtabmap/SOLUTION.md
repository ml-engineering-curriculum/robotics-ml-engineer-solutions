# exercise-03: LiDAR SLAM with Cartographer and RTAB-Map — Solution

> Module: `mod-103-robotics-perception-and-state-estimation`
> Paired learning file: `lessons/mod-103-robotics-perception-and-state-estimation/exercises/exercise-03-lidar-slam-with-cartographer-or-rtabmap.md`
> Exercise type: recipe (reproducible ROS 2 workflow) + architectural comparison

## 1. Solution overview

The exercise asks you to stand up a **LiDAR SLAM** stack on ROS 2 with
two different systems — **Cartographer** and **RTAB-Map** — on the same
recorded log, produce occupancy grids / 3-D maps that an autonomy stack
can actually consume, and explain *when you choose which*. Both systems
are listed in the ROS 2 package index and are the canonical references
an RMLE will encounter in the field.

Why both, not one:

- **Cartographer (Google)** is a tightly engineered real-time SLAM that
  does 2-D and 3-D scan matching + submap stitching + global pose-graph
  optimisation. Its strength is low-drift indoor 2-D mapping on cheap
  LiDAR; its weakness is that it is not a general multi-session mapping
  system and the Google-maintained upstream is in slow maintenance mode
  (community forks exist and are usable).
- **RTAB-Map (Labbé & Michaud)** is an appearance-based
  graph-SLAM/mapping system with first-class support for RGB-D, stereo,
  and LiDAR, with **loop-closure detection via bag-of-words** and
  **multi-session** map management. Its strength is long-horizon /
  warehouse-scale maps and re-localisation across sessions; its
  weakness is it needs more tuning per sensor rig.

The worked solution below gives one recipe on a public dataset so a
reviewer can reproduce it, then a decision table and an output-contract
section about what the downstream stack actually needs to consume.

Why this is a recipe, not a reimplementation: both systems are 50k+ LOC
and the RMLE value-add is landing them correctly on a new rig, not
rebuilding them.

## 2. Implementation (worked answer)

### 2.1 Prerequisites and dataset

- **ROS 2 distribution.** Humble (LTS) or newer. Jazzy is fine; the
  recipe is unchanged.
- **Packages (`apt`).** `ros-<distro>-cartographer`,
  `ros-<distro>-cartographer-ros`, `ros-<distro>-rtabmap-ros`.
  Both ship as Debian binaries for the LTS distros; prefer that over a
  from-source build unless you need a specific patched behaviour.
- **Dataset.** Use the `cartographer_ros` **Deutsches Museum 2-D**
  recorded bag (official example dataset — ships in the project
  documentation as the canonical "hello world" dataset). It is a 2-D
  horizontal-LiDAR log with odometry and IMU, ~ 30 minutes, closes
  multiple loops, and the project provides a validated `.lua` config.
  See References for the dataset and the ROS 1 → ROS 2 playback note.
- **Visualisation.** RViz 2 is sufficient for both systems.

If your organisation has its own bag, substitute it; the config edits
are the same ones the recipe calls out below.

### 2.2 Running Cartographer on the demo bag

```bash
# (One time) convert the demo ROS 1 bag to ROS 2 if you are on ROS 2:
ros2 bag convert -i b2-2016-04-05-14-44-52.bag -o cartographer_demo_db3

# Launch
ros2 launch cartographer_ros demo_backpack_2d.launch.py \
    bag_filenames:=$(pwd)/cartographer_demo_db3
```

What you should see:

- RViz with the robot's trajectory extending as scans arrive.
- The occupancy grid growing; when a loop is closed, the whole map
  snaps — that is the global pose-graph optimisation ("Sparse Pose
  Adjustment", SPA) running.
- A finish banner from the launch file.

Save the finished map:

```bash
# cartographer_ros ships a utility to serialise the finished state
ros2 run cartographer_ros cartographer_pbstream_to_ros_map \
    -pbstream_filename finished.pbstream \
    -map_filestem demo_map
# Produces demo_map.pgm and demo_map.yaml, the standard ROS 2 occupancy-grid pair
```

### 2.3 Running RTAB-Map on the same bag

RTAB-Map ships ROS 2 launch files. On a 2-D-only bag use the
`rtabmap_launch` variant; on an RGB-D or LiDAR-plus-vision bag use the
rgbd/lidar variants. For the cartographer demo bag (2-D LiDAR + odom):

```bash
ros2 launch rtabmap_launch rtabmap.launch.py \
    args:="--delete_db_on_start Reg/Strategy 1 Icp/PointToPlane true" \
    subscribe_scan:=true scan_topic:=/scan odom_topic:=/odom \
    frame_id:=base_link approx_sync:=false \
    use_sim_time:=true
# In another shell, play the bag with --clock
ros2 bag play cartographer_demo_db3 --clock
```

Key RTAB-Map parameters that matter in the comparison:

- `Reg/Strategy 1` → ICP-based scan-to-scan registration (necessary
  for LiDAR-only input; the default is visual).
- `RGBD/OptimizeFromGraphEnd true` → graph optimisation applied
  back-to-front after each loop closure.
- `Mem/IncrementalMemory false` → loads a saved map for pure
  re-localisation (switch on when demonstrating multi-session).

After the run, RTAB-Map writes `~/.ros/rtabmap.db`. Inspect it:

```bash
ros2 run rtabmap_ros rtabmap-info ~/.ros/rtabmap.db
# -- or GUI --
rtabmap-databaseViewer ~/.ros/rtabmap.db
```

### 2.4 Comparing outputs

Run the standard ROS 2 occupancy-grid comparison. Both systems publish
`/map` as `nav_msgs/OccupancyGrid`, so you can record both to bag files
and compare:

```bash
# Run once with Cartographer and save:
ros2 topic echo --qos-durability transient_local /map > carto_map.yaml
# Run once with RTAB-Map and save:
ros2 topic echo --qos-durability transient_local /map > rtab_map.yaml
```

For a quantitative comparison, align both maps to the demo bag's
hand-measured floor plan (if you have one) via `evo_traj` on the
published `/tf` → `base_link` pose stream using TUM format; APE on the
final map centre is the scalar your submission should report.

If you do not have a ground-truth floor plan, the comparison is
*qualitative*: side-by-side screenshots after the final loop closes,
annotated with "wall A is here in both", "corridor length differs
by X cm".

### 2.5 Architectural comparison

| Dimension | Cartographer | RTAB-Map |
|---|---|---|
| Front-end (scan matching) | Correlative scan matcher + Ceres scan matcher on each new scan into the current *submap* | ICP (point-to-plane for LiDAR, Point-to-Point as fallback); appearance front-end on RGB-D when enabled |
| Back-end | Global pose-graph optimisation ("Sparse Pose Adjustment", Ceres-based) | Graph-SLAM backend with GTSAM / g2o / TORO; selectable |
| Loop closure | Branch-and-bound scan matching against finished submaps | Bag-of-words (BoW) place-recognition on RGB / LiDAR descriptors; candidate check via ICP or RANSAC |
| Multi-session | Not first-class; one map per invocation | First-class via `rtabmap.db` + `Mem/IncrementalMemory` toggle |
| Output contract | Occupancy grid (2-D) or voxel grid (3-D) + pose-graph `pbstream` | Occupancy grid + 3-D point cloud + `rtabmap.db` with every keyframe, images, descriptors, and graph |
| Operating sweet spot | Indoor 2-D LTS mapping run on constrained compute | Long-horizon, multi-session, mixed-sensor sites; warehouses, campuses |
| Typical failure mode | Fails on long featureless corridors (branch-and-bound finds nothing) | BoW false matches in visually repetitive environments (identical aisles); ICP divergence on sparse LiDAR |

The decision isn't "which is better" — it's "which problem is in front
of you":

- "Factory cell, map once, never regenerate" → **Cartographer**, run
  offline, publish the `.pgm` to the nav stack. Simpler op story.
- "Warehouse that changes weekly, operators want to patch the map" →
  **RTAB-Map**, keep the DB under version control, enable multi-session
  re-localisation. Operator-friendly tooling.
- "Outdoor, long-range 3-D LiDAR" → neither is ideal; consider LIO-SAM
  or FAST-LIO for the front-end and layer RTAB-Map for loop closure.
  (Beyond this exercise's scope; call it out explicitly.)

### 2.6 Required artifact: submission notes (fill in)

```
Dataset: cartographer_ros Deutsches Museum 2-D bag
ROS 2:   <distro>
Cartographer: ros-<distro>-cartographer build <commit/hash>
RTAB-Map:     ros-<distro>-rtabmap-ros build <commit/hash>

Cartographer run:
  Total duration:          ___ s
  Submaps built:           ___
  Loop closures accepted:  ___
  Final occupancy-grid resolution: ___ m
  CPU at peak:             ___ %
  Memory at peak:          ___ MB

RTAB-Map run:
  Keyframes stored:        ___
  Loop closures accepted:  ___
  DB size at end:          ___ MB
  Graph-optimiser:         ___  (gtsam / g2o / toro)
  CPU at peak:             ___ %

Side-by-side notes:
  - Agreement on corridor length (eye-ball):  cm-level / dm-level / larger
  - Disagreement region:                      <describe>
  - Where would you deploy each:              <one line each>
```

## 3. Validation steps

1. **Build / package sanity.** `ros2 pkg list | grep -E 'cartographer|rtabmap'`
   returns both packages.
2. **Smoke test.** Both runs finish without the ROS 2 lifecycle
   complaining; RViz shows a connected trajectory.
3. **Loop-closure trigger.** Confirm Cartographer prints
   `Loop closure constraint <id>` messages in the terminal when the
   robot revisits a corridor. Confirm RTAB-Map prints `Loop closure`
   messages in its node output. If neither system closes a loop on a
   bag that visibly revisits places, the sensor TF frames are wrong —
   stop and fix `base_link`→sensor TFs before continuing.
4. **TF sanity.** `ros2 run tf2_tools view_frames` → the generated PDF
   should show one connected tree with `map` → `odom` → `base_link` →
   sensor frames. A disconnected tree is the #1 cause of silent SLAM
   failures.
5. **Determinism.** Re-run each system on the same bag with the same
   config: Cartographer is largely deterministic on the same hardware;
   RTAB-Map's loop-closure order may shift slightly due to timing but
   the final map should match within a few cells.
6. **Output-contract test.** `ros2 topic hz /map` should report a
   steady rate (Cartographer: on-change updates; RTAB-Map: configurable
   via `Grid/PublishRate`). The occupancy-grid metadata
   (`nav_msgs/OccupancyGrid/info`) should name resolution and origin
   consistently with whatever the nav stack expects.
7. **Multi-session (RTAB-Map only).** Re-run with the saved DB and
   `Mem/IncrementalMemory false`, confirm the system **re-localises**
   on the first scan rather than creating a new map origin.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Installs and runs Cartographer on the official demo bag | Does not run | Runs but no loop closure visible | End-to-end run, loop closures land, `demo_map.pgm` saved |
| Installs and runs RTAB-Map on the same bag | Does not run | Runs with wrong `Reg/Strategy` for LiDAR | Runs with `Reg/Strategy 1`, LiDAR ICP, map stored in `rtabmap.db` |
| TF frames correctly wired for the bag | Disconnected tree | Connected but with a wrong fixed-frame | `map` → `odom` → `base_link` → sensor chain verified via `view_frames` |
| Architectural comparison names the back-end optimiser of each | Prose only | One system named correctly | Both named: Ceres SPA (Cartographer) + GTSAM/g2o (RTAB-Map) |
| Loop-closure mechanism correctly described for each | Confused | One correct | Both correct: branch-and-bound scan matching vs. appearance-based BoW |
| Decision table or paragraph answers "when do I choose which?" | Absent | Opinion with no reasoning | Three concrete scenarios, each tied to a Dimension column |
| Multi-session demonstrated with RTAB-Map | Not attempted | Attempted but new map is written on restart | Second run re-localises without creating a new origin |
| Side-by-side output recorded | Absent | One run only | Both runs recorded, screenshots or `nav_msgs/OccupancyGrid` dumps compared |

**Pass threshold:** 12 / 16 and no 0 on the TF-frames row or the
loop-closure-mechanism row.

## 5. Common mistakes

- **Running Cartographer with a bag whose TF tree is broken.** The
  system silently publishes a drifting `map` → `odom` without ever
  closing a loop. Always inspect `view_frames` before suspecting the
  algorithm.
- **Using RTAB-Map's default (visual) registration for a LiDAR-only
  bag.** Produces an empty map and no useful log messages. Set
  `Reg/Strategy 1` for ICP.
- **Saving `.pgm` but forgetting `.yaml`.** The ROS 2 map-server needs
  both files; the `.yaml` carries `resolution`, `origin`, `occupied`
  and `free` thresholds. Shipping just the `.pgm` is not a complete
  map artefact.
- **Comparing maps by eyeballing in RViz at different zoom levels.**
  Export the `OccupancyGrid` or open the `.pgm` in a fixed-pixel-size
  viewer; RViz's rendering is not stable across sessions.
- **Treating multi-session as "run twice and hope".** RTAB-Map's DB
  must be preserved and `Mem/IncrementalMemory` toggled appropriately;
  otherwise the second run opens a new origin and you've learned nothing.
- **Over-interpreting single-run numbers.** Bags vary; a 2 % difference
  in final map alignment between the two systems is not a signal. The
  value of the exercise is the architectural / operational judgement,
  not a horse race.
- **Shipping outdoor 3-D LiDAR runs under a 2-D config.** Both systems
  have 3-D code paths; Cartographer's 3-D config is non-trivial and
  requires a tuned `.lua`. For outdoor LiDAR do **not** pretend the
  2-D config generalises — call the limitation out explicitly.
- **Ignoring the Google-maintainership state of Cartographer.** The
  upstream is in slow maintenance. Record the commit / Debian package
  version in the submission; production sites usually pin to a
  community fork and the RMLE should be aware of that.

## 6. References

- Cartographer — official project docs and design notes. The paper of
  record is Hess, W., Kohler, D., Rapp, H., Andor, D. "Real-Time Loop
  Closure in 2D LIDAR SLAM." *ICRA 2016*. Describes the submap +
  branch-and-bound loop-closure architecture used above.
  <https://doi.org/10.1109/ICRA.2016.7487258>
- Cartographer documentation site (algorithm, parameters, ROS
  integration).
  <https://google-cartographer.readthedocs.io/>
- Cartographer source (Google org).
  <https://github.com/cartographer-project/cartographer>
- `cartographer_ros` (ROS 1 & 2 integration).
  <https://github.com/cartographer-project/cartographer_ros>
- Labbé, M., Michaud, F. "RTAB-Map as an Open-Source Lidar and Visual
  SLAM Library for Large-Scale and Long-Term Online Operation."
  *Journal of Field Robotics*, 2019. Primary RTAB-Map citation.
  <https://doi.org/10.1002/rob.21831>
- RTAB-Map source (IntRoLab / `introlab`).
  <https://github.com/introlab/rtabmap>
- `rtabmap_ros` (ROS 1 & 2 integration).
  <https://github.com/introlab/rtabmap_ros>
- ROS 2 `nav_msgs/OccupancyGrid` interface.
  <https://docs.ros2.org/latest/api/nav_msgs/msg/OccupancyGrid.html>
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Measure* and
  *Manage* functions. Recording loop-closure counts, resolution, and
  version-pinned build commits is the *Measure* discipline for a
  map-producing system; multi-session DB stewardship is *Manage*.
  <https://www.nist.gov/itl/ai-risk-management-framework>
