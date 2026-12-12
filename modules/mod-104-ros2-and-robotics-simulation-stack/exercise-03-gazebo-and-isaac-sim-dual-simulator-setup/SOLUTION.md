# exercise-03: Gazebo and Isaac Sim Dual-Simulator Setup — Solution

> Module: `mod-104-ros2-and-robotics-simulation-stack`
> Paired learning file: `lessons/mod-104-ros2-and-robotics-simulation-stack/exercises/exercise-03-gazebo-and-isaac-sim-dual-simulator-setup.md`
> Exercise type: setup + integration drill (parity test harness between two simulators)

## 1. Solution overview

Modern robotics teams rarely bet on one simulator. **Gazebo** (the
"new" Gazebo, previously called Ignition, current LTS **Gazebo
Harmonic** on ROS 2 Jazzy, **Gazebo Fortress** on Humble) is open
source, CPU-driven, and trivially cheap to run in CI. **NVIDIA Isaac
Sim** is GPU-accelerated, physically higher fidelity for contact and
materials, and the only path into **Isaac Lab** for large-scale RL.
A real program uses both:

- **Gazebo** for CI, regression tests, headless CPU rollouts, and
  "does my ROS 2 stack bring up?" smoke tests.
- **Isaac Sim** for high-fidelity single-run evaluation, photoreal
  rendering, RTX-based perception training data, and RL at scale via
  Isaac Lab.

This exercise is graded against three outcomes:

1. **A working install of both simulators** that each run the same
   robot URDF/USD and the same ROS 2 interface (topic names, action
   names, services).
2. **A parity harness** — a small test suite the same ROS 2 client
   runs against both simulators and whose metrics must agree inside
   an explicit tolerance. This is the real deliverable: without
   parity, any sim-to-sim transfer story is wishful.
3. **A decision matrix** that says *when* to use which simulator for
   which activity (CI, policy training, perception training, release
   evaluation, demo).

Three things that are easy to get wrong and that the rubric targets:

- **Version pinning.** ROS 2 Jazzy pairs with Gazebo Harmonic via
  `ros_gz`. ROS 2 Humble pairs with Gazebo Fortress. Mixing versions
  (Humble + Harmonic, Jazzy + Fortress) is unsupported.
- **ROS 2 bridge direction.** `ros_gz_bridge` and the Isaac Sim
  ROS 2 bridge each bridge selective topic/service pairs; you must
  enumerate them per topic and set QoS explicitly.
- **Clock parity.** Both simulators should publish `/clock` and your
  ROS 2 nodes should run with `use_sim_time:=true`. Otherwise your
  controller runs on wall time while physics runs at a different
  rate.

## 2. Implementation (worked answer)

### 2.1 Version pinning (fix before anything else)

| Component | Recommended pin (as of 2026) |
|---|---|
| ROS 2 | **Jazzy Jalisco** (LTS, pairs with Gazebo Harmonic) OR **Humble Hawksbill** (older LTS, pairs with Gazebo Fortress) |
| Gazebo | **Harmonic** on Jazzy, **Fortress** on Humble (see <https://gazebosim.org/docs/all/getstarted/>) |
| `ros_gz` | The branch matching your pair (e.g., `jazzy` branch for Jazzy + Harmonic) |
| NVIDIA Isaac Sim | 4.x+ (latest at time of install; verify compatibility against the Isaac Sim release notes) |
| Isaac Lab | matching Isaac Sim version |
| NVIDIA driver / CUDA | per the Isaac Sim release-notes compatibility matrix |

Confirm the exact Isaac Sim / Isaac Lab / CUDA / driver version numbers
against the Isaac Sim release notes at install time before shipping —
NVIDIA's compatibility matrix moves faster than ROS 2 LTS pins, so
treat this row as the single thing to re-check whenever you cut a new
image.

The ROS 2 / Gazebo pairing comes straight from the Gazebo
documentation's "ROS 2 install" page
(<https://gazebosim.org/docs/all/ros_installation/>). Do not deviate.

### 2.2 Install procedure (abbreviated)

Pin the pair first; then install both simulators side-by-side.

```bash
# --- ROS 2 Jazzy + Gazebo Harmonic + ros_gz ---
sudo apt install ros-jazzy-desktop ros-jazzy-ros-gz gz-harmonic
# Verify:
ros2 doctor
gz sim --versions

# --- NVIDIA Isaac Sim (via Omniverse Launcher or pip) ---
# Follow NVIDIA's official install guide; two paths:
#   1. Omniverse Launcher (GUI)
#   2. pip install isaacsim[all]   (headless/scripted; requires CUDA toolkit)
# Reference: https://docs.isaacsim.omniverse.nvidia.com/latest/installation/

# --- ROS 2 bridge for Isaac Sim ---
# Isaac Sim ships with a ROS 2 Bridge Extension that must be enabled.
# From inside Isaac Sim: Window -> Extensions -> search "ROS 2 Bridge"
# For headless scripts, set ENABLE_EXTENSIONS before loading the kit.
```

Do **not** attempt to run both simulators in the same container unless
you have carefully segregated GPUs; Isaac Sim expects exclusive control
of the RTX context. Separate containers, bridged on the same ROS 2
domain, is the standard arrangement.

### 2.3 Common robot asset (one robot, two formats)

Keep the robot's canonical description in **URDF+SDF** form and derive
the **USD** for Isaac Sim from it. Exercise 04 covers the authoring
details; for this exercise you need the following files checked in:

```
assets/robots/mobile_manip/
├── urdf/
│   ├── mobile_manip.urdf.xacro           # single source of truth
│   └── mobile_manip.gazebo.xacro         # Gazebo plugin tags (sensors, control)
├── sdf/                                  # generated from urdf for Gazebo worlds
│   └── mobile_manip.sdf
└── usd/
    └── mobile_manip.usd                  # converted via Isaac Sim's URDF importer
```

Conversion commands (one-off, re-run on URDF edits):

```bash
# URDF -> SDF for Gazebo:
xacro mobile_manip.urdf.xacro > mobile_manip.urdf
gz sdf -p mobile_manip.urdf > mobile_manip.sdf

# URDF -> USD for Isaac Sim (via the URDF Importer extension; scripted path):
python - <<'PY'
from omni.isaac.kit import SimulationApp
app = SimulationApp({"headless": True})
from omni.isaac.urdf import _urdf
import omni.kit.commands
# Call "URDFCreateImportConfig" and "URDFParseAndImportFile" per Isaac Sim docs.
PY
```

The URDF importer and the resulting USD prim hierarchy are documented
in the Isaac Sim user guide ("URDF Importer" page).

### 2.4 ROS 2 interface parity contract

The whole point of running two simulators is that your ROS 2 stack
cannot tell them apart from the outside. Define the interface as a
contract; the simulators implement it.

| ROS 2 interface | Direction | Type | QoS | Who publishes in Gazebo | Who publishes in Isaac Sim |
|---|---|---|---|---|---|
| `/clock` | from sim | `rosgraph_msgs/Clock` | RELIABLE, VOLATILE, depth 10 | `ros_gz_bridge` with `/world/<name>/clock` → `/clock` | Isaac Sim ROS 2 Bridge, Clock publisher |
| `/tf`, `/tf_static` | from sim | `tf2_msgs/TFMessage` | per Exercise 01 | `gz_ros2_bridge` + `robot_state_publisher` | Isaac Sim `ArticulationStatePublisher` + `robot_state_publisher` |
| `/joint_states` | from sim | `sensor_msgs/JointState` | RELIABLE, VOLATILE, depth 10 | `ign_ros2_control` / joint_state_broadcaster | Isaac Sim joint states node (Omni action graph) |
| `/cmd_vel` | into sim | `geometry_msgs/Twist` | RELIABLE | `gz_ros2_control` diff-drive controller | Isaac Sim differential controller node |
| `/camera/color/image_raw` | from sim | `sensor_msgs/Image` | BEST_EFFORT, depth 1 | Gazebo camera sensor, bridged | Isaac Sim RTX camera publisher |
| `/camera/color/camera_info` | from sim | `sensor_msgs/CameraInfo` | RELIABLE, TRANSIENT_LOCAL | Gazebo CameraInfo sensor | Isaac Sim CameraInfo publisher |
| `/camera/depth/image_rect_raw` | from sim | `sensor_msgs/Image` | BEST_EFFORT | Gazebo depth camera | Isaac Sim depth publisher |
| `/scan` (optional) | from sim | `sensor_msgs/LaserScan` | BEST_EFFORT | Gazebo GPU-Lidar | Isaac Sim RTX Lidar publisher |
| `/imu` | from sim | `sensor_msgs/Imu` | BEST_EFFORT, depth 5 | Gazebo IMU sensor | Isaac Sim IMU publisher |

The point: **topic names, types, and QoS match**. If they don't, the
ROS 2 nodes built in Exercise 01 and 02 need two code paths — which is
what we are trying to avoid.

#### 2.4.1 `ros_gz_bridge` YAML

File: `config/ros_gz_bridge.yaml`

```yaml
# Format: https://github.com/gazebosim/ros_gz/tree/jazzy/ros_gz_bridge
- ros_topic_name: /clock
  gz_topic_name: /clock
  ros_type_name: rosgraph_msgs/msg/Clock
  gz_type_name: gz.msgs.Clock
  direction: GZ_TO_ROS

- ros_topic_name: /cmd_vel
  gz_topic_name: /model/mobile_manip/cmd_vel
  ros_type_name: geometry_msgs/msg/Twist
  gz_type_name: gz.msgs.Twist
  direction: ROS_TO_GZ

- ros_topic_name: /joint_states
  gz_topic_name: /world/default/model/mobile_manip/joint_state
  ros_type_name: sensor_msgs/msg/JointState
  gz_type_name: gz.msgs.Model
  direction: GZ_TO_ROS

- ros_topic_name: /camera/color/image_raw
  gz_topic_name: /mobile_manip/camera/image
  ros_type_name: sensor_msgs/msg/Image
  gz_type_name: gz.msgs.Image
  direction: GZ_TO_ROS

- ros_topic_name: /camera/color/camera_info
  gz_topic_name: /mobile_manip/camera/camera_info
  ros_type_name: sensor_msgs/msg/CameraInfo
  gz_type_name: gz.msgs.CameraInfo
  direction: GZ_TO_ROS
```

#### 2.4.2 Isaac Sim ROS 2 Bridge (action graph)

In Isaac Sim, the equivalent bridge is set up as an **Omni Action
Graph** (`OmniGraph`) with nodes like `ROS2SubscribeTwist`,
`ROS2PublishJointState`, `ROS2CameraHelper`. You can either build this
by hand in the GUI or construct it in a Python script using the
`omni.graph` API. The Isaac Sim user guide's "ROS 2 Bridge" page has
the full node list and sample graphs.

Minimum per-robot graph:

```
[Playback Tick] ─▶ [ReadSimulationTime] ─▶ [ROS2PublishClock]
[Playback Tick] ─▶ [ROS2SubscribeTwist /cmd_vel] ─▶ [DifferentialController] ─▶ [ArticulationController]
[Playback Tick] ─▶ [IsaacReadArticulation] ─▶ [ROS2PublishJointState /joint_states]
[Playback Tick] ─▶ [IsaacCreateViewport + RTXCamera + ROS2CameraHelper → /camera/...]
```

### 2.5 Clock and time synchronisation

Two rules:

- **Simulator publishes `/clock`.** Enabled by default in Gazebo; must
  be wired into the Isaac Sim action graph.
- **All ROS 2 nodes run with `use_sim_time:=true`.** A node on wall
  time will misalign timestamps and `tf2` extrapolation errors cascade.

```bash
ros2 launch your_bringup robot.launch.py use_sim_time:=true
```

For CI the simulator can be stepped at `real_time_factor > 1.0` (both
Gazebo and Isaac Sim support this). Record the achieved factor and
check that controller deadlines are not violated at the accelerated
rate.

### 2.6 Parity harness (the real deliverable)

A tiny `pytest` suite that runs the *same* controller against each
simulator and compares metrics. The controller is intentionally
simple: command a straight-line drive for 10 s, then a 90° turn.
Any mismatch beyond tolerance is a bug in one of the bridges or the
physics tuning.

File: `tests/test_sim_parity.py`

```python
"""Parity harness: same client, two simulators, compare metrics.

Usage:
  SIM=gazebo pytest -q tests/test_sim_parity.py
  SIM=isaac  pytest -q tests/test_sim_parity.py
  python tests/compare_runs.py gazebo.json isaac.json
"""

from __future__ import annotations

import json
import os
import pathlib
import time

import pytest
import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node


SIM = os.environ["SIM"]            # 'gazebo' or 'isaac'
OUT = pathlib.Path(f"out/{SIM}.json")


class DriveAndRecord(Node):
    def __init__(self) -> None:
        super().__init__("parity_client")
        self._pub = self.create_publisher(Twist, "/cmd_vel", 10)
        self._odom: list[tuple[float, float, float, float]] = []
        self.create_subscription(Odometry, "/odometry/filtered",
                                 self._on_odom, 10)

    def _on_odom(self, msg: Odometry) -> None:
        t = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        self._odom.append((t,
                           msg.pose.pose.position.x,
                           msg.pose.pose.position.y,
                           msg.twist.twist.linear.x))

    def drive(self, v: float, w: float, duration: float) -> None:
        end = self.get_clock().now().seconds_nanoseconds()[0] + duration
        msg = Twist()
        msg.linear.x = v
        msg.angular.z = w
        while self.get_clock().now().seconds_nanoseconds()[0] < end:
            self._pub.publish(msg)
            rclpy.spin_once(self, timeout_sec=0.05)
        self._pub.publish(Twist())   # stop


@pytest.fixture(scope="module")
def node() -> DriveAndRecord:
    rclpy.init()
    n = DriveAndRecord()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_drive_straight(node: DriveAndRecord) -> None:
    # 10 s straight at 0.3 m/s then 5 s turn at 0.5 rad/s.
    node.drive(0.3, 0.0, 10.0)
    node.drive(0.0, 0.5, 5.0)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(node._odom))


# Comparison is done in a separate script (compare_runs.py) that reads
# both JSON files and asserts |Δx| < 5 cm, |Δy| < 5 cm, |Δθ| < 3°
# after the same open-loop command. Any deviation outside those
# tolerances fails the parity suite.
```

Parity tolerances to defend in the submission:

| Metric | Why | Tolerance |
|---|---|---|
| Straight-line distance after 10 s @ 0.3 m/s | Wheel radius × joint rate parity | ±5 cm |
| Heading after 5 s @ 0.5 rad/s | Wheel separation / inertia parity | ±3° |
| `/joint_states` rate | Publishing path parity | ±5 % |
| `/camera/color/image_raw` rate | Sensor-graph parity | ±5 % |
| `tf` publication count over 10 s | tf publishers alive on both sides | ±2 % |

A failure outside tolerance is almost always:

1. **Different `time_step`** between the two simulators (SDF
   `physics//max_step_size` vs Isaac Sim stage `Physics Scene` step).
2. **Different friction** between wheels and ground (SDF collision
   material vs Isaac Sim physics material).
3. **Bridge dropping samples** at `BEST_EFFORT` because the queue is
   too small.

### 2.7 Decision matrix — which simulator for which activity

| Activity | Gazebo | Isaac Sim | Notes |
|---|---|---|---|
| ROS 2 stack bring-up smoke tests | **Primary** | optional | Gazebo starts in seconds, headless on CPU |
| Nightly CI for Nav2 / MoveIt 2 | **Primary** | optional | Isaac Sim GPU cost rarely worth it here |
| Perception training data (photoreal) | — | **Primary** | RTX renderer + randomized materials in Omniverse |
| RL at scale with parallel envs | — | **Primary** | Isaac Lab + GPU physics; thousands of parallel envs |
| Contact-rich manipulation fidelity | secondary | **Primary** | PhysX GPU contact superior for grasping |
| Release evaluation / customer demo | secondary | **Primary** | Visual fidelity + viewport capture |
| Multi-robot swarm (10+ robots) | **Primary** | secondary | CPU parallelism cheaper for large-scale |
| Headless hardware-in-the-loop | **Primary** | secondary | Smaller image, simpler container |

Use the matrix to justify each use of Isaac Sim in a cost review —
GPU-seconds are the expensive resource.

## 3. Validation steps

1. **Versions match.** `ros2 doctor --report` and `gz sim --versions`
   show the pinned pair; Isaac Sim version is recorded in a
   `VERSIONS.md` next to this exercise.
2. **Both simulators start headless.** `gz sim -s -r
   mobile_manip_world.sdf` and Isaac Sim with `--headless` both run
   to completion on CI hardware.
3. **`/clock` present on both.** `ros2 topic hz /clock` returns a
   positive rate inside each simulator; `ros2 param get <any_node>
   use_sim_time` returns `true`.
4. **ROS 2 topic surface parity.** For each row in the interface
   contract (Section 2.4), `ros2 topic list` shows the exact topic
   under both simulators and `ros2 topic info -v` shows matching QoS.
5. **Open-loop drive parity.** Run the parity harness (Section 2.6)
   against both simulators; the comparison script passes inside the
   stated tolerances.
6. **Camera stream parity.** `ros2 topic hz /camera/color/image_raw`
   shows the expected rate under both; frames are the expected
   resolution and encoding.
7. **Sim-time acceleration.** Set `real_time_factor=5` in Gazebo and
   `app.update()` loop in Isaac Sim's standalone script; both reach
   the same simulated elapsed time in 1/5 the wall time; parity
   harness still passes.
8. **Fault-injection smoke test.** Kill the bridge process in each
   simulator; `ros2 topic list` drops the simulator's topics but the
   simulator does not crash. Restarting the bridge restores topics.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Version pinning (ROS 2, Gazebo, Isaac Sim) | Not recorded | Partial table | Full table with sources, verified against docs |
| Install procedure reproducible headless | Manual GUI-only | Scripted but only one sim | Scripted + headless for both |
| Common robot asset (URDF-to-SDF + URDF-to-USD) | Only one format | Both formats, hand-edited | One source, scripted conversion |
| ROS 2 interface parity contract (topic names/types/QoS) | Different names on each side | Names match but QoS does not | Names + types + QoS match per the matrix |
| `/clock` wired and `use_sim_time:=true` | Not set | One side only | Both sides, verified |
| Parity harness defined with tolerances | None | Harness exists, no tolerances | Harness + tolerances + comparison script pass |
| Decision matrix (which sim for which activity) | None | Prose paragraph | Tabular matrix with cost justification |
| Fault handling (bridge restart, crash isolation) | Not addressed | Addressed in prose | Scripted restart + CI-covered |

**Pass threshold:** 12 / 16, **no 0** on the version-pinning, parity
contract, or parity-harness rows.

## 5. Common mistakes

- **Mixing Gazebo versions.** Gazebo Classic (`gazebo11`), Gazebo
  Fortress, and Gazebo Harmonic are three different simulators. The
  ROS 2 bridge name differs (`ros_gz` for new, `gazebo_ros` for
  classic). If `ros2 run ros_gz_bridge parameter_bridge` is not
  installed, you are on Classic — stop and re-pin.
- **Forgetting `use_sim_time:=true`.** The single most common cause of
  "my controller works on Monday and not on Tuesday." Nodes on wall
  time while physics runs faster or slower than real-time produce
  inconsistent tf extrapolation and failed goals.
- **Different physics `max_step_size`.** Gazebo defaults to 1 ms,
  Isaac Sim's physics scene defaults vary. Pin `max_step_size=0.001`
  in both or document the discrepancy.
- **BEST_EFFORT + small queue on image topics.** Dropped frames break
  the parity harness. Keep queue depth 1 but confirm the bridge is
  not capping below 30 Hz.
- **Isaac Sim ROS 2 Bridge not enabled.** The extension must be
  enabled in `extensions.toml` (or via `ENABLE_EXTENSIONS=...` on
  headless). Missing it looks like a silent "no topics".
- **Attempting to run Gazebo and Isaac Sim in one Docker container.**
  Isaac Sim's Omniverse Kit expects exclusive RTX context; Gazebo's
  OpenGL sensors conflict with it. One container per simulator.
- **No parity harness.** "I visually looked at both and they looked
  the same" is not parity. Metrics inside tolerances is parity.
- **Using different robot assets.** Checking in `mobile_manip_gazebo.urdf`
  and `mobile_manip_isaac.urdf` side-by-side guarantees drift. One
  source, scripted conversion.
- **No `/tf_static` in one sim.** Easy to miss because Gazebo and
  Isaac Sim publish static TFs differently; verify both cases with
  `ros2 run tf2_ros tf2_echo`.
- **Writing policies against Isaac Sim–specific topics.** If a policy
  reads `/camera_pose_gt` that only Isaac Sim publishes, it is not
  portable. Keep ground-truth topics out of the interface contract.

## 6. References

- **Gazebo documentation — ROS 2 install.** Normative ROS 2 / Gazebo
  pairing matrix and install commands.
  <https://gazebosim.org/docs/all/ros_installation/>
- **ros_gz GitHub (bridge configuration).** YAML schema and supported
  message mappings.
  <https://github.com/gazebosim/ros_gz>
- **NVIDIA Isaac Sim documentation.** Installation, extensions, ROS 2
  Bridge usage, URDF importer.
  <https://docs.isaacsim.omniverse.nvidia.com/>
- **NVIDIA Isaac Sim ROS 2 Bridge extension.** Concrete action-graph
  nodes used in Section 2.4.2.
  <https://docs.isaacsim.omniverse.nvidia.com/latest/ros2_tutorials/index.html>
- **NVIDIA Isaac Lab.** Primary reason to adopt Isaac Sim for RL.
  <https://isaac-sim.github.io/IsaacLab/>
- **REP-105 — Coordinate Frames for Mobile Platforms.** Used by both
  simulators' bridges.
  <https://www.ros.org/reps/rep-0105.html>
- **ROS 2 About QoS.** QoS used in the parity contract.
  <https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html>
- **NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Measure*
  function.** The parity harness is the Measure discipline applied to
  two environments: without measured sameness, cross-sim claims
  are unsupported.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **MITRE ATLAS — ML Supply Chain.** Each simulator is a supply-chain
  component: version drift, extension-store compromise, and bridge
  ABI breaks fall under the supply-chain surface ATLAS describes.
  <https://atlas.mitre.org/>
- **OWASP ML Top 10 — ML06 Insecure Supply Chain.** Pinning both
  simulators and the bridge versions is the supply-chain control.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
