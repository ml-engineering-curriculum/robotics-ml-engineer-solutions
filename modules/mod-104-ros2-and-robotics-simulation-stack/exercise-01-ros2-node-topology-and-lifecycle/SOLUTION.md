# exercise-01: ROS 2 Node Topology and Lifecycle — Solution

> Module: `mod-104-ros2-and-robotics-simulation-stack`
> Paired learning file: `lessons/mod-104-ros2-and-robotics-simulation-stack/exercises/exercise-01-ros2-node-topology-and-lifecycle.md`
> Exercise type: design (node graph + QoS matrix + lifecycle state machine) with a small runnable reference

## 1. Solution overview

The exercise asks you to turn a vague "robot does X with cameras and an
arm" description into a **ROS 2 node graph that actually survives
production**. Three decisions dominate every real deployment and they
are what the rubric grades:

1. **Node topology.** Which nodes exist, which run inside one process
   via *composition*, which are **lifecycle-managed**, and how they are
   grouped under *executors*. Getting this wrong manifests as unused
   cores, latency spikes under load, and shutdown deadlocks.
2. **QoS matrix.** For every topic you publish or subscribe, the pair
   `(Reliability, Durability, History, Depth, Deadline, Lifespan,
   Liveliness)` must be declared. Mismatched QoS silently prevents
   subscription — DDS lets publisher and subscriber each have
   incompatible profiles and does not warn by default.
3. **Lifecycle state machine.** `managed nodes` give you deterministic
   bring-up, orderly shutdown, and the ability to pause a subsystem
   without killing it. Every node that owns a resource (camera,
   realtime controller, GPU context) must be a lifecycle node.

A fourth decision — **the middleware (RMW) choice and DDS tuning** —
appears in the rubric but is scenario-specific.

This solution walks a concrete reference scenario — a mobile
manipulator with one RGB-D camera, wheel odometry, a 6-DoF arm, and a
teleop/autonomy mux — and shows:

- the node graph (Section 2.2)
- the full QoS matrix (Section 2.3)
- the lifecycle orchestration diagram (Section 2.4)
- a minimal runnable `LifecycleNode` in Python (Section 2.5) that a
  reviewer can execute end-to-end

The scenario is intentionally small — big enough to exercise every
decision, small enough to grade in one sitting.

## 2. Implementation (worked answer)

### 2.1 Reference scenario (fixed for the rubric)

> A differential-drive mobile base with a 6-DoF arm on top.
> Sensors: wheel encoders (100 Hz), IMU (200 Hz), one RGB-D camera
> (30 Hz color + depth, 720p). Actuators: two wheel motors (500 Hz
> control loop) and a 6-DoF arm (1 kHz control loop via `ros2_control`).
> Features: Nav2 for base, MoveIt 2 for the arm, a teleop joystick,
> and an autonomy node that can request either stack. A safety monitor
> watches an e-stop topic and the controller heartbeat.

Everything below is framed against this scenario.

### 2.2 Node topology

```
ROS 2 node graph (boxes = processes; stacks inside = composable nodes).

┌─────────────────────────────── realtime_container ────────────────────────────────┐
│  (process pinned to isolated CPUs, SCHED_FIFO; MultiThreadedExecutor, callback    │
│   groups per controller; uses rclcpp, not rclpy)                                  │
│                                                                                   │
│   [controller_manager]  ──loads──►  [diff_drive_controller]  (500 Hz)             │
│                               └──►  [joint_trajectory_controller]  (1 kHz)        │
│                               └──►  [joint_state_broadcaster]      (200 Hz)       │
│                               └──►  [imu_sensor_broadcaster]       (200 Hz)       │
│                                                                                   │
│   /joint_states, /tf, /dynamic_joint_states, /odom ──► out                        │
└───────────────────────────────────────────────────────────────────────────────────┘

┌───────────── perception_container ─────────────┐  ┌──────── localisation ─────────┐
│  (composed; MultiThreadedExecutor;             │  │   [robot_localization        │
│   not realtime; may use GPU)                   │  │     ekf_node]  (lifecycle)   │
│                                                │  │                               │
│  [rgbd_camera_driver]   (lifecycle)            │  │   /odometry/filtered ──► out │
│  [image_rectify]        (intra-process)        │  └───────────────────────────────┘
│  [depth_to_pointcloud]  (intra-process)        │
│  /camera/color/image_rect, /camera/points      │
└────────────────────────────────────────────────┘

┌──────────── nav2_bringup (lifecycle) ──────────┐  ┌──── moveit2_move_group ──────┐
│  [map_server] [amcl] [controller_server]       │  │  (lifecycle-aware but not a  │
│  [planner_server] [behavior_server]            │  │   LifecycleNode itself)      │
│  [bt_navigator] [waypoint_follower]            │  │                              │
│  [velocity_smoother] [collision_monitor]       │  │  Planning scene from /tf +   │
│  All exposed via [lifecycle_manager_nav]       │  │  /joint_states; serves       │
│  with `autostart: true` and bond-timeout set.  │  │  MoveGroup.action.           │
└────────────────────────────────────────────────┘  └──────────────────────────────┘

┌── autonomy ──┐  ┌── teleop ──┐  ┌─ safety_monitor ──┐  ┌── diagnostics_agg ──┐
│ [autonomy_   │  │ [joy]      │  │ [heartbeat_       │  │ [diagnostic_        │
│  controller] │  │ [teleop_   │  │  watchdog]        │  │  aggregator]        │
│ (lifecycle)  │  │  twist_    │  │ [estop_bridge]    │  │                     │
│              │  │  joy]      │  │  — gates /cmd_vel │  │  /diagnostics_agg   │
└──────────────┘  └────────────┘  └───────────────────┘  └─────────────────────┘
```

Rationale for the groupings:

- **`realtime_container`** uses `rclcpp` only; it owns deterministic
  loops and is pinned to isolated CPUs. Everything inside is composed
  into one process so publishers/subscribers can use **intra-process
  communication** (zero-copy for `unique_ptr` messages) — crossing
  process boundaries at 1 kHz would push jitter past the controller's
  tolerance. *ros2_control* explicitly recommends running the
  `controller_manager` in-process with the controllers it manages
  (ros2_control docs — Writing a Hardware Component / Controller
  Manager). The `MultiThreadedExecutor` gives each `ros2_control`
  callback group its own thread so the arm's 1 kHz loop does not block
  on diagnostics.
- **`perception_container`** composes the driver, rectification, and
  pointcloud nodes so intra-process communication can hand off image
  messages without serialisation. The ROS 2 Composition tutorial calls
  this out as the primary motivation for component-style nodes.
- **`nav2_bringup`** is a single lifecycle-managed group because Nav2
  ships its own `lifecycle_manager` and expects to be driven as one
  unit; bringing up `amcl` before `map_server` would deadlock.
- **`moveit2_move_group`** is run as its own process because its
  OMPL/CHOMP planning pipelines can be long-running and
  compute-heavy; isolating it prevents it from stealing time from the
  controller executor.
- **Safety monitor is always its own process.** It must keep running
  when any other node crashes, and it must not share a Python GIL or
  C++ executor with a node that can block.

### 2.3 QoS matrix

Every topic published or subscribed in the graph above, with the
profile chosen. The three ROS 2–defined "well-known" profiles below
come straight from the `rclcpp::QoS` / `rclpy.qos` named presets:

- **`SensorData`**: `BEST_EFFORT`, `VOLATILE`, `KEEP_LAST`, depth 5
- **`SystemDefault`**: `RELIABLE`, `VOLATILE`, `KEEP_LAST`, depth 10
- **`Services`** (used for services/actions): `RELIABLE`, `VOLATILE`
- **`Parameters`** / **`TransientLocal`**: `RELIABLE`, `TRANSIENT_LOCAL`

| Topic | Type | Rate | Reliability | Durability | History / Depth | Deadline | Rationale |
|---|---|---|---|---|---|---|---|
| `/tf` | `tf2_msgs/TFMessage` | burst | RELIABLE | VOLATILE | KEEP_LAST / 100 | — | tf2 publishes aggressively; losing one is fine but a burst of 10+ is not |
| `/tf_static` | `tf2_msgs/TFMessage` | one-shot | RELIABLE | **TRANSIENT_LOCAL** | KEEP_LAST / 1 | — | late joiners must still receive the static frame tree |
| `/joint_states` | `sensor_msgs/JointState` | 200 Hz | RELIABLE | VOLATILE | KEEP_LAST / 10 | 20 ms | required by MoveIt and robot_state_publisher |
| `/odom` | `nav_msgs/Odometry` | 100 Hz | RELIABLE | VOLATILE | KEEP_LAST / 10 | 20 ms | consumed by ekf and Nav2 |
| `/imu/data` | `sensor_msgs/Imu` | 200 Hz | **BEST_EFFORT** | VOLATILE | KEEP_LAST / 5 | — | `SensorData` profile; losing a sample is cheaper than head-of-line blocking |
| `/odometry/filtered` | `nav_msgs/Odometry` | 50 Hz | RELIABLE | VOLATILE | KEEP_LAST / 10 | 50 ms | authoritative base pose for autonomy |
| `/camera/color/image_rect` | `sensor_msgs/Image` | 30 Hz | **BEST_EFFORT** | VOLATILE | KEEP_LAST / 1 | — | large payload; latest frame only |
| `/camera/depth/image_rect_raw` | `sensor_msgs/Image` | 30 Hz | **BEST_EFFORT** | VOLATILE | KEEP_LAST / 1 | — | same |
| `/camera/color/camera_info` | `sensor_msgs/CameraInfo` | 30 Hz | RELIABLE | **TRANSIENT_LOCAL** | KEEP_LAST / 1 | — | downstream nodes join after startup and still need intrinsics |
| `/map` | `nav_msgs/OccupancyGrid` | one-shot | RELIABLE | **TRANSIENT_LOCAL** | KEEP_LAST / 1 | — | published once by `map_server`; Nav2 subscribes with matching durability |
| `/cmd_vel` | `geometry_msgs/Twist` | 20–50 Hz | RELIABLE | VOLATILE | KEEP_LAST / 1 | 100 ms | `collision_monitor` enforces freshness via Deadline |
| `/cmd_vel_safe` | `geometry_msgs/Twist` | ≤ 50 Hz | RELIABLE | VOLATILE | KEEP_LAST / 1 | 100 ms | output of `safety_monitor` into the controller |
| `/estop` | `std_msgs/Bool` | 10 Hz heartbeat | RELIABLE | **TRANSIENT_LOCAL** | KEEP_LAST / 1 | 200 ms | late joiners must learn current state immediately; `Deadline` fires the watchdog |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | 1 Hz | RELIABLE | VOLATILE | KEEP_LAST / 10 | — | aggregated upstream |
| `/parameter_events` | `rcl_interfaces/ParameterEvent` | event | RELIABLE | VOLATILE | KEEP_LAST / 1000 | — | ROS 2 default |

Two rules that this matrix enforces:

- **Matched profiles are required for a subscription to form.**
  Publisher `BEST_EFFORT` + subscriber `RELIABLE` → no delivery
  (compatibility rule from the DDS RTPS spec; also documented in the
  ROS 2 `About QoS` concepts page). The matrix therefore pins both
  sides.
- **Durability for any topic that late joiners depend on.** `TF static`,
  camera intrinsics, map, and e-stop all use `TRANSIENT_LOCAL` so a
  node starting after the publisher still gets the latched value.

### 2.4 Lifecycle state machine and bring-up order

Every resource-owning node is a `LifecycleNode`. The ROS 2 managed-node
state machine has four **primary states** and six **transition
states** (`configuring`, `activating`, `deactivating`, `cleaningUp`,
`shuttingDown`, `errorProcessing`) — see
<https://design.ros2.org/articles/node_lifecycle.html>.

```
                 create (constructor)
                      │
                      ▼
               ┌─────────────┐    configure()        ┌─────────────┐
               │ UNCONFIGURED│ ────────────────────► │   INACTIVE  │
               │             │ ◄──────────────────── │             │
               └─────────────┘     cleanup()         └─────────────┘
                   ▲   ▲                              │   ▲
                   │   │  shutdown()      activate()  │   │  deactivate()
                   │   │                              ▼   │
                   │   │                        ┌─────────────┐
                   │   └──────── shutdown() ────│    ACTIVE   │
                   │                            └─────────────┘
                   │                                   │
                   └───────── shutdown() ──────────────┘
                                   │
                                   ▼
                              ┌─────────────┐
                              │  FINALIZED  │
                              └─────────────┘
```

Transitions you must implement in the solution:

- `on_configure(...)`: load parameters, open hardware handles, create
  publishers/subscribers/clients. **No callbacks fire yet.**
- `on_activate(...)`: call `publisher->on_activate()` on every
  `LifecyclePublisher` so it starts actually publishing; start any
  timers.
- `on_deactivate(...)`: stop timers; deactivate lifecycle publishers;
  release *compute* resources but keep hardware handles.
- `on_cleanup(...)`: release hardware; delete publishers/subscribers.
  Back to `UNCONFIGURED`, as if the node had just constructed.
- `on_shutdown(...)`: idempotent; may be entered from any state.
- `on_error(...)`: return `SUCCESS` to go back to `UNCONFIGURED`,
  `FAILURE` to go to `FINALIZED`.

#### Bring-up order (what the lifecycle manager must do)

```
0. Bring up realtime_container  →  controller_manager loads controllers
                                   (joint_state_broadcaster CONFIGURE+ACTIVATE)
1. Bring up robot_state_publisher  (regular node, publishes /tf from /joint_states)
2. CONFIGURE ekf_node
3. CONFIGURE rgbd_camera_driver
4. ACTIVATE  rgbd_camera_driver   (camera starts streaming)
5. ACTIVATE  ekf_node
6. Nav2 lifecycle_manager:
     CONFIGURE map_server → amcl → controller_server → planner_server →
               behavior_server → bt_navigator → waypoint_follower →
               velocity_smoother → collision_monitor
     ACTIVATE  (same order)
7. ACTIVATE  autonomy_controller   (last — it issues goals to the stacks above)

Teardown is strict reverse order. The lifecycle_manager must wait for each
transition to report SUCCESS before issuing the next; its bond-timeout kills
any node that fails to report within N seconds and triggers reverse-order
cleanup.
```

This ordering is what Nav2's `lifecycle_manager_navigation.yaml`
encodes; copy its pattern rather than inventing one.

### 2.5 Reference `LifecycleNode` (runnable)

A minimal Python node that owns a (fake) hardware handle and
implements all five transitions. The point is to show the shape — a
real driver fills in the transitions.

File: `fake_sensor_lifecycle.py`

```python
"""Minimal LifecycleNode in rclpy.

Run:
  ros2 run <your_pkg> fake_sensor_lifecycle
  # then in another shell:
  ros2 lifecycle set /fake_sensor configure
  ros2 lifecycle set /fake_sensor activate
  ros2 lifecycle set /fake_sensor deactivate
  ros2 lifecycle set /fake_sensor cleanup
"""

import rclpy
from rclpy.lifecycle import LifecycleNode, State, TransitionCallbackReturn
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from std_msgs.msg import Float32


SENSOR_QOS = QoSProfile(
    depth=5,
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
)


class FakeSensor(LifecycleNode):
    def __init__(self):
        super().__init__("fake_sensor")
        self.declare_parameter("rate_hz", 100.0)
        self._pub = None
        self._timer = None
        self._handle = None  # stand-in for a hardware handle

    # ---- transitions ----------------------------------------------------

    def on_configure(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("configuring")
        # Resources allocated here, callbacks NOT yet live.
        self._handle = _open_fake_hardware()
        self._pub = self.create_lifecycle_publisher(
            Float32, "~/value", SENSOR_QOS
        )
        return TransitionCallbackReturn.SUCCESS

    def on_activate(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("activating")
        super().on_activate(state)   # activates lifecycle publishers
        period = 1.0 / float(self.get_parameter("rate_hz").value)
        self._timer = self.create_timer(period, self._tick)
        return TransitionCallbackReturn.SUCCESS

    def on_deactivate(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("deactivating")
        if self._timer is not None:
            self._timer.cancel()
            self.destroy_timer(self._timer)
            self._timer = None
        super().on_deactivate(state)   # deactivates lifecycle publishers
        return TransitionCallbackReturn.SUCCESS

    def on_cleanup(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("cleaning up")
        if self._pub is not None:
            self.destroy_publisher(self._pub)
            self._pub = None
        _close_fake_hardware(self._handle)
        self._handle = None
        return TransitionCallbackReturn.SUCCESS

    def on_shutdown(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().info("shutdown")
        # Idempotent: may arrive from any state.
        if self._timer is not None:
            self._timer.cancel()
        if self._pub is not None:
            self.destroy_publisher(self._pub)
        if self._handle is not None:
            _close_fake_hardware(self._handle)
        return TransitionCallbackReturn.SUCCESS

    def on_error(self, state: State) -> TransitionCallbackReturn:
        self.get_logger().error("entering error state")
        return TransitionCallbackReturn.SUCCESS  # -> UNCONFIGURED

    # ---- callbacks ------------------------------------------------------

    def _tick(self):
        # Only runs while ACTIVE.
        msg = Float32()
        msg.data = _read_fake_hardware(self._handle)
        self._pub.publish(msg)


def _open_fake_hardware():
    return {"opened": True, "ticks": 0}


def _close_fake_hardware(h):
    if h is not None:
        h["opened"] = False


def _read_fake_hardware(h):
    h["ticks"] += 1
    return float(h["ticks"])


def main():
    rclpy.init()
    node = FakeSensor()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
```

Key points the rubric looks for:

- Uses `create_lifecycle_publisher`, not `create_publisher` — otherwise
  the publisher is always live and the transition is a lie.
- Calls `super().on_activate(state)` / `super().on_deactivate(state)` so
  the lifecycle publishers are activated/deactivated.
- Allocates hardware in `on_configure`, not `__init__` — construction
  happens for every lifecycle node at process start regardless of
  bring-up order.
- `on_shutdown` is **idempotent**; it may be reached from any state.
- Timer is created in `on_activate` and destroyed in `on_deactivate` so
  no callbacks fire in `INACTIVE`.

### 2.6 Executor choice (per process)

| Process | Executor | Why |
|---|---|---|
| `realtime_container` | `MultiThreadedExecutor` with explicit `callback_groups` (`MutuallyExclusive` per controller, `Reentrant` for diagnostics) | `ros2_control` controllers must not block on each other |
| `perception_container` | `MultiThreadedExecutor` | image rectification and pointcloud can run in parallel |
| `nav2` nodes | `SingleThreadedExecutor` per node (Nav2 default) | Behavior-tree control-flow is simpler with single-threaded nodes; Nav2 handles parallelism across nodes |
| `move_group` | `SingleThreadedExecutor` | long-running planners; isolation matters more than internal parallelism |
| Python lifecycle nodes | `SingleThreadedExecutor` | GIL makes multi-threaded Python executors a usually-net-negative |

The ROS 2 Executors design article
(<https://design.ros2.org/articles/executor.html>) is the normative
reference for callback-group semantics.

### 2.7 RMW / middleware notes (brief)

- **rmw_fastrtps_cpp (default on Humble/Iron).** Needs
  `FASTRTPS_DEFAULT_PROFILES_FILE` for anything beyond localhost;
  tune participants and discovery.
- **rmw_cyclonedds_cpp.** Lower latency and more predictable, favoured
  in autonomy teams. On the same scenario it is usually the choice for
  the realtime container.
- **DDS discovery server.** For any system bigger than a laptop
  (multiple hosts, Wi-Fi, > ~20 nodes), run a discovery server to
  keep multicast traffic bounded.

Do not specify an RMW until you have a reason; call the choice out
explicitly in the submission so the reviewer can evaluate it.

## 3. Validation steps

1. **Node graph is drawable with `ros2 node list` and `rqt_graph`.**
   After `ros2 launch` every node in Section 2.2 appears; no
   orphaned nodes and no duplicates.
2. **QoS matches both sides.** Pick any topic from Section 2.3 and
   run `ros2 topic info -v /topic`. Reliability, Durability, and
   History on publisher and subscriber must match. A mismatch is a
   hard bug.
3. **`tf_static` latched.** Start a late subscriber after
   `robot_state_publisher` has already published and confirm it
   receives the static transforms immediately.
4. **Lifecycle transitions.** For each lifecycle node, run
   `ros2 lifecycle set /<node> configure` then `activate`, then
   `deactivate`, then `cleanup`. Each returns `Transitioning
   successful`. `ros2 lifecycle get` shows the expected state at every
   step.
5. **Deadline enforcement on `/estop`.** Kill the e-stop publisher;
   `safety_monitor` must latch `/cmd_vel_safe` to zero within one
   deadline period (200 ms in the matrix).
6. **Executor isolation.** Inject a `sleep(0.5)` into one controller
   callback and confirm the other controller's loop rate on
   `/joint_states` does not drop. If it does, the callback groups or
   executor choice is wrong.
7. **Intra-process communication is on.** `ros2 run rqt_graph` →
   "Statistics" or `ros2 topic hz` run outside vs inside the container
   differ by zero copies for `unique_ptr` messages. Easiest objective
   check: `grep "intraprocess_communication:" <launch config>` is
   `true`.
8. **Nav2 and MoveIt 2 bring-up is a single `ros2 launch` with
   `autostart: true`.** No manual lifecycle commands needed; a reboot
   brings the stack back to `ACTIVE` with no human in the loop.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Node topology with composition decisions justified | Flat node list, no process grouping | Groups drawn but justification missing | Containers + composition + per-process executor choice justified |
| Lifecycle nodes used for every resource-owning node | No lifecycle usage | Some drivers lifecycle-managed | Every hardware/GPU/realtime owner is a `LifecycleNode`; others explicitly not |
| QoS matrix is complete and matched | Default QoS everywhere | Matrix exists but some rows missing `TRANSIENT_LOCAL` for late-joiner topics | Every topic listed with the five dimensions and rationale per row |
| `tf_static`, `/map`, `/camera_info`, `/estop` use `TRANSIENT_LOCAL` | None latched | Some latched | All four latched, late-joiner tested |
| Bring-up order documented, enforced by a lifecycle manager | Manual `ros2 lifecycle set` chain | Order documented, no enforcer | `lifecycle_manager` with bond-timeout + strict reverse teardown |
| Executor / callback-group choices per process | Not stated | Stated but not justified against blocking risk | Per-process executor + callback-group plan that defends realtime loops |
| Safety monitor is its own process and gates `/cmd_vel` | No gating | Gating exists but shares process with Nav2 | Dedicated process; `/cmd_vel_safe` output; Deadline on `/estop` enforced |
| Reference lifecycle node runnable and passes all five transitions | Does not build | Builds but `on_activate` does not activate publishers | All transitions implemented, idempotent `on_shutdown`, uses `create_lifecycle_publisher` |

**Pass threshold:** 12 / 16, and **no 0** on the QoS, lifecycle, or
safety-monitor rows — those three are the structural correctness
anchors.

## 5. Common mistakes

- **Mismatched QoS silently drops the connection.** Publisher
  `BEST_EFFORT`, subscriber `RELIABLE`: DDS considers these incompatible
  and does not form the match. `ros2 topic hz` is zero and nothing
  logs. Always `ros2 topic info -v` both sides before assuming the
  message is lost "somewhere".
- **Forgetting `TRANSIENT_LOCAL`** for `tf_static`, `camera_info`,
  `map`, and e-stop. Late joiners never see the latched state;
  subsystems come up wrong on restart but work from a clean boot, so
  the bug hides.
- **Using `create_publisher` inside a `LifecycleNode`.** The publisher
  is live from construction; the lifecycle transition is cosmetic. Use
  `create_lifecycle_publisher`.
- **Allocating hardware in `__init__`.** Breaks the whole point of
  lifecycle: no graceful retry on failure, no `cleanup` path. Open
  hardware in `on_configure`.
- **`MultiThreadedExecutor` in `rclpy` without understanding the GIL.**
  Python threads do not parallelise CPU work; a multi-threaded
  Python executor usually just adds context-switch overhead and lock
  contention. Use `MultiThreadedExecutor` in Python only when the
  bottleneck is I/O.
- **Running `move_group`, Nav2, and controllers in one container.** A
  single long planner call blocks the controller's executor and the
  robot jitters or faults. Separate processes.
- **Skipping the `lifecycle_manager`.** Manual `ros2 lifecycle set`
  chains work on the bench and fall over on reboot. Use Nav2's
  pattern: `lifecycle_manager` with ordered node lists and
  `bond_timeout`.
- **Nav2 `autostart: true` + a lifecycle node without `on_activate`
  implemented.** The bringup times out at the first
  `activate` and the stack sits in `UNCONFIGURED` forever.
- **ROS 1-style "rosparam dump".** Parameters in ROS 2 belong to a
  node; declare them with `declare_parameter` and consume them via
  `on_parameter_event` or parameter callbacks, not via globals.
- **Publishing on `/tf` from more than one source without namespaces.**
  tf2 does not de-duplicate conflicting parents; two publishers of the
  same edge make localisation and MoveIt see different trees. Pick one
  publisher per edge.
- **Using `BEST_EFFORT` on `/joint_states`.** It is the one sensor-like
  topic that MoveIt and `robot_state_publisher` need to be reliable;
  dropped samples cause tf gaps.

## 6. References

- **ROS 2 Managed Nodes design article.** Normative definition of the
  lifecycle state machine and its transitions.
  <https://design.ros2.org/articles/node_lifecycle.html>
- **ROS 2 Executors design article.** Callback-group semantics, the
  single- vs multi-threaded executor contract.
  <https://design.ros2.org/articles/executor.html>
- **ROS 2 About QoS concepts.** The seven QoS policies and the
  compatibility rules between publisher and subscriber.
  <https://docs.ros.org/en/humble/Concepts/Intermediate/About-Quality-of-Service-Settings.html>
- **ROS 2 Composition tutorial.** Rationale for running components in
  one process and the intra-process communication path.
  <https://docs.ros.org/en/humble/Tutorials/Intermediate/Composition.html>
- **Nav2 lifecycle manager.** Reference implementation of the
  bring-up pattern used in Section 2.4.
  <https://docs.nav2.org/configuration/packages/configuring-lifecycle.html>
- **MoveIt 2 concepts — move_group.** Architecture reference for the
  `move_group` process in the topology.
  <https://moveit.picknik.ai/main/doc/concepts/move_group.html>
- **ros2_control framework.** `controller_manager` lifecycle, realtime
  threading, and composition recommendations.
  <https://control.ros.org/humble/doc/getting_started/getting_started.html>
- **NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Manage*
  function.** The whole exercise is an exercise in *managing* a
  robotic system: explicit QoS matrix, explicit bring-up order,
  explicit safety-monitor isolation, each of which maps to the Manage
  function's "mapped risks are managed" outcome.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML09 "Output Integrity".** The safety-monitor
  gating of `/cmd_vel` is the robotics counterpart to output-integrity
  controls in the OWASP list — a downstream actuator must trust the
  output only when the upstream stack is live.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Impact: System Misuse / Physical Effects.** Provides
  the threat vocabulary for why the e-stop deadline is a *security*
  control, not only a safety one.
  <https://atlas.mitre.org/>
