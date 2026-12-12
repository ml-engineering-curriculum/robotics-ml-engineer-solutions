# exercise-02: MoveIt 2 and Nav2 Integration Drill — Solution

> Module: `mod-104-ros2-and-robotics-simulation-stack`
> Paired learning file: `lessons/mod-104-ros2-and-robotics-simulation-stack/exercises/exercise-02-moveit2-and-nav2-integration-drill.md`
> Exercise type: integration drill (behavior-tree + launch + runnable Python client)

## 1. Solution overview

The drill asks you to connect the two ROS 2 reference stacks — **Nav2**
for the mobile base and **MoveIt 2** for the arm — into one coordinated
mobile-manipulation pipeline. The stacks are built by different teams,
use different behavior-tree runtimes, and expose different action
interfaces. The integration failures that this exercise targets are
almost all at the *handoff* — not inside either stack.

The reference task used throughout this solution is:

> **"Drive to a shelf pose, then pick a bottle from the shelf, then drive
> to a drop pose, then place the bottle."**

The deliverables the rubric grades are:

1. **A TF tree and frame contract** that works for both stacks at
   once. Both stacks assume `map → odom → base_link` and both publish
   to `/tf`; MoveIt 2 additionally needs the arm chain rooted at
   `base_link`.
2. **An orchestrator**, implemented either as a top-level ROS 2 node
   or as a behavior tree, that calls `NavigateToPose` and `MoveGroup`
   in sequence with clean failure handling. This solution uses a
   behavior tree because it is the idiom both stacks use internally
   and it keeps retries and timeouts declarative.
3. **Coupled motion rules.** The base must be stationary while the
   arm is moving, and the arm must be in a drive-safe tucked
   configuration while the base is moving. A single contract on
   `/cmd_vel` and on a `arm_tucked` latched topic enforces this.
4. **Scene synchronisation.** Nav2's global/local costmaps and
   MoveIt's planning scene must each receive the same map / obstacle
   updates. The arm is on a moving base, so MoveIt's planning scene
   must treat the base and obstacles around it correctly.
5. **Runnable artifacts.** A launch file, a BT XML, and a Python
   orchestration client that drives the whole task end-to-end.

The two normative references for this exercise are:

- Nav2 documentation (behavior trees, `nav2_bringup`, lifecycle)
- MoveIt 2 documentation (`move_group`, `MoveGroupInterface`,
  `MoveItCpp`, `PlanningScene`)

## 2. Implementation (worked answer)

### 2.1 Frame contract and TF tree

Both stacks use REP-105 frame conventions
(<https://www.ros.org/reps/rep-0105.html>). The tree is:

```
map
 └── odom                                   (published by robot_localization or ekf)
      └── base_link                         (odometry child)
           ├── laser_frame                  (from URDF static TF)
           ├── camera_link                  (from URDF static TF)
           └── arm_base_link
                └── link_1 … link_6
                     └── tool0 / eef_link   (MoveIt's end-effector frame)
```

Who publishes what:

- `map → odom` — **AMCL** (Nav2) or **slam_toolbox** (if localising
  online).
- `odom → base_link` — the wheel odometry node (`diff_drive_controller`
  from ros2_control or a driver-specific equivalent).
- `base_link → arm_base_link` — **static TF** from the URDF via
  `robot_state_publisher`.
- `arm_base_link → link_N … tool0` — **robot_state_publisher**, driven
  by `/joint_states`.

Two things that break naive integrations:

- **Two publishers for the same edge.** If AMCL and `slam_toolbox` are
  both running and both publish `map → odom`, tf2 does not warn — it
  picks whichever is latest. Pick one.
- **MoveIt 2's planning frame vs Nav2's planning frame.** MoveIt plans
  in a *fixed* frame defined in its config (often `base_link` or
  `arm_base_link`); Nav2 plans in `map`. Moving the base while an arm
  plan is executing invalidates the MoveIt trajectory. The orchestrator
  in Section 2.4 serialises the two phases so they never overlap.

### 2.2 Coupled motion contract

A single latched boolean topic and one safety check turn two
independent stacks into one safe coordinated system.

| Topic | Type | QoS | Purpose |
|---|---|---|---|
| `/arm_tucked` | `std_msgs/Bool` | `RELIABLE`, `TRANSIENT_LOCAL`, depth 1 | `true` iff the arm is in the drive-safe home configuration |
| `/base_moving` | `std_msgs/Bool` | `RELIABLE`, `TRANSIENT_LOCAL`, depth 1 | `true` iff Nav2 currently has an active goal (orchestrator publishes it) |
| `/cmd_vel_gated` | `geometry_msgs/Twist` | `RELIABLE`, VOLATILE, depth 1 | Output of the gate — fed to the controller |

The gate rule, inside a tiny `coupling_gate` node:

```python
# Pseudocode of the gate (real implementation in Section 2.4.4).
if arm_tucked and not arm_moving:
    publish /cmd_vel_gated = /cmd_vel from Nav2
else:
    publish /cmd_vel_gated = Twist(0)      # hard brake
```

The MoveIt side has a symmetric rule: the orchestrator does not send
a `MoveGroup` goal while `/base_moving` is `true`, and the MoveIt
planning scene is set to treat the base footprint as a static
collision object at the current pose.

### 2.3 Scene / costmap synchronisation

- **Nav2 costmaps** are built from laser + depth (configured via
  `local_costmap/plugins` in `nav2_params.yaml`). Nothing to share
  with MoveIt.
- **MoveIt 2 planning scene.** Add two kinds of objects:
  1. The **mobile base footprint** as a static box attached to
     `base_link` (so arm plans do not go through the base).
  2. The **current environment** as a `PlanningSceneWorld`. For the
     pick-and-place scenario, push one `CollisionObject` for the
     shelf and one for the drop surface — their poses come from an
     a-priori map, not perception.
- **Octomap mode** is the "treat everything the depth camera sees as
  possibly-occupied" variant. Useful for clutter, costs CPU; call it
  out as a knob but do not enable it by default in the drill.

### 2.4 The orchestrator

Two valid implementations: a top-level Python node using
`ActionClient` or a BehaviorTree.CPP tree run by Nav2's
`bt_navigator` with custom nodes. The BT is the canonical answer; the
Python node is included for readers who want a bar-low reference.

#### 2.4.1 Behavior-tree XML (canonical)

File: `mobile_manipulation.xml`

```xml
<root main_tree_to_execute="MainTree">
  <BehaviorTree ID="MainTree">
    <Sequence name="PickAndPlace">
      <!-- Preflight: arm is tucked. -->
      <RetryUntilSuccessful num_attempts="3">
        <TuckArm server_name="move_group" named_target="home"/>
      </RetryUntilSuccessful>

      <!-- Drive to shelf. -->
      <SetBlackboard output_key="pose" value="{shelf_pose}"/>
      <PipelineSequence>
        <PublishBool topic="/base_moving" value="true" latch="true"/>
        <NavigateToPose goal="{pose}" server_name="navigate_to_pose"
                        server_timeout="60000"/>
        <PublishBool topic="/base_moving" value="false" latch="true"/>
      </PipelineSequence>

      <!-- Pick. -->
      <MoveToPrePick server_name="move_group" named_target="shelf_prepick"/>
      <MoveLinearCartesian  server_name="move_group" axis="x" distance="0.20"/>
      <GripperCommand       server_name="gripper_cmd" position="0.0" effort="20"/>
      <AttachObject         link="tool0" object_id="bottle"/>
      <MoveLinearCartesian  server_name="move_group" axis="x" distance="-0.20"/>
      <TuckArm              server_name="move_group" named_target="home"/>

      <!-- Drive to drop pose. -->
      <SetBlackboard output_key="pose" value="{drop_pose}"/>
      <PipelineSequence>
        <PublishBool topic="/base_moving" value="true" latch="true"/>
        <NavigateToPose goal="{pose}" server_name="navigate_to_pose"
                        server_timeout="60000"/>
        <PublishBool topic="/base_moving" value="false" latch="true"/>
      </PipelineSequence>

      <!-- Place. -->
      <MoveToPrePick       server_name="move_group" named_target="drop_prepick"/>
      <MoveLinearCartesian server_name="move_group" axis="z" distance="-0.10"/>
      <GripperCommand      server_name="gripper_cmd" position="0.08" effort="0"/>
      <DetachObject        object_id="bottle"/>
      <MoveLinearCartesian server_name="move_group" axis="z" distance="0.10"/>
      <TuckArm             server_name="move_group" named_target="home"/>
    </Sequence>
  </BehaviorTree>
</root>
```

Points the rubric looks for:

- **The arm is always tucked before the base moves** (first `TuckArm`
  and the `TuckArm` after each manipulation step).
- **`PipelineSequence`** around `NavigateToPose` because it must latch
  `/base_moving=true` before the goal is sent and reset it after —
  independent of whether navigation succeeded (handled by cancel/abort
  paths not shown here for brevity; the BT must set `/base_moving=false`
  on failure too).
- **`AttachObject` / `DetachObject`** on the MoveIt planning scene so
  the planner accounts for the bottle while it is in the gripper.
- **`RetryUntilSuccessful`** on the initial tuck — the single most
  common bring-up failure.

The behavior-tree nodes `NavigateToPose` and the `move_group` action
wrappers are standard Nav2 / MoveIt BT nodes; `TuckArm`,
`MoveToPrePick`, `MoveLinearCartesian`, `GripperCommand`,
`PublishBool`, `AttachObject`, `DetachObject` are custom BT nodes you
provide. A minimal implementation of `PublishBool` and `TuckArm` is
shown below.

#### 2.4.2 Custom BT node — `PublishBool`

```cpp
// publish_bool.hpp
#include "behaviortree_cpp_v3/action_node.h"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

class PublishBool : public BT::SyncActionNode
{
public:
  PublishBool(const std::string & name, const BT::NodeConfiguration & cfg)
  : BT::SyncActionNode(name, cfg)
  {
    node_ = rclcpp::Node::make_shared("bt_publish_bool");
  }

  static BT::PortsList providedPorts()
  {
    return { BT::InputPort<std::string>("topic"),
             BT::InputPort<bool>("value"),
             BT::InputPort<bool>("latch") };
  }

  BT::NodeStatus tick() override
  {
    auto topic = getInput<std::string>("topic").value();
    auto value = getInput<bool>("value").value();
    auto latch = getInput<bool>("latch").value_or(true);

    rclcpp::QoS qos(1);
    qos.reliable();
    if (latch) qos.transient_local();

    auto pub = node_->create_publisher<std_msgs::msg::Bool>(topic, qos);
    std_msgs::msg::Bool msg;
    msg.data = value;
    pub->publish(msg);
    rclcpp::spin_some(node_);
    return BT::NodeStatus::SUCCESS;
  }

private:
  rclcpp::Node::SharedPtr node_;
};
```

#### 2.4.3 Custom BT node — `TuckArm`

Wraps a `MoveGroup` goal with `named_target="home"`. The implementation
is a thin `BT::StatefulActionNode` around `moveit::planning_interface::MoveGroupInterface::setNamedTarget()`
and `move_group`. See the MoveIt 2 tutorials for the full idiom.

#### 2.4.4 Coupling-gate node

A standalone ROS 2 node (own process) that subscribes to
`/cmd_vel`, `/arm_tucked`, and the MoveIt execution state and
republishes `/cmd_vel_gated`. Code in Python for brevity:

```python
"""coupling_gate.py — enforces the 'arm tucked while base moves' rule.

Subscribes: /cmd_vel, /arm_tucked, /move_group/execute_trajectory/_action/status
Publishes:  /cmd_vel_gated
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy
from action_msgs.msg import GoalStatus, GoalStatusArray
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool


LATCHED = QoSProfile(
    depth=1,
    reliability=QoSReliabilityPolicy.RELIABLE,
    durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
)


class CouplingGate(Node):
    def __init__(self) -> None:
        super().__init__("coupling_gate")
        self._tucked = False
        self._arm_moving = False
        self.create_subscription(Bool, "/arm_tucked", self._on_tucked, LATCHED)
        self.create_subscription(
            GoalStatusArray,
            "/move_group/execute_trajectory/_action/status",
            self._on_arm_status,
            10,
        )
        self.create_subscription(Twist, "/cmd_vel", self._on_cmd, 10)
        self._pub = self.create_publisher(Twist, "/cmd_vel_gated", 10)

    def _on_tucked(self, msg: Bool) -> None:
        self._tucked = msg.data

    def _on_arm_status(self, msg: GoalStatusArray) -> None:
        active = [GoalStatus.STATUS_ACCEPTED, GoalStatus.STATUS_EXECUTING]
        self._arm_moving = any(s.status in active for s in msg.status_list)

    def _on_cmd(self, msg: Twist) -> None:
        if self._tucked and not self._arm_moving:
            self._pub.publish(msg)
        else:
            self._pub.publish(Twist())   # all-zero stop


def main() -> None:
    rclpy.init()
    rclpy.spin(CouplingGate())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
```

Two non-obvious points the rubric looks for:

- The gate is a **separate process**, outside the realtime container
  and outside Nav2's process. If it crashes, Nav2 still has a sane
  `/cmd_vel` output — the controller just stops receiving the gated
  version and falls back to its own deadline-fail-safe (Section 2.6).
- `/arm_tucked` uses `TRANSIENT_LOCAL` so the gate sees the correct
  value on startup even if the arm is already tucked.

#### 2.4.5 Pure-Python orchestration client (alternative to BT)

For teams that do not want to maintain a BT runtime for the top-level
task:

```python
"""mobile_manipulation_client.py — top-level Python orchestrator."""

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from nav2_msgs.action import NavigateToPose
from moveit_msgs.action import MoveGroup   # or use MoveItPy


class Orchestrator(Node):
    def __init__(self) -> None:
        super().__init__("orchestrator")
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.move = ActionClient(self, MoveGroup, "move_action")

    def go_to(self, pose: PoseStamped) -> bool:
        self.nav.wait_for_server()
        goal = NavigateToPose.Goal()
        goal.pose = pose
        fut = self.nav.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, fut)
        handle = fut.result()
        if not handle.accepted:
            return False
        result_fut = handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_fut)
        return result_fut.result().result.error_code.value == 0
```

The BT version remains the canonical answer; this exists so a solution
is still complete if BT tooling is not available in the reviewer's
environment.

### 2.5 Launch file skeleton (top-level)

```python
# mobile_manipulation_bringup.launch.py
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description() -> LaunchDescription:
    return LaunchDescription([
        IncludeLaunchDescription(PythonLaunchDescriptionSource([
            FindPackageShare("your_robot_bringup"), "/launch/robot.launch.py",
        ])),
        IncludeLaunchDescription(PythonLaunchDescriptionSource([
            FindPackageShare("nav2_bringup"), "/launch/bringup_launch.py",
        ])),
        IncludeLaunchDescription(PythonLaunchDescriptionSource([
            FindPackageShare("your_robot_moveit_config"),
            "/launch/move_group.launch.py",
        ])),
        Node(package="your_bt_pkg", executable="mobile_manipulation_bt",
             name="orchestrator", output="screen",
             parameters=[{"bt_xml_path":
                 FindPackageShare("your_bt_pkg").find("your_bt_pkg")
                 + "/bts/mobile_manipulation.xml"}]),
        Node(package="your_safety_pkg", executable="coupling_gate",
             name="coupling_gate", output="screen"),
    ])
```

### 2.6 Failure-handling contract

Every real integration adds these — the rubric grades them explicitly:

| Failure | Who detects | What happens |
|---|---|---|
| Nav2 goal timeout | BT via `server_timeout` | Reset `/base_moving=false`; retry up to N times; escalate to `recovery_behavior_server` on the Nav2 side |
| `move_group` planning failure | BT `MoveGroup` wrapper returns FAILURE | Fall back to `MoveLinearCartesian` tuck; abort the top-level sequence; return the robot to a safe pose |
| Bottle not grasped (force < threshold after close) | Grasp-verify BT node | Detach object from planning scene, retry prepick |
| `/estop` latched | safety monitor (separate node, Exercise 01) | Gate zeroes `/cmd_vel_gated`; MoveIt execution is aborted via `/execute_trajectory/_action/cancel_all_goals` |
| Gate crash | Controller | Controller must be configured with a `cmd_vel` deadline; it zero-outputs if `/cmd_vel_gated` goes stale |

The `deadline` on `/cmd_vel_gated` is required at the controller side —
do not rely on the gate being the only enforcement.

## 3. Validation steps

1. **Static TF forest.** `ros2 run tf2_tools view_frames` produces a
   PDF with exactly one tree rooted at `map`. Two trees means two
   publishers of the same edge or a missing static TF.
2. **AMCL and `move_group` agree on the base pose.** `ros2 topic
   echo /amcl_pose` and the MoveIt planning scene's robot state agree
   within sensor noise.
3. **Nav2 reaches the shelf pose.** Send a `NavigateToPose` goal
   directly with `ros2 action send_goal /navigate_to_pose
   nav2_msgs/action/NavigateToPose "{pose: ...}"` and confirm
   completion.
4. **MoveIt plans a pick in isolation.** With the base stationary,
   execute the `shelf_prepick → linear_in → close → linear_out → home`
   sequence from `rviz2`'s MoveIt motion-planning plugin.
5. **BT drives both.** Run the top-level launch and the BT must
   complete the full `drive → pick → drive → place` task without
   human intervention.
6. **Gate enforcement.** Publish `/arm_tucked=false` manually; confirm
   `/cmd_vel_gated` goes to zero no matter what Nav2 outputs on
   `/cmd_vel`. Set it back to `true` and the base can drive again.
7. **Negative: send MoveGroup goal while `/base_moving=true`.**
   Orchestrator refuses. If it does not, the BT is missing the guard.
8. **Deadline fail-safe.** Kill the gate process while Nav2 is
   driving. The controller stops within one deadline period.
9. **Planning-scene attach.** After `AttachObject bottle`, `ros2
   service call /get_planning_scene` shows `bottle` attached to
   `tool0`. After `DetachObject`, it is back in the world.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Frame tree is single-rooted at `map` with REP-105 names | Multiple roots or non-standard names | Single root but a non-standard intermediate | Single root, REP-105 names, one publisher per edge |
| Coupled-motion contract (arm tucked while base moves) | None | Enforced only on the BT side | BT guard + separate `coupling_gate` node + controller deadline |
| Orchestrator sequences Nav2 → pick → Nav2 → place | Monolithic script that does not retry | BT or Python with happy-path only | BT with explicit retries, cancels, and failure branches |
| Planning scene has base footprint + attach/detach grasped object | Neither | One of the two | Both, verified by `/get_planning_scene` |
| Failure-handling table implemented | Not addressed | Only timeout handled | Timeout, planning fail, grasp fail, e-stop, gate crash each have a documented and tested response |
| Launch file brings up both stacks + orchestrator + gate | Manual multi-shell bringup | Single launch but gate missing | Single `ros2 launch`, lifecycle-aware, deterministic |
| `/cmd_vel_gated` deadline enforced at controller side | None | Deadline declared but not acted on | Declared and controller zero-outputs on deadline miss |
| End-to-end task completes in simulation | Does not run | Drives OR picks but not both | Full drive → pick → drive → place completes repeatedly |

**Pass threshold:** 12 / 16, **no 0** on the coupled-motion contract,
planning-scene, or end-to-end rows.

## 5. Common mistakes

- **Letting the base move while the arm is reaching.** Gravity and
  inertia alone will deposit your bottle on the floor. The BT and the
  gate must both enforce the "arm tucked while driving" rule.
- **Two publishers of `map → odom`.** AMCL *and* `slam_toolbox` both
  running, or Nav2 on top of a visual-odom node that itself publishes
  `map → odom`. Pick one; disable the other.
- **Planning-scene drift.** Forgetting to `AttachObject` on grasp
  makes MoveIt plan straight through the bottle it is holding. Always
  attach on grasp and detach on release.
- **Forgetting the base footprint as a collision object.** Arm plans
  go through the robot's own torso. Add a static `CollisionObject` on
  `base_link`.
- **MoveIt `fixed_frame` set to `map` on a moving base.** Plans
  computed in `map` become invalid as the base moves. Pin the planning
  frame to `base_link` (or `arm_base_link`) so the plan is expressed
  in the base-relative frame.
- **Blocking the BT thread with `rclpy.spin_until_future_complete`.**
  BT nodes must return control to the tree between ticks; use
  `StatefulActionNode` with `onStart` / `onRunning` / `onHalted`.
- **Lifecycle not configured.** Nav2's bringup times out at the first
  `activate` because a custom lifecycle node has no `on_activate`.
  Run the `lifecycle_manager`'s diagnostics first.
- **Using `BEST_EFFORT` for `/cmd_vel` or `/cmd_vel_gated`.** Dropped
  Twists cause the base to glitch. Keep both `RELIABLE`.
- **Sending a `MoveGroup` goal with the start state unset.** MoveIt 2
  defaults to the current `/joint_states` but if `/joint_states` is
  stale the plan is wrong. Set `start_state_in_current_state_updater`
  true in the MoveIt config.
- **Ignoring `recovery_behavior_server`.** Nav2 has a recovery stack
  for stuck poses; disabling it makes the BT try to recover itself and
  hit edge cases Nav2 already handles.
- **One process for everything.** `move_group`, Nav2, controller, and
  BT in one process make a planner blockage cascade into a drive
  fault. Keep processes separated as in the launch file.

## 6. References

- **Nav2 documentation.** Behavior trees, lifecycle, costmap and
  recovery server reference.
  <https://docs.nav2.org/>
- **MoveIt 2 documentation.** `move_group`, `MoveGroupInterface`,
  `PlanningScene` concepts.
  <https://moveit.picknik.ai/main/doc/>
- **MoveIt 2 BT integration (Pilz, MoveIt Pro) overview.** Idioms for
  wrapping `move_group` as behavior-tree nodes.
  <https://moveit.picknik.ai/main/doc/concepts/behavior_trees.html>
- **REP-105 — Coordinate Frames for Mobile Platforms.** Normative
  frame names (`map`, `odom`, `base_link`).
  <https://www.ros.org/reps/rep-0105.html>
- **REP-120 / REP-144 / REP-003 series for naming conventions.**
  Supporting conventions for frames and package naming.
  <https://www.ros.org/reps/>
- **BehaviorTree.CPP v3 documentation.** The runtime both Nav2 and
  MoveIt 2 use for BT execution.
  <https://www.behaviortree.dev/>
- **ros2_control framework.** Deadline enforcement at the controller
  side; `diff_drive_controller` reference.
  <https://control.ros.org/>
- **NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Govern* and
  *Measure* functions.** The failure-handling table in Section 2.6 is
  the Measure discipline applied to integration: each failure mode is
  named, detected, and responded to.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **MITRE ATLAS — Impact: Physical Effects.** Coupled-motion violations
  (base moving with arm extended) are precisely the physical-effects
  pattern ATLAS describes; the gate is the mitigation.
  <https://atlas.mitre.org/>
- **OWASP ML Top 10 — ML09 Output Integrity.** `/cmd_vel_gated`
  implements output-integrity gating between an untrusted planner
  output and the actuator.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
