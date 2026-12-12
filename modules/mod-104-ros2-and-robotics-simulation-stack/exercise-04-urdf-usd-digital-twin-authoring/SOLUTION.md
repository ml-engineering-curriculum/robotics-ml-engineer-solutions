# exercise-04: URDF / USD Digital-Twin Authoring — Solution

> Module: `mod-104-ros2-and-robotics-simulation-stack`
> Paired learning file: `lessons/mod-104-ros2-and-robotics-simulation-stack/exercises/exercise-04-urdf-usd-digital-twin-authoring.md`
> Exercise type: authoring drill (write one URDF/xacro and derive a USD) + review checklist

## 1. Solution overview

The robot description is the *contract between the real robot and the
digital twin*. Bad inertia, wrong collision meshes, and silent joint-
limit drift are the three reasons simulators and controllers disagree.
This exercise asks you to author:

1. A **xacro / URDF** that cleanly separates **visual** meshes,
   **collision** meshes, and **inertial** parameters, with
   explicit joint limits and transmissions.
2. A **Gazebo extension** (xacro namespace `gazebo`) that adds physics
   materials, sensor plugins, and `ros2_control` wiring.
3. A **USD** derived from the same URDF for Isaac Sim, with the Isaac
   Sim–specific physics / rendering attributes layered on top.
4. A **review checklist** a reviewer uses to grade a submitted
   description, and a worked example of applying it.

The two normative references are:

- **URDF** — the ROS 2 "URDF in XML" page and the `urdfdom` schema.
- **OpenUSD** — the Pixar OpenUSD documentation plus the NVIDIA Isaac
  Sim "URDF Importer" guide.

The example robot used throughout is a **minimal 2-DoF planar arm on
a fixed base** with a camera. It is intentionally small — small enough
to fit entirely in this file, large enough to exercise every rubric
row.

## 2. Implementation (worked answer)

### 2.1 Directory layout

```
assets/robots/planar_arm/
├── urdf/
│   ├── planar_arm.urdf.xacro           # top-level
│   ├── _macros.xacro                   # reusable link / joint macros
│   ├── _inertial.xacro                 # closed-form inertias
│   ├── _gazebo.xacro                   # Gazebo plugins + materials
│   └── _ros2_control.xacro             # ros2_control hardware wiring
├── meshes/
│   ├── visual/                         # .dae or .glb, textured, high-poly OK
│   └── collision/                      # .stl, convex or decomposed, low-poly
├── config/
│   └── planar_arm_controllers.yaml     # controller_manager params
└── usd/
    └── planar_arm.usd                  # derived from URDF via Isaac Sim import
```

Two rules that every description must follow:

- **Visual and collision meshes live in separate directories and
  differ.** Visual can be textured and dense; collision must be
  convex or convex-decomposed and low-poly (≤ a few hundred triangles
  per shape). A collision mesh that is the visual mesh is the #1
  cause of simulator jitter.
- **Inertia is closed-form, not guessed.** Every link needs mass,
  COM, and a 3×3 inertia tensor. The xacro macro below computes the
  tensor for the primitives you actually used, or from a mesh-tool
  export.

### 2.2 `planar_arm.urdf.xacro` — top-level

```xml
<?xml version="1.0"?>
<robot name="planar_arm" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:include filename="$(find planar_arm_description)/urdf/_inertial.xacro"/>
  <xacro:include filename="$(find planar_arm_description)/urdf/_macros.xacro"/>
  <xacro:include filename="$(find planar_arm_description)/urdf/_gazebo.xacro"/>
  <xacro:include filename="$(find planar_arm_description)/urdf/_ros2_control.xacro"/>

  <!-- World anchor so robot_state_publisher does not warn on root -->
  <link name="world"/>

  <joint name="world_to_base" type="fixed">
    <parent link="world"/>
    <child link="base_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
  </joint>

  <!-- Base: 0.2 m cube, 2 kg. -->
  <xacro:box_link name="base_link"
                  size_x="0.20" size_y="0.20" size_z="0.20"
                  mass="2.0"
                  visual_mesh="meshes/visual/base.dae"
                  collision_mesh="meshes/collision/base.stl"/>

  <!-- Shoulder: revolute about Z. -->
  <joint name="shoulder_joint" type="revolute">
    <parent link="base_link"/>
    <child  link="link_1"/>
    <origin xyz="0 0 0.20" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="${-pi}" upper="${pi}" effort="20.0" velocity="2.5"/>
    <dynamics damping="0.1" friction="0.01"/>
    <safety_controller soft_lower_limit="${-pi + 0.05}"
                       soft_upper_limit="${ pi - 0.05}"
                       k_position="100" k_velocity="40"/>
  </joint>

  <xacro:cylinder_link name="link_1"
                       radius="0.03" length="0.30"
                       mass="0.5"
                       visual_mesh="meshes/visual/link_1.dae"
                       collision_mesh="meshes/collision/link_1.stl"/>

  <!-- Elbow: revolute about Z, at end of link_1. -->
  <joint name="elbow_joint" type="revolute">
    <parent link="link_1"/>
    <child  link="link_2"/>
    <origin xyz="0 0 0.30" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="${-2.5}" upper="${2.5}" effort="15.0" velocity="3.0"/>
    <dynamics damping="0.1" friction="0.01"/>
    <safety_controller soft_lower_limit="-2.45" soft_upper_limit="2.45"
                       k_position="100" k_velocity="40"/>
  </joint>

  <xacro:cylinder_link name="link_2"
                       radius="0.025" length="0.25"
                       mass="0.3"
                       visual_mesh="meshes/visual/link_2.dae"
                       collision_mesh="meshes/collision/link_2.stl"/>

  <!-- End-effector frame. -->
  <joint name="tool_mount" type="fixed">
    <parent link="link_2"/>
    <child  link="tool0"/>
    <origin xyz="0 0 0.25" rpy="0 0 0"/>
  </joint>
  <link name="tool0"/>

  <!-- Camera: fixed to base_link, pointing forward. -->
  <joint name="camera_mount" type="fixed">
    <parent link="base_link"/>
    <child  link="camera_link"/>
    <origin xyz="0.10 0 0.15" rpy="0 0 0"/>
  </joint>
  <link name="camera_link"/>
  <link name="camera_optical_frame"/>
  <joint name="camera_optical" type="fixed">
    <parent link="camera_link"/>
    <child  link="camera_optical_frame"/>
    <!-- REP-103: optical frame is Z-forward, X-right, Y-down. -->
    <origin xyz="0 0 0" rpy="${-pi/2} 0 ${-pi/2}"/>
  </joint>

  <!-- Include the Gazebo + ros2_control extensions. -->
  <xacro:planar_arm_gazebo/>
  <xacro:planar_arm_ros2_control/>
</robot>
```

Points the rubric looks for in the top level:

- Every joint has `limit`, `dynamics`, and (for revolute) a
  `safety_controller` block. Missing any one means the controller
  will clip or oscillate silently.
- Every link is created through a macro that enforces
  `inertial`/`visual`/`collision` consistency.
- The camera has both a **`camera_link`** (mounting frame, X-forward
  as the ROS body convention) and a **`camera_optical_frame`**
  (image frame, Z-forward per REP-103). Downstream perception
  expects the optical frame; getting this wrong rotates every point
  cloud by 90°.

### 2.3 `_inertial.xacro` — closed-form inertia

```xml
<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <!-- Solid box about its centre. -->
  <xacro:macro name="inertial_box" params="mass size_x size_y size_z">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="${mass}"/>
      <inertia
        ixx="${mass*(size_y*size_y + size_z*size_z)/12}" ixy="0" ixz="0"
        iyy="${mass*(size_x*size_x + size_z*size_z)/12}" iyz="0"
        izz="${mass*(size_x*size_x + size_y*size_y)/12}"/>
    </inertial>
  </xacro:macro>

  <!-- Solid cylinder with symmetry axis along Z, origin at centre. -->
  <xacro:macro name="inertial_cylinder" params="mass radius length">
    <inertial>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <mass value="${mass}"/>
      <inertia
        ixx="${mass*(3*radius*radius + length*length)/12}" ixy="0" ixz="0"
        iyy="${mass*(3*radius*radius + length*length)/12}" iyz="0"
        izz="${mass*radius*radius/2}"/>
    </inertial>
  </xacro:macro>
</robot>
```

These are the textbook rigid-body inertias (Featherstone,
*Rigid Body Dynamics Algorithms*). Verify against a mesh tool like
**MeshLab** (`Filters → Quality Measure and Computations → Compute
Geometric Measures`) or **Trimesh** before shipping.

### 2.4 `_macros.xacro` — link macros

```xml
<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="box_link"
               params="name size_x size_y size_z mass visual_mesh collision_mesh">
    <link name="${name}">
      <xacro:inertial_box mass="${mass}"
                          size_x="${size_x}" size_y="${size_y}"
                          size_z="${size_z}"/>
      <visual>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <geometry>
          <mesh filename="package://planar_arm_description/${visual_mesh}"/>
        </geometry>
      </visual>
      <collision>
        <origin xyz="0 0 0" rpy="0 0 0"/>
        <geometry>
          <mesh filename="package://planar_arm_description/${collision_mesh}"/>
        </geometry>
      </collision>
    </link>
  </xacro:macro>

  <xacro:macro name="cylinder_link"
               params="name radius length mass visual_mesh collision_mesh">
    <link name="${name}">
      <xacro:inertial_cylinder mass="${mass}"
                               radius="${radius}" length="${length}"/>
      <visual>
        <origin xyz="0 0 ${length/2}" rpy="0 0 0"/>
        <geometry>
          <mesh filename="package://planar_arm_description/${visual_mesh}"/>
        </geometry>
      </visual>
      <collision>
        <origin xyz="0 0 ${length/2}" rpy="0 0 0"/>
        <geometry>
          <mesh filename="package://planar_arm_description/${collision_mesh}"/>
        </geometry>
      </collision>
    </link>
  </xacro:macro>
</robot>
```

Note the origin at `length/2` for cylinders: the link frame is at the
**joint**, but the geometry's centre is at mid-link. Getting this
wrong puts the link half-length away from where the kinematics
expects it.

### 2.5 `_gazebo.xacro` — physics materials + sensors

```xml
<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="planar_arm_gazebo">

    <!-- Friction / damping per link (SDF-ish surface properties via Gazebo). -->
    <gazebo reference="link_1">
      <mu1>0.6</mu1><mu2>0.6</mu2>
      <kp>1e6</kp><kd>10</kd>
      <selfCollide>false</selfCollide>
    </gazebo>
    <gazebo reference="link_2">
      <mu1>0.6</mu1><mu2>0.6</mu2>
      <kp>1e6</kp><kd>10</kd>
      <selfCollide>false</selfCollide>
    </gazebo>

    <!-- ros2_control plugin wiring (Gazebo side). -->
    <gazebo>
      <plugin filename="gz-sim-system-joint-state-publisher"
              name="gz::sim::systems::JointStatePublisher">
        <topic>joint_state</topic>
      </plugin>
      <plugin filename="gz-sim-joint-controller-system"
              name="gz::sim::systems::JointController">
        <joint_name>shoulder_joint</joint_name>
        <joint_name>elbow_joint</joint_name>
      </plugin>
    </gazebo>

    <!-- Camera sensor attached to camera_optical_frame. -->
    <gazebo reference="camera_optical_frame">
      <sensor name="rgb" type="camera">
        <topic>planar_arm/camera/image</topic>
        <camera>
          <horizontal_fov>1.047</horizontal_fov>
          <image><width>640</width><height>480</height><format>R8G8B8</format></image>
          <clip><near>0.05</near><far>10.0</far></clip>
        </camera>
        <always_on>1</always_on>
        <update_rate>30</update_rate>
      </sensor>
    </gazebo>

  </xacro:macro>
</robot>
```

Observe: the **sensor is attached to `camera_optical_frame`**, not
`camera_link`. Gazebo's image coordinate system matches the optical
frame; if you attach the sensor to `camera_link` the image is rotated
90° and every downstream perception node is wrong.

### 2.6 `_ros2_control.xacro` — hardware interface

```xml
<?xml version="1.0"?>
<robot xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:macro name="planar_arm_ros2_control">
    <ros2_control name="PlanarArmHW" type="system">
      <hardware>
        <plugin>gz_ros2_control/GazeboSimSystem</plugin>
      </hardware>
      <joint name="shoulder_joint">
        <command_interface name="position"/>
        <state_interface  name="position"/>
        <state_interface  name="velocity"/>
        <state_interface  name="effort"/>
      </joint>
      <joint name="elbow_joint">
        <command_interface name="position"/>
        <state_interface  name="position"/>
        <state_interface  name="velocity"/>
        <state_interface  name="effort"/>
      </joint>
    </ros2_control>

    <gazebo>
      <plugin filename="gz_ros2_control-system"
              name="gz_ros2_control::GazeboSimROS2ControlPlugin">
        <parameters>$(find planar_arm_description)/config/planar_arm_controllers.yaml</parameters>
      </plugin>
    </gazebo>
  </xacro:macro>
</robot>
```

### 2.7 Deriving the USD for Isaac Sim

Isaac Sim ships a **URDF Importer** extension. The script path is the
rubric answer because it is CI-friendly.

```python
"""urdf_to_usd.py — headless URDF-to-USD conversion for Isaac Sim.

Run from inside an Isaac Sim python environment (standalone_examples).
"""
from omni.isaac.kit import SimulationApp
app = SimulationApp({"headless": True})

import omni.kit.commands
from omni.isaac.urdf import _urdf

urdf_path = "/path/to/planar_arm.urdf"
usd_out   = "/path/to/usd/planar_arm.usd"

cfg = _urdf.ImportConfig()
cfg.merge_fixed_joints = False
cfg.convex_decomp = True                # convex-decompose collision meshes
cfg.fix_base = True
cfg.make_default_prim = True
cfg.default_drive_type = _urdf.UrdfJointTargetType.JOINT_DRIVE_POSITION
cfg.default_drive_strength = 1e4
cfg.default_position_drive_damping = 1e2
cfg.distance_scale = 1.0                # URDF uses metres; USD stage metres-per-unit=1

omni.kit.commands.execute(
    "URDFParseAndImportFile",
    urdf_path=urdf_path,
    import_config=cfg,
    dest_path=usd_out,
)
app.close()
```

After import, USD-specific physics / rendering attributes are layered
on **without editing the imported prims directly**. Keep overrides in
a separate USD layer (e.g., `planar_arm_isaac_overrides.usd`) that
references the imported file:

```usda
#usda 1.0
(
    defaultPrim = "planar_arm"
    upAxis = "Z"
    metersPerUnit = 1.0
)

over "planar_arm"
{
    over "shoulder_joint"
    {
        float drive:angular:physics:stiffness = 2e4
        float drive:angular:physics:damping   = 1e2
        float drive:angular:physics:maxForce  = 25.0
    }
    over "camera_link"
    {
        over "Camera"
        {
            float focalLength    = 2.5
            float horizontalAperture = 3.76
            float focusDistance  = 1.0
        }
    }
}
```

This **layer-and-override** pattern is the OpenUSD idiom: the imported
file remains byte-identical, and simulator-specific tuning sits in a
separate file that is easy to review and diff.

### 2.8 Review checklist (deliverable)

The reviewer uses this checklist, top-down, on any submitted
description.

**Structure**

- [ ] xacro splits into clear files: top-level, inertial, macros,
  Gazebo, ros2_control.
- [ ] Visual and collision meshes in separate directories; collision
  meshes are convex or decomposed; triangle count per collision mesh
  ≤ 500 or justified.
- [ ] All packages referenced via `package://` URIs, not absolute
  paths.

**Kinematics**

- [ ] Every joint is one of `fixed`, `revolute`, `continuous`, or
  `prismatic`; no `floating` on terrestrial robots.
- [ ] Every non-`fixed` joint has `limit lower upper effort velocity`
  all set (not `0`, not missing).
- [ ] `safety_controller` on every revolute joint with soft limits
  inside the hard limits.
- [ ] `dynamics damping` set (non-zero) on every non-`fixed` joint.
- [ ] Coordinate-frame conventions follow REP-103 and REP-105 (`x`
  forward for body, `z` forward + `y` down for camera optical).

**Inertia**

- [ ] Every link has mass > 0.
- [ ] Inertia tensors are computed closed-form from geometry **or**
  measured from a mesh tool, not left at the default identity.
- [ ] Principal moments pass sanity: `ixx + iyy > izz` (and the two
  cyclic permutations) for any convex body — the triangle inequality
  for inertia tensors.

**Simulation extensions**

- [ ] Gazebo `mu1`, `mu2` set per link in contact.
- [ ] Gazebo sensors attached to `*_optical_frame` for cameras.
- [ ] `ros2_control` hardware plugin matches the simulator
  (`gz_ros2_control/GazeboSimSystem` for Harmonic; the Isaac Sim
  action graph does the equivalent in Omniverse).
- [ ] Transmissions (or the ros2_control hardware interfaces) declared
  for every actuated joint.

**USD derivation**

- [ ] URDF → USD conversion is scripted and reproducible (not
  GUI-only).
- [ ] Isaac Sim–specific tuning lives in an **overrides layer**, not
  inside the imported USD.
- [ ] `metersPerUnit = 1.0`, `upAxis = "Z"` set on the stage.
- [ ] Convex decomposition is applied to collision meshes during
  import (`convex_decomp = True`).

**Round-trip checks**

- [ ] `check_urdf planar_arm.urdf` returns no errors.
- [ ] `robot_state_publisher` publishes `/robot_description` and the
  tf tree without warnings.
- [ ] `ros2 launch` into Gazebo spawns the robot and `ros2 topic hz
  /joint_states` reports the configured rate.
- [ ] Isaac Sim opens the USD, physics simulation plays, and the
  robot does not fall through the floor.

## 3. Validation steps

1. **Schema validation.** `check_urdf planar_arm.urdf` passes
   (requires `liburdfdom-tools`).
2. **Visual inspection.** `ros2 launch urdf_tutorial display.launch.py
   model:=planar_arm.urdf` shows the expected geometry in RViz2
   with no missing meshes.
3. **Inertia sanity.** Run the triangle-inequality check on every
   inertia block:
   `python -c "import numpy as np; ...; assert ixx+iyy>izz"`.
4. **Collision-mesh quality.** `meshlabserver -i collision/link_1.stl
   -o convex.stl -s convex.mlx` and diff triangle count; collision
   mesh should not exceed convex-hull triangle count by much.
5. **Gazebo spawn.** `ros2 launch planar_arm_description
   spawn_gazebo.launch.py` brings up the robot in Harmonic and
   `/joint_states` appears at the declared rate.
6. **Isaac Sim import.** Running `urdf_to_usd.py` produces a USD; the
   USD opens in Isaac Sim and `Play` starts physics without the
   arm falling or collapsing.
7. **Override layer composes cleanly.** Open
   `planar_arm_isaac_overrides.usd` as the stage; `usdview` shows the
   override drive values, and the base USD is unmodified.
8. **Image-frame sanity.** Place a textured target in front of the
   camera in both simulators and confirm the rendered image is not
   rotated relative to the target — this verifies the optical frame
   convention.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| xacro structure (split into top/inertial/macros/gazebo/control) | Single flat file | Split but macros not used | Clean split, macros for all links, no duplication |
| Visual vs collision meshes (separate, low-poly collision) | Same mesh for both | Separated but collision high-poly | Separated, collision convex or decomposed |
| Joint limits + safety controllers + dynamics | Missing on ≥ 1 joint | Present on some joints | Present on every non-fixed joint |
| Closed-form inertias passing triangle inequality | Default or missing | Values present, not verified | Closed-form, verified by checker and by mesh tool |
| REP-103 / REP-105 frame conventions | Non-standard body / optical frames | Body OK, optical wrong | Both correct; camera sensors attached to optical frame |
| ros2_control wiring matches simulator plugin | Not wired | Wired to Gazebo Classic (unsupported) | Wired to gz_ros2_control (Harmonic) or equivalent |
| Scripted URDF→USD derivation | Manual GUI import | Script exists, overrides not separated | Script + overrides layer, reproducible |
| Round-trip validation (RViz + Gazebo + Isaac Sim + optical frame) | Only visual check | Spawns in one sim | Spawns in both sims, image-frame sanity passes |

**Pass threshold:** 12 / 16, **no 0** on the inertia, collision-mesh,
or frame-convention rows.

## 5. Common mistakes

- **Collision mesh = visual mesh.** A 50k-triangle textured mesh used
  for collision pushes contact-solve cost through the roof and
  generates spurious contact points along mesh seams. Decompose.
- **Default identity inertia.** `<inertia ixx="1" ... izz="1"/>` is
  physically wrong for almost every link and quietly makes dynamics
  wrong. Use closed-form inertia or measure from mesh.
- **Sensor on `camera_link` instead of `camera_optical_frame`.** Image
  axes come out rotated 90°. Every subsequent perception, calibration,
  and pose-estimation step is then off by the same rotation.
- **Missing `safety_controller`.** A controller drives the joint past
  the soft limit and pins at the hard limit, wedging the arm. Soft
  limits inside hard limits are the cheap fix.
- **`continuous` joints on robots that actually have limits.** Easy to
  copy from a mobile-base wheel URDF. Gives the arm planner an
  infinite search space and surprising solutions.
- **Absolute file paths in `<mesh filename="...">`.** Only works on
  the author's machine. Use `package://` URIs.
- **Hand-editing the Isaac-Sim-imported USD.** You lose the ability to
  regenerate from URDF. Keep edits in an overrides layer.
- **`metersPerUnit` mismatch.** Isaac Sim stage at
  `metersPerUnit=0.01` while URDF is in metres makes the robot 100×
  larger or smaller. Always pin to `metersPerUnit=1.0`.
- **Dropping `<dynamics damping="..."/>`.** Simulators default to zero
  damping; the arm chatters at resonance when touched.
- **Flipped joint axis.** `<axis xyz="0 0 1"/>` vs `0 0 -1` gives
  inverted direction; the ROS 2 side then compensates with a negative
  sign that nobody remembers to carry into Isaac Sim's overrides.
- **No `world` root.** `robot_state_publisher` emits a warning and
  Nav2's tf extrapolation gets confused when the robot is "floating".

## 6. References

- **ROS 2 — URDF user guide.** Schema reference for URDF elements and
  xacro macros.
  <https://docs.ros.org/en/humble/Tutorials/Intermediate/URDF/URDF-Main.html>
- **urdfdom.** The underlying URDF parser and the `check_urdf` tool.
  <https://github.com/ros/urdfdom>
- **REP-103 — Standard Units of Measure and Coordinate Conventions.**
  Body-frame X-forward, image-frame Z-forward.
  <https://www.ros.org/reps/rep-0103.html>
- **REP-105 — Coordinate Frames for Mobile Platforms.** Parent-frame
  conventions for `map`/`odom`/`base_link`.
  <https://www.ros.org/reps/rep-0105.html>
- **xacro documentation.** Macro and property system used to deduplicate
  description files.
  <https://wiki.ros.org/xacro>
- **Gazebo documentation — SDF extensions / plugins.** Reference for
  the `<gazebo>` extensions used in Section 2.5.
  <https://gazebosim.org/docs/all/>
- **gz_ros2_control.** `ros2_control` plugin for Gazebo Harmonic.
  <https://github.com/ros-controls/gz_ros2_control>
- **NVIDIA Isaac Sim — URDF Importer.** Scripted import path used in
  Section 2.7.
  <https://docs.isaacsim.omniverse.nvidia.com/latest/robot_setup/import_urdf.html>
- **OpenUSD documentation — Layers and composition.** Normative
  reference for the overrides-layer pattern.
  <https://openusd.org/release/>
- **Featherstone, R. *Rigid Body Dynamics Algorithms*, Springer.**
  Source of the closed-form inertia formulas in Section 2.3.
  <https://link.springer.com/book/10.1007/978-1-4899-7560-7>
- **NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Map*
  function.** The review checklist is the Map function applied to
  robot descriptions: every risk-bearing field (inertia, limits,
  collision quality) is named and inspected before deployment.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML06 Insecure Supply Chain.** The robot
  description is a supply-chain artefact; the review checklist is the
  mitigation.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Reconnaissance: Model/Asset collection.** Robot
  descriptions leaked without redaction can include proprietary
  dimensions and payloads; the review checklist calls that out at
  authoring time.
  <https://atlas.mitre.org/>
