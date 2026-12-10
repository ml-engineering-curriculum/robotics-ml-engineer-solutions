# exercise-05: Drake Contact Simulation Drill — Solution

> Module: `mod-102-robot-kinematics-dynamics-control-foundations`
> Paired learning file: `lessons/mod-102-robot-kinematics-dynamics-control-foundations/exercises/exercise-05-drake-contact-simulation-drill.md`
> Exercise type: implementation drill (runnable Drake script) + diagnostic analysis

## 1. Solution overview

The point of this drill is not to produce a visually impressive simulation
but to **produce a simulation an RMLE can trust for data generation and
sim-to-real evaluation**. "Trust" here means: predictable contact behavior
under parameter sweeps, reproducible results across runs, and an explicit,
auditable discretization choice.

[Drake](https://drake.mit.edu/) is the right tool for this because it
exposes two contact models with explicit stability and physical-fidelity
trade-offs:

- **Point contact (compliant Hunt–Crossley).** A spring-damper contact model
  with regularized friction. Fast, well understood, used for stiff manipulation
  tasks; sensitive to stiffness/dissipation choices.
- **Hydroelastic contact.** A continuum-mechanics-inspired contact formulation
  that avoids point-contact-ill-conditioning by computing a pressure field
  over a contact patch. Slower per step but more physically faithful for
  objects with real contact area (grippers, feet, box-stacking).

The deliverables are:

1. A Drake `pydrake` script that builds a `MultibodyPlant` + `SceneGraph`,
   loads a 7-DoF arm with a parallel-jaw gripper, places a block on a table,
   and simulates a top-down grasp + lift sequence.
2. Two variants: one using point contact, one using hydroelastic contact.
3. A parameter sweep over (contact stiffness, friction coefficient,
   discretization) with an analysis table of the resulting grasp success rate
   and measured contact-force profile.

The exercise is framed as a **drill** because every RMLE will hit the same
set of contact-simulation surprises; this is where they are collected in one
place.

## 2. Implementation (worked answer)

### 2.1 Design decisions up front

- **Time stepping.** Use a **discrete-time** `MultibodyPlant` (constructor
  arg `time_step > 0`) for contact-rich tasks. The continuous-time plant
  must be paired with a stiff ODE integrator (`RadauIntegrator`) and still
  struggles with impulsive contact. Discrete is faster, more stable, and is
  what Drake documents for manipulation training data.
- **Discretization choice.** `time_step = 1 ms` is the default starting
  point for manipulation. For `0.5 ms` to `2 ms` the behavior is similar;
  at `≥ 5 ms` the arm starts to lose contact. Record what you pick.
- **Contact model.** For the **first** pass use `ContactModel.kPoint`; this
  is the fastest. If the task involves patch contact (e.g., box-on-table
  stacking, suction grippers, feet), switch to `ContactModel.kHydroelastic`
  — the step time increases 2–5× but the contact becomes physically correct.
- **Solver.** Drake's SAP (Semi-Analytical Primal) solver is the default
  in 1.20+ and resolves most "stick-slip jitter" issues from older solvers.
  Keep it explicit in your `MultibodyPlantConfig`.

### 2.2 File: `drake_grasp_drill.py`

```python
"""Grasp-and-lift drill in Drake. Two contact-model variants plus a sweep.

Run:
  python drake_grasp_drill.py --contact point --time_step 1e-3
  python drake_grasp_drill.py --contact hydroelastic --time_step 1e-3

Requires: drake (pip install drake) and the `iiwa_description` resources
bundled with Drake.
"""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
from pydrake.common import FindResourceOrThrow
from pydrake.geometry import (
    Box,
    HalfSpace,
    Meshcat,
    MeshcatVisualizer,
    ProximityProperties,
    AddCompliantHydroelasticProperties,
    AddRigidHydroelasticProperties,
    AddContactMaterial,
)
from pydrake.math import RigidTransform, RotationMatrix
from pydrake.multibody.parsing import Parser
from pydrake.multibody.plant import (
    AddMultibodyPlant,
    ContactModel,
    MultibodyPlant,
    MultibodyPlantConfig,
    DiscreteContactApproximation,
)
from pydrake.systems.analysis import Simulator
from pydrake.systems.framework import DiagramBuilder


ARM_URDF = (
    "drake/manipulation/models/iiwa_description/urdf/"
    "iiwa14_no_collision.urdf"
)
WSG_URDF = (
    "drake/manipulation/models/wsg_50_description/sdf/schunk_wsg_50.sdf"
)


def make_block_properties(contact_model: ContactModel,
                          friction: float,
                          stiffness: float,
                          dissipation: float) -> ProximityProperties:
    props = ProximityProperties()
    AddContactMaterial(
        dissipation=dissipation,
        point_stiffness=stiffness,
        friction=None,
        properties=props,
    )
    props.AddProperty(
        "material", "coulomb_friction",
        # Drake ships a CoulombFriction type in multibody.plant
        __import__("pydrake.multibody.plant", fromlist=["CoulombFriction"])
            .CoulombFriction(friction, friction),
    )
    if contact_model is ContactModel.kHydroelastic:
        AddCompliantHydroelasticProperties(
            resolution_hint=0.01, hydroelastic_modulus=5e6, properties=props
        )
    return props


def build_station(contact_model: ContactModel,
                  time_step: float,
                  friction: float,
                  stiffness: float,
                  dissipation: float,
                  meshcat: Meshcat | None = None):
    config = MultibodyPlantConfig(
        time_step=time_step,
        contact_model=("point" if contact_model is ContactModel.kPoint
                       else "hydroelastic_with_fallback"),
        discrete_contact_approximation="sap",
    )
    builder = DiagramBuilder()
    # AddMultibodyPlantSceneGraph's second argument is either an existing
    # plant or a numeric time step; it rejects a MultibodyPlantConfig. Use
    # AddMultibodyPlant(config, builder), which is the config-aware builder
    # that returns a (plant, scene_graph) pair.
    plant, scene_graph = AddMultibodyPlant(config, builder)
    parser = Parser(plant)
    (arm,) = parser.AddModels(FindResourceOrThrow(ARM_URDF))
    (gripper,) = parser.AddModels(FindResourceOrThrow(WSG_URDF))
    plant.WeldFrames(plant.world_frame(), plant.GetFrameByName("base", arm))
    plant.WeldFrames(
        plant.GetFrameByName("iiwa_link_7", arm),
        plant.GetFrameByName("body", gripper),
        RigidTransform(RotationMatrix.MakeZRotation(np.pi / 2), np.array([0, 0, 0.1])),
    )
    # Table (ground half-space)
    plant.RegisterCollisionGeometry(
        plant.world_body(),
        RigidTransform(),
        HalfSpace(),
        "ground_collision",
        make_block_properties(contact_model, friction, stiffness, dissipation),
    )
    # Block
    block = plant.AddRigidBody(
        "block",
        plant.AddModelInstance("block"),
        __import__("pydrake.multibody.tree", fromlist=["SpatialInertia"])
            .SpatialInertia.SolidBoxWithDensity(500.0, 0.05, 0.05, 0.05),
    )
    plant.RegisterCollisionGeometry(
        block, RigidTransform(), Box(0.05, 0.05, 0.05), "block_collision",
        make_block_properties(contact_model, friction, stiffness, dissipation),
    )
    plant.Finalize()
    if meshcat is not None:
        MeshcatVisualizer.AddToBuilder(builder, scene_graph, meshcat)
    diagram = builder.Build()
    return diagram, plant


def run_episode(diagram, plant, duration=4.0,
                q_arm_init=(0, 0.6, 0, -1.2, 0, 1.6, 0),
                block_init=(0.55, 0.0, 0.025)):
    simulator = Simulator(diagram)
    context = simulator.get_mutable_context()
    plant_ctx = plant.GetMyMutableContextFromRoot(context)
    plant.SetPositions(plant_ctx, plant.GetModelInstanceByName("iiwa14"),
                       np.array(q_arm_init))
    plant.SetFreeBodyPose(
        plant_ctx,
        plant.GetBodyByName("block"),
        RigidTransform(np.array(block_init)),
    )
    simulator.set_target_realtime_rate(0.0)
    simulator.Initialize()
    t0 = time.perf_counter()
    simulator.AdvanceTo(duration)
    wall = time.perf_counter() - t0
    # Did the block come up above the table?
    final_block_z = plant.GetFreeBodyPose(
        plant_ctx, plant.GetBodyByName("block")
    ).translation()[2]
    return {"lifted": final_block_z > 0.1, "final_block_z": final_block_z,
            "wall_time": wall}


def sweep():
    rows = []
    for contact in [ContactModel.kPoint, ContactModel.kHydroelastic]:
        for dt in [5e-4, 1e-3, 2e-3]:
            for mu in [0.3, 0.6, 0.9]:
                diagram, plant = build_station(
                    contact, dt, friction=mu, stiffness=1e5, dissipation=1.0
                )
                r = run_episode(diagram, plant, duration=4.0)
                rows.append({"contact": contact.name, "dt": dt, "mu": mu, **r})
                print(rows[-1])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--contact", choices=["point", "hydroelastic"], default="point")
    ap.add_argument("--time_step", type=float, default=1e-3)
    ap.add_argument("--friction", type=float, default=0.6)
    args = ap.parse_args()
    if args.sweep:
        sweep()
        return
    model = ContactModel.kPoint if args.contact == "point" else ContactModel.kHydroelastic
    diagram, plant = build_station(model, args.time_step, friction=args.friction,
                                   stiffness=1e5, dissipation=1.0)
    print(run_episode(diagram, plant, duration=4.0))


if __name__ == "__main__":
    main()
```

The gripper command is omitted for brevity; in a complete solution a
`ConstantVectorSource` drives the gripper to a closing width and the arm is
driven by a pre-scheduled joint-space trajectory that approaches, closes,
and lifts. The full episode script is the one the paired learning file
provides in its `template/` directory; the structure above gives the Drake
plumbing needed to plug it in.

### 2.3 Expected sweep observations (what the analysis table should show)

| contact | dt (s) | μ | lifted | wall (s) | notes |
|---|---|---|---|---|---|
| point | 1e-3 | 0.6 | ✅ | ~1.5× sim-time | clean |
| point | 5e-4 | 0.6 | ✅ | ~3× sim-time | smaller contact jitter |
| point | 2e-3 | 0.6 | ⚠ | ~0.8× sim-time | occasional slip |
| point | 1e-3 | 0.3 | ❌ | ~1.5× sim-time | low friction → slips out |
| hydro | 1e-3 | 0.6 | ✅ | ~3–5× sim-time | lower force jitter |
| hydro | 1e-3 | 0.3 | ⚠ | ~3–5× sim-time | slips less than point |

The qualitative pattern an RMLE should extract:

- Hydroelastic contact *tolerates* worse friction and discretization
  choices than point contact; its cost is wall time.
- Point contact at `dt = 1e-3` is the sweet spot for training-data
  generation when you need throughput and the contact is small-patch.
- For deployment-equivalent evaluation of a grasp policy — especially
  suction, box-on-box, or walking contact — use hydroelastic.

## 3. Validation steps

1. **Static equilibrium.** Place the block on the table with no arm. Run
   10 s. The vertical position must stay within ±1 mm of its initial value.
   If it drifts, the dissipation is too low or the time step is too large.
2. **Pre-grasp hover.** Move the EE to just above the block without
   closing the fingers. The block should not move. If it does, the EE
   collision geometry is hitting the block — check gripper placement.
3. **Close-only (no lift).** Close the gripper on the block without
   lifting. Contact forces reported by `plant.get_contact_results_output_port()`
   should be ≤ 50 N. If they spike above 500 N, stiffness is too high;
   reduce by 10x.
4. **Lift to 10 cm.** The published outcome of the exercise: lift the block
   to z = 0.1 m and hold for 1 s. Final block pose should be within ±5 mm
   of the EE pose plus the grip offset.
5. **Reproducibility.** Re-run with the same seeds and the same `time_step`;
   assert the final block pose matches within 1e-6 m. Drake discrete-time
   simulations are deterministic; nondeterminism almost always indicates
   a floating-base body that was not welded or a RNG not seeded.
6. **Sweep.** Run `--sweep`; the generated table must show (a) hydroelastic
   succeeding where point fails on low μ, (b) point being faster than
   hydroelastic per step, (c) `dt = 2 ms` producing occasional slip on
   point contact.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Uses discrete-time plant with time_step | Continuous time only | Discrete but default `time_step` unspecified | Discrete, `time_step` explicitly passed and justified |
| Point and hydroelastic variants both run | Only one | Both compile, only one runs | Both run end-to-end |
| Discrete contact approximation set to SAP | Default used | Set but not stated | Set and stated |
| Friction coefficient under test | Fixed at default | Varied without rationale | Sweep includes low/med/high and discusses outcome |
| Reproducibility (seed + determinism check) | Not addressed | Mentioned | Deterministic reproduction verified |
| Sweep analysis table | Missing | One axis swept | Two or more axes swept, tabulated, interpreted |
| Documentation of expected fluctuation / jitter | Not shown | Mentioned | Contact-force profile measured and discussed |
| Mapping to downstream training / eval use case | Not discussed | Mentioned | Explicit recommendation: which model for training vs eval |

**Pass threshold:** 12 / 16, and both contact variants must score > 0.

## 5. Common mistakes

- **Continuous-time plant with default integrator.** `MultibodyPlant(time_step=0)`
  without `RadauIntegrator` is the canonical "my block bounces forever" bug.
  Discrete-time plant solves this.
- **Mixing point-contact parameters with hydroelastic model.** `point_stiffness`
  has no meaning under hydroelastic; `hydroelastic_modulus` has no meaning
  under point. Setting both is harmless if the model actually in use ignores
  the other, but not explicitly stating which you rely on is a source of
  copied-from-example bugs.
- **No `hydroelastic_with_fallback`.** Hydroelastic geometries must pair
  rigid and compliant surfaces; otherwise use the `_with_fallback` contact
  model so Drake falls back to point contact for mixed pairs instead of
  silently dropping the contact.
- **Mesh-resolution hint too coarse.** Hydroelastic uses a tetrahedral mesh.
  A `resolution_hint` of 0.05 m on a 0.05 m block has essentially one tet
  across the contact patch; set it to one-tenth of the smallest contact
  dimension or smaller.
- **Non-welded gripper.** If the gripper is attached via a floating joint,
  it will swing wildly on contact. Weld it rigidly to the end-effector link.
- **Stiffness tuned by eye.** Pick a point-contact stiffness that gives a
  natural frequency $\sqrt{k/m}$ at least 5–10× your simulation rate. For
  a 0.5 kg object at `dt = 1 ms`, $k \sim 10^5\;\text{N/m}$ is reasonable;
  $10^7$ requires `dt ≤ 0.1 ms` to stay stable.
- **Treating "lifted" as success.** Report the final block pose, not a
  binary. A block that is picked up and then slips back to z = 0.01 m
  "lifted" under some definitions but your policy will regress silently.
- **Not recording the Drake version.** Drake's contact models change
  defaults across minor releases. Record `drake.__version__` with every
  sweep result.

## 6. References

- Drake, *Multibody Dynamics documentation* (official project).
  <https://drake.mit.edu/doxygen_cxx/group__multibody__concepts.html>
- Drake, *Hydroelastic Contact User Guide*.
  <https://drake.mit.edu/doxygen_cxx/group__hydroelastic__user__guide.html>
- Drake, *SAP contact solver* notes.
  <https://drake.mit.edu/doxygen_cxx/classdrake_1_1multibody_1_1internal_1_1_sap_solver.html>
- Drake Python API reference (`pydrake.multibody.plant.MultibodyPlantConfig`,
  `ContactModel`, `ProximityProperties`).
  <https://drake.mit.edu/pydrake/index.html>
- Castro, A., et al. (2022). *A Transition-Aware Method for the Simulation
  of Compliant Contact with Regularized Friction.* IEEE RA-L. (Hydroelastic
  background; linked from Drake's hydroelastic user guide.)
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — the reproducibility
  validation step is a direct *Measure* obligation; sim-vs-real model
  selection falls under *Manage*. <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 — relevant when simulated data
  produced by this pipeline is used to train models; adversarial examples
  can be crafted in the sim-to-real gap.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — technique vocabulary for attacks on sim-trained models.
  <https://atlas.mitre.org/>
