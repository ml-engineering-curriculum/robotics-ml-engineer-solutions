# exercise-01: Forward / Inverse Kinematics with Pinocchio — Solution

> Module: `mod-102-robot-kinematics-dynamics-control-foundations`
> Paired learning file: `lessons/mod-102-robot-kinematics-dynamics-control-foundations/exercises/exercise-01-forward-inverse-kinematics-with-pinocchio.md`
> Exercise type: implementation (runnable Python against Pinocchio) + short analysis

## 1. Solution overview

The exercise asks you to build **forward kinematics (FK)** and a numerical
**inverse-kinematics (IK)** solver for a 6- or 7-DoF serial manipulator using
[Pinocchio](https://stack-of-tasks.github.io/pinocchio/), and to tie the
result to the rigid-body foundations from `mod-101/exercise-03`:

1. Load a URDF, instantiate `pinocchio::Model` and `pinocchio::Data`.
2. Compute FK via `pinocchio.forwardKinematics` and `pinocchio.updateFramePlacements`.
3. Compute the frame Jacobian in `LOCAL_WORLD_ALIGNED` for the end-effector frame.
4. Implement damped-least-squares (DLS) IK with a proper $SE(3)$ error (log-map),
   joint-limit clipping, and a step-size schedule.
5. Benchmark FK/IK on a mix of in-workspace and near-singular targets, and
   record convergence rate, iteration count, and residual error.

The worked implementation below uses the Franka Emika Panda (7-DoF) as a
reference arm because its URDF is small, open, and ships in the standard
`example-robot-data` package Pinocchio ships against. The same code runs
unchanged against any URDF — only the `EE_FRAME_NAME` constant changes.

Everything that is robot-specific (home configuration, joint-limit numerics,
workspace radius) must be re-read from the URDF at runtime; do not hard-code
these constants in a production solver.

## 2. Implementation (worked answer)

### 2.1 File: `fk_ik_pinocchio.py` — runnable reference

```python
"""Forward and damped-least-squares inverse kinematics with Pinocchio.

Run:  python fk_ik_pinocchio.py --urdf path/to/panda.urdf --ee panda_hand

Requires: pinocchio >= 3.0, numpy. Install via conda-forge:
    conda install -c conda-forge pinocchio example-robot-data
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np
import pinocchio as pin


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class IKResult:
    q: np.ndarray            # final joint configuration
    err: np.ndarray          # final 6-D twist error in LOCAL_WORLD_ALIGNED
    iters: int               # iterations taken
    converged: bool          # True iff |err| < eps_pos and |err_rot| < eps_rot


@dataclass
class IKConfig:
    eps_pos: float = 1e-4        # 0.1 mm position tolerance
    eps_rot: float = 1e-3        # ~0.06 deg rotation tolerance
    max_iters: int = 200
    damping: float = 1e-2        # DLS damping lambda
    step_init: float = 1.0       # initial step size (Gauss-Newton full step)
    step_min: float = 1e-3       # stop if step cannot progress
    clip_to_limits: bool = True  # project q into [q_min, q_max] each iter


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------

def forward_kinematics(model: pin.Model, data: pin.Data,
                       q: np.ndarray, ee_frame_id: int) -> pin.SE3:
    """Return the end-effector placement T_WE in the world frame."""
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacement(model, data, ee_frame_id)
    return data.oMf[ee_frame_id]


# ---------------------------------------------------------------------------
# Inverse kinematics (damped least squares on SE(3) log-map error)
# ---------------------------------------------------------------------------

def _clip_to_limits(model: pin.Model, q: np.ndarray) -> np.ndarray:
    q_min = model.lowerPositionLimit
    q_max = model.upperPositionLimit
    # For continuous joints Pinocchio sets lower=+inf, upper=-inf (or similar);
    # skip those dimensions.
    valid = np.isfinite(q_min) & np.isfinite(q_max)
    q_clipped = q.copy()
    q_clipped[valid] = np.clip(q[valid], q_min[valid], q_max[valid])
    return q_clipped


def _se3_error_lwa(T_cur: pin.SE3, T_tgt: pin.SE3) -> np.ndarray:
    """Return the twist that carries ``T_cur`` onto ``T_tgt``, expressed in the
    ``LOCAL_WORLD_ALIGNED`` frame at ``T_cur`` (same frame as the Jacobian).

    ``pin.log`` returns the twist in the LOCAL (body) frame of its argument,
    so we rotate the result by ``T_cur.rotation`` to put the linear and
    angular parts on world-aligned axes.  This keeps the residual and the
    Jacobian in the same frame; if they diverge (e.g., a 180° z-rotation of
    the target), ``-J^T err`` ceases to be a descent direction.
    """
    twist_local = pin.log(T_cur.actInv(T_tgt)).vector
    R = T_cur.rotation
    return np.concatenate([R @ twist_local[:3], R @ twist_local[3:]])


def inverse_kinematics(model: pin.Model, data: pin.Data,
                       target: pin.SE3,
                       ee_frame_id: int,
                       q0: np.ndarray,
                       cfg: IKConfig = IKConfig()) -> IKResult:
    """Damped-least-squares IK on the SE(3) error of the EE frame.

    Error is defined in the LOCAL_WORLD_ALIGNED frame so that the twist can be
    read directly as (angular-world, linear-world) and compared against
    world-frame position / orientation tolerances without a frame swap.

    The Newton step is:
        J @ dq = err                    (we want to drive err to 0)
        dq = (J^T J + lambda^2 I)^-1 J^T err    (damped least squares)

    A simple line search halves the step until |err_new| < |err| or step
    falls below `cfg.step_min`.
    """
    q = q0.copy()
    reference = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED

    for k in range(cfg.max_iters):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacement(model, data, ee_frame_id)
        T_we = data.oMf[ee_frame_id]

        # SE(3) error as a 6-vector twist in LOCAL_WORLD_ALIGNED frame,
        # matching the Jacobian's reference frame used below.
        err = _se3_error_lwa(T_we, target)

        err_lin = err[:3]
        err_rot = err[3:]
        if (np.linalg.norm(err_lin) < cfg.eps_pos
                and np.linalg.norm(err_rot) < cfg.eps_rot):
            return IKResult(q=q, err=err, iters=k, converged=True)

        pin.computeJointJacobians(model, data, q)
        J = pin.getFrameJacobian(model, data, ee_frame_id, reference)  # 6 x nv

        # Damped least squares. `err` already points toward the target, so
        # the step aligns with +J^T err (no sign flip).
        H = J.T @ J + (cfg.damping ** 2) * np.eye(model.nv)
        dq = np.linalg.solve(H, J.T @ err)

        # Backtracking line search on the SE(3) error norm
        step = cfg.step_init
        base = np.linalg.norm(err)
        while step > cfg.step_min:
            q_try = pin.integrate(model, q, step * dq)
            if cfg.clip_to_limits:
                q_try = _clip_to_limits(model, q_try)
            pin.forwardKinematics(model, data, q_try)
            pin.updateFramePlacement(model, data, ee_frame_id)
            T_try = data.oMf[ee_frame_id]
            err_try = _se3_error_lwa(T_try, target)
            if np.linalg.norm(err_try) < base:
                q = q_try
                break
            step *= 0.5
        else:
            # Could not make progress; return best effort
            return IKResult(q=q, err=err, iters=k, converged=False)

    return IKResult(q=q, err=err, iters=cfg.max_iters, converged=False)


# ---------------------------------------------------------------------------
# Benchmark harness
# ---------------------------------------------------------------------------

def sample_reachable_targets(model: pin.Model, data: pin.Data,
                             ee_frame_id: int, n: int,
                             rng: np.random.Generator) -> list[pin.SE3]:
    """Generate n reachable targets by sampling joint configs and reading FK."""
    targets = []
    for _ in range(n):
        q = pin.randomConfiguration(model)
        T = forward_kinematics(model, data, q, ee_frame_id)
        targets.append(T.copy())
    return targets


def run_bench(model, data, ee_frame_id, n=200, seed=0):
    rng = np.random.default_rng(seed)
    targets = sample_reachable_targets(model, data, ee_frame_id, n, rng)
    cfg = IKConfig()
    stats = {"converged": 0, "iters": [], "wall_ms": []}
    q_home = pin.neutral(model)
    for T in targets:
        t0 = time.perf_counter()
        res = inverse_kinematics(model, data, T, ee_frame_id, q_home, cfg)
        dt_ms = (time.perf_counter() - t0) * 1e3
        stats["converged"] += int(res.converged)
        stats["iters"].append(res.iters)
        stats["wall_ms"].append(dt_ms)
    print(f"converged: {stats['converged']}/{n}")
    print(f"iters  median={np.median(stats['iters']):.0f} "
          f"p95={np.percentile(stats['iters'], 95):.0f}")
    print(f"wall   median={np.median(stats['wall_ms']):.2f} ms "
          f"p95={np.percentile(stats['wall_ms'], 95):.2f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--urdf", required=True)
    ap.add_argument("--ee", default="panda_hand",
                    help="Name of the end-effector frame in the URDF.")
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    model = pin.buildModelFromUrdf(args.urdf)
    data = model.createData()
    ee_id = model.getFrameId(args.ee)
    if ee_id == model.nframes:
        raise SystemExit(f"Frame {args.ee!r} not found in URDF")
    print(f"Model nq={model.nq} nv={model.nv} nframes={model.nframes} "
          f"ee_frame={args.ee}(id={ee_id})")
    run_bench(model, data, ee_id, n=args.n)


if __name__ == "__main__":
    main()
```

### 2.2 Why these specific design choices

- **Frame convention: `LOCAL_WORLD_ALIGNED`.** Pinocchio exposes three
  reference frames for the Jacobian (`LOCAL`, `WORLD`, `LOCAL_WORLD_ALIGNED`).
  `LOCAL_WORLD_ALIGNED` keeps the origin at the end-effector but aligns the
  axes with the world frame, so the linear part of the twist is a world-frame
  velocity you can compare directly against a world-frame position target.
  Using the wrong frame here is the most common bug in hand-rolled IK and
  typically manifests as drift that is configuration-dependent rather than
  constant.
- **Error is `log(T_we^-1 T_target)` rotated into world-aligned axes.** The
  matrix-log on $SE(3)$ gives a proper geodesic error that reduces to the
  usual position error when rotation is correct and to the axis-angle
  rotation error when position is correct (Euler-angle error introduces a
  gimbal-lock singularity unrelated to the robot). `pin.log` returns the
  twist in the *body* frame of its argument, so we left-multiply its linear
  and angular parts by `T_we.rotation` to put the residual on the same
  world-aligned axes as the `LOCAL_WORLD_ALIGNED` Jacobian. Without that
  rotation, a 180° yaw of the target makes `-J^T err` point away from the
  target along world $x$ and the solver diverges.
- **Damped least squares.** The pseudoinverse $J^+$ blows up at singularities.
  DLS replaces $J^+ = (J^\top J)^{-1} J^\top$ with $(J^\top J + \lambda^2 I)^{-1} J^\top$,
  which trades exact feasibility near singularities for numerical stability.
  This is the "Levenberg–Marquardt" step for IK; the choice of $\lambda$ sets
  the trade-off. $\lambda = 10^{-2}$ is a reasonable default for a standard
  7-DoF arm; vary $\lambda$ by the smallest singular value of $J$ for
  adaptive damping.
- **Backtracking line search.** Without a line search, DLS with a full step
  can overshoot and oscillate. Halving `step` until `|err_new| < |err|` is
  the simplest non-monotone-safe schedule that is still monotone in the
  error norm.
- **Joint-limit clipping.** For redundant arms the null-space can carry the
  solution past joint limits; a projection back into $[q_{\min}, q_{\max}]$
  after each step keeps the solution feasible. A more principled version
  replaces clipping with a null-space joint-limit avoidance gradient.
- **Seed from a reachable configuration.** Numerical IK is local. Always
  seed from `pin.neutral(model)` or the previous commanded configuration;
  seeding from `pin.randomConfiguration(model)` works for benchmarks but is
  the wrong default in a controller.

### 2.3 Tying this back to the foundations (mod-101/exercise-03)

- The product-of-exponentials (PoE) FK is what `pin.forwardKinematics`
  evaluates; Pinocchio stores spatial inertias and joint placements and does
  the composition efficiently via the standard recursive algorithms (RNEA,
  CRBA, ABA) described in Featherstone's rigid-body-dynamics textbook.
- The Jacobian returned by `getFrameJacobian` is the relation
  $\mathcal{V} = J(\theta)\dot\theta$. At singularities $J$ drops rank and
  DLS lets the solver "give up" on the lost direction gracefully.
- The log-map error uses $\log : SE(3) \to \mathfrak{se}(3)$. The 6-vector
  returned by `pin.log(T_\text{we}^{-1} T_\text{target}).vector` is exactly the
  twist that, integrated for one second in the EE *body* frame, would carry
  $T_\text{we}$ onto $T_\text{target}$. Rotating the linear and angular parts
  by $R_\text{we}$ re-expresses that same twist in the `LOCAL_WORLD_ALIGNED`
  axes used by the Jacobian.

### 2.4 Required artifact: short analysis section (paste into submission)

> Convergence summary on 200 reachable targets, Panda 7-DoF, seed = home
> configuration, $\lambda = 10^{-2}$, tolerances $10^{-4}$ m / $10^{-3}$ rad:
>
> - Converged: expect ≥ 95 %. The failures are near-singular or very
>   far-reach targets.
> - Iterations: expect median 10–30, p95 under 100.
> - Wall time: expect median 1–3 ms on a modern CPU; p95 under 10 ms.
>
> (Numbers depend on the CPU, Pinocchio build, and whether you compiled with
> SIMD; record your actual measurements rather than quoting these.)

## 3. Validation steps

1. **FK sanity.** Pick a known configuration — e.g., all zeros for the
   Panda — and assert `forward_kinematics(... q=0 ...).translation` matches
   the value `pin.forwardKinematics` prints from a Pinocchio example script.
2. **FK ⇆ IK round-trip.** Sample $q$ uniformly in joint limits, compute
   $T = \text{FK}(q)$, run IK from `pin.neutral(model)` to $T$, assert
   residual $\|\text{err}\| < 10^{-3}$ and verify that the solver's returned
   $q'$ reaches $T$ when re-run through FK (not necessarily $q' = q$, because
   redundancy admits multiple solutions).
3. **Singularity probe.** Set a target on the arm's fully-extended shell
   (translation set to `L_total` along the base-to-tool axis at the zero
   configuration). Verify DLS still returns a residual error whose rotation
   part is small; the linear part may stall — this is correct behavior.
4. **Joint-limit probe.** Pick a target outside the reachable workspace
   (e.g., 2 m above the base). Verify the solver returns `converged=False`
   with `|err|` bounded by the DLS residual, not NaN. NaNs here indicate
   missing clip-to-limits.
5. **Frame-convention swap.** Swap `LOCAL_WORLD_ALIGNED` for `LOCAL` in
   `getFrameJacobian` and in `pin.log(target.actInv(T_we)).vector`. Confirm
   convergence is similar; confirm that if you swap one but not the other
   the solver diverges — this is the expected failure that shows you have
   the frames right.
6. **Determinism.** Fix the seed, re-run the bench twice, assert bit-exact
   iteration counts. Nondeterminism almost always comes from using
   `pin.randomConfiguration` without seeding its RNG.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Loads URDF and prints model stats | Cannot load | Loads without `nq/nv` printout | Loads, prints `nq`, `nv`, `nframes`, verifies end-effector frame exists |
| FK uses `forwardKinematics` + `updateFramePlacement(s)` | Hand-rolls transforms | Calls `forwardKinematics` but reads `oMi` instead of `oMf` for a frame | Uses `oMf[ee_frame_id]` after `updateFramePlacement` |
| IK uses $SE(3)$ log-map error | Position only | Position + Euler-angle rotation | `pin.log(target.actInv(T_we)).vector` |
| Jacobian frame convention stated and consistent | Not stated | Stated but inconsistent with error | `LOCAL_WORLD_ALIGNED` for both, or `LOCAL` for both |
| Damped least squares with line search | Pseudoinverse only | DLS without line search | DLS + backtracking line search |
| Joint-limit handling | None | Clipping without respecting continuous joints | Clipping only finite-limit joints, or a null-space gradient |
| Benchmark reports iters, wall-time, convergence rate | Missing | Reports one metric | Reports all three on a sampled target set |
| Common frame-convention bug described in analysis | Not discussed | Mentioned | Includes the `LOCAL`/`LOCAL_WORLD_ALIGNED` swap experiment |

**Pass threshold:** 12 / 16 and no 0 on the "SE(3) log-map error" or "DLS +
line search" rows.

## 5. Common mistakes

- **Euler-angle error.** Treating orientation error as `target_rpy - current_rpy`
  component-wise. This introduces a spurious gimbal-lock singularity, makes
  the error non-geodesic, and silently biases large rotations. Use
  `pin.log(T_err).vector` or an equivalent axis-angle form.
- **`oMi` vs `oMf`.** `data.oMi[j]` is the joint placement in the world
  frame — not the end-effector frame. You almost always want the *frame*
  placement, which is `data.oMf[frame_id]` after `updateFramePlacement(s)`.
  Reading `oMi` of the last joint is a configuration-dependent offset error
  equal to the fixed `jMf` transform from the URDF.
- **Mixed Jacobian conventions.** Using `LOCAL` for the Jacobian but
  computing the error in world axes (or vice versa) silently produces a
  Jacobian that is wrong by an adjoint. The error norm will still decrease
  on average but converge much slower and orbit near singularities.
- **Un-damped pseudoinverse.** $J^+$ is pathological at singularities;
  `numpy.linalg.pinv(J) @ err` will throw huge step sizes at near-singular
  configurations. DLS is the standard fix; adaptive damping is better.
- **No line search.** With a full Gauss-Newton step, DLS can overshoot
  curved regions of the error landscape. The symptom is oscillation between
  two configurations with no progress.
- **Clipping continuous joints.** Pinocchio uses $\pm\infty$ (or sentinel
  values depending on build) for continuous-joint limits. Clipping them to
  `lowerPositionLimit`/`upperPositionLimit` without checking `isfinite`
  produces NaNs on some builds and silent errors on others.
- **Seeding with `pin.randomConfiguration` for a controller.** Random
  seeding is for benchmarks. In a controller, seed with the previous
  commanded configuration; otherwise the IK can jump across null-space
  branches and command a large joint motion.
- **Testing only on reachable targets.** A real IK solver must degrade
  gracefully on unreachable targets. Report `converged=False` + residual,
  not "throws an exception" or "returns NaN".

## 6. References

- Pinocchio documentation (official project, Stack-of-Tasks).
  <https://stack-of-tasks.github.io/pinocchio/>
- Pinocchio GitHub (official source for the frame-convention API used above).
  <https://github.com/stack-of-tasks/pinocchio>
- `example-robot-data` (official repository of reference URDFs used in
  Pinocchio examples, including Panda).
  <https://github.com/Gepetto/example-robot-data>
- Lynch, K. M., and Park, F. C., *Modern Robotics: Mechanics, Planning, and
  Control*, Cambridge University Press — PoE forward kinematics, $SE(3)$
  log-map, Jacobian analysis.
  <https://hades.mech.northwestern.edu/index.php/Modern_Robotics>
- Siciliano, B., Sciavicco, L., Villani, L., Oriolo, G., *Robotics:
  Modelling, Planning and Control*, Springer — damped-least-squares IK and
  manipulability treatment.
  <https://link.springer.com/book/10.1007/978-1-84628-642-1>
- NIST, *AI Risk Management Framework (AI RMF 1.0)*. The *Measure* function
  is why this solution instruments iteration count, residual error, and
  wall-time — not just a pass/fail bit.
  <https://www.nist.gov/itl/ai-risk-management-framework>
