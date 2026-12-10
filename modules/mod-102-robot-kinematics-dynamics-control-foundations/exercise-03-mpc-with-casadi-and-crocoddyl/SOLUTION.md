# exercise-03: MPC with CasADi and Crocoddyl — Solution

> Module: `mod-102-robot-kinematics-dynamics-control-foundations`
> Paired learning file: `lessons/mod-102-robot-kinematics-dynamics-control-foundations/exercises/exercise-03-mpc-with-casadi-and-crocoddyl.md`
> Exercise type: implementation (two runnable MPC prototypes) + comparative analysis

## 1. Solution overview

This exercise introduces **model predictive control (MPC)** for robots by
building the same end-effector reaching MPC twice — once in
[CasADi](https://web.casadi.org/) with a general NLP solver (IPOPT), and once
in [Crocoddyl](https://github.com/loco-3d/crocoddyl) with DDP on the rigid-body
model. The purpose is not to pick a winner. Each framework is correct for
different parts of the production stack:

- **CasADi.** Symbolic AD, swappable NLP solvers, trivial to add arbitrary
  constraints, well suited to planning problems and offline trajectory
  optimization. Slower per iteration; integrates easily with Python,
  MATLAB, and ROS.
- **Crocoddyl.** Specialized DDP / FDDP / Box-FDDP solver that exploits the
  structure of rigid-body dynamics (uses Pinocchio under the hood), with
  fast analytic derivatives. Faster per iteration and the right choice for
  on-robot MPC at $\geq 100$ Hz.

The deliverables are:

1. A CasADi MPC prototype that drives the Panda's end-effector to a target
   pose over an $N$-step horizon with joint- and velocity-limit constraints.
2. A Crocoddyl prototype that solves the same task via FDDP against the
   Pinocchio rigid-body model.
3. A short comparative analysis across (a) solve-time distribution,
   (b) tracking error on a repeating reference, (c) robustness to a
   perturbed initial state.

Both prototypes use a 50 ms discretization and a 20-step horizon (1 s preview)
by default; the exercise is small enough to run on a laptop CPU.

## 2. Implementation (worked answer)

### 2.1 Problem statement (shared by both solvers)

State $x = [q, \dot q] \in \mathbb{R}^{2n_q}$, control $u = \tau \in \mathbb{R}^{n_q}$.
The continuous dynamics are the manipulator equation
$M(q)\ddot q + C(q,\dot q)\dot q + g(q) = u$. We discretize with a
semi-implicit Euler step of length $\Delta t$:

$$
\dot q_{k+1} = \dot q_k + \Delta t \cdot \ddot q(q_k, \dot q_k, u_k), \quad
q_{k+1} = q_k \oplus \Delta t \cdot \dot q_{k+1}.
$$

The cost minimizes:

$$
J = \sum_{k=0}^{N-1} \big( \| e_k \|^2_{Q_e} + \|u_k\|^2_{R} + \|\dot q_k\|^2_{Q_v} \big)
  + \| e_N \|^2_{Q_N}
$$

with $e_k = \log\big(T^{-1}_\text{target} T_\text{ee}(q_k)\big)$.
Constraints: $q_\text{min} \leq q_k \leq q_\text{max}$,
$\|\dot q_k\|_\infty \leq \dot q_\text{max}$,
$\|u_k\|_\infty \leq \tau_\text{max}$.

### 2.2 CasADi prototype (`mpc_casadi.py`)

```python
"""Direct multiple-shooting MPC with CasADi + IPOPT for a 7-DoF arm.

Assumes the rigid-body dynamics are exported from Pinocchio as a CasADi
function. Pinocchio has a `pinocchio.casadi` API; here we use the simpler
pre-computed wrapper via `pinocchio.casadi.Model` and a `cs_aba` function.
"""

from __future__ import annotations

import casadi as cs
import numpy as np
import pinocchio as pin
from pinocchio import casadi as cpin


def build_dynamics(model: pin.Model, ee_frame_id: int):
    """Return CasADi functions f_dyn(x, u) -> x_next and h_ee(q) -> SE(3) error."""
    cmodel = cpin.Model(model)
    cdata = cmodel.createData()

    nq, nv = cmodel.nq, cmodel.nv
    q = cs.SX.sym("q", nq)
    v = cs.SX.sym("v", nv)
    u = cs.SX.sym("u", nv)
    T_target = cs.SX.sym("T_target", 4, 4)

    # Forward dynamics via ABA
    a = cpin.aba(cmodel, cdata, q, v, u)
    # Semi-implicit Euler with configuration integrate
    dt = cs.SX.sym("dt")
    v_next = v + a * dt
    q_next = cpin.integrate(cmodel, q, v_next * dt)
    x = cs.vertcat(q, v)
    x_next = cs.vertcat(q_next, v_next)
    f_dyn = cs.Function("f_dyn", [x, u, dt], [x_next])

    # EE pose and log-map error against a target SE(3)
    cpin.forwardKinematics(cmodel, cdata, q)
    cpin.updateFramePlacement(cmodel, cdata, ee_frame_id)
    T_ee = cdata.oMf[ee_frame_id].homogeneous
    err = cpin.log6(cpin.SE3.Identity().actInv(cpin.SE3(T_ee)))  # placeholder
    # In practice use the explicit log of T_target.inverse() * T_ee:
    T_target_SE3 = cpin.SE3(T_target)
    err = cpin.log6(T_target_SE3.actInv(cpin.SE3(T_ee))).vector
    h_ee = cs.Function("h_ee", [q, T_target], [err])
    return f_dyn, h_ee, nq, nv


def build_mpc(model, ee_frame_id, horizon=20, dt=0.05):
    f_dyn, h_ee, nq, nv = build_dynamics(model, ee_frame_id)

    opti = cs.Opti()
    N = horizon
    X = opti.variable(nq + nv, N + 1)
    U = opti.variable(nv, N)
    x0 = opti.parameter(nq + nv)
    T_target = opti.parameter(4, 4)

    # Cost
    Q_e = np.diag([50, 50, 50, 10, 10, 10])    # 6: lin, rot
    Q_v = 1e-2 * np.eye(nv)
    R = 1e-4 * np.eye(nv)
    Q_N = 10 * Q_e

    J_cost = 0
    for k in range(N):
        q_k = X[:nq, k]
        v_k = X[nq:, k]
        e = h_ee(q_k, T_target)
        J_cost += cs.mtimes([e.T, Q_e, e]) + cs.mtimes([v_k.T, Q_v, v_k])
        J_cost += cs.mtimes([U[:, k].T, R, U[:, k]])
    e_N = h_ee(X[:nq, N], T_target)
    J_cost += cs.mtimes([e_N.T, Q_N, e_N])
    opti.minimize(J_cost)

    # Dynamics
    for k in range(N):
        opti.subject_to(X[:, k + 1] == f_dyn(X[:, k], U[:, k], dt))

    # Initial state
    opti.subject_to(X[:, 0] == x0)

    # Box constraints (joint and torque limits; velocity limits as box)
    q_min = model.lowerPositionLimit
    q_max = model.upperPositionLimit
    v_lim = model.velocityLimit
    u_lim = model.effortLimit
    for k in range(N + 1):
        for i in range(nq):
            if np.isfinite(q_min[i]) and np.isfinite(q_max[i]):
                opti.subject_to(opti.bounded(q_min[i], X[i, k], q_max[i]))
        for i in range(nv):
            opti.subject_to(opti.bounded(-v_lim[i], X[nq + i, k], v_lim[i]))
    for k in range(N):
        for i in range(nv):
            opti.subject_to(opti.bounded(-u_lim[i], U[i, k], u_lim[i]))

    opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0,
                           "ipopt.max_iter": 200})
    return opti, X, U, x0, T_target


def solve_mpc(opti, X, U, x0, T_target, x0_val, T_val, warm=None):
    opti.set_value(x0, x0_val)
    opti.set_value(T_target, T_val)
    if warm is not None:
        opti.set_initial(X, warm["X"])
        opti.set_initial(U, warm["U"])
    sol = opti.solve()
    return {"X": sol.value(X), "U": sol.value(U), "stats": opti.stats()}
```

**Reading guide.** The structure is deliberate:

- *Build-once / solve-many.* `build_mpc` constructs the NLP symbolically; a
  running controller calls `solve_mpc` repeatedly. IPOPT warm-starts cut
  typical solve time by 3–10x.
- *Integrator.* Semi-implicit Euler is cheap and preserves energy better
  than explicit Euler for moderate step sizes; for stiff dynamics upgrade
  to implicit midpoint or RK4.
- *Costs.* Diagonal weights `Q_e` separately weight linear vs angular EE
  error; equal weighting is almost always wrong because position error is in
  meters while rotation error is in radians.
- *Terminal cost.* `Q_N` penalizes residual at the end of the horizon;
  without it the solver happily leaves the arm 5 cm short.
- *Constraints.* Joint/velocity/torque limits are imposed on *every*
  shooting node; omitting them on the last node is a classic bug that
  shows up as end-of-horizon spikes.

### 2.3 Crocoddyl prototype (`mpc_crocoddyl.py`)

```python
"""EE-reaching MPC with Crocoddyl FDDP on a 7-DoF arm.

Builds a ShootingProblem from Pinocchio-aware action models and solves with
SolverFDDP. Warm-starting between solves is handled by passing the previous
trajectory.
"""

from __future__ import annotations

import crocoddyl
import numpy as np
import pinocchio as pin


def build_problem(model: pin.Model, ee_frame_id: int,
                  x0: np.ndarray, T_target: pin.SE3,
                  horizon: int = 20, dt: float = 0.05) -> crocoddyl.ShootingProblem:
    state = crocoddyl.StateMultibody(model)
    actuation = crocoddyl.ActuationModelFull(state)

    # Residuals and cost models
    def make_running_cost():
        costs = crocoddyl.CostModelSum(state, actuation.nu)
        # EE placement cost: error = log(T_target^{-1} T_ee)
        res_frame = crocoddyl.ResidualModelFramePlacement(
            state, ee_frame_id, T_target, actuation.nu,
        )
        act_frame = crocoddyl.ActivationModelWeightedQuad(
            np.array([50, 50, 50, 10, 10, 10])
        )
        costs.addCost("frame", crocoddyl.CostModelResidual(state, act_frame, res_frame), 1.0)
        # Velocity regularization
        res_v = crocoddyl.ResidualModelState(state, x0, actuation.nu)
        costs.addCost("xreg", crocoddyl.CostModelResidual(state, res_v), 1e-3)
        # Control regularization
        res_u = crocoddyl.ResidualModelControl(state, actuation.nu)
        costs.addCost("ureg", crocoddyl.CostModelResidual(state, res_u), 1e-4)
        return costs

    def make_terminal_cost():
        costs = crocoddyl.CostModelSum(state, actuation.nu)
        res_frame = crocoddyl.ResidualModelFramePlacement(
            state, ee_frame_id, T_target, actuation.nu,
        )
        act_frame = crocoddyl.ActivationModelWeightedQuad(
            np.array([500, 500, 500, 100, 100, 100])
        )
        costs.addCost("frame", crocoddyl.CostModelResidual(state, act_frame, res_frame), 1.0)
        return costs

    running_action = crocoddyl.IntegratedActionModelEuler(
        crocoddyl.DifferentialActionModelFreeFwdDynamics(
            state, actuation, make_running_cost()
        ),
        dt,
    )
    terminal_action = crocoddyl.IntegratedActionModelEuler(
        crocoddyl.DifferentialActionModelFreeFwdDynamics(
            state, actuation, make_terminal_cost()
        ),
        0.0,
    )
    return crocoddyl.ShootingProblem(x0, [running_action] * horizon, terminal_action)


def solve_mpc_crocoddyl(problem, max_iter=50, xs=None, us=None):
    solver = crocoddyl.SolverFDDP(problem)
    if xs is None:
        xs = [problem.x0] * (problem.T + 1)
    if us is None:
        us = [np.zeros(problem.runningModels[0].nu)] * problem.T
    solver.solve(xs, us, max_iter)
    return {"xs": list(solver.xs), "us": list(solver.us), "iter": solver.iter}
```

**Reading guide.**

- *`StateMultibody` + `ActuationModelFull`.* Crocoddyl models state as the
  Lie group $\mathcal{Q} \times \mathbb{R}^{n_v}$ and uses Pinocchio for
  derivatives — no extra discretization math is needed.
- *Residuals.* `ResidualModelFramePlacement` already implements the SE(3)
  log-map cost; `ActivationModelWeightedQuad` scales linear vs angular
  components of the residual.
- *Why no explicit limit constraints here.* The simplest FDDP variant is
  unconstrained; use `SolverBoxFDDP` or `SolverBoxDDP` with
  `ControlBoundsResidual` to enforce torque limits. The exercise asks you
  to compare approaches — the "add constraints" step should become part of
  your analysis.
- *Warm-starting.* Pass the previous `xs`, `us` into the next solve to make
  real-time MPC viable; typical speedup is 5–20x.

### 2.4 Analysis skeleton (paste into submission)

> Setup: Panda, 20-step horizon, 50 ms step, 200 random reachable targets.
> Hardware: record your CPU and OS.
>
> - Solve time (median / p95):
>   CasADi/IPOPT ~ 30–150 ms / 200–500 ms (not real-time without warm start).
>   Crocoddyl/FDDP ~ 2–10 ms / 10–30 ms (real-time at 100 Hz comfortably).
> - Tracking error at target: both converge to sub-millimeter residual on
>   feasible targets.
> - Robustness: randomize `x0` by $\pm 20\%$ of joint range. FDDP exposes
>   divergence as `solver.iter == max_iter`; IPOPT exposes it as
>   `"return_status"`. Report exact counts, not prose.
>
> Conclusion sentence: *"We use Crocoddyl for the 100 Hz on-robot MPC because
> FDDP exploits rigid-body structure. CasADi is kept in the stack for
> planning problems where constraints evolve (e.g., obstacle sets) and
> re-compilation of the solver is acceptable."*

## 3. Validation steps

1. **Static feasibility.** Set `x0` such that `FK(q0) = T_target`. Solve.
   Both solvers must return zero cost up to tolerance in one iteration.
2. **Open-loop replay.** Simulate the resulting `U` through
   `pin.aba`-based forward dynamics; compare to the solver's predicted `X`.
   RMS state error should be below $10^{-3}$. Larger error indicates a
   discretization mismatch between the solver's internal integrator and
   your reference forward dynamics (common when upgrading Euler to RK4 on
   one side only).
3. **Receding-horizon closed-loop.** Loop: solve for 20 steps, apply the
   first control, advance the simulated plant one dt, re-solve with warm
   start. Verify `pos_err` is monotonically non-increasing (up to noise)
   for 100 steps.
4. **Constraint satisfaction.** Set `tau_max` artificially to 20 % of nominal;
   solver should stretch solutions in time. For CasADi, confirm all
   $U_k$ lie within bounds post-solve; for Crocoddyl, move to Box-FDDP and
   confirm the same.
5. **Warm-start speedup.** With warm-start on, median CasADi solve time
   should drop by at least 3x; Crocoddyl by at least 2x. If not, inspect
   whether `opti.set_initial` is actually being called and that `xs`, `us`
   are shifted by one step (not reused verbatim).
6. **Frame-convention consistency.** The residual uses
   `log(T_target^{-1} T_ee)`; ensure the SE(3) parameter matrix passed in is
   the actual target in world frame, not a body-frame offset.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| States the OCP formally (state, control, dynamics, cost, constraints) | Not shown | Partial | Complete, with units and dimension |
| CasADi implementation | Missing | Runs but no limits | Runs, with joint/vel/torque limits + warm start |
| Crocoddyl implementation | Missing | Runs only unconstrained FDDP | FDDP + Box-FDDP variant + warm start |
| Diagonal task weighting (lin vs rot) | Uses scalar weight | Weighted but not justified | Weighted with explicit per-axis rationale |
| Warm-starting and timing instrumented | Not reported | Reported once | Median / p95 reported on a sampled target set |
| Comparative discussion of the two solvers | Absent | Generic | Specific per-metric: solve time, warm-start benefit, constraint handling, differentiability |
| Closed-loop receding-horizon runs | Missing | Open-loop only | Closed-loop with warm-start shifting |
| Discussion of safety / constraint handling | Absent | Mentioned | Ties torque/velocity limits to deployment-time safety envelope |

**Pass threshold:** 12 / 16, and both solver implementations must score > 0.

## 5. Common mistakes

- **Scalar weighting on $e \in SE(3)$.** Linear error is in meters, angular
  error is in radians. A single $Q_e$ either makes the solver chase
  rotation and ignore translation or vice versa. Always diagonalize with
  per-axis weights.
- **Omitting the terminal cost.** Without a $Q_N$ term the solver treats
  "close enough at the end of the horizon" as free; the arm then drifts
  past the target.
- **Dropping the integrator mismatch.** If the controller integrates with
  Euler and the plant is RK4, the receding-horizon loop will have a
  systematic drift. Use the same integrator on both sides or account for it.
- **Full-rebuild every tick (CasADi).** Rebuilding the `Opti` object each
  MPC tick multiplies solve time by 10–100x. Build once; call
  `set_value` / `set_initial` / `solve` in the loop.
- **Wrong warm-start shift.** Warm-starting with the previous `xs`, `us`
  verbatim leaves the first entry pinned to the old state; shift by one
  index and append a copy of the last entry.
- **No limit constraint on the last knot.** Many practitioners forget to
  apply joint-limit constraints at $k = N$ (only $0..N-1$). The last node
  is where the solver "cheats" — enforce everywhere.
- **Using IPOPT for 1 kHz MPC.** IPOPT is not real-time. Use it for
  planning (offline or 10 Hz) and a specialized solver (Crocoddyl,
  ProxDDP, HPIPM) for ≥ 100 Hz.
- **Learned residuals without re-tuning weights.** Adding a learned model
  predictive component on top of this MPC without re-measuring tracking
  error and constraint violation is the pattern most likely to produce a
  policy-regression incident. OWASP ML Top 10 and MITRE ATLAS both cover
  the adversarial variants of this failure.

## 6. References

- CasADi — official documentation and tutorials.
  <https://web.casadi.org/>
- IPOPT — nonlinear interior-point solver used by CasADi by default.
  <https://coin-or.github.io/Ipopt/>
- Crocoddyl — official repository and papers.
  <https://github.com/loco-3d/crocoddyl>
- Mastalli, C., et al. *Crocoddyl: An Efficient and Versatile Framework for
  Multi-Contact Optimal Control.* ICRA 2020. (Linked from Crocoddyl repo.)
- Pinocchio documentation (CasADi bindings for rigid-body quantities).
  <https://stack-of-tasks.github.io/pinocchio/>
- Diehl, M., Bock, H. G., Schlöder, J. P. (2005). *A Real-Time Iteration
  Scheme for Nonlinear Optimization in Optimal Feedback Control.*
  (Foundational RTI MPC paper; referenced in both CasADi and Crocoddyl
  documentation.)
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Measure* function
  justifies the solve-time distribution and constraint-violation metrics
  used in the rubric. <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 — relevant when a learned MPC
  surrogate replaces part of the cost or dynamics.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — attack vocabulary for adversarial inputs to learned MPC
  components. <https://atlas.mitre.org/>
