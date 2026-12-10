# exercise-04: Whole-Body-QP Controller Walkthrough — Solution

> Module: `mod-102-robot-kinematics-dynamics-control-foundations`
> Paired learning file: `lessons/mod-102-robot-kinematics-dynamics-control-foundations/exercises/exercise-04-whole-body-qp-controller-walkthrough.md`
> Exercise type: walkthrough + partially runnable reference (QP formulation + solve)

## 1. Solution overview

Whole-body QP control (WBQP) is the industry-standard low-level controller
for floating-base robots (humanoids, quadrupeds, manipulators with a mobile
base) that need to satisfy multiple **prioritized or weighted tasks** while
respecting **physical constraints**: contact friction cones, torque limits,
non-slipping contacts, and under-actuation of the floating base.

The exercise walks you through:

1. The formal QP formulation (decision variables, constraints, costs).
2. A worked priority stack for a humanoid torso-balance + arm-reach task.
3. A runnable Python prototype that builds and solves the QP via
   [Pinocchio](https://stack-of-tasks.github.io/pinocchio/) for rigid-body
   quantities and [proxsuite](https://github.com/Simple-Robotics/proxsuite)
   (or qpOASES / OSQP as drop-in replacements) for the QP.
4. A short analysis that demonstrates how task weighting changes behavior
   and where hierarchical (strict-priority) QPs matter.

The goal is not to ship a controller but to make the formulation concrete
enough that an RMLE can (a) read a WBQP paper and recognize every term and
(b) decide where a learned residual or learned cost can safely slot in.

## 2. Implementation (worked answer)

### 2.1 Decision variables

For a floating-base robot with $n_v$ velocity DoF (6 floating + $n_a$
actuated) and $n_c$ contact points (each generating a 3D linear wrench on a
point-contact, or a 6D wrench on a patch contact), the QP decision vector is:

$$ z = \begin{bmatrix} \ddot q \\ \tau \\ \lambda \end{bmatrix}, \quad
   \ddot q \in \mathbb{R}^{n_v}, \quad
   \tau \in \mathbb{R}^{n_a}, \quad
   \lambda \in \mathbb{R}^{3 n_c}. $$

Three choices follow:

- *Joint-acceleration-based WBQP (used below).* Decision variables are the
  generalized accelerations, actuator torques, and contact forces. This is
  the formulation in OpenSoT, TSID, and most humanoid control papers.
- *Joint-velocity-based WBQP.* Replace $\ddot q$ with $\dot q$ and integrate;
  simpler but misses contact-force feedback.
- *Direct-torque WBQP.* Decision variable is $\tau$ only, with contact
  wrenches coming from a separate contact solver. Harder to prove feasibility.

### 2.2 Constraints

- **Equations of motion (equality).** With contact Jacobians $J_c$:
  $$ M(q)\ddot q + h(q,\dot q) = S^\top \tau + J_c^\top \lambda, $$
  where $S$ is the actuation selection matrix (zeros for the floating base,
  identity for actuated joints). This is $n_v$ equations.
- **No-slip contact (equality).** For each stable contact $i$:
  $$ J_{c,i} \ddot q + \dot J_{c,i} \dot q = 0. $$
  This is $3$ rows per linear contact (or $6$ rows per planar / patch contact).
  Soft contacts relax to $\|\cdot\| \leq \epsilon$.
- **Friction cone (inequality).** Linearize each contact's friction cone with
  a $k$-sided pyramid: $A_f \lambda_i \leq 0$, including the normal-force
  $\geq 0$ row. Typical $k = 4$ (square pyramid).
- **Torque limits (inequality).** $-\tau_\text{max} \leq \tau \leq \tau_\text{max}$.
- **Joint position / velocity limits (via acceleration).**
  The Del Prete-style trick turns position/velocity limits on $q$, $\dot q$ into
  acceleration bounds applied at this tick:
  $$\ddot q_i \leq \frac{\dot q_\text{max,i} - \dot q_i}{\Delta t}, \quad
    \ddot q_i \leq \frac{2(q_\text{max,i} - q_i - \Delta t \dot q_i)}{\Delta t^2}, \dots$$
  Both sides, min-combined.

### 2.3 Costs (soft tasks)

Each task $k$ contributes a quadratic cost of the form $\|J_k \ddot q + \dot J_k \dot q - \ddot x_k^*\|^2_{W_k}$,
where $\ddot x_k^*$ is the desired task-space acceleration (typically a PD on
the task's error). Typical tasks:

| Task | Dimension | Typical weight |
|---|---|---|
| Center-of-mass (CoM) tracking | 3 | 10–100 |
| Base orientation / stability | 3 | 100–1000 |
| Swing-foot pose (bipeds, quads) | 6 | 100–1000 when swinging |
| End-effector pose for manipulation | 6 | 10–100 |
| Posture regularization (joint-space PD) | $n_a$ | 0.1–1 |
| Momentum / angular momentum shaping | 3 or 6 | 1–10 |

Strict priorities (as in the classical Siciliano / Kanoun / Mansard
"hierarchical QP") are implemented either as (a) sequential QPs where the
higher-priority task's active-set becomes equality for the lower-priority QP,
or (b) a single QP with weights separated by multiple orders of magnitude
(the "soft priority" approximation that is good enough for most robots).

### 2.4 Runnable reference: `wbqp.py`

```python
"""Floating-base whole-body QP for a humanoid-style robot.

The reference runs on a Pinocchio model with a `free-flyer` root (6 DoF
floating base) and a user-chosen list of contact frames. Tasks are stacked
as soft objectives with configurable weights; strict priorities are approximated
via weight separation. The QP is solved with proxsuite.

Dependencies:
    pip install pin crocoddyl proxsuite     # pin brings in Pinocchio
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pinocchio as pin
import proxsuite


Reference = pin.ReferenceFrame


# ---------------------------------------------------------------------------
# Task API
# ---------------------------------------------------------------------------

@dataclass
class TaskBlock:
    rows_A: np.ndarray    # shape (m, n_z) — Jacobian of task vs decision var z
    rows_b: np.ndarray    # shape (m,)     — target acceleration minus drift
    weight: float = 1.0


def se3_pd_target(T_cur: pin.SE3, T_des: pin.SE3,
                  v_cur: np.ndarray, v_des: np.ndarray,
                  kp: np.ndarray, kd: np.ndarray) -> np.ndarray:
    """Desired task-space acceleration for a 6-D SE(3) task."""
    err = pin.log(T_des.actInv(T_cur)).vector * (-1.0)
    v_err = v_des - v_cur
    return kp * err + kd * v_err


def ee_task(model, data, frame_id, q, v, T_des, v_des, kp, kd,
            n_v, n_tau, n_lambda) -> TaskBlock:
    """Build a 6-DoF EE pose task block that acts on ddq only."""
    reference = Reference.LOCAL_WORLD_ALIGNED
    pin.computeJointJacobians(model, data, q)
    pin.updateFramePlacement(model, data, frame_id)
    J = pin.getFrameJacobian(model, data, frame_id, reference)   # 6 x nv
    dJdq = pin.getFrameClassicalAcceleration(
        model, data, frame_id, reference
    ).vector   # 6
    # Note: `getFrameClassicalAcceleration` returns J*ddq + dJ*dq with ddq=0 at this call
    # when called in the Pinocchio pipeline; practitioners typically compute dJ*dq by
    # calling forwardKinematics with zero acceleration.
    T_cur = data.oMf[frame_id]
    v_cur = J @ v
    ddx_des = se3_pd_target(T_cur, T_des, v_cur, v_des, kp, kd)
    # rows: J ddq + dJ v - ddx_des = 0  -> A ddq = ddx_des - dJ v
    A = np.hstack([J, np.zeros((6, n_tau)), np.zeros((6, n_lambda))])
    b = ddx_des - dJdq
    return TaskBlock(rows_A=A, rows_b=b, weight=1.0)


# ---------------------------------------------------------------------------
# Constraint builders
# ---------------------------------------------------------------------------

def equations_of_motion(model, data, q, v, S, J_contacts,
                        n_v, n_tau, n_lambda) -> tuple[np.ndarray, np.ndarray]:
    """Return C, d such that C z = d encodes  M ddq + h = S^T tau + Jc^T lambda."""
    M = pin.crba(model, data, q)
    M = np.triu(M) + np.triu(M, 1).T
    h = pin.nonLinearEffects(model, data, q, v)
    Jc = np.vstack(J_contacts) if J_contacts else np.zeros((0, n_v))
    JcT = Jc.T
    # [M | -S^T | -Jc^T] z = -h
    C = np.hstack([M, -S.T, -JcT])
    d = -h
    return C, d


def contact_noslip(model, data, q, v, contact_frame_ids,
                   n_v, n_tau, n_lambda) -> tuple[np.ndarray, np.ndarray]:
    """Return C, d so that  J_c ddq + dJ_c v = 0 for stable contacts."""
    rows_A = []
    rows_b = []
    for fid in contact_frame_ids:
        pin.updateFramePlacement(model, data, fid)
        J = pin.getFrameJacobian(model, data, fid, Reference.LOCAL_WORLD_ALIGNED)[:3]  # linear part
        dJv = pin.getFrameClassicalAcceleration(
            model, data, fid, Reference.LOCAL_WORLD_ALIGNED
        ).vector[:3]
        rows_A.append(np.hstack([J, np.zeros((3, n_tau + n_lambda))]))
        rows_b.append(-dJv)
    if not rows_A:
        return np.zeros((0, n_v + n_tau + n_lambda)), np.zeros((0,))
    return np.vstack(rows_A), np.concatenate(rows_b)


def friction_cone_rows(mu: float, n_contacts: int, n_v: int, n_tau: int) -> np.ndarray:
    """Linearized 4-sided friction pyramid. Returns inequality rows on z."""
    # Per contact, linearized as:   lambda_z >= 0,  |lambda_x|, |lambda_y| <= mu lambda_z
    # Equivalent to G_i @ lambda_i <= 0 with 5 rows per contact.
    G_single = np.array([
        [ 0, 0, -1],              # -lambda_z <= 0  i.e. lambda_z >= 0
        [ 1, 0, -mu],
        [-1, 0, -mu],
        [ 0,  1, -mu],
        [ 0, -1, -mu],
    ])
    G = np.zeros((5 * n_contacts, 3 * n_contacts))
    for i in range(n_contacts):
        G[5*i:5*i+5, 3*i:3*i+3] = G_single
    return np.hstack([np.zeros((G.shape[0], n_v + n_tau)), G])


# ---------------------------------------------------------------------------
# Top-level solve
# ---------------------------------------------------------------------------

def solve_wbqp(model, data, q, v, S, contact_frame_ids, tasks: Sequence[TaskBlock],
               mu=0.6, tau_max=None) -> dict:
    n_v = model.nv
    n_tau = int(S.shape[0])
    n_contacts = len(contact_frame_ids)
    n_lambda = 3 * n_contacts
    n_z = n_v + n_tau + n_lambda

    # Refresh kinematics with zero acceleration so dJ*v is captured
    zero = np.zeros(n_v)
    pin.forwardKinematics(model, data, q, v, zero)
    pin.computeJointJacobians(model, data, q)
    J_contacts = []
    for fid in contact_frame_ids:
        pin.updateFramePlacement(model, data, fid)
        J_contacts.append(
            pin.getFrameJacobian(model, data, fid, Reference.LOCAL_WORLD_ALIGNED)[:3]
        )

    # Equality constraints: EoM + no-slip
    C_eom, d_eom = equations_of_motion(model, data, q, v, S, J_contacts,
                                       n_v, n_tau, n_lambda)
    C_cs, d_cs = contact_noslip(model, data, q, v, contact_frame_ids,
                                n_v, n_tau, n_lambda)
    A_eq = np.vstack([C_eom, C_cs]) if C_cs.size else C_eom
    b_eq = np.concatenate([d_eom, d_cs]) if C_cs.size else d_eom

    # Inequality constraints: friction cone + torque limits
    G_fric = friction_cone_rows(mu, n_contacts, n_v, n_tau)
    h_fric = np.zeros(G_fric.shape[0])
    if tau_max is None:
        tau_lim = model.effortLimit[-n_tau:]  # skip floating-base rows
    else:
        tau_lim = tau_max
    G_tau = np.zeros((2 * n_tau, n_z))
    G_tau[:n_tau, n_v:n_v + n_tau] = np.eye(n_tau)         # tau <= tau_max
    G_tau[n_tau:, n_v:n_v + n_tau] = -np.eye(n_tau)        # -tau <= tau_max
    h_tau = np.concatenate([tau_lim, tau_lim])
    G = np.vstack([G_fric, G_tau])
    h = np.concatenate([h_fric, h_tau])

    # Quadratic cost: sum_k w_k || A_k z - b_k ||^2
    H = np.zeros((n_z, n_z))
    g = np.zeros(n_z)
    for t in tasks:
        w = t.weight
        H += w * (t.rows_A.T @ t.rows_A)
        g += -w * (t.rows_A.T @ t.rows_b)
    # Tikhonov on all decision vars for numerical robustness
    H += 1e-8 * np.eye(n_z)

    qp = proxsuite.proxqp.dense.QP(n_z, A_eq.shape[0], G.shape[0])
    qp.init(H, g, A_eq, b_eq, G, None, h)   # G z <= h, no lower bound
    qp.solve()
    z = qp.results.x
    return {
        "ddq": z[:n_v],
        "tau": z[n_v:n_v + n_tau],
        "lambda": z[n_v + n_tau:],
        "info": qp.results.info,
    }
```

### 2.5 Walkthrough: humanoid torso-balance + arm-reach priority stack

Priorities (highest first), expressed as weighted tasks in a single QP:

1. **Equations of motion** — hard equality, weight ∞.
2. **Contact no-slip at both feet** — hard equality, weight ∞ (soft fallback
   is acceptable with a weight of $10^6$ if the solver struggles).
3. **Friction cone, torque limits, joint limits** — hard inequality.
4. **CoM task** — weight $10^3$. Drives the projection of CoM onto the
   support polygon to the reference point via a PD.
5. **Base orientation** — weight $10^2$. Keeps the torso upright.
6. **End-effector reach** — weight $10^1$. Secondary to balance.
7. **Posture regularization** — weight $10^{-1}$. Prevents null-space drift.

**Why these weights.** Separating the weights by at least one order of
magnitude approximates a strict priority: the balance tasks are met to
numerical precision before the reach task is honored, as long as the two
are not in direct conflict. When they conflict (e.g., reaching further than
the CoM can afford), the ordering is enforced by the magnitude.

**When to go hierarchical instead.** Use a strict hierarchical QP solver
(e.g., the one in `OpenSoT`, or a lexicographic LQ sequence) if (a) weight
separation introduces numerical ill-conditioning, or (b) you can prove the
higher-priority task is always *feasible* — which lets you use its active-set
as the equality constraint for the next level.

### 2.6 Where learned components slot in

- **Learned CoM reference.** A policy learned on recorded human CoM
  trajectories can produce $x_\text{CoM}^\text{ref}(t)$; the WBQP tracks it
  with full physical-constraint satisfaction. Most common and safest entry
  point.
- **Learned residual on the CoM-tracking acceleration.** Replace $\ddot x^*_\text{CoM}$
  with $\text{PD}(e) + f_\theta(\text{state})$. Validate against a
  configuration-space safety envelope.
- **Learned cost shaping.** Weights $W_k$ become state-dependent via a
  learned function. Most dangerous entry point; requires an OOD monitor on
  the input to $f_\theta$.
- **Not acceptable:** replacing the hard constraints (EoM, friction cone,
  limits) with a learned surrogate. Physics is cheap; the QP's feasibility
  guarantee is what makes the controller safe.

## 3. Validation steps

1. **Zero-task sanity.** Remove all tasks, keep only EoM + contacts + limits.
   The QP should return $\ddot q$ consistent with gravity and $\tau = $
   whatever holds the robot at rest against gravity. Any nonzero EE
   motion is a bug.
2. **CoM step.** Shift the CoM reference 10 cm laterally. CoM must track
   with the closed-loop bandwidth implied by $(K_p, K_d)$, and the ZMP
   (Zero-Moment Point) must remain inside the support polygon. If it
   doesn't, the CoM weight is too high or the gains too aggressive.
3. **Arm reach while balancing.** Attach a 2 kg mass to the EE in sim,
   command a reach 30 cm away. CoM task should hold; reach may lag.
4. **Priority swap.** Interchange CoM weight and EE weight. Observe the
   robot preferring reach over balance — it falls over. This is the
   expected failure mode and confirms the weights do what you say they do.
5. **Friction coefficient sweep.** Sweep $\mu \in [0.2, 0.9]$. Contact
   forces should respect the cone; at $\mu = 0.2$ the QP should either
   reduce the reach amplitude (soft tasks give way to inequalities) or
   report infeasibility.
6. **Torque-limit probe.** Reduce $\tau_\text{max}$ to 30 % of nominal. The
   QP should still return a solution but with worse EE tracking. Infeasibility
   at this bound indicates a conflict between no-slip and torque limit —
   change the task priorities or activate a slack variable.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Decision-variable choice justified | Not stated | Named ($\ddot q, \tau, \lambda$) without justification | Named and justified against two alternatives |
| Full QP written out | Missing or informal | Written but constraints missing | EoM + contact + limit + cone all written |
| Friction cone linearization explained | Not addressed | Shown but $\lambda_z \geq 0$ missing | Full $k$-sided pyramid with normal-force row |
| Task weighting scheme | Scalar / arbitrary | Per-task weights without rationale | Weights separated by ≥ 1 order of magnitude with explicit priority discussion |
| Comparison to strict hierarchical | Not mentioned | Mentioned | Trade-off discussed, with named solver families |
| Runnable prototype | Missing | Runs without contacts | Runs with contacts + cone + limits + tasks |
| Analysis walks through the priority swap | Not shown | Mentioned | Priority swap is executed and the failure mode is reported |
| Learned-component entry points enumerated | Not shown | Mentioned | Three entry points with safety discussion for each |

**Pass threshold:** 12 / 16 and no 0 on "Full QP written out" or
"Runnable prototype".

## 5. Common mistakes

- **Treating the floating base as actuated.** The selection matrix $S$ must
  zero out the first 6 rows (floating base). Forgetting this makes the QP
  "cheat" by pretending to apply 6D wrenches at the base that no motor can
  deliver.
- **Non-symmetrized $M$.** `pin.crba` returns an upper-triangular matrix;
  passing it to the QP as-is produces a non-symmetric $H$ and usually a
  non-PSD warning. Symmetrize.
- **Missing $\dot J \dot q$.** The task "desired acceleration" must be
  compared to $J\ddot q + \dot J \dot q$, not $J\ddot q$. The missing drift
  term is configuration-dependent and causes large transients.
- **Scalar friction coefficient only, no normal-force row.** The row
  $\lambda_z \geq 0$ is what prevents the QP from "pushing with suction".
  Omitting it is a reliable way to generate non-physical contact forces.
- **Equal priority CoM and EE.** With equal weights, the QP splits the
  difference and the robot both reaches and falls. Weight separation is
  critical.
- **Solving a non-PSD QP.** Numerical noise in $H$ can push a small
  negative eigenvalue. Add a Tikhonov term `1e-8 * I` to the cost.
- **Trusting the QP solve status.** Even a "solved" status can be
  near-infeasible. Record constraint violation (`info.pri_res`, `info.dua_res`
  in proxsuite / OSQP) and alarm on it.
- **Letting the learned residual bypass the QP.** Any learned control
  component must feed the QP as a *task* or a *reference*, never as
  $\tau$ directly. Otherwise you have inherited exactly the failure modes
  OWASP ML Top 10 and MITRE ATLAS warn about: adversarial inputs produce
  joint torques that the physics-level safety case never saw.

## 6. References

- Del Prete, A. (2018). *Joint Position and Velocity Bounds in Discrete-Time
  Acceleration/Torque Control of Robot Manipulators.* IEEE Robotics and
  Automation Letters. (Source of the acceleration-level limit trick.)
- Kanoun, O., Lamiraux, F., and Wieber, P.-B. (2011). *Kinematic Control of
  Redundant Manipulators: Generalizing the Task-Priority Framework to
  Inequality Task.* IEEE Transactions on Robotics. (Hierarchical QP.)
- Sentis, L., and Khatib, O. (2005). *Synthesis of Whole-Body Behaviors
  through Hierarchical Control of Behavioral Primitives.* IJHR. (Operational
  space / whole-body-control foundations.)
- Pinocchio, *crba / nonLinearEffects / getFrameJacobian / getFrameClassicalAcceleration*
  documentation. <https://stack-of-tasks.github.io/pinocchio/>
- proxsuite — official repository and documentation.
  <https://github.com/Simple-Robotics/proxsuite>
- OSQP — alternative QP solver often used in WBQP stacks.
  <https://osqp.org/>
- OpenSoT — practitioner example of a strict-priority WBQP implementation.
  <https://opensot.readthedocs.io/>
- TSID (Task Space Inverse Dynamics) — practitioner reference WBQP.
  <https://github.com/stack-of-tasks/tsid>
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — constraint-violation
  telemetry falls under *Measure*; the learned-component risk taxonomy
  aligns to *Manage*. <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 — classifies adversarial-input
  attacks on learned cost / reference inputs to this QP.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — technique vocabulary for adversarial attacks on learned
  control components. <https://atlas.mitre.org/>
