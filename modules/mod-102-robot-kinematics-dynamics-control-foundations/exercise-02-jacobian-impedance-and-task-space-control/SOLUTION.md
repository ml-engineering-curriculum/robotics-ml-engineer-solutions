# exercise-02: Jacobian, Impedance, and Task-Space Control — Solution

> Module: `mod-102-robot-kinematics-dynamics-control-foundations`
> Paired learning file: `lessons/mod-102-robot-kinematics-dynamics-control-foundations/exercises/exercise-02-jacobian-impedance-and-task-space-control.md`
> Exercise type: implementation (runnable Python with Pinocchio + explicit controller math) + design analysis

## 1. Solution overview

This exercise asks the RMLE to go one step above pure kinematics (exercise-01)
and wire up a **task-space impedance controller** on top of the manipulator
equation. The deliverables are:

1. A derivation of the task-space (operational-space) dynamics and the
   rationale for the Jacobian-pseudoinverse-free torque law.
2. A runnable Python implementation of a Cartesian impedance controller
   driving a simulated 7-DoF arm (the same Pinocchio model used in
   exercise-01), including a null-space posture task for redundancy.
3. A short analysis that compares (a) pure PD-on-pose, (b) Cartesian
   impedance, and (c) impedance with a secondary posture task, under both
   step and contact disturbances.

The controller follows the operational-space formulation of Khatib and the
Cartesian impedance formulation used in the DLR / Franka literature:

$$\tau = J^\top \big(\Lambda(q)\, \ddot x^* + \mu(q,\dot q) + p(q)\big)
        + (I - J^\top J_\text{dyn}^{+\top})\,\tau_0$$

where

- $\Lambda = (J M^{-1} J^\top)^{-1}$ is the task-space inertia;
- $\mu, p$ are task-space Coriolis / gravity terms;
- $\ddot x^* = \ddot x_d + K_d(\dot x_d - \dot x) + K_p \, e_{\text{se3}}$
  is the desired task-space acceleration;
- $(I - J^\top J_\text{dyn}^{+\top})$ projects $\tau_0$ into the dynamically
  consistent null space of the task.

For the impedance variant, $K_p, K_d, \Lambda$ are typically shaped so that
the closed-loop task-space behavior is $\Lambda_d \ddot e + D_d \dot e + K_d e = F_\text{ext}$.

## 2. Implementation (worked answer)

### 2.1 Derivation at a glance

Start from the joint-space manipulator equation (see mod-101/exercise-03):

$$ M(q)\ddot q + C(q,\dot q)\dot q + g(q) = \tau + J^\top F_\text{ext}. $$

End-effector velocity/acceleration are $\dot x = J \dot q$, $\ddot x = J\ddot q + \dot J \dot q$.
Solve the dynamics for $\ddot q$ and substitute:

$$ \ddot x = J M^{-1}(\tau - C\dot q - g + J^\top F_\text{ext}) + \dot J \dot q. $$

Define the task-space inertia $\Lambda = (J M^{-1} J^\top)^{-1}$ and the
dynamically consistent Jacobian pseudoinverse $J_\text{dyn}^{+} = M^{-1} J^\top \Lambda$.
Multiply the dynamics by $\Lambda J M^{-1}$ and collect terms; the resulting
operational-space equation is:

$$ \Lambda \ddot x + \mu \dot x + p = F_\text{cmd} + F_\text{ext}, $$

with $\mu = \Lambda(J M^{-1} C - \dot J) J_\text{dyn}^{+}$ and
$p = \Lambda J M^{-1} g$.

The task-space control law that imposes an impedance behavior
$\Lambda_d \ddot e + D_d \dot e + K_p e = F_\text{ext}$ is:

$$ F_\text{cmd} = \Lambda \ddot x_d + \mu \dot x + p + K_p e + D_d (\dot x_d - \dot x), $$

and the joint-space torque is $\tau = J^\top F_\text{cmd}$. Redundancy is
handled by adding $(I - J^\top J_\text{dyn}^{+\top}) \tau_0$, which does
not disturb the task.

For most arms it is acceptable (and common) to drop $\dot J \dot q$ and to
use $\Lambda_d \approx \Lambda(q)$ — this yields the "Cartesian impedance"
law shipped on the Franka FCI and KUKA LBR controllers; the RMLE should
know *why* the simplification is safe (small Cartesian accelerations,
bounded task-space inertia) rather than merely copying the law.

### 2.2 File: `cartesian_impedance.py`

```python
"""Cartesian impedance controller on a 7-DoF arm using Pinocchio.

The controller computes a torque command tau for a fixed-base manipulator
such that the end-effector tracks a desired SE(3) pose with configurable
stiffness/damping, while a null-space PD task pulls the configuration toward
a comfortable posture.

Integrates its own forward dynamics with a fixed 1 ms RK2 step for demo use.
For production, this control law is designed to feed into a real-time
driver (e.g., the Franka Control Interface) at 1 kHz.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pinocchio as pin


@dataclass
class ImpedanceGains:
    # Diagonal stiffness/damping on a 6-vector (lin xyz, rot xyz)
    kp: np.ndarray                  # shape (6,)
    kd: np.ndarray                  # shape (6,)
    # Null-space posture PD (joint space)
    k_null: float = 10.0
    d_null: float = 2.0 * np.sqrt(10.0)


def se3_error(T_cur: pin.SE3, T_des: pin.SE3) -> np.ndarray:
    """Return a 6-vector twist error in the LOCAL_WORLD_ALIGNED frame,
    expressing how to move T_cur onto T_des."""
    return pin.log(T_des.actInv(T_cur)).vector * (-1.0)
    # Sign: log(T_cur^-1 T_des) is the twist from cur to des; we return
    # that directly (the explicit multiply by -1 above makes the identity
    # visible to the reader).


def cartesian_impedance_torque(
    model: pin.Model, data: pin.Data,
    q: np.ndarray, v: np.ndarray,
    T_des: pin.SE3, v_des: np.ndarray,
    ee_frame_id: int, q_nominal: np.ndarray,
    gains: ImpedanceGains,
) -> np.ndarray:
    """Compute the joint torque command.

    v_des is a 6-vector (angular, linear) desired twist in LOCAL_WORLD_ALIGNED.
    """
    reference = pin.ReferenceFrame.LOCAL_WORLD_ALIGNED

    # Kinematics + Jacobians
    pin.forwardKinematics(model, data, q, v)
    pin.updateFramePlacement(model, data, ee_frame_id)
    pin.computeJointJacobians(model, data, q)
    J = pin.getFrameJacobian(model, data, ee_frame_id, reference)   # 6 x nv
    T_cur = data.oMf[ee_frame_id]
    v_cur = J @ v                                                   # 6

    # Task-space error and velocity error
    err = se3_error(T_cur, T_des)                                   # 6
    verr = v_des - v_cur                                            # 6

    # Dynamics quantities
    M = pin.crba(model, data, q)                                    # nv x nv (upper tri; symmetrize)
    M = np.triu(M) + np.triu(M, 1).T
    nle = pin.nonLinearEffects(model, data, q, v)                   # C(q,v) v + g(q), shape nv
    M_inv = np.linalg.inv(M)

    # Task-space inertia Lambda = (J M^-1 J^T)^-1 (with small reg for near-singularity)
    Jt = J.T
    Minv_Jt = M_inv @ Jt
    A = J @ Minv_Jt
    A_reg = A + 1e-6 * np.eye(6)
    Lambda = np.linalg.inv(A_reg)

    # Cartesian PD force (wrench units: N for linear, Nm for rotational).
    # Applying Lambda here would re-scale the physical stiffness and break the
    # F_ext / kp steady-state offset documented in section 2.3; Lambda only
    # multiplies desired-acceleration feedforward, which is zero for a static
    # setpoint.
    F_task = gains.kp * err + gains.kd * verr

    # Dynamically-consistent pseudoinverse and null-space projector
    J_dyn_pinv = Minv_Jt @ Lambda                                   # nv x 6
    N = np.eye(model.nv) - Jt @ J_dyn_pinv.T                        # nv x nv

    # Null-space posture PD toward q_nominal
    tau_null = -gains.k_null * (q - q_nominal) - gains.d_null * v

    # Compensation
    tau = Jt @ F_task + N @ tau_null + nle                          # add nle to cancel C v + g
    return tau


# ---------------------------------------------------------------------------
# Simple integrator for a stand-alone demo (not for real-time use)
# ---------------------------------------------------------------------------

def forward_dynamics(model, data, q, v, tau, f_ext_frame=None):
    if f_ext_frame is None:
        a = pin.aba(model, data, q, v, tau)
    else:
        # f_ext_frame: dict frame_id -> pin.Force in LOCAL_WORLD_ALIGNED.
        # ABA wants the external wrench expressed in each joint's LOCAL frame,
        # so we must rotate the world-aligned wrench into the frame's LOCAL
        # axes with R_world_frame^T before applying the fixed joint-to-frame
        # placement. Skipping this rotation mis-applies the disturbance along
        # body-x whenever the EE is rotated relative to the world.
        pin.forwardKinematics(model, data, q)
        f_list = [pin.Force.Zero() for _ in range(model.njoints)]
        for fid, F_lwa in f_ext_frame.items():
            pin.updateFramePlacement(model, data, fid)
            R = data.oMf[fid].rotation
            F_local = pin.Force(R.T @ F_lwa.linear, R.T @ F_lwa.angular)
            jid = model.frames[fid].parent
            iMf = model.frames[fid].placement
            f_list[jid] = f_list[jid] + iMf.act(F_local)
        a = pin.aba(model, data, q, v, tau, f_list)
    return a


def simulate(model, data, ee_frame_id, T_des, q_nominal, gains,
             duration=2.0, dt=1e-3, ext_wrench=None):
    """Run a short closed-loop simulation and return traces."""
    q = q_nominal.copy()
    v = np.zeros(model.nv)
    v_des = np.zeros(6)
    traces = {"t": [], "pos_err": [], "rot_err": []}
    T = int(duration / dt)
    for k in range(T):
        tau = cartesian_impedance_torque(
            model, data, q, v, T_des, v_des, ee_frame_id, q_nominal, gains
        )
        f_ext = None
        if ext_wrench is not None and 0.5 <= k * dt < 1.5:
            f_ext = {ee_frame_id: pin.Force(ext_wrench)}
        a = forward_dynamics(model, data, q, v, tau, f_ext)
        # Symplectic Euler is adequate for this demo
        v = v + a * dt
        q = pin.integrate(model, q, v * dt)

        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacement(model, data, ee_frame_id)
        err = pin.log(T_des.actInv(data.oMf[ee_frame_id])).vector
        traces["t"].append(k * dt)
        traces["pos_err"].append(np.linalg.norm(err[:3]))
        traces["rot_err"].append(np.linalg.norm(err[3:]))
    return traces
```

### 2.3 Gain-selection guidance

- **Translational stiffness.** For a Panda-class arm, `kp_lin` on the order
  of $300\text{–}1000\;\text{N/m}$ gives firm but compliant tracking. Higher
  stiffness demands shorter control periods (closer to 1 kHz) and tighter
  encoder quantization.
- **Rotational stiffness.** `kp_rot` on the order of $20\text{–}80\;\text{Nm/rad}$;
  rotational inertia is small so the same number can look "very stiff" in
  rad/s² even though it looks modest in Nm/rad.
- **Critical damping.** $K_d \approx 2\sqrt{\Lambda\,K_p}$, applied
  component-wise after projecting onto the task's principal axes. The
  diagonal approximation $K_d = 2\sqrt{K_p}$ scaled by $\sqrt{\Lambda_{ii}}$
  is close enough for a first bring-up.
- **Null-space gains.** `k_null` of $5\text{–}20$ and `d_null`
  critically damped. Larger null-space gains make the posture "sticky";
  smaller gains let the arm "hang" and are safer for human interaction.

### 2.4 Three variants to compare in the analysis

1. **PD-on-pose only.** $\tau = J^\top (K_p e + K_d \dot e)$. Simplest, works,
   but at high stiffness it couples joint inertia into the task error and
   gives non-ideal impedance on interaction. Use it only when $\Lambda$ is
   not easy to compute or when the task is purely kinematic.
2. **Operational-space + gravity comp.** Adds `nle` compensation and
   $\Lambda$-shaping. This is the canonical Cartesian impedance law.
3. **Variant 2 + null-space posture.** Adds the $(I - J^\top J_\text{dyn}^{+\top})\tau_0$
   projection with a joint-space PD to a comfortable configuration.

Record pose-error $L_2$ norm over time on (a) step input, (b) sinusoidal
tracking, (c) 20 N external force applied at the EE between $t \in [0.5, 1.5]$
seconds. Variants 2 and 3 should exhibit the designed stiffness ($20\text{N}/K_p \approx$
steady-state offset); variant 1 should overshoot.

## 3. Validation steps

1. **Static hold.** Start at `q_nominal`, set `T_des = FK(q_nominal)`,
   simulate for 1 s. Peak `pos_err` must be < 1 mm and `rot_err` < 0.1 deg;
   this is the gravity-comp sanity test.
2. **Step response.** Shift `T_des` 10 cm along the world $x$ axis.
   Simulated step should be approximately 2nd-order with damping ratio ≈ 1,
   settling in $4\tau = 4\sqrt{\Lambda / K_p}$ seconds. Overshoot ≤ 5 %
   indicates critical damping was set correctly.
3. **External force ramp.** Apply $f_x = 20\;\text{N}$ at the EE. Steady-state
   offset should be $\approx f_x / K_{p,x}$. A deviation of more than 10 %
   indicates the impedance is not seeing the right $\Lambda$ (most often a
   pseudoinverse vs dynamically-consistent-pseudoinverse bug).
4. **Null-space activity.** With variant 3, hold `T_des` fixed, perturb a
   redundant joint by 0.2 rad. The task error should not grow (or grow by
   less than numerical drift), but the arm should drift back toward
   `q_nominal`.
5. **Singularity check.** Command `T_des` close to a stretched-out
   configuration. Verify that `Lambda` remains finite (reg term dominates);
   if `np.linalg.inv` returns NaNs, the regularization is too small.
6. **Frame-convention swap.** As in exercise-01, swap the Jacobian frame
   and the error frame to `LOCAL`. The controller should still track; if
   you swap only one, it should diverge. This probe makes the frame
   conventions explicit.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Derives operational-space dynamics | Not shown | Starts from $\tau = J^\top F$ without $\Lambda$ | Shows $\Lambda$, $\mu$, $p$ and names each |
| Implements $\Lambda = (JM^{-1}J^\top)^{-1}$ with regularization | Uses scalar damping on $F$ | Uses $\Lambda$ without reg | Computes $\Lambda$ with a small-eigenvalue regularization |
| Handles redundancy with dynamically-consistent null space | No null-space task | Uses $(I - J^+ J)$ (kinematic) | Uses $(I - J^\top J_\text{dyn}^{+\top})$ (dynamic) |
| Torque law adds `nle` compensation | Missing | Adds $g(q)$ only | Adds $C\dot q + g(q)$ via `nonLinearEffects` |
| Separates task gains from joint gains | Only joint PD | Only task PD | Both, with gain-selection notes |
| Benchmark compares the three variants | Missing | One variant | All three on the step/force/sinusoid trio |
| Ties impedance behavior to a Cartesian compliance spec | Not discussed | Mentioned | Shows $F_\text{ext}/K_p$ offset on the step/force probe |
| Documents frame-convention consistency | Not stated | Stated once | Consistent through code and comments |

**Pass threshold:** 12 / 16 and no 0 on the $\Lambda$ or null-space rows.

## 5. Common mistakes

- **Using the kinematic pseudoinverse for null-space projection.** $(I - J^+ J)$
  projects into the kinematic null space, which is only equal to the dynamic
  null space when $M$ is proportional to identity. The result is that the
  null-space task *does* perturb the Cartesian task for non-identity
  inertia — the posture leaks into the trajectory.
- **Forgetting $\dot J \dot q$ silently.** For slow motions this is fine;
  for fast motions it is not. The exam-quality answer either keeps it or
  states the bound on $\dot J \dot q$ that justifies dropping it.
- **PD gains in joint-space-equivalent units.** Writing `kp = 100` without
  saying whether that is "N/m on the EE" or "Nm/rad on joint 7" is a
  reliable way to blow up an arm.
- **Not compensating the bias term.** Omitting `nle` leaves gravity and
  Coriolis unmodelled; the arm tracks but with a configuration-dependent
  steady-state offset.
- **Over-stiff + under-sampled.** Running a 10 kN/m stiffness at 250 Hz
  samples the control law too slowly; the "effective impedance" becomes
  hysteretic and the arm can oscillate on contact. Always report the control
  period alongside the gains.
- **Treating impedance and admittance as interchangeable.** Impedance
  controllers take position input and output force; admittance controllers
  take force input and output position. They are not symmetric in stability
  margins; swap only with care.
- **Testing on simulation with perfectly known $M$, $C$, $g$.** Real robots
  have model error. A robust answer reports the sensitivity of the Cartesian
  compliance to a $\pm 10\%$ mass miscalibration.

## 6. References

- Khatib, O. (1987). *A Unified Approach for Motion and Force Control of
  Robot Manipulators: The Operational Space Formulation.* IEEE J. Robotics
  and Automation. The original operational-space / dynamically-consistent
  pseudoinverse paper. <https://ieeexplore.ieee.org/document/1087068>
- Siciliano, B., Sciavicco, L., Villani, L., Oriolo, G., *Robotics:
  Modelling, Planning and Control*, Springer. Chapter on impedance/admittance
  and operational-space control. <https://link.springer.com/book/10.1007/978-1-84628-642-1>
- Pinocchio documentation (`crba`, `nonLinearEffects`, `aba`,
  `computeJointJacobians`, `getFrameJacobian`).
  <https://stack-of-tasks.github.io/pinocchio/>
- Franka Control Interface — official Cartesian impedance interface
  documentation (practitioner example of the law in this solution).
  <https://frankaemika.github.io/docs/>
- NIST, *AI Risk Management Framework (AI RMF 1.0)*. The RMF *Measure*
  function is the reason the rubric demands the impedance-behavior spec is
  measured, not asserted; *Manage* is the reason the common-mistakes list
  treats model error (mass miscalibration) as a first-class variable.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 — relevant when learned components
  (e.g., a learned residual that modulates $K_p$) are added on top of this
  controller; threats against the learned gain scheduler must be mapped to
  OWASP categories.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
