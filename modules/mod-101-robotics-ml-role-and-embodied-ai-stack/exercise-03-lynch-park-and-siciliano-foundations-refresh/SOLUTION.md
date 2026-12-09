# exercise-03: Lynch & Park and Siciliano Foundations Refresh — Solution

> Module: `mod-101-robotics-ml-role-and-embodied-ai-stack`
> Paired learning file: `lessons/mod-101-robotics-ml-role-and-embodied-ai-stack/exercises/exercise-03-lynch-park-and-siciliano-foundations-refresh.md`
> Exercise type: short-answer refresh (recall + brief derivation + rubric)

## 1. Solution overview

The exercise is a self-check that an RMLE still has the kinematics / dynamics
vocabulary from the two canonical textbooks referenced in the module:

- Lynch & Park, *Modern Robotics: Mechanics, Planning, and Control*
  (Cambridge University Press).
- Siciliano, Sciavicco, Villani, Oriolo, *Robotics: Modelling, Planning
  and Control* (Springer).

Both are widely used graduate texts on rigid-body robotics. The worked
answers below give the conceptual kernel a staff-level RMLE should be able
to state in one line each, plus one longer worked example (serial-arm
forward / differential kinematics) that the exercise typically asks for.

Everything below is textbook canonical material; no numerical results are
asserted that depend on a specific robot. If the paired learning file asks
for numerical answers against a named robot, those numbers must be
re-derived against the robot's URDF / DH parameters in that file.

## 2. Implementation (worked answer)

### 2.1 Core-concept one-liners

| Concept | One-line definition / result |
|---|---|
| Configuration space ($\mathcal{C}$) | The set of all configurations of the robot; dimension equals the robot's number of degrees of freedom (DoF) |
| Degrees of freedom (Grübler's / Kutzbach's formula) | $\text{DoF} = m(N - 1 - J) + \sum_{i=1}^{J} f_i$, where $m$ is 3 for planar / 6 for spatial mechanisms, $N$ is link count (including ground), $J$ is joint count, and $f_i$ is joint DoF |
| Task space | The space the end-effector pose lives in (e.g., $SE(3)$ for a free-flying rigid body); usually 6-dim for a spatial manipulator |
| Rigid-body pose group | $SE(3) = \mathbb{R}^3 \rtimes SO(3)$; a pose is $(R, p)$ with $R \in SO(3), p \in \mathbb{R}^3$ |
| Rotation group | $SO(3) = \{ R \in \mathbb{R}^{3\times 3} : R^\top R = I, \det R = +1 \}$ |
| Product of exponentials (PoE) | Forward kinematics as $T(\theta) = e^{[\mathcal{S}_1]\theta_1} e^{[\mathcal{S}_2]\theta_2} \cdots e^{[\mathcal{S}_n]\theta_n} M$, where $\mathcal{S}_i$ are screw axes in space frame and $M$ is the zero-configuration end-effector pose (Lynch & Park formulation) |
| Twist | $\mathcal{V} = (\omega, v) \in \mathbb{R}^6$ — angular + linear velocity packaged as one spatial velocity |
| Wrench | $\mathcal{F} = (m, f) \in \mathbb{R}^6$ — moment + force; dual to twist under the pairing $\mathcal{F}^\top \mathcal{V} = \text{power}$ |
| Adjoint $[\text{Ad}_T]$ | $6\times 6$ matrix that changes the frame of a twist: $\mathcal{V}_a = [\text{Ad}_{T_{ab}}] \mathcal{V}_b$ |
| Jacobian | Linear map from joint velocities to end-effector twist: $\mathcal{V} = J(\theta)\dot\theta$; space-Jacobian and body-Jacobian differ by an adjoint |
| Singularity | A configuration where $J(\theta)$ drops rank; end-effector loses the ability to move instantaneously in some direction |
| Manipulability | Scalar summary of how "far" the current configuration is from singularity, e.g., $w(\theta) = \sqrt{\det(J J^\top)}$ (Yoshikawa measure) |
| Statics duality | Joint torques for a wrench at the end-effector: $\tau = J(\theta)^\top \mathcal{F}$ |
| Lagrangian dynamics (manipulator equation) | $M(\theta)\ddot\theta + C(\theta,\dot\theta)\dot\theta + g(\theta) = \tau + J^\top \mathcal{F}_\text{ext}$; $M$ is positive-definite inertia, $C$ captures Coriolis/centrifugal, $g$ is gravity |
| Newton–Euler recursive dynamics | Alternative formulation: outward recursion propagates velocities/accelerations, inward recursion propagates forces/torques; same equations of motion as Lagrangian, different computation |
| Passivity | The mapping $\tau \to \dot\theta$ is passive for an unactuated, unforced manipulator — the basis for passivity-based control proofs (Siciliano et al.) |
| Holonomic vs non-holonomic | Holonomic constraints are integrable (reduce $\mathcal{C}$); non-holonomic constraints restrict velocities but not reachable set (e.g., rolling without slip, differential-drive) |

### 2.2 Worked example — forward and differential kinematics of a planar 2R arm

Set-up. Two revolute joints in the plane, link lengths $L_1, L_2$, joint
angles $\theta_1, \theta_2$. End-effector position $p = (x, y)$.

**Forward kinematics.**
$$
x(\theta) = L_1 \cos\theta_1 + L_2 \cos(\theta_1 + \theta_2)
$$
$$
y(\theta) = L_1 \sin\theta_1 + L_2 \sin(\theta_1 + \theta_2)
$$

**Jacobian** (planar, 2-DoF position Jacobian):
$$
J(\theta) =
\begin{bmatrix}
-L_1 \sin\theta_1 - L_2 \sin(\theta_1 + \theta_2) & -L_2 \sin(\theta_1 + \theta_2) \\
\phantom{-}L_1 \cos\theta_1 + L_2 \cos(\theta_1 + \theta_2) & \phantom{-}L_2 \cos(\theta_1 + \theta_2)
\end{bmatrix}
$$

**Singularity analysis.** $\det J = L_1 L_2 \sin\theta_2$. $\det J = 0$
whenever $\theta_2 \in \{0, \pi\}$ — the arm is fully stretched or fully
folded; motion in the radial direction becomes instantaneously impossible.

**Manipulability** (Yoshikawa): $w(\theta) = \sqrt{\det(JJ^\top)} = |\det J|
= L_1 L_2 |\sin\theta_2|$. Maximum at $\theta_2 = \pm\pi/2$ (arm
"L-shaped"), zero at the singularities above.

**Statics duality example.** A horizontal force $f_x$ at the end-effector
produces joint torques $\tau = J^\top \begin{bmatrix} f_x \\ 0 \end{bmatrix}$.
At $\theta_2 = 0$ (stretched out, $\theta_1 = 0$), both rows of $J^\top$
have zero in the $f_y$ slot and $-(L_1 + L_2) \sin\theta_1 \to 0$ in the
$f_x$ slot — the arm cannot resist $f_x$ at the extended singularity.

**Dynamics skeleton (not expanded).** $M(\theta) \in \mathbb{R}^{2\times 2}$
is dense because the inertia of link 2 depends on $\theta_2$; $C(\theta,
\dot\theta)$ picks up Coriolis coupling $\propto \dot\theta_1 \dot\theta_2$;
for a planar arm in the horizontal plane $g(\theta) = 0$. Writing out $M$
and $C$ element-by-element is a standard textbook derivation (Siciliano et
al., manipulator dynamics chapter).

### 2.3 Why these foundations matter for ML on robots

A staff RMLE uses this vocabulary daily even when the policy is learned:

- **Reward and cost shaping.** Task costs typically mix $SE(3)$ error
  (orientation + position), joint-limit penalties, and manipulability. Using
  a naive Euclidean distance on quaternions or Euler angles instead of a
  proper $SO(3)$ metric is a recurring source of silent policy regressions.
- **Observation and action spaces.** Twists and wrenches are the right action
  space for many force-interaction tasks; treating actions as raw joint
  torques without the manipulator equation discards the inductive bias that
  makes offline RL sample-efficient.
- **Sim-to-real.** Non-holonomic constraints (mobile bases, driving) must be
  modeled in sim, or sim policies will learn to "slide sideways".
- **Safety monitors.** Singularity proximity (via manipulability or condition
  number of $J$) is a cheap, model-free runtime monitor that the policy's
  task reward will not catch.
- **Teleop demonstration collection.** Operator effort and the quality of
  demonstrations are both easiest to reason about in task-space (twists /
  wrenches), not joint space.

## 3. Validation steps

1. **One-liners.** Each row in §2.1 is a single sentence. A submitted answer
   that uses the vocabulary (adjoint, twist, wrench, manipulability,
   manipulator equation) correctly and consistently passes this gate.
2. **2R arm derivation.** Re-derive $J(\theta)$, $\det J$, and the singular
   configurations. Verify at $\theta_2 = \pi/2$: $\det J = L_1 L_2$ and the
   arm is non-singular.
3. **Units + frame check.** Every velocity vector must be labeled with its
   frame (space or body). A worked answer that swaps space- and body-twist
   mid-derivation fails.
4. **ML tie-in.** For each foundation, the learner should give one concrete
   place it affects an ML pipeline (reward shaping, action space, monitor,
   sim fidelity, teleop ergonomics).

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| States $SE(3)$, $SO(3)$, twists, wrenches, adjoint correctly | Uses rotation matrices only, no twist language | States them but mixes frames | Clean statements with frame labels |
| Can state the PoE forward-kinematics formula and identify its pieces ($\mathcal{S}_i$, $M$) | Does not state it | States formula without naming pieces | States formula and names each piece |
| Can derive the 2R arm Jacobian and its singularities | No derivation | Derivation present with arithmetic errors | Clean derivation, singularities identified, manipulability stated |
| Can state the manipulator equation $M\ddot\theta + C\dot\theta + g = \tau + J^\top\mathcal{F}_\text{ext}$ | Not stated | Stated but $C$ or $J^\top$ missing | Fully stated and each term named |
| Distinguishes holonomic vs non-holonomic correctly | Confused | Correct definitions only | Definitions plus one robot example each (arm vs differential drive) |
| Explicitly ties ≥ 3 foundations to an ML consequence | Not attempted | Generic statements | Three concrete, implementation-level ties |

**Pass threshold:** 9 / 12 and no 0 on the manipulator-equation or Jacobian rows.

## 5. Common mistakes

- **Euler angles in the loss.** Treating orientation error as a Euclidean
  distance on roll/pitch/yaw instead of a proper $SO(3)$ metric. Use
  geodesic distance or the magnitude of the log-map $\|\log(R_\text{des}^\top
  R)\|$.
- **Swapping space- and body-twist silently.** $J_s$ and $J_b$ differ by an
  adjoint; mixing them inside a controller or reward term produces subtle,
  configuration-dependent bugs.
- **Ignoring the inertia matrix's $\theta$-dependence.** Writing $\tau =
  M\ddot\theta$ with $M$ treated as constant hides Coriolis and gravity
  terms. The whole point of the manipulator equation is that $M$, $C$, $g$
  all depend on $\theta$.
- **Treating singularities as "bad poses to avoid" only.** They are
  observability events too: $J$ losing rank means the end-effector cannot
  move in a direction *and* small joint motions do not change the
  end-effector in that direction — which breaks estimators that assume full
  rank Jacobians.
- **Confusing non-holonomic with under-actuated.** A differential drive is
  non-holonomic but fully actuated in its two DoF; an acrobot is
  under-actuated. Two different phenomena.
- **Treating "manipulability" as a scalar without stating its definition.**
  Yoshikawa, condition number, smallest singular value — all give different
  answers; name which one is in use.

## 6. References

- Lynch, K. M., and Park, F. C., *Modern Robotics: Mechanics, Planning, and
  Control*, Cambridge University Press. Official site:
  <https://hades.mech.northwestern.edu/index.php/Modern_Robotics>
- Siciliano, B., Sciavicco, L., Villani, L., Oriolo, G., *Robotics:
  Modelling, Planning and Control*, Springer.
  <https://link.springer.com/book/10.1007/978-1-84628-642-1>
- NIST, *Artificial Intelligence Risk Management Framework (AI RMF 1.0)*
  (for the "ML tie-in" framing of monitors and measurement): <https://www.nist.gov/itl/ai-risk-management-framework>
