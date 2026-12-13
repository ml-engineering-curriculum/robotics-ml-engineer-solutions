# exercise-02: System Identification and Residual-Policy Recipe — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-02-sysid-and-residual-policy-recipe.md`
> Exercise type: design + implementation recipe (sysID fit + residual policy wrapper) with grading rubric

## 1. Solution overview

Wide domain randomization (Exercise 01) is the brute-force path to
sim-to-real transfer: train on a distribution so big that the real
world is inside it. The targeted path is to **identify the real
system's physics** and **learn a small residual** on top of the
sim-trained nominal policy. The two paths are complementary, not
competing. This exercise asks the learner to design and implement both
halves of the targeted path:

1. **System identification (sysID)** — collect a small on-robot
   dataset, fit simulator parameters (masses, damping, friction,
   actuator model, latency) to the data, and quantify uncertainty.
2. **Residual policy** — wrap the sim-trained policy with a small
   corrective module trained on the real robot (or on sim with the
   fitted parameters), with a **safety envelope** that clamps the
   residual magnitude.

The grader cares about four things:

1. **The sysID loss and dataset are task-relevant.** Fitting on
   free-swing motion and then deploying for high-force contact is a
   classic failure. The dataset must excite the regime the policy
   will use.
2. **Fitted parameters come with uncertainty, not point estimates.**
   A posterior (even a bootstrap) is the minimum. Point estimates
   silently over-trust the fit.
3. **The residual policy is bounded.** Magnitude cap, rate cap, and
   failure-mode fallback to the nominal policy. Unbounded residuals
   are how sim-to-real transfer regresses on day one of deployment.
4. **The two halves compose.** The sysID result narrows DR; the
   narrowed-DR-trained policy is what the residual corrects. Running
   residual on wide-DR-trained is a strictly weaker recipe.

The example task used throughout is **"push a 2-kg box along a
varnished tabletop to a goal pose, 2-DoF planar arm, joint-torque
control"**. It is small enough to work the recipe end-to-end on paper,
large enough that contact friction dominates — where sysID actually
matters.

Normative references drawn on below:

- **Ljung, System Identification: Theory for the User** — the
  identifiability / excitation framework used in Section 2.1.
- **Peng et al., Sim-to-Real Transfer of Robotic Control with
  Dynamics Randomization (2018)** — connects DR and sysID.
  <https://arxiv.org/abs/1710.06537>
- **Johannink et al., Residual Reinforcement Learning for Robot
  Control (2019)** — the residual-policy framing.
  <https://arxiv.org/abs/1812.03201>
- **Silver et al., Residual Policy Learning (2018)** —
  simulator-nominal + learned residual pattern.
  <https://arxiv.org/abs/1812.06298>
- **NIST AI RMF 1.0 — Manage 4.1 / 4.3** — monitoring deployed
  behaviour and bounding the blast radius of an ML component. The
  residual bounds in Section 2.3 are the Manage-function artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>

## 2. Implementation (worked answer)

### 2.1 Stage 1 — Identifiability-aware data collection

The sysID dataset must **excite** the parameters it is meant to fit.
"Excitation" means the trajectories vary each parameter's effect on
the measured output enough to make the parameter identifiable from
the data.

The table below pairs each unknown parameter with the excitation it
needs. It is the design artifact the grader looks at.

| Parameter | Observable most sensitive to it | Required excitation | Measurement |
|---|---|---|---|
| Link masses, inertia | Joint accelerations, torques | Chirp joint-position commands 0.1 → 3 Hz | Encoder + joint torque |
| Joint viscous damping | Decay of free-swing velocity | Impulse + free swing | Encoder |
| Joint Coulomb friction | Low-speed "stiction" plateau | Slow quasi-static sweeps | Encoder + torque |
| Actuator delay | Phase lag in sinusoidal tracking | Sine sweep 0.1 → 2 Hz | Encoder vs cmd |
| Actuator gain / saturation | Step response amplitude | Step inputs at ± 20, 50, 100 % | Encoder + torque |
| Tool-box friction (contact) | Force to initiate slide | Push until slide + continue at steady speed | Force/torque sensor on EE |
| Contact restitution | Rebound velocity in collision | Light-contact bump | F/T + camera |
| Observation latency | Step response of vision loop | Visual step target; measure delay | Timestamped camera frames |

Minimum viable dataset: ~20–30 min of robot time, logged at 100 Hz.
Deliverable is a `trajectories.parquet` file with columns
`(t, q, qdot, tau_cmd, tau_meas, ft_ee, cam_t)` where `cam_t` is the
camera-frame timestamp used for latency estimation.

The exercise does *not* require autonomous data collection. Running
pre-canned trajectories through a safe position-controlled loop is
fine and is the recommended default.

### 2.2 Stage 2 — Fitting the simulator parameters

The fit is "find simulator parameters θ such that rolling the
simulator forward from the recorded initial conditions and inputs
best matches the recorded outputs". For low-DOF systems a
differentiable simulator (MuJoCo MJX, Brax, Drake) lets this run as
gradient descent; for higher-DOF or stiff-contact systems, derivative-
free (CMA-ES, Bayesian optimization) is more robust.

```python
# sysid_fit.py — simulator-agnostic skeleton.
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Callable, Sequence
import numpy as np


@dataclass
class SysIDParams:
    link1_mass: float
    link2_mass: float
    joint_damping: tuple          # (shoulder, elbow)
    joint_coulomb: tuple
    tool_friction_mu: float
    actuator_delay_s: float
    actuator_gain: float


def roll_sim(sim_make: Callable, params: SysIDParams,
             t: np.ndarray, u: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Roll simulator with params θ; return simulated q(t)."""
    sim = sim_make(params)
    sim.set_state(q0)
    q_out = []
    for u_k in u:
        sim.step(u_k)
        q_out.append(sim.q.copy())
    return np.stack(q_out)


def loss(params: SysIDParams, data: dict, sim_make) -> float:
    q_sim = roll_sim(sim_make, params, data["t"], data["u"], data["q0"])
    q_meas = data["q"]
    # Normalize each joint by its observed range so scales are comparable.
    scale = q_meas.std(axis=0) + 1e-6
    return float(np.mean(((q_sim - q_meas) / scale) ** 2))


def fit_cmaes(sim_make, data, x0: np.ndarray, sigma0: float = 0.1,
              generations: int = 60, pop_size: int = 24) -> np.ndarray:
    """Minimal CMA-ES — swap in `cma` library for production."""
    import cma
    opt = cma.CMAEvolutionStrategy(x0, sigma0, {
        "popsize": pop_size, "maxiter": generations, "verbose": -9,
    })
    def flat_to_params(x):
        return SysIDParams(
            link1_mass=float(np.clip(x[0], 0.05, 5.0)),
            link2_mass=float(np.clip(x[1], 0.05, 5.0)),
            joint_damping=(float(np.clip(x[2], 0.0, 2.0)),
                           float(np.clip(x[3], 0.0, 2.0))),
            joint_coulomb=(float(np.clip(x[4], 0.0, 1.0)),
                           float(np.clip(x[5], 0.0, 1.0))),
            tool_friction_mu=float(np.clip(x[6], 0.1, 2.0)),
            actuator_delay_s=float(np.clip(x[7], 0.0, 0.1)),
            actuator_gain=float(np.clip(x[8], 0.5, 1.5)),
        )
    while not opt.stop():
        xs = opt.ask()
        fs = [loss(flat_to_params(x), data, sim_make) for x in xs]
        opt.tell(xs, fs)
    return opt.result.xbest
```

Design decisions:

- **Normalize each output channel by its observed range.** Joint
  positions in rad and torques in N·m are on different scales; an
  unnormalized MSE lets the biggest-magnitude channel dominate.
- **Bounded search.** Every parameter has a physical lower / upper
  cap. Unbounded optimization will happily report negative mass.
- **Derivative-free unless you have a differentiable simulator with
  stable gradients.** Stiff contact gradients are nonsense in most
  rigid-body simulators; CMA-ES does not care.

#### 2.2.1 Uncertainty quantification

A point estimate is not the deliverable. Produce a posterior.
Two cheap options:

- **Parametric bootstrap.** Fit θ, roll the sim forward with θ,
  perturb with observation noise matching the measured residual,
  refit N times, return the empirical distribution of θ.
- **Random-restart CMA-ES.** Fit θ from K ≥ 20 random seeds and
  return the empirical distribution of the K minima. Fast; enough
  signal to detect non-identifiability (parameters whose minima are
  scattered are not identified).

Report **per-parameter 5th / 50th / 95th percentile** plus
**Pearson correlation matrix across parameters**. A high off-diagonal
correlation flags that two parameters are jointly trading off against
each other (classic for Coulomb vs viscous damping).

### 2.2.2 Decision rule — narrow DR vs reject the fit

The sysID output is used to **narrow DR** for the next training run.
The decision rule:

- If the per-parameter 5–95% band is **within the physical plausibility
  bounds**, set the new DR range to the 5–95% band padded by 50%
  (per OpenAI 2019 common practice) and retrain.
- If the band is **wider** than the physical plausibility bounds, the
  fit is non-identifiable on this dataset — go back to Stage 1 and
  add excitation for the under-identified parameter.
- If the point estimate is **outside** the physical plausibility
  bounds, there is a model-structure bug (missing friction term,
  wrong URDF). Fix the model before proceeding.

### 2.3 Stage 3 — Residual policy on top of the nominal

Given a nominal policy π_sim trained in the narrowed-DR simulator,
the residual policy π_res learns a small corrective action:

    a = π_sim(o) + clip(π_res(o), -Δ, +Δ)

Hyperparameters that must be stated:

- **Δ (per-dimension action cap)** — the residual cannot exceed this
  fraction of the nominal action range. Default: 20 %.
- **Rate cap** — residual change per timestep bounded; prevents a
  fast oscillating residual from exciting dynamics the simulator
  failed to model.
- **Fallback** — if the residual norm saturates Δ for N consecutive
  steps or any safety invariant trips, residual is frozen to zero.

```python
# residual_wrapper.py
from __future__ import annotations
import numpy as np


class ResidualPolicy:
    def __init__(self, pi_sim, pi_res, delta: np.ndarray, rate_cap: np.ndarray,
                 saturation_steps_limit: int = 50):
        self.pi_sim = pi_sim
        self.pi_res = pi_res
        self.delta = delta                # (action_dim,)
        self.rate_cap = rate_cap          # (action_dim,)
        self.saturation_steps_limit = saturation_steps_limit
        self._last_residual = None
        self._sat_counter = 0
        self._frozen = False

    def reset(self):
        self._last_residual = np.zeros_like(self.delta)
        self._sat_counter = 0
        self._frozen = False

    def __call__(self, obs):
        a_nom = self.pi_sim(obs)
        if self._frozen:
            return a_nom
        r_raw = self.pi_res(obs)
        r_clipped = np.clip(r_raw, -self.delta, self.delta)
        if self._last_residual is not None:
            step = np.clip(r_clipped - self._last_residual,
                           -self.rate_cap, self.rate_cap)
            r_clipped = self._last_residual + step
        self._last_residual = r_clipped

        # Saturation watchdog.
        at_cap = np.isclose(np.abs(r_clipped), self.delta, atol=1e-3).any()
        self._sat_counter = self._sat_counter + 1 if at_cap else 0
        if self._sat_counter >= self.saturation_steps_limit:
            self._frozen = True
            return a_nom
        return a_nom + r_clipped
```

#### 2.3.1 Training the residual

Two options; the choice depends on whether real-world rollouts are
cheap enough to use for policy-gradient training.

**(A) Sim-residual: fit on narrowed-DR sim with a different seed.**
The residual learns to compensate for the *remaining* DR spread.
Safe, cheap, no safety pager. Use this when real-robot time is
expensive or the policy will be deployed to many robots with
per-unit variation.

**(B) Real-residual: on-robot PPO or SAC with the residual as the
only learnable term.** The nominal policy is frozen. Start with the
residual at zero (initialize the final layer to zero) so the first
real rollouts are identical to the nominal policy — this is the key
safety property.

```python
# real_residual_init.py
import torch
import torch.nn as nn


class ZeroInitResidual(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, hidden: int = 64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ELU(),
            nn.Linear(hidden, hidden), nn.ELU(),
        )
        self.head = nn.Linear(hidden, action_dim)
        # Zero-init the head so initial output is 0 everywhere.
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, obs):
        return self.head(self.body(obs))
```

Design decisions:

- **Zero-init the residual head.** Day-zero deployment runs the
  nominal policy. Learning can only increase the residual from zero.
  Random-init residuals have ruined more than one deployment.
- **Freeze the nominal policy.** You are not retraining the nominal;
  you are correcting it. Co-training both blurs the responsibility
  for each failure mode.
- **Do not use a shaped reward on real.** The reward used to train
  the nominal in sim is likely shaped; on real, use a *task-success*
  reward. The residual should learn to make the robot *finish the
  task*, not to maximize the sim-side shaping.

### 2.4 Composing the recipe

The full recipe (what the deliverable runbook documents):

1. Collect sysID data (Section 2.1).
2. Fit simulator parameters with uncertainty (Section 2.2).
3. Derive narrowed DR from the posterior.
4. Train nominal policy π_sim under narrowed DR (Exercise 03/04
   training machinery).
5. Train residual π_res in sim (option A) or on real (option B).
6. Deploy wrapped policy `a = π_sim(o) + clip(π_res(o), -Δ, +Δ)`
   with the saturation watchdog of Section 2.3.
7. Measure real-world task success under Exercise 06's eval contract.
8. If performance regresses, go back to step 1 — not step 6. The
   bug is almost always in the sysID fit or the DR narrowing, not in
   the residual.

Deliverables (committed to the repo):

- `data/sysid/trajectories.parquet` with column schema from Section 2.1.
- `configs/sysid_fit.yaml` with the bounds and loss definition.
- `artifacts/sysid_posterior.json` with per-parameter percentiles and
  the correlation matrix.
- `configs/narrowed_dr.yaml` derived from the posterior; explicit
  provenance line "derived from `artifacts/sysid_posterior.json@<sha>`".
- `models/pi_sim.ckpt` trained under narrowed DR.
- `models/pi_res.ckpt` with zero-init-head weights at step 0 logged.
- `runbook.md` describing the five sections above and the owner /
  rollback plan.

## 3. Validation steps

1. **Data-schema check.** `trajectories.parquet` loads with expected
   columns, no NaNs, and the sample rate matches the declared 100 Hz
   within tolerance.
2. **Excitation check.** For each parameter row of Section 2.1, verify
   the dataset contains the required excitation (e.g., a 0.1–3 Hz
   chirp exists in the joint-position commands; a quasi-static sweep
   exists; a free swing exists).
3. **Loss sanity.** `loss` of the initial guess is finite and larger
   than the loss of the fit by a factor of ≥ 3. A smaller gap means
   the initial guess was already near-optimal and the fit learned
   nothing.
4. **Posterior inspection.** Each parameter's 5–95% band is strictly
   inside the physical plausibility bounds; no band collapses to a
   point (likely overfitting) and none spans the entire bound (likely
   non-identifiable).
5. **Narrowed DR regenerates.** Running the "derive narrowed DR"
   script on the committed posterior reproduces the committed
   `narrowed_dr.yaml` byte-for-byte.
6. **Nominal policy trained on narrowed DR passes OAT sweep in the
   narrowed range.** Exercise 01's sweep applied; no row drops below
   threshold.
7. **Residual zero-init property.** On day 0 (before any training
   step), `pi_res(obs) == 0` for all obs, so the wrapped policy
   returns exactly `pi_sim(obs)`. Unit-tested.
8. **Residual clipping tested.** Feed synthetic `pi_res` outputs
   outside `[-Δ, +Δ]`; verify the wrapper clips.
9. **Saturation watchdog tested.** Force saturation for
   `saturation_steps_limit + 1` steps; verify the wrapper freezes to
   the nominal action.
10. **End-to-end deployment test.** Run the wrapped policy in sim on a
    held-out seed and record task success; score ≥ nominal-only on
    the same seed.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| sysID dataset explicitly maps parameters → excitation → measurement | Ad-hoc dataset | Dataset exists, no mapping | Explicit table + excitation verified in logs |
| Fit optimization is bounded per-parameter with physical limits | Unbounded | Bounded on some | Every parameter bounded with a physical rationale |
| Uncertainty quantified (bootstrap or multi-start) | Point estimate | Report has quantiles but no correlation matrix | Quantiles + correlation matrix + identifiability triage |
| Narrowed DR derived from posterior, reproducibly | Hand-edited | Derived but no provenance link | Derived and provenance-linked to posterior artifact |
| Residual policy magnitude- and rate-capped with watchdog | Unbounded | Magnitude cap only | Magnitude cap + rate cap + saturation watchdog |
| Residual head zero-initialized so day-0 deployment == nominal | Random init | Small-init but non-zero | Zero-init, unit-tested |
| Nominal frozen while residual trains | Co-trained | Frozen in config but in-code update slips | Nominal frozen; gradient flow verified |
| Runbook documents the 8 recipe steps + owner + rollback | No runbook | Partial runbook | Complete runbook with owner, Slack channel, and rollback trigger |

**Pass threshold:** 12 / 16, **no 0** on the uncertainty, residual-cap,
or zero-init rows.

## 5. Common mistakes

- **sysID on free-swing data; deploy for contact.** Friction,
  restitution, and impact dynamics are invisible to free-swing
  motion. Dataset must excite the regime the policy uses.
- **Point-estimate fit, no posterior.** Over-trusts the fit.
  Downstream DR narrows too aggressively, the real robot sits
  outside the narrow range, transfer fails.
- **No normalization in the loss.** The channel with the biggest
  magnitude dominates. Encoder (rad) vs torque (N·m) are different
  scales; normalize each by its observed std.
- **Fitting a simulator parameter that the simulator does not
  actually use.** Common with URDF inertia tags that are overridden
  by the physics engine's auto-compute. Verify the parameter is
  live.
- **Non-identifiable parameters silently compensate for each other.**
  Coulomb friction and joint damping often trade off. The correlation
  matrix catches this; the "band inside bounds" rule catches it too.
- **Residual trained with the sim-side shaped reward.** The residual
  learns to maximize shaping, not task success. Use a sparse task-
  success signal on real.
- **Random-init residual head.** Day-zero deployment is a random
  policy perturbation. Zero-init or deploy tests will catch injury,
  equipment damage, or a very bad first PR.
- **No magnitude cap.** The residual grows during training to
  dominate the nominal. The sim knowledge is wasted.
- **Co-training the nominal and residual.** Blurs responsibility.
  Worse, if the nominal drifts, the residual becomes a correction
  for a correction and the system oscillates.
- **Narrowed DR generated by hand.** The provenance line
  "derived from `sysid_posterior.json@<sha>`" is mandatory; without
  it you cannot audit which policy was trained on which fit.
- **No saturation watchdog.** A residual that saturates `Δ` for
  seconds is a signal the sim and real have diverged beyond what
  the residual can correct. Freeze to nominal; alert.
- **"We only need sysID; DR is unnecessary."** sysID posteriors are
  never tight enough in practice to eliminate DR. Keep both.
- **"We only need DR; sysID is unnecessary."** Wide DR spends
  samples on parts of the distribution the real robot never visits.
  sysID narrows the DR efficiently.

## 6. References

- **Ljung, System Identification: Theory for the User, 2nd ed.** The
  identifiability / excitation framework used in Section 2.1 and the
  interpretation of the parameter-correlation matrix.
- **Peng et al., Sim-to-Real Transfer of Robotic Control with
  Dynamics Randomization (2018).** Connects DR and sysID; motivates
  the "narrow DR from posterior" step in Section 2.2.2.
  <https://arxiv.org/abs/1710.06537>
- **Johannink et al., Residual Reinforcement Learning for Robot
  Control (ICRA 2019).** The residual-policy framing of Section 2.3
  and the "freeze the nominal, zero-init the residual" pattern.
  <https://arxiv.org/abs/1812.03201>
- **Silver et al., Residual Policy Learning (2018).** The
  nominal-plus-residual architecture used in `residual_wrapper.py`.
  <https://arxiv.org/abs/1812.06298>
- **Hwangbo et al., Learning Agile and Dynamic Motor Skills for
  Legged Robots (Science Robotics 2019).** Actuator-network sysID
  that inspired the "fit an actuator model from data" pattern of
  Section 2.1's actuator-delay / gain rows.
  <https://doi.org/10.1126/scirobotics.aau5872>
- **Drake dynamics documentation.** Physical-plausibility bounds on
  mass, friction, damping used in the `np.clip` bounds of the
  `fit_cmaes` skeleton. <https://drake.mit.edu/>
- **MuJoCo MJX documentation.** Differentiable-simulator path for
  the gradient-descent sysID alternative referenced in Section 2.2.
  <https://mujoco.readthedocs.io/en/stable/mjx.html>
- **Hansen, The CMA Evolution Strategy: A Tutorial.** The derivative-
  free optimizer used in `fit_cmaes`. <https://arxiv.org/abs/1604.00772>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Manage 4.1 and
  Manage 4.3.** Residual bounding + saturation watchdog of Section
  2.3 is the Manage-function artifact for the ML-component blast
  radius. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML06 AI Supply Chain
  Attacks / ML07 Transfer-Learning Attack.** The nominal-policy
  checkpoint is a transfer-learning asset; the "freeze and version
  the nominal; residual separately versioned" discipline in Section
  2.4 is the mitigation. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Reconnaissance and Resource Development tactics.**
  sysID artifacts (posterior, correlation matrix) describe the real
  system in enough detail to be sensitive; the runbook's "who owns"
  and "where it lives" rows are the ATLAS-aligned access controls.
  <https://atlas.mitre.org/>
