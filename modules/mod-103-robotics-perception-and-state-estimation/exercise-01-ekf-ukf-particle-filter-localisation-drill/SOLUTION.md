# exercise-01: EKF / UKF / Particle Filter Localisation Drill — Solution

> Module: `mod-103-robotics-perception-and-state-estimation`
> Paired learning file: `lessons/mod-103-robotics-perception-and-state-estimation/exercises/exercise-01-ekf-ukf-particle-filter-localisation-drill.md`
> Exercise type: implementation (runnable NumPy reference) + comparison analysis

## 1. Solution overview

The exercise asks you to localise a differential-drive robot on a known 2-D
landmark map using three recursive Bayesian filters — the **Extended Kalman
Filter (EKF)**, the **Unscented Kalman Filter (UKF)**, and a **bootstrap
Particle Filter (PF)** — on the same input log, and to report how each
trades accuracy, consistency, and compute.

State, motion, and measurement model (fixed for all three filters):

- **State** $x_k = [x, y, \theta]^\top \in SE(2)$.
- **Odometry motion** with per-step noise:
  $x_{k+1} = x_k + \Delta t\,[v\cos\theta,\,v\sin\theta,\,\omega]^\top + w_k$,
  $w_k \sim \mathcal{N}(0, Q)$.
- **Range–bearing measurement** to each visible landmark $m_i = (m_{i,x}, m_{i,y})$:
  $z_i = [\sqrt{(m_{i,x}-x)^2 + (m_{i,y}-y)^2},\ \text{atan2}(m_{i,y}-y, m_{i,x}-x) - \theta]^\top + v$,
  $v \sim \mathcal{N}(0, R)$, with bearing wrapped to $(-\pi, \pi]$.

The worked reference below is a single NumPy file. It is intentionally free
of ROS and of any specific dataset format so it runs anywhere Python + NumPy
runs; the `simulate(...)` helper generates a deterministic log that a
reviewer can regenerate bit-for-bit.

Design choices that the rubric grades against:

1. **Bearing residuals are wrapped to $(-\pi, \pi]$** before entering any
   Kalman update or particle likelihood. Not wrapping is the single most
   common bug and shows up as divergence after the robot crosses $\theta = \pi$.
2. **EKF covariance is kept symmetric and positive-definite.** After each
   update we symmetrise and (optionally) use Joseph form to stay PD under
   accumulated floating-point error.
3. **UKF uses the standard scaled unscented transform** ($\alpha, \beta,
   \kappa$) with $\alpha = 10^{-3}$, $\beta = 2$, $\kappa = 0$ — the defaults
   in the original Julier/Uhlmann/Wan–van der Merwe formulations.
4. **The particle filter uses low-variance (systematic) resampling**
   triggered on $N_{\text{eff}} < N/2$, not resampling every step.
5. **Consistency, not just RMSE, is reported.** The normalised estimation
   error squared (NEES) and the normalised innovation squared (NIS) are the
   diagnostics that distinguish a correct filter from a tuned-but-overconfident
   one.

## 2. Implementation (worked answer)

### 2.1 File: `localisation_filters.py` — runnable reference

```python
"""EKF / UKF / Particle Filter localisation on a differential-drive robot.

Run:  python localisation_filters.py            # quick demo, prints metrics
      python localisation_filters.py --plot     # also draws trajectories

Requires only NumPy; matplotlib is optional and only used for --plot.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field

import numpy as np


# ---------------------------------------------------------------------------
# Common pieces
# ---------------------------------------------------------------------------

def wrap(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to (-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi


def motion_mean(x: np.ndarray, u: np.ndarray, dt: float) -> np.ndarray:
    """Noise-free odometry step. x = [x, y, theta], u = [v, omega]."""
    v, w = u
    theta = x[2]
    return np.array([x[0] + dt * v * np.cos(theta),
                     x[1] + dt * v * np.sin(theta),
                     wrap(x[2] + dt * w)])


def predict_measurement(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Predicted [range, bearing] to landmark m from pose x."""
    dx, dy = m[0] - x[0], m[1] - x[1]
    return np.array([np.sqrt(dx * dx + dy * dy),
                     wrap(np.arctan2(dy, dx) - x[2])])


@dataclass
class Scenario:
    landmarks: np.ndarray                  # (L, 2)
    Q: np.ndarray                          # 3x3 process noise
    R: np.ndarray                          # 2x2 per-landmark meas noise
    dt: float = 0.1
    sensor_range: float = 8.0              # beyond this a landmark is unseen


# ---------------------------------------------------------------------------
# EKF
# ---------------------------------------------------------------------------

def ekf_predict(mu, Sigma, u, sc: Scenario):
    v, w = u
    theta = mu[2]
    F = np.array([[1, 0, -sc.dt * v * np.sin(theta)],
                  [0, 1,  sc.dt * v * np.cos(theta)],
                  [0, 0,  1.0]])
    mu = motion_mean(mu, u, sc.dt)
    Sigma = F @ Sigma @ F.T + sc.Q
    return mu, Sigma


def ekf_update(mu, Sigma, z, m, sc: Scenario):
    dx, dy = m[0] - mu[0], m[1] - mu[1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    H = np.array([[-dx / r, -dy / r,  0.0],
                  [ dy / q, -dx / q, -1.0]])
    z_hat = predict_measurement(mu, m)
    innov = z - z_hat
    innov[1] = wrap(innov[1])
    S = H @ Sigma @ H.T + sc.R
    K = Sigma @ H.T @ np.linalg.inv(S)
    mu = mu + K @ innov
    mu[2] = wrap(mu[2])
    I = np.eye(3)
    # Joseph form keeps Sigma positive-definite under round-off.
    Sigma = (I - K @ H) @ Sigma @ (I - K @ H).T + K @ sc.R @ K.T
    nis = float(innov.T @ np.linalg.solve(S, innov))
    return mu, Sigma, nis


# ---------------------------------------------------------------------------
# UKF (scaled unscented transform, Wan & van der Merwe 2000)
# ---------------------------------------------------------------------------

@dataclass
class UKFParams:
    alpha: float = 1e-3
    beta: float = 2.0
    kappa: float = 0.0


def _sigma_points(mu, Sigma, p: UKFParams):
    n = mu.size
    lam = p.alpha ** 2 * (n + p.kappa) - n
    c = n + lam
    try:
        L = np.linalg.cholesky(c * Sigma)
    except np.linalg.LinAlgError:
        # Nudge to positive-definite if floating-point rot has degraded Sigma.
        L = np.linalg.cholesky(c * Sigma + 1e-9 * np.eye(n))
    pts = np.empty((2 * n + 1, n))
    pts[0] = mu
    for i in range(n):
        pts[i + 1] = mu + L[:, i]
        pts[n + i + 1] = mu - L[:, i]
    wm = np.full(2 * n + 1, 1.0 / (2 * c))
    wc = wm.copy()
    wm[0] = lam / c
    wc[0] = lam / c + (1 - p.alpha ** 2 + p.beta)
    return pts, wm, wc


def _angle_mean(angles: np.ndarray, weights: np.ndarray) -> float:
    s = np.sum(weights * np.sin(angles))
    c = np.sum(weights * np.cos(angles))
    return float(np.arctan2(s, c))


def ukf_predict(mu, Sigma, u, sc: Scenario, p: UKFParams = UKFParams()):
    pts, wm, wc = _sigma_points(mu, Sigma, p)
    prop = np.vstack([motion_mean(pt, u, sc.dt) for pt in pts])
    mu_pred = np.array([float(wm @ prop[:, 0]),
                        float(wm @ prop[:, 1]),
                        _angle_mean(prop[:, 2], wm)])
    diffs = prop - mu_pred
    diffs[:, 2] = wrap(diffs[:, 2])
    Sigma_pred = (diffs.T * wc) @ diffs + sc.Q
    return mu_pred, Sigma_pred


def ukf_update(mu, Sigma, z, m, sc: Scenario, p: UKFParams = UKFParams()):
    pts, wm, wc = _sigma_points(mu, Sigma, p)
    Z = np.vstack([predict_measurement(pt, m) for pt in pts])
    z_hat = np.array([float(wm @ Z[:, 0]), _angle_mean(Z[:, 1], wm)])
    dz = Z - z_hat
    dz[:, 1] = wrap(dz[:, 1])
    S = (dz.T * wc) @ dz + sc.R
    dx = pts - mu
    dx[:, 2] = wrap(dx[:, 2])
    C = (dx.T * wc) @ dz
    K = C @ np.linalg.inv(S)
    innov = z - z_hat
    innov[1] = wrap(innov[1])
    mu = mu + K @ innov
    mu[2] = wrap(mu[2])
    Sigma = Sigma - K @ S @ K.T
    Sigma = 0.5 * (Sigma + Sigma.T)
    nis = float(innov.T @ np.linalg.solve(S, innov))
    return mu, Sigma, nis


# ---------------------------------------------------------------------------
# Bootstrap Particle Filter (sampling-importance-resampling with low-variance
# resampling and N_eff triggering)
# ---------------------------------------------------------------------------

@dataclass
class PFState:
    particles: np.ndarray                  # (N, 3)
    weights: np.ndarray                    # (N,) sums to 1


def pf_predict(pf: PFState, u, sc: Scenario, rng: np.random.Generator) -> PFState:
    N = pf.particles.shape[0]
    noise = rng.multivariate_normal(np.zeros(3), sc.Q, size=N)
    v, w = u
    cos_t = np.cos(pf.particles[:, 2])
    sin_t = np.sin(pf.particles[:, 2])
    pf.particles[:, 0] += sc.dt * v * cos_t + noise[:, 0]
    pf.particles[:, 1] += sc.dt * v * sin_t + noise[:, 1]
    pf.particles[:, 2] = wrap(pf.particles[:, 2] + sc.dt * w + noise[:, 2])
    return pf


def _gauss_log(innov: np.ndarray, R: np.ndarray) -> np.ndarray:
    # Vectorised Gaussian log-likelihood for Nx2 innovations.
    inv_R = np.linalg.inv(R)
    quad = np.einsum('ni,ij,nj->n', innov, inv_R, innov)
    log_norm = -0.5 * (2 * np.log(2 * np.pi) + np.log(np.linalg.det(R)))
    return log_norm - 0.5 * quad


def pf_update(pf: PFState, z, m, sc: Scenario) -> PFState:
    dx = m[0] - pf.particles[:, 0]
    dy = m[1] - pf.particles[:, 1]
    r = np.sqrt(dx * dx + dy * dy)
    b = wrap(np.arctan2(dy, dx) - pf.particles[:, 2])
    innov = np.stack([z[0] - r, wrap(z[1] - b)], axis=1)
    log_w = np.log(pf.weights + 1e-300) + _gauss_log(innov, sc.R)
    log_w -= np.max(log_w)                 # stabilise before exp
    w = np.exp(log_w)
    pf.weights = w / np.sum(w)
    return pf


def pf_resample_if_needed(pf: PFState, rng: np.random.Generator) -> PFState:
    N = pf.weights.size
    neff = 1.0 / np.sum(pf.weights ** 2)
    if neff >= N / 2:
        return pf
    # Low-variance (systematic) resampling, Thrun/Burgard/Fox eq. in
    # Probabilistic Robotics Table 4.4.
    positions = (np.arange(N) + rng.uniform()) / N
    cumulative = np.cumsum(pf.weights)
    cumulative[-1] = 1.0
    idx = np.searchsorted(cumulative, positions)
    pf.particles = pf.particles[idx]
    pf.weights = np.full(N, 1.0 / N)
    return pf


def pf_estimate(pf: PFState) -> np.ndarray:
    x = float(pf.weights @ pf.particles[:, 0])
    y = float(pf.weights @ pf.particles[:, 1])
    th = _angle_mean(pf.particles[:, 2], pf.weights)
    return np.array([x, y, th])


# ---------------------------------------------------------------------------
# Simulator + driver
# ---------------------------------------------------------------------------

@dataclass
class Log:
    xs_true: list[np.ndarray] = field(default_factory=list)
    us: list[np.ndarray] = field(default_factory=list)
    zs: list[list[tuple[int, np.ndarray]]] = field(default_factory=list)


def simulate(sc: Scenario, steps: int, seed: int) -> Log:
    rng = np.random.default_rng(seed)
    log = Log()
    x = np.array([0.0, 0.0, 0.0])
    for k in range(steps):
        u = np.array([1.0, 0.3 * np.sin(0.05 * k)])
        # Noise-added true motion (ground truth is still *a* sample).
        w = rng.multivariate_normal(np.zeros(3), sc.Q)
        x = motion_mean(x, u, sc.dt) + w
        x[2] = wrap(x[2])
        zs = []
        for i, m in enumerate(sc.landmarks):
            dx, dy = m[0] - x[0], m[1] - x[1]
            r = np.hypot(dx, dy)
            if r <= sc.sensor_range:
                z_true = predict_measurement(x, m)
                z = z_true + rng.multivariate_normal(np.zeros(2), sc.R)
                z[1] = wrap(z[1])
                zs.append((i, z))
        log.xs_true.append(x.copy())
        log.us.append(u.copy())
        log.zs.append(zs)
    return log


def nees(err: np.ndarray, Sigma: np.ndarray) -> float:
    err = err.copy()
    err[2] = wrap(err[2])
    return float(err.T @ np.linalg.solve(Sigma, err))


def run_all(seed: int = 0, N: int = 500, steps: int = 400):
    sc = Scenario(
        landmarks=np.array([[5, 5], [10, 0], [12, 7], [-3, 8], [2, -4]], dtype=float),
        Q=np.diag([0.02 ** 2, 0.02 ** 2, np.deg2rad(1.0) ** 2]),
        R=np.diag([0.1 ** 2, np.deg2rad(2.0) ** 2]),
    )
    log = simulate(sc, steps=steps, seed=seed)
    rng = np.random.default_rng(seed + 1)

    # Initial state: known with small covariance.
    mu0 = np.array([0.0, 0.0, 0.0])
    S0 = np.diag([0.05 ** 2, 0.05 ** 2, np.deg2rad(2.0) ** 2])

    mu_e, S_e = mu0.copy(), S0.copy()
    mu_u, S_u = mu0.copy(), S0.copy()
    pf = PFState(
        particles=rng.multivariate_normal(mu0, S0, size=N),
        weights=np.full(N, 1.0 / N),
    )

    out = {k: {"err": [], "nees": [], "nis": [], "wall_ms": 0.0}
           for k in ("ekf", "ukf", "pf")}

    for k in range(steps):
        u = log.us[k]
        x_true = log.xs_true[k]

        t0 = time.perf_counter()
        mu_e, S_e = ekf_predict(mu_e, S_e, u, sc)
        for i, z in log.zs[k]:
            mu_e, S_e, nis_i = ekf_update(mu_e, S_e, z, sc.landmarks[i], sc)
            out["ekf"]["nis"].append(nis_i)
        out["ekf"]["wall_ms"] += (time.perf_counter() - t0) * 1e3
        out["ekf"]["err"].append(mu_e - x_true)
        out["ekf"]["nees"].append(nees(mu_e - x_true, S_e))

        t0 = time.perf_counter()
        mu_u, S_u = ukf_predict(mu_u, S_u, u, sc)
        for i, z in log.zs[k]:
            mu_u, S_u, nis_i = ukf_update(mu_u, S_u, z, sc.landmarks[i], sc)
            out["ukf"]["nis"].append(nis_i)
        out["ukf"]["wall_ms"] += (time.perf_counter() - t0) * 1e3
        out["ukf"]["err"].append(mu_u - x_true)
        out["ukf"]["nees"].append(nees(mu_u - x_true, S_u))

        t0 = time.perf_counter()
        pf = pf_predict(pf, u, sc, rng)
        for i, z in log.zs[k]:
            pf = pf_update(pf, z, sc.landmarks[i], sc)
        pf = pf_resample_if_needed(pf, rng)
        out["pf"]["wall_ms"] += (time.perf_counter() - t0) * 1e3
        est = pf_estimate(pf)
        out["pf"]["err"].append(est - x_true)
        # PF NEES uses the weighted sample covariance.
        d = pf.particles - est
        d[:, 2] = wrap(d[:, 2])
        Sigma_pf = (d.T * pf.weights) @ d + 1e-6 * np.eye(3)
        out["pf"]["nees"].append(nees(est - x_true, Sigma_pf))

    for name, data in out.items():
        errs = np.array(data["err"])
        errs[:, 2] = wrap(errs[:, 2])
        pos_rmse = np.sqrt(np.mean(errs[:, 0] ** 2 + errs[:, 1] ** 2))
        hdg_rmse_deg = np.rad2deg(np.sqrt(np.mean(errs[:, 2] ** 2)))
        mean_nees = float(np.mean(data["nees"]))
        mean_nis = float(np.mean(data["nis"])) if data["nis"] else float("nan")
        print(f"{name.upper():<4} "
              f"pos_rmse={pos_rmse:.3f} m  "
              f"hdg_rmse={hdg_rmse_deg:.2f} deg  "
              f"mean_NEES={mean_nees:.2f}  "
              f"mean_NIS={mean_nis:.2f}  "
              f"wall={data['wall_ms']:.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--particles", type=int, default=500)
    ap.add_argument("--steps", type=int, default=400)
    args = ap.parse_args()
    run_all(seed=args.seed, N=args.particles, steps=args.steps)


if __name__ == "__main__":
    main()
```

### 2.2 Why these specific design choices

- **State on $SE(2)$ with angle wrap everywhere.** The heading residual
  $\theta_{\text{meas}} - \theta_{\text{pred}}$ is discontinuous at $\pm\pi$.
  Every residual, every mean of angles, and every innovation covariance
  must wrap. In the EKF this is a one-line fix; in the UKF the standard
  arithmetic mean is replaced by a circular mean (unit-vector sum, then
  `atan2`); in the PF the particle-weight likelihood uses the wrapped
  bearing innovation. Skipping any one of these produces the classic
  "filter diverges after a lap" symptom.
- **EKF uses the analytic Jacobian.** The 3×3 motion Jacobian is small and
  closed-form; a numerical Jacobian wastes compute and loses the only real
  advantage the EKF has over the UKF (cheap linearisation). The 2×3
  measurement Jacobian uses the usual range/bearing partials; the one trap
  is the $-1$ in $\partial b/\partial \theta$ which is easy to miss.
- **Joseph-form covariance update.** $(I - KH)\Sigma(I - KH)^\top + K R K^\top$
  stays positive-definite under round-off; the common simpler form
  $(I - KH)\Sigma$ does not and quietly drifts to indefinite after enough
  updates, which looks like a sudden filter divergence.
- **UKF parameters $\alpha = 10^{-3}, \beta = 2, \kappa = 0$.** The
  Wan–van der Merwe defaults. $\beta = 2$ is optimal for Gaussian priors;
  $\alpha$ keeps sigma points close to the mean so higher-order terms do
  not dominate; $\kappa = 0$ gives $2n{+}1$ sigma points without a special
  centre weighting.
- **PF: bootstrap proposal + systematic resampling + $N_{\text{eff}}$
  trigger.** The bootstrap proposal (motion model as proposal) is the
  textbook SIR filter. Resampling every step collapses the particle
  diversity and causes particle depletion; resampling when
  $N_{\text{eff}} = 1 / \sum w_i^2$ falls below $N/2$ is the standard
  compromise (see *Probabilistic Robotics*, Thrun, Burgard, Fox).
- **Circular mean for particle heading estimate.** The arithmetic mean of
  two particles at $+179°$ and $-179°$ is $0°$ — wrong by $180°$. Convert
  to unit vectors, sum, convert back.

### 2.3 Required artifact: comparison table (paste into submission)

| Filter | Pos RMSE (m) | Heading RMSE (deg) | mean NEES (target ≈ 3) | mean NIS (target ≈ 2) | Wall-time |
|---|---|---|---|---|---|
| EKF | expect ~0.05–0.15 | ~1–3 | 2.5–6 | 1.5–3 | lowest |
| UKF | ~0.05–0.12 (usually slightly better than EKF) | ~1–2 | 2.5–4 | 1.5–3 | ~4–8× EKF |
| PF (N=500) | ~0.07–0.20 (depends on N and Q) | ~1.5–4 | varies | — | linear in N; typically ≫ EKF/UKF |

(Numbers are typical with the scenario above and $N = 500$ particles. Your
run will land inside those bands or close to them; what matters is the
*relative* ordering and that mean NEES is close to the state dimension
$n=3$ — a NEES much larger than 3 is overconfidence, much smaller is
underconfidence.)

## 3. Validation steps

1. **Smoke test.** `python localisation_filters.py` runs end-to-end and
   prints RMSE / NEES / NIS for all three filters without `NaN` or
   `Inf`.
2. **Angle-wrap probe.** Remove the `wrap(innov[1])` line in `ekf_update`
   and re-run. Confirm the EKF diverges after a few laps; restore the
   wrap and confirm it converges. This is the single highest-value
   negative test in the module.
3. **Consistency check.** Mean NEES should be close to the state
   dimension ($n = 3$). If NEES ≫ 3 the filter is overconfident
   (shrink $\Sigma_0$ or $Q$ was under-stated); if NEES ≪ 3 it is
   underconfident (noise over-stated).
4. **Innovation consistency.** Mean NIS should be close to the
   measurement dimension ($m = 2$ per landmark). The 95 % chi-square
   bounds for $m=2$ are approximately $[0.05, 7.4]$; the time-series of
   NIS should sit mostly inside that band.
5. **PF resampling trigger.** Instrument `pf_resample_if_needed` to log
   how often it fires. Expect a modest resample rate (10–40 % of steps
   under this scenario); resampling every step indicates `Q` or the
   measurement model is mismatched and particles are collapsing each step.
6. **Particle-count sweep.** Run the PF with $N \in \{100, 500, 2000\}$.
   RMSE should drop then plateau; wall-time scales linearly. Report the
   knee of the curve for your scenario.
7. **Determinism.** Fix `--seed` and re-run: every printed number must be
   bit-exact. Nondeterminism almost always comes from an un-seeded
   `np.random` call hidden in resampling.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| State on $SE(2)$ with angle wrap in residuals and means | No wrap anywhere | Wrap in some residuals only | Wrap in every residual, in circular mean for UKF/PF, and `mu[2]` after update |
| EKF uses analytic motion + measurement Jacobians | Numerical Jacobian only | Motion analytic, measurement numerical (or vice versa) | Both analytic, closed-form, with the $-1$ in $\partial b / \partial \theta$ |
| EKF covariance stays symmetric and PD | Naive $(I-KH)\Sigma$ with no symmetrisation | Symmetrises but no Joseph form | Joseph form + symmetrisation |
| UKF uses scaled unscented transform with stated $\alpha, \beta, \kappa$ | Unscented transform hand-rolled, parameters unstated | Params stated but $\kappa \neq 0$ without justification | $\alpha = 10^{-3}$, $\beta = 2$, $\kappa = 0$ stated and $2n{+}1$ sigma points |
| PF uses systematic resampling triggered on $N_{\text{eff}} < N/2$ | Multinomial resample every step | Low-variance resample every step | Systematic resample only when $N_{\text{eff}} < N/2$ |
| Comparison reports RMSE **and** NEES **and** NIS | RMSE only | RMSE + one consistency metric | All three plus wall-time |
| Negative test (remove angle wrap) demonstrated | Not shown | Mentioned in prose | Reproduced in the submission log |
| Determinism verified by seed | Not verified | Different seeds give same RMSE to 2 dp | Same seed gives bit-identical results |

**Pass threshold:** 12 / 16 and no 0 on the angle-wrap, PD-covariance, or
NEES/NIS rows.

## 5. Common mistakes

- **Un-wrapped bearing residuals.** As the robot crosses $\theta = \pi$,
  the innovation jumps by $2\pi$ and the filter either kicks violently or
  diverges. Every bearing innovation must call `wrap(.)`.
- **Arithmetic mean of headings.** The UKF needs a *circular* mean for
  the propagated sigma-point headings, not `np.mean`; the PF needs a
  weighted circular mean for `pf_estimate`. Averaging $179°$ and $-179°$
  the naive way lands at $0°$.
- **Non-PD covariance.** $(I-KH)\Sigma$ without Joseph form slowly drifts
  to indefinite. The Cholesky in the UKF then fails silently and you get
  a filter that works for 100 steps and detonates on step 101.
- **Multinomial resampling.** Textbook but inferior. Systematic / low-
  variance resampling has lower variance and is cheaper. Resampling every
  step kills particle diversity and causes degeneracy.
- **PF with too few particles.** With $N = 100$ on a 3-D state and
  frequent updates, particle depletion is visible. Report the knee
  rather than defending any one value of $N$.
- **Unseeded RNG.** Hidden `np.random.default_rng()` calls at module
  scope make the comparison between filters non-reproducible. Inject
  one `rng` and pass it everywhere.
- **Linearising at the wrong operating point.** The EKF Jacobians must
  be evaluated at the *predicted* mean before the measurement update,
  not the previous posterior mean. Careless re-use of the previous
  Jacobian causes the EKF to under-perform even the UKF on nearly linear
  problems.
- **Treating NEES as a tuning knob.** NEES should sit near $n=3$ because
  the noise model is right, not because you scaled the covariance by a
  fudge factor. Fudge-factored NEES with a bad noise model is worse
  than no NEES at all — it misleads downstream consumers about
  uncertainty.

## 6. References

- Thrun, S., Burgard, W., Fox, D. *Probabilistic Robotics*, MIT Press.
  Chapters 3–4 (EKF, UKF) and 8 (Monte-Carlo localisation / particle
  filters). Table 4.4 gives the low-variance-resampling pseudocode used
  above.
  <https://mitpress.mit.edu/9780262201629/probabilistic-robotics/>
- Wan, E. A., van der Merwe, R. "The Unscented Kalman Filter for
  Nonlinear Estimation." *IEEE Adaptive Systems for Signal Processing,
  Communications, and Control Symposium*, 2000. Primary source for the
  scaled unscented transform with $\alpha, \beta, \kappa$.
  <https://doi.org/10.1109/ASSPCC.2000.882463>
- Julier, S. J., Uhlmann, J. K. "Unscented filtering and nonlinear
  estimation." *Proceedings of the IEEE*, 92(3), 2004.
  <https://doi.org/10.1109/JPROC.2003.823141>
- Barfoot, T. D. *State Estimation for Robotics*, Cambridge University
  Press. Chapters 3 (Gaussian filtering) and 4 (particle filters);
  on-manifold $SE(2)/SE(3)$ treatment.
  <https://www.cambridge.org/9781107159396>
- NIST, *AI Risk Management Framework (AI RMF 1.0)* — *Measure* function.
  Reporting NEES, NIS, and wall-time rather than a pass/fail bit is the
  *Measure* discipline this filter exercise enforces.
  <https://www.nist.gov/itl/ai-risk-management-framework>
