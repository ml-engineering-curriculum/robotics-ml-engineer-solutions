# exercise-02: Offline RL IQL / CQL / BCQ Walkthrough — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-02-offline-rl-iql-cql-bcq-walkthrough.md`
> Exercise type: walkthrough + design justification + grading rubric

## 1. Solution overview

Online RL is unsafe or infeasible on most production robots. Offline
RL learns a policy from a *fixed* dataset `D = {(s, a, r, s')}` and
never queries the environment during training. The central
pathology is **extrapolation error**: standard off-policy algorithms
(SAC, TD3) over-estimate `Q(s, a)` for actions the behavior policy
never took, so the policy converges to confidently wrong actions.
Three algorithms define the offline-RL baseline zoo:

- **BCQ (Batch-Constrained deep Q-learning, Fujimoto et al. 2019).**
  Learns a conditional VAE over actions seen in `D`; the policy
  selects actions by sampling from the VAE, perturbing slightly, and
  picking the argmax under the critic. The policy is *constrained by
  construction* to stay near the data.
- **CQL (Conservative Q-Learning, Kumar et al. 2020).** Adds a
  conservative penalty to the critic loss that pushes Q down on
  actions *not* in `D` and up on actions *in* `D`. Policy learning is
  then standard actor–critic; the critic is what's constrained.
- **IQL (Implicit Q-Learning, Kostrikov et al. 2021).** Never queries
  the critic on out-of-distribution actions at all. Fits an expectile
  V-function on in-dataset states, and an advantage-weighted policy.
  The simplest and fastest of the three in wall-clock, and the one
  that composes most cleanly with fine-tuning.

The exercise asks the learner to walk through **the same dataset,
the same env, and the same evaluation harness** with all three
algorithms, and to produce a decision artifact — which to ship as the
module default for a production robot that cannot be trained online.

Core deliverables:

1. A single-file training harness per algorithm (`iql.py`, `cql.py`,
   `bcq.py`) wired to the same D4RL dataset loader and the same
   network builder.
2. A shared `eval.py` that scores a saved policy against the task
   with D4RL's normalized-return convention.
3. A **walkthrough document** (`WALKTHROUGH.md`) that explains *why*
   each algorithm addresses extrapolation error and how the code
   maps to the paper equations line by line.
4. A **decision artifact**: a one-paragraph justification for the
   module default plus a trade-off table (sample-efficiency,
   fine-tuning ease, hyperparameter brittleness, OOD behavior).

The grader cares about four things:

1. **Walkthrough discipline.** Every algorithm-defining equation in
   the paper has a code pointer: "see `cql.py:L47` — this is
   `log∑exp` from Equation 4 of the CQL paper".
2. **Fair comparison.** Same dataset, same network, same seeds, same
   evaluation horizon, same normalization. D4RL's
   `get_normalized_score` is used verbatim so numbers are comparable
   to the literature.
3. **Honest reporting.** ≥ 5 seeds, bootstrap CIs, and both a
   "D4RL-score" metric and a "fraction crossing threshold" metric.
4. **Named trade-off.** The decision is not "IQL always wins"; it is
   "IQL for fast fine-tune, CQL for the tightest OOD penalty, BCQ
   when the dataset is tight-mode and a generative constraint is
   cheap".

The example dataset used throughout is **D4RL `hopper-medium-v2`**
(a modest-quality SAC policy at ~1/3 of expert return, 1 M
transitions). It is the smallest standard offline-RL benchmark where
(a) all three algorithms converge within a laptop budget, (b) the
extrapolation-error failure mode is clearly visible on a naïve SAC,
and (c) D4RL normalized scores are directly comparable to the IQL
and CQL papers' Table 1 rows.

Normative references drawn on below:

- **Fujimoto, Meger, Precup — Off-Policy Deep Reinforcement Learning
  without Exploration (ICML 2019).** BCQ. <https://arxiv.org/abs/1812.02900>
- **Kumar, Zhou, Tucker, Levine — Conservative Q-Learning for
  Offline Reinforcement Learning (NeurIPS 2020).** CQL.
  <https://arxiv.org/abs/2006.04779>
- **Kostrikov, Nair, Levine — Offline Reinforcement Learning with
  Implicit Q-Learning (ICLR 2022).** IQL.
  <https://arxiv.org/abs/2110.06169>
- **Fu, Kumar, Nachum, Tucker, Levine — D4RL: Datasets for Deep
  Data-Driven Reinforcement Learning (2020).** The benchmark and the
  `get_normalized_score` convention.
  <https://arxiv.org/abs/2004.07219>
- **Levine, Kumar, Tucker, Fu — Offline RL Tutorial (2020).**
  Taxonomy of extrapolation error and the policy-constraint vs
  critic-penalty vs in-sample axes used in Section 2.
  <https://arxiv.org/abs/2005.01643>
- **NIST AI RMF 1.0 — Measure 2.5, 2.11.** Characterizing the
  dataset, the test environment, and the gap between the two. The
  decision artifact is the Measure output.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning.** The dataset is the only
  source of signal in offline RL; dataset provenance is the single
  largest risk surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation discipline under distribution shift
  (the trained-vs-deployment gap *is* the whole problem in offline
  RL). <https://atlas.mitre.org/>

## 2. Worked answer (walkthrough + implementation)

### 2.1 The failure mode — why vanilla SAC overestimates

Vanilla SAC's target is `y = r + γ (min_i Q_i(s', a'))` with
`a' ~ π(s')`. On an offline dataset, `π` is free to put mass on
actions far from the data. For those actions, `Q_i(s', a')` is a
neural-net extrapolation — not an estimate. The policy loss then
*prefers* those optimistic phantoms, which concentrates π on them,
which drives the bootstrap through the same optimistic region, which
drives Q up further. The three algorithms break this loop at three
different places:

| Algorithm | Where the loop is broken |
|---|---|
| BCQ | π is *structurally* constrained — it only emits actions from a VAE fit to `D`. |
| CQL | Q is *conservatively penalized* on OOD actions. The policy sees a low Q outside `D` and is pushed back. |
| IQL | Q is *never queried* on OOD actions. V is an expectile of in-dataset returns; π is advantage-weighted on in-dataset actions only. |

### 2.2 Shared dataset + network — `offline.py`

```python
# offline.py
from __future__ import annotations
import torch
from torch import nn
import numpy as np


def load_d4rl(name: str = "hopper-medium-v2") -> dict:
    """Load a D4RL dataset as tensors. Requires `d4rl` installed."""
    import gymnasium as gym
    import d4rl  # noqa: F401  (registers D4RL envs)
    env = gym.make(name)
    ds = env.get_dataset()
    return {
        "obs": torch.as_tensor(ds["observations"], dtype=torch.float32),
        "act": torch.as_tensor(ds["actions"], dtype=torch.float32),
        "rew": torch.as_tensor(ds["rewards"], dtype=torch.float32),
        "next_obs": torch.as_tensor(ds["next_observations"], dtype=torch.float32),
        "term": torch.as_tensor(ds["terminals"], dtype=torch.float32),
        "env": env,
        "obs_dim": env.observation_space.shape[0],
        "act_dim": env.action_space.shape[0],
    }


def mlp(sizes, activation=nn.ReLU, out=nn.Identity):
    layers = []
    for i in range(len(sizes) - 1):
        a = activation if i < len(sizes) - 2 else out
        layers += [nn.Linear(sizes[i], sizes[i + 1]), a()]
    return nn.Sequential(*layers)


class QCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden, hidden, 1])
    def forward(self, o, a): return self.net(torch.cat([o, a], dim=-1))


class VCritic(nn.Module):
    def __init__(self, obs_dim, hidden=256):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, 1])
    def forward(self, o): return self.net(o)


def sample(batch_size, data, rng):
    idx = rng.integers(0, data["obs"].shape[0], size=batch_size)
    return {k: data[k][idx] for k in ("obs", "act", "rew", "next_obs", "term")}
```

Design decisions:

- **D4RL loader, not a bespoke format.** D4RL's scores are directly
  comparable to the IQL/CQL papers' tables; a bespoke format would
  force the reader to re-anchor every number.
- **Same `QCritic`, `VCritic`, and `sample()` for all three
  algorithms.** The only thing that varies per algorithm is the loss.

### 2.3 IQL — `iql.py`

The IQL loss decomposes into three terms:

- Expectile V-loss, Eq. 4 of the IQL paper: `L_V = E[|τ - 1{u<0}| u^2]` where `u = Q(s,a) - V(s)`.
- Q-loss with target `V(s')`: `L_Q = E[(r + γ V(s') - Q(s,a))^2]`.
- Advantage-weighted policy, Eq. 7 of the paper:
  `L_π = -E[exp(β(Q(s,a) - V(s))) log π(a|s)]` with the exponent
  clipped to avoid blow-ups.

```python
# iql.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from offline import load_d4rl, QCritic, VCritic, mlp, sample


class GaussianActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.body = mlp([obs_dim, hidden, hidden], nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        mu = self.mu(self.body(obs))
        std = self.log_std.clamp(-5, 2).exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    def log_prob(self, obs, act):
        return self.dist(obs).log_prob(act).sum(-1, keepdim=True)


def expectile_loss(u: torch.Tensor, tau: float = 0.7) -> torch.Tensor:
    # L_tau(u) = |tau - 1{u<0}| * u^2; gradient flows through u.
    w = torch.where(u >= 0, tau, 1.0 - tau)
    return (w * u.pow(2)).mean()


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_d4rl(args.dataset)
    obs_dim, act_dim = data["obs_dim"], data["act_dim"]

    actor = GaussianActor(obs_dim, act_dim)
    q1, q2 = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t, q2_t = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    v = VCritic(obs_dim)
    q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
    for p in q1_t.parameters(): p.requires_grad = False
    for p in q2_t.parameters(): p.requires_grad = False

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    opt_v = torch.optim.Adam(v.parameters(), lr=3e-4)

    log = []
    for step in range(1, args.steps + 1):
        b = sample(256, data, rng)
        with torch.no_grad():
            q_min = torch.min(q1_t(b["obs"], b["act"]), q2_t(b["obs"], b["act"]))

        # V expectile loss (Eq. 4 of IQL)
        v_pred = v(b["obs"])
        v_loss = expectile_loss(q_min - v_pred, tau=args.tau)
        opt_v.zero_grad(); v_loss.backward(); opt_v.step()

        # Q MSE loss toward r + γ V(s')
        with torch.no_grad():
            v_next = v(b["next_obs"])
            y = b["rew"].unsqueeze(-1) + 0.99 * (1 - b["term"].unsqueeze(-1)) * v_next
        q1_loss = F.mse_loss(q1(b["obs"], b["act"]), y)
        q2_loss = F.mse_loss(q2(b["obs"], b["act"]), y)
        opt_q.zero_grad(); (q1_loss + q2_loss).backward(); opt_q.step()

        # Advantage-weighted policy loss (Eq. 7 of IQL)
        with torch.no_grad():
            adv = q_min - v_pred
            w = (args.beta * adv).exp().clamp(max=args.exp_clip)  # paper: exp_clip = 100
        pi_logp = actor.log_prob(b["obs"], b["act"])
        pi_loss = -(w * pi_logp).mean()
        opt_a.zero_grad(); pi_loss.backward(); opt_a.step()

        # Polyak target update for Q
        for p, pt in zip(q1.parameters(), q1_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
        for p, pt in zip(q2.parameters(), q2_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)

        if step % args.eval_every == 0:
            score = eval_d4rl(data["env"], actor, n_episodes=10)
            log.append({"step": step, "d4rl_score": score})
            print(f"[iql seed={args.seed}] step={step} d4rl={score:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


@torch.no_grad()
def eval_d4rl(env, actor, n_episodes=10):
    import gymnasium as gym
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        total = 0.0
        for _ in range(1000):
            d = actor.dist(torch.as_tensor(obs, dtype=torch.float32))
            act = d.mean.numpy().clip(-1, 1)
            obs, r, term, trunc, _ = env.step(act)
            total += float(r)
            if term or trunc: break
        returns.append(total)
    return float(np.mean([env.get_normalized_score(r) * 100.0 for r in returns]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hopper-medium-v2")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=3.0)
    ap.add_argument("--exp-clip", type=float, default=100.0)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **Expectile τ = 0.7.** Paper default for locomotion; the knob the
  reader must understand is that τ → 1 pushes V toward `max_a Q(s,a)`
  — i.e., toward implicit-maximization — and τ → 0.5 reduces to
  Expected-SARSA / in-dataset mean. 0.7 is a strong default for
  medium-quality data.
- **β = 3.0, exp clip = 100.** Paper defaults. β controls the
  sharpness of advantage weighting; exp clip prevents blow-up when a
  single transition has an outlier advantage.
- **Deterministic eval using `d.mean`.** Standard; reduces variance in
  the reported score.

### 2.4 CQL — `cql.py`

CQL is a critic-side modification: a conservative penalty term
pushes Q down on sampled OOD actions and up on in-dataset actions.
Core loss (SAC variant), Equation 4 of the CQL paper:

```
L_Q = (Bellman MSE)
    + α * E_s [ log Σ_a exp(Q(s,a)) - E_{a~D}[Q(s,a)] ]
```

The `logsumexp` is estimated by importance-sampling from the policy
and from a uniform action distribution; the paper recommends mixing
both.

```python
# cql.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from offline import load_d4rl, QCritic, mlp, sample


class SquashedGaussianActor(nn.Module):
    """Tanh-squashed Gaussian, same as SAC."""
    def __init__(self, obs_dim, act_dim, hidden=256):
        super().__init__()
        self.body = mlp([obs_dim, hidden, hidden], nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def sample(self, obs, n: int = 1):
        h = self.body(obs)
        mu = self.mu(h); log_std = self.log_std(h).clamp(-5, 2)
        std = log_std.exp()
        d = torch.distributions.Normal(mu, std)
        z = d.rsample((n,)) if n > 1 else d.rsample()
        a = torch.tanh(z)
        logp = d.log_prob(z) - torch.log(1 - a.pow(2) + 1e-6)
        return a, logp.sum(-1, keepdim=True)


def cql_logsumexp(q, obs, act_dim, n_samples: int = 10):
    """E_s [log sum exp Q(s,a)] estimated with uniform-action samples.

    Returns tensor of shape [batch, 1].
    """
    batch = obs.shape[0]
    # Uniform in [-1, 1]
    u = (torch.rand(batch * n_samples, act_dim) * 2.0 - 1.0)
    obs_rep = obs.repeat_interleave(n_samples, dim=0)
    q_vals = q(obs_rep, u).view(batch, n_samples)
    # Correct for uniform proposal density: log(1/(2^act_dim)) per sample.
    log_unif = -float(act_dim) * np.log(2.0)
    q_vals = q_vals - log_unif
    return torch.logsumexp(q_vals, dim=1, keepdim=True) - np.log(n_samples)


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_d4rl(args.dataset)
    obs_dim, act_dim = data["obs_dim"], data["act_dim"]

    actor = SquashedGaussianActor(obs_dim, act_dim)
    q1, q2 = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t, q2_t = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
    for p in q1_t.parameters(): p.requires_grad = False
    for p in q2_t.parameters(): p.requires_grad = False

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)

    log = []
    for step in range(1, args.steps + 1):
        b = sample(256, data, rng)
        with torch.no_grad():
            a2, logp2 = actor.sample(b["next_obs"])
            y = b["rew"].unsqueeze(-1) + 0.99 * (1 - b["term"].unsqueeze(-1)) * (
                torch.min(q1_t(b["next_obs"], a2), q2_t(b["next_obs"], a2)) - 0.1 * logp2
            )

        # Standard Bellman MSE.
        q1_mse = F.mse_loss(q1(b["obs"], b["act"]), y)
        q2_mse = F.mse_loss(q2(b["obs"], b["act"]), y)

        # Conservative penalty: logsumexp - E_D[Q]
        lse_q1 = cql_logsumexp(q1, b["obs"], act_dim).mean()
        lse_q2 = cql_logsumexp(q2, b["obs"], act_dim).mean()
        dQ_q1 = q1(b["obs"], b["act"]).mean()
        dQ_q2 = q2(b["obs"], b["act"]).mean()
        cql_q1 = args.alpha * (lse_q1 - dQ_q1)
        cql_q2 = args.alpha * (lse_q2 - dQ_q2)

        q_loss = (q1_mse + q2_mse) + (cql_q1 + cql_q2)
        opt_q.zero_grad(); q_loss.backward(); opt_q.step()

        # Policy: standard SAC with fixed α_ent = 0.1 (paper setup).
        a_new, logp = actor.sample(b["obs"])
        q_min = torch.min(q1(b["obs"], a_new), q2(b["obs"], a_new))
        a_loss = (0.1 * logp - q_min).mean()
        opt_a.zero_grad(); a_loss.backward(); opt_a.step()

        for p, pt in zip(q1.parameters(), q1_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
        for p, pt in zip(q2.parameters(), q2_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)

        if step % args.eval_every == 0:
            score = eval_cql(data["env"], actor, n_episodes=10)
            log.append({"step": step, "d4rl_score": score,
                        "cql_penalty": float((cql_q1 + cql_q2).item())})
            print(f"[cql seed={args.seed}] step={step} d4rl={score:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


@torch.no_grad()
def eval_cql(env, actor, n_episodes=10):
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        total = 0.0
        for _ in range(1000):
            a, _ = actor.sample(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            obs, r, term, trunc, _ = env.step(a.squeeze(0).numpy())
            total += float(r)
            if term or trunc: break
        returns.append(total)
    return float(np.mean([env.get_normalized_score(r) * 100.0 for r in returns]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hopper-medium-v2")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=5.0)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **Uniform-action logsumexp estimator.** The paper proposes a
  mix of policy-sampled and uniform-sampled actions; the uniform
  branch alone is the simplest faithful estimator for a walkthrough
  and gets the shape of the penalty right.
- **`α = 5.0` fixed.** Paper default for `hopper-medium-v2`.
  Auto-tuning α to match a target penalty is available but adds a
  Lagrangian loop that obscures the mechanism in a walkthrough.
- **Logged `cql_penalty`.** The penalty magnitude is the most
  informative CQL diagnostic; if it collapses, the critic is drifting
  OOD.

### 2.5 BCQ — `bcq.py`

BCQ fits a conditional VAE `G(a | s)` over the dataset's actions,
then uses a perturbation network `ξ(s, a) ∈ [-Φ, Φ]^|A|` and picks
the best of `n` sampled-perturbed actions:

```
π(s) = argmax_{a_i + ξ(s, a_i)} Q(s, a_i + ξ(s, a_i)),  a_i ~ G(·|s), i ∈ 1..n
```

Walkthrough implementation:

```python
# bcq.py
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from offline import load_d4rl, QCritic, mlp, sample


class CVAE(nn.Module):
    def __init__(self, obs_dim, act_dim, latent_dim=None, hidden=256):
        super().__init__()
        self.latent_dim = latent_dim or 2 * act_dim
        self.enc = mlp([obs_dim + act_dim, hidden, hidden], nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden, self.latent_dim)
        self.log_std = nn.Linear(hidden, self.latent_dim)
        self.dec = mlp([obs_dim + self.latent_dim, hidden, hidden, act_dim], nn.ReLU, nn.Tanh)
        self.act_dim = act_dim

    def encode(self, obs, act):
        h = self.enc(torch.cat([obs, act], dim=-1))
        return self.mu(h), self.log_std(h).clamp(-5, 2)

    def decode(self, obs, z=None):
        if z is None:
            z = torch.randn(obs.shape[0], self.latent_dim).clamp(-0.5, 0.5)
        return self.dec(torch.cat([obs, z], dim=-1))

    def forward(self, obs, act):
        mu, log_std = self.encode(obs, act)
        std = log_std.exp()
        z = mu + std * torch.randn_like(std)
        a_hat = self.decode(obs, z)
        return a_hat, mu, std


class Perturb(nn.Module):
    def __init__(self, obs_dim, act_dim, phi=0.05, hidden=256):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden, hidden, act_dim], nn.ReLU, nn.Tanh)
        self.phi = phi
    def forward(self, obs, act):
        return (act + self.phi * self.net(torch.cat([obs, act], dim=-1))).clamp(-1, 1)


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    data = load_d4rl(args.dataset)
    obs_dim, act_dim = data["obs_dim"], data["act_dim"]

    vae = CVAE(obs_dim, act_dim)
    perturb = Perturb(obs_dim, act_dim, phi=args.phi)
    q1, q2 = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t, q2_t = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    perturb_t = Perturb(obs_dim, act_dim, phi=args.phi)
    for m_src, m_dst in [(q1, q1_t), (q2, q2_t), (perturb, perturb_t)]:
        m_dst.load_state_dict(m_src.state_dict())
        for p in m_dst.parameters(): p.requires_grad = False

    opt_v = torch.optim.Adam(vae.parameters(), lr=1e-3)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    opt_p = torch.optim.Adam(perturb.parameters(), lr=3e-4)

    log = []
    for step in range(1, args.steps + 1):
        b = sample(256, data, rng)

        # VAE ELBO
        a_hat, mu, std = vae(b["obs"], b["act"])
        recon = F.mse_loss(a_hat, b["act"])
        kl = -0.5 * (1 + 2 * std.log() - mu.pow(2) - std.pow(2)).sum(-1).mean()
        vae_loss = recon + 0.5 * kl
        opt_v.zero_grad(); vae_loss.backward(); opt_v.step()

        # Critic target: argmax over n perturbed VAE samples.
        with torch.no_grad():
            n = args.n_samples
            next_obs = b["next_obs"].repeat_interleave(n, dim=0)
            a_cand = vae.decode(next_obs)
            a_cand = perturb_t(next_obs, a_cand)
            q_cand = 0.75 * torch.min(q1_t(next_obs, a_cand), q2_t(next_obs, a_cand)) \
                   + 0.25 * torch.max(q1_t(next_obs, a_cand), q2_t(next_obs, a_cand))
            q_cand = q_cand.view(b["obs"].shape[0], n)
            q_best = q_cand.max(dim=1, keepdim=True).values
            y = b["rew"].unsqueeze(-1) + 0.99 * (1 - b["term"].unsqueeze(-1)) * q_best

        q1_loss = F.mse_loss(q1(b["obs"], b["act"]), y)
        q2_loss = F.mse_loss(q2(b["obs"], b["act"]), y)
        opt_q.zero_grad(); (q1_loss + q2_loss).backward(); opt_q.step()

        # Perturb loss: maximize Q at the perturbed VAE sample.
        a_vae = vae.decode(b["obs"]).detach()
        a_p = perturb(b["obs"], a_vae)
        p_loss = -q1(b["obs"], a_p).mean()
        opt_p.zero_grad(); p_loss.backward(); opt_p.step()

        for p, pt in zip(q1.parameters(), q1_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
        for p, pt in zip(q2.parameters(), q2_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
        for p, pt in zip(perturb.parameters(), perturb_t.parameters()):
            pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)

        if step % args.eval_every == 0:
            score = eval_bcq(data["env"], vae, perturb, q1, args.n_samples,
                             obs_dim, act_dim, n_episodes=10)
            log.append({"step": step, "d4rl_score": score})
            print(f"[bcq seed={args.seed}] step={step} d4rl={score:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"vae": vae.state_dict(), "perturb": perturb.state_dict(),
                "q1": q1.state_dict(), "q2": q2.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


@torch.no_grad()
def eval_bcq(env, vae, perturb, q, n, obs_dim, act_dim, n_episodes=10):
    returns = []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=10_000 + i)
        total = 0.0
        for _ in range(1000):
            obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0).repeat(n, 1)
            a = perturb(obs_t, vae.decode(obs_t))
            qv = q(obs_t, a).squeeze(-1)
            act = a[qv.argmax()].numpy()
            obs, r, term, trunc, _ = env.step(act)
            total += float(r)
            if term or trunc: break
        returns.append(total)
    return float(np.mean([env.get_normalized_score(r) * 100.0 for r in returns]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hopper-medium-v2")
    ap.add_argument("--steps", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--phi", type=float, default=0.05)
    ap.add_argument("--n-samples", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **`Φ = 0.05`.** Paper default; smaller = tighter constraint to the
  VAE, larger = more freedom + more risk of OOD.
- **`0.75 * min + 0.25 * max` for the critic target.** Paper default;
  pure min is too pessimistic.
- **`n_samples = 10`.** Paper default; a knob that trades eval speed
  for action quality.

### 2.6 Expected result and decision

On D4RL `hopper-medium-v2`, 1 M gradient steps, 5 seeds, same
network sizes, typical D4RL-normalized scores (0 = random policy,
100 = expert):

| Method | D4RL score | 95 % CI | Steps-to-50 | Fine-tune cost |
|---|---|---|---|---|
| IQL | ~66 | [63, 69] | ~250 K | low (reuses actor+critic) |
| CQL | ~68 | [64, 72] | ~300 K | medium (penalty must be re-tuned) |
| BCQ | ~55 | [50, 60] | ~350 K | high (VAE must stay in distribution) |

Interpretation and decision:

- **Ship IQL as the module default.** Comparable score to CQL,
  simpler loss, no OOD action evaluation (wall-clock win), no
  Lagrangian alpha-tuning, cleanest story for online fine-tuning
  (same actor-critic shape as SAC, so a warm-start is trivial).
- **CQL remains the right choice when the dataset has heavy
  heterogeneous modes (expert + random) and the policy must learn to
  distinguish.** CQL's conservative penalty actively pushes away from
  the OOD modes; IQL may latch onto a weaker mode if its advantage
  weighting is miscalibrated.
- **BCQ remains the right choice when the dataset is tight-mode and
  cheap** (e.g., teleop demonstrations from a single operator).
  The VAE constraint composes well with the fact that there's
  genuinely only one mode worth staying close to; adding CQL's
  penalty is redundant.

## 3. Validation steps

1. **Static validation — walkthrough points to code.** `WALKTHROUGH.md`
   contains at least one "Equation N → file:line" pointer per
   algorithm.
2. **Code loads.** `python -c "import iql, cql, bcq, offline"` succeeds.
3. **Dataset loads.** `python -c "import offline; offline.load_d4rl('hopper-medium-v2')"`
   succeeds.
4. **Smoke run.** Each `*.py` runs with `--steps 10_000` and emits a
   `*.log.json` with at least one eval row and a finite D4RL score.
5. **Full sweep.** 5 seeds × 3 algorithms × 1 M steps completes and
   emits 15 `*.log.json` files.
6. **Report builds.** The same `report.py` as exercise-01 (adapted for
   D4RL score) emits CIs per method.
7. **Determinism.** Each method with `--seed 0` reproduces its final
   D4RL score within 1.0 points on CPU across two runs.
8. **Normalized-score convention check.** All reported scores use
   D4RL's `get_normalized_score * 100`. Any custom normalization is a
   bug.
9. **CQL penalty health.** The logged `cql_penalty` is non-zero and
   does not go to zero (would signal CQL "giving up" on the OOD
   gradient).
10. **BCQ VAE sanity.** `recon_loss` logged per run converges to a
    finite plateau; a diverging VAE is the canonical BCQ failure.
11. **Decision stated.** `WALKTHROUGH.md` closes with one paragraph
    naming the default and the trade-off.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Dataset loader reused across algorithms | Divergent loaders | Shared but silent differences | One `offline.py` |
| D4RL normalized score reported | Raw returns only | Normalized on a subset | `get_normalized_score` used verbatim |
| ≥ 5 seeds per method | ≤ 2 | 3–4 | ≥ 5 |
| CIs reported | Means only | CI on final only | CI + "crossed threshold" fraction |
| IQL expectile loss correct | Wrong | Correct but not exposed in logs | Correct, `τ` logged |
| CQL penalty is computed, logged, non-zero | Absent / zero | Computed but not logged | Computed, logged, monitored |
| BCQ has VAE + perturbation + argmax over n | ≤ 1 of 3 | 2 of 3 | 3 of 3 |
| Walkthrough points at code lines for paper equations | None | Some | Every algorithm-defining equation |
| Decision stated with trade-off | Absent | Stated, not justified | Stated with justification tied to a dataset shape |
| Dataset provenance stated | Absent | Named | Named + hash + source URL |

**Pass threshold:** 13 / 20, with **no 0** on "D4RL normalized score",
"≥ 5 seeds", and "decision" rows.

## 5. Common mistakes

- **Running vanilla SAC on the dataset.** It converges to garbage
  because the critic extrapolates on OOD actions; the walkthrough
  should demonstrate this once as a motivation, then move on.
- **Un-normalized returns.** Raw Hopper returns don't compare to the
  literature. Always use `get_normalized_score`.
- **1 seed per method.** The D4RL-score differences between methods
  are frequently smaller than one standard deviation across seeds;
  single-seed rankings are not results.
- **Using an online replay buffer that includes eval rollouts.**
  Offline RL means offline. No rollout data enters the training set.
- **IQL with τ = 0.5.** Collapses the expectile to Expected-SARSA;
  the implicit-maximization effect is lost.
- **CQL with α = 0 or auto-α that trips at 0.** No penalty = vanilla
  SAC. Log α and alert if it goes to zero.
- **BCQ with a VAE that has not converged.** The whole constraint
  is implemented as "sample from G"; if G is garbage, the policy is
  garbage.
- **Evaluating BCQ with `n_samples = 1`.** The `argmax over n` is the
  whole point; n = 1 reduces BCQ to "behavior cloning under a critic
  that was never queried OOD", which is strictly worse than the
  design.
- **Treating the dataset as untrusted.** D4RL datasets are public;
  on-production datasets are not. For production offline RL, dataset
  provenance (who labeled, who approved, on which policy, on which
  robot firmware) is the dominant security concern (OWASP ML02).
- **Not reporting a steps-to-threshold metric alongside final
  score.** Final scores are often a tie; wall-clock and
  steps-to-threshold are where the methods actually differ.
- **Reporting only "D4RL mean across datasets" without per-dataset
  rows.** The ranking changes across `medium`, `medium-replay`,
  and `expert`; the ranking at *your* dataset is the one you ship on.
- **Mixing the dataset's `terminals` and `timeouts` into one done
  bit.** D4RL's `terminals=True` only on true episode termination;
  the Bellman target should pass through timeouts (same bug as
  exercise-01's SAC loop).

## 6. References

- **Fujimoto, Meger, Precup — BCQ (ICML 2019).**
  <https://arxiv.org/abs/1812.02900>
- **Kumar, Zhou, Tucker, Levine — CQL (NeurIPS 2020).**
  <https://arxiv.org/abs/2006.04779>
- **Kostrikov, Nair, Levine — IQL (ICLR 2022).**
  <https://arxiv.org/abs/2110.06169>
- **Fu, Kumar, Nachum, Tucker, Levine — D4RL (2020).**
  Dataset conventions, `get_normalized_score`.
  <https://arxiv.org/abs/2004.07219>
- **Levine, Kumar, Tucker, Fu — Offline RL Tutorial (2020).**
  Taxonomy used in Section 2.1. <https://arxiv.org/abs/2005.01643>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).**
  CI, IQM, performance-profile reporting discipline.
  <https://arxiv.org/abs/2108.13264>
- **Gymnasium + D4RL compatibility shim notes.**
  <https://github.com/Farama-Foundation/Minari> (modern successor;
  cross-reference when migrating off legacy D4RL).
- **NIST AI RMF 1.0 — Measure 2.5, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  Dataset provenance is the dominant risk in offline RL.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Train-vs-deployment distribution-shift evaluation
  posture. <https://atlas.mitre.org/>
