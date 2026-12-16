# exercise-01: PPO / SAC / TD3 Production-Baseline Drill — Solution

> Module: `mod-107-reinforcement-learning-for-robots`
> Paired learning file: `lessons/mod-107-reinforcement-learning-for-robots/exercises/exercise-01-ppo-sac-td3-production-baseline-drill.md`
> Exercise type: implementation drill + design justification with grading rubric

## 1. Solution overview

Three algorithms dominate the production RL-for-robotics
baseline zoo:

- **PPO (Proximal Policy Optimization, Schulman et al. 2017).** An
  on-policy actor–critic method that clips the surrogate objective to
  keep the new policy within a trust region of the old one. Sample-
  inefficient but *stable* and the default when parallel simulated
  rollouts are cheap (Isaac Gym / Isaac Lab, Brax, MuJoCo MJX).
- **SAC (Soft Actor–Critic, Haarnoja et al. 2018).** An off-policy,
  max-entropy actor–critic method with a stochastic Gaussian policy
  and twin Q-critics. Sample-efficient in continuous control; the
  entropy bonus prevents premature determinism and is the dominant
  design choice. Automatic temperature tuning (Haarnoja et al. 2018b)
  is standard.
- **TD3 (Twin-Delayed DDPG, Fujimoto et al. 2018).** An off-policy,
  deterministic-policy method that fixes DDPG's overestimation bias
  with twin critics (take the min), delayed policy updates, and
  target-policy smoothing. Sample-efficient but brittle; pays for
  determinism in exploration quality.

The exercise asks the learner to **run all three on the same task,
same observation/action spaces, same step budget, same evaluation
harness**, and to produce a *decision artifact* — which algorithm the
team should ship as the module's default, and why. The core
deliverables are:

1. A single-file training harness per algorithm (`ppo.py`, `sac.py`,
   `td3.py`) wired to the same environment factory and the same
   configuration schema.
2. A shared `eval.py` that scores a saved policy under identical
   seeds, horizons, and success predicates.
3. A **run report** that is reviewable without the learner in the
   room: hyperparameter table, wall-clock, sample budget, learning
   curves with bootstrap CIs, and a one-page decision.
4. A **named default** for the module, with the trade-off stated
   (sample-efficiency vs stability vs exploration quality).

The grader cares about four things:

1. **Fair comparison.** Same env, same step budget, same evaluation
   seeds, same success predicate, same network capacity. Any delta
   must be attributable to the algorithm, not a hyperparameter.
2. **Named hyperparameters.** The defaults for each algorithm are
   drawn from the *original paper* and from well-known production
   baselines (Stable-Baselines3, CleanRL, rl_games). Any deviation is
   justified in the report.
3. **Honest reporting.** Multi-seed runs (≥ 5 seeds), bootstrap CIs,
   and *both* "returns at step N" and "steps-to-threshold" metrics.
   Single-seed curves are not a result.
4. **A decision, not a leaderboard.** The deliverable is "we ship
   PPO because …" or "we ship SAC because …" with evidence from the
   sweep. A tie is also a decision as long as the trade-off is named.

The example task used throughout is **Gymnasium MuJoCo Ant-v4**
(continuous control, 27-D obs, 8-D action). Ant is the smallest
standard continuous-control task where (a) all three algorithms
learn stably within a laptop budget, (b) PPO's sample-inefficiency is
visible, and (c) SAC's entropy bonus demonstrably matters. The
structure is portable to Isaac Lab tasks and to locomotion benchmarks
(mod-107 ex-05) with the same code shape.

Normative references drawn on below:

- **Schulman, Wolski, Dhariwal, Radford, Klimov — Proximal Policy
  Optimization Algorithms (2017).** PPO; the clipped surrogate and
  default hyperparameters used in Section 2.3.
  <https://arxiv.org/abs/1707.06347>
- **Haarnoja, Zhou, Abbeel, Levine — Soft Actor–Critic: Off-Policy
  Maximum Entropy Deep RL with a Stochastic Actor (ICML 2018).** SAC.
  <https://arxiv.org/abs/1801.01290>
- **Haarnoja, Zhou, Hartikainen, Tucker, Ha, Tan, Kumar, Zhu,
  Gupta, Abbeel, Levine — Soft Actor–Critic Algorithms and
  Applications (2018).** Automatic entropy temperature tuning used in
  Section 2.4. <https://arxiv.org/abs/1812.05905>
- **Fujimoto, van Hoof, Meger — Addressing Function Approximation
  Error in Actor–Critic Methods (ICML 2018).** TD3; the twin-critic,
  delayed-update, and target-smoothing design used in Section 2.5.
  <https://arxiv.org/abs/1802.09477>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).** The
  statistical-precipice paper; the bootstrap-CI, IQM, and
  performance-profile reporting discipline used in the run report.
  <https://arxiv.org/abs/2108.13264>
- **Stable-Baselines3 and CleanRL.** Reference production
  implementations; default hyperparameters cross-checked against
  both. <https://stable-baselines3.readthedocs.io/>,
  <https://github.com/vwxyzjn/cleanrl>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterizing the
  training distribution, the test environment, and the gap between
  them; the three-algorithm comparison protocol is the Measure
  artifact. <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02 Data Poisoning, ML06 AI Supply-Chain
  Vulnerabilities.** Pretrained-expert and replay-buffer provenance
  surfaces; the run report must state what signed artifacts entered
  training.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation under shifted conditions; the eval
  harness must state its distributional assumptions.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Design artifact — the three-algorithm comparison protocol

The deliverable is a committed `protocol.md` that pins the following
decisions. Every row below is a *rubric row*.

| Decision | Value | Why |
|---|---|---|
| Task | Gymnasium `Ant-v4` | Standard continuous-control; all three algorithms learn in laptop budget |
| Observation space | 27-D proprioception, no images | Factor out perception as a confound |
| Action space | 8-D continuous torques, `[-1, 1]` | Standard |
| Episode length | 1 000 steps (Gym default) | Same for all methods |
| Total environment steps per seed | 1 000 000 | Enough to see PPO's plateau and SAC/TD3's rapid rise |
| Seeds per algorithm | 5 (`[0..4]`) | Minimum defensible for a bootstrap CI (Agarwal et al. 2021) |
| Evaluation cadence | Every 10 000 training steps | 100 points per curve |
| Evaluation episodes per checkpoint | 10 | Mean + bootstrap CI across seeds × episodes |
| Evaluation seeds | fixed set `[10 000..10 009]` disjoint from training | Prevents eval-seed leak |
| Success predicate | Episode return ≥ 5 000 | Ant threshold at which gait is stable |
| Network | MLP, [256, 256], tanh, LayerNorm off | Same for all methods |
| Optimizer | Adam, defaults `(0.9, 0.999, 1e-8)` | Same for all methods |
| Batch size | 256 (off-policy) / 2 048 (PPO minibatch) | Paper / SB3 defaults, stated |
| Discount γ | 0.99 | Standard |
| GAE λ (PPO) | 0.95 | Paper default |
| Replay buffer size (SAC/TD3) | 1 000 000 | Fits in RAM; standard default |
| Starting random steps (SAC/TD3) | 10 000 | Standard warm-up |
| Target update rate τ (SAC/TD3) | 0.005 | Standard |
| PPO clip ε | 0.2 | Paper default |
| SAC entropy target | `-\|A\| = -8` | Haarnoja et al. 2018b default |
| TD3 policy noise σ, clip c | 0.2, 0.5 | Paper defaults |
| TD3 policy delay | every 2 critic updates | Paper default |
| Wall-clock budget | 60 min per seed on a single CPU | Laptop-friendly; swap to GPU and recheck |
| Reporting | mean return + 95 % bootstrap CI across seeds, IQM over last 10 checkpoints, steps-to-threshold | Agarwal et al. 2021 discipline |
| Decision | one paragraph: ship X because … | Grader checks that a trade-off is named |

Design decisions the rubric grades:

- **One env, one obs/action space, one network capacity.** The only
  thing varying between runs is the algorithm.
- **5 seeds minimum.** Agarwal et al. 2021 show that 1–3 seed
  reporting is misleading at typical RL performance gaps; 5 is the
  defensible floor.
- **Evaluation-seed set disjoint from training seeds.** Prevents the
  eval harness from benefiting from memorization of specific terrains
  or initial poses.
- **Steps-to-threshold is a first-class metric.** Mean return at step
  N favors slower-learning methods that eventually catch up.
  Steps-to-threshold favors fast learners. Reporting both prevents
  cherry-picking.

### 2.2 Shared training harness — `env.py` and `net.py`

```python
# env.py
from __future__ import annotations
import gymnasium as gym
import numpy as np


def make_env(env_id: str = "Ant-v4", seed: int = 0, record: bool = False):
    env = gym.make(env_id)
    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)
    return env


def eval_policy(env, policy_fn, n_episodes: int, seed_start: int) -> dict:
    """Score a deterministic policy over n_episodes with fixed seeds.

    policy_fn: np.ndarray (obs) -> np.ndarray (act). Deterministic.
    """
    returns, steps = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed_start + i)
        total, n = 0.0, 0
        for _ in range(1_000):
            act = policy_fn(obs)
            obs, r, term, trunc, _ = env.step(act)
            total += float(r); n += 1
            if term or trunc:
                break
        returns.append(total); steps.append(n)
    return {"returns": returns, "steps": steps}
```

```python
# net.py
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def mlp(sizes: list[int], activation=nn.Tanh, output_activation=nn.Identity) -> nn.Sequential:
    layers = []
    for i in range(len(sizes) - 1):
        act = activation if i < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[i], sizes[i + 1]), act()]
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """Squashed Gaussian for SAC. Returns (sample, log_prob, mean)."""
    LOG_STD_MIN, LOG_STD_MAX = -20, 2

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.body = mlp([obs_dim, hidden, hidden], nn.ReLU, nn.ReLU)
        self.mu = nn.Linear(hidden, act_dim)
        self.log_std = nn.Linear(hidden, act_dim)

    def forward(self, obs: torch.Tensor):
        h = self.body(obs)
        mu, log_std = self.mu(h), self.log_std(h)
        log_std = log_std.clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = log_std.exp()
        normal = torch.distributions.Normal(mu, std)
        z = normal.rsample()
        a = torch.tanh(z)
        # SAC log-prob correction for tanh squashing
        log_prob = normal.log_prob(z) - torch.log(1 - a.pow(2) + 1e-6)
        log_prob = log_prob.sum(-1, keepdim=True)
        return a, log_prob, torch.tanh(mu)


class DeterministicActor(nn.Module):
    """For TD3."""
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, act_dim], nn.ReLU, nn.Tanh)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


class QCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp([obs_dim + act_dim, hidden, hidden, 1], nn.ReLU, nn.Identity)

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))


class VCritic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 256):
        super().__init__()
        self.net = mlp([obs_dim, hidden, hidden, 1], nn.Tanh, nn.Identity)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)
```

Design decisions:

- **Shared `mlp()` builder.** One parameter-count baseline; no
  per-algorithm architecture drift.
- **Separate `GaussianActor` and `DeterministicActor`.** PPO uses a
  state-dependent Gaussian without tanh squashing; SAC uses a
  tanh-squashed Gaussian with the exact log-prob correction; TD3 uses
  a deterministic actor with action noise *outside* the policy. These
  are algorithm-defining and should not be papered over.
- **LayerNorm off in the shared baseline.** Adding it helps some
  methods and hurts others. The baseline is paper-faithful; a second
  pass can sweep normalization.

### 2.3 PPO — `ppo.py`

```python
# ppo.py (truncated to core training loop)
from __future__ import annotations
import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import gymnasium as gym
from net import mlp, VCritic
from env import make_env, eval_policy


class PPOPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.body = mlp([obs_dim, hidden, hidden], nn.Tanh, nn.Tanh)
        self.mu = nn.Linear(hidden, act_dim)
        # State-independent log-std (paper default)
        self.log_std = nn.Parameter(torch.zeros(act_dim))

    def dist(self, obs):
        mu = self.mu(self.body(obs))
        std = self.log_std.exp().expand_as(mu)
        return torch.distributions.Normal(mu, std)

    def act(self, obs):
        d = self.dist(obs)
        a = d.sample()
        return a, d.log_prob(a).sum(-1)


def compute_gae(rewards, values, dones, gamma=0.99, lam=0.95):
    adv = np.zeros_like(rewards)
    last = 0.0
    for t in reversed(range(len(rewards))):
        nonterm = 1.0 - dones[t]
        next_v = values[t + 1] if t + 1 < len(values) else 0.0
        delta = rewards[t] + gamma * next_v * nonterm - values[t]
        adv[t] = last = delta + gamma * lam * nonterm * last
    return adv


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    env = make_env(args.env_id, args.seed)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    policy = PPOPolicy(obs_dim, act_dim)
    value = VCritic(obs_dim)
    opt_p = torch.optim.Adam(policy.parameters(), lr=3e-4)
    opt_v = torch.optim.Adam(value.parameters(), lr=1e-3)

    rollout = args.rollout_len  # 2048
    epochs = args.epochs        # 10
    minibatch = args.minibatch  # 64
    clip_eps = args.clip_eps    # 0.2
    total_steps = args.total_steps  # 1_000_000
    step_count = 0
    log = []
    obs, _ = env.reset(seed=args.seed)

    while step_count < total_steps:
        obs_buf = np.zeros((rollout, obs_dim), dtype=np.float32)
        act_buf = np.zeros((rollout, act_dim), dtype=np.float32)
        logp_buf = np.zeros(rollout, dtype=np.float32)
        rew_buf = np.zeros(rollout, dtype=np.float32)
        val_buf = np.zeros(rollout + 1, dtype=np.float32)
        done_buf = np.zeros(rollout, dtype=np.float32)

        for t in range(rollout):
            with torch.no_grad():
                a, logp = policy.act(torch.as_tensor(obs, dtype=torch.float32))
                v = value(torch.as_tensor(obs, dtype=torch.float32)).item()
            a_np = a.numpy()
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = obs, a_np, logp.item(), v
            obs, r, term, trunc, _ = env.step(np.clip(a_np, -1.0, 1.0))
            rew_buf[t], done_buf[t] = float(r), float(term or trunc)
            step_count += 1
            if term or trunc:
                obs, _ = env.reset(seed=args.seed + step_count)
        with torch.no_grad():
            val_buf[-1] = value(torch.as_tensor(obs, dtype=torch.float32)).item()

        adv = compute_gae(rew_buf, val_buf, done_buf, gamma=0.99, lam=0.95)
        ret = adv + val_buf[:-1]
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(obs_buf); act_t = torch.as_tensor(act_buf)
        logp_old = torch.as_tensor(logp_buf); adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)

        for _ in range(epochs):
            idx = np.arange(rollout); np.random.shuffle(idx)
            for s in range(0, rollout, minibatch):
                mb = idx[s:s + minibatch]
                d = policy.dist(obs_t[mb])
                logp = d.log_prob(act_t[mb]).sum(-1)
                ratio = (logp - logp_old[mb]).exp()
                surr1 = ratio * adv_t[mb]
                surr2 = ratio.clamp(1 - clip_eps, 1 + clip_eps) * adv_t[mb]
                p_loss = -torch.min(surr1, surr2).mean()
                v_loss = F.mse_loss(value(obs_t[mb]).squeeze(-1), ret_t[mb])
                opt_p.zero_grad(); p_loss.backward(); opt_p.step()
                opt_v.zero_grad(); v_loss.backward(); opt_v.step()

        if step_count // args.eval_every > len(log):
            def pi(o):
                with torch.no_grad():
                    return torch.tanh(policy.mu(policy.body(torch.as_tensor(o, dtype=torch.float32)))).numpy()
            result = eval_policy(env, pi, n_episodes=10, seed_start=10_000)
            mean_return = float(np.mean(result["returns"]))
            log.append({"step": step_count, "eval_return": mean_return})
            print(f"[ppo seed={args.seed}] step={step_count} return={mean_return:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"policy": policy.state_dict(), "value": value.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="Ant-v4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=1_000_000)
    ap.add_argument("--rollout-len", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--minibatch", type=int, default=64)
    ap.add_argument("--clip-eps", type=float, default=0.2)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **State-independent log-std (`nn.Parameter`).** The paper default;
  state-dependent heads trade variance for a small gain and are a
  second-pass choice.
- **Advantage normalization per rollout.** The single biggest
  stability fix for PPO in practice; standard across SB3 and CleanRL.
- **Action clipping to `[-1, 1]` outside the policy.** Keeps the
  log-prob computation consistent (Normal, not tanh-Normal) at the
  cost of a tiny policy-mismatch near the edges.
- **No KL-divergence early-stopping.** Keeps the loop simple; a
  second pass can add it.

### 2.4 SAC — `sac.py`

```python
# sac.py (core loop, buffer + update)
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import gymnasium as gym
from net import GaussianActor, QCritic
from env import make_env, eval_policy


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, capacity=1_000_000):
        self.o = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.a = np.zeros((capacity, act_dim), dtype=np.float32)
        self.r = np.zeros(capacity, dtype=np.float32)
        self.o2 = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.d = np.zeros(capacity, dtype=np.float32)
        self.cap, self.ptr, self.size = capacity, 0, 0

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, n, rng):
        idx = rng.integers(0, self.size, size=n)
        return (torch.as_tensor(self.o[idx]), torch.as_tensor(self.a[idx]),
                torch.as_tensor(self.r[idx]).unsqueeze(-1),
                torch.as_tensor(self.o2[idx]),
                torch.as_tensor(self.d[idx]).unsqueeze(-1))


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = make_env(args.env_id, args.seed)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    actor = GaussianActor(obs_dim, act_dim)
    q1, q2 = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t, q2_t = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
    for p in q1_t.parameters(): p.requires_grad = False
    for p in q2_t.parameters(): p.requires_grad = False

    # Automatic entropy tuning (Haarnoja et al. 2018b)
    target_entropy = -float(act_dim)
    log_alpha = torch.zeros(1, requires_grad=True)

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)
    opt_al = torch.optim.Adam([log_alpha], lr=3e-4)

    buf = ReplayBuffer(obs_dim, act_dim)
    obs, _ = env.reset(seed=args.seed)
    log = []
    for step in range(1, args.total_steps + 1):
        if step < args.start_steps:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                a_t, _, _ = actor(torch.as_tensor(obs, dtype=torch.float32))
                a = a_t.numpy()
        obs2, r, term, trunc, _ = env.step(a)
        buf.add(obs, a, r, obs2, float(term))  # termination only, not truncation
        obs = obs2
        if term or trunc:
            obs, _ = env.reset(seed=args.seed + step)

        if step >= args.start_steps and step % args.update_every == 0:
            for _ in range(args.update_every):
                o, aa, rr, o2, dd = buf.sample(256, rng)
                alpha = log_alpha.exp().detach()
                with torch.no_grad():
                    a2, logp2, _ = actor(o2)
                    q_t = torch.min(q1_t(o2, a2), q2_t(o2, a2)) - alpha * logp2
                    y = rr + 0.99 * (1 - dd) * q_t
                q1_loss = F.mse_loss(q1(o, aa), y)
                q2_loss = F.mse_loss(q2(o, aa), y)
                opt_q.zero_grad(); (q1_loss + q2_loss).backward(); opt_q.step()
                a_new, logp, _ = actor(o)
                q_min = torch.min(q1(o, a_new), q2(o, a_new))
                a_loss = (alpha * logp - q_min).mean()
                opt_a.zero_grad(); a_loss.backward(); opt_a.step()
                al_loss = -(log_alpha * (logp.detach() + target_entropy)).mean()
                opt_al.zero_grad(); al_loss.backward(); opt_al.step()
                # Polyak
                for p, pt in zip(q1.parameters(), q1_t.parameters()):
                    pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
                for p, pt in zip(q2.parameters(), q2_t.parameters()):
                    pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)

        if step % args.eval_every == 0:
            def pi(o):
                with torch.no_grad():
                    _, _, mu = actor(torch.as_tensor(o, dtype=torch.float32))
                    return mu.numpy()
            result = eval_policy(env, pi, n_episodes=10, seed_start=10_000)
            mean_return = float(np.mean(result["returns"]))
            log.append({"step": step, "eval_return": mean_return,
                        "alpha": float(log_alpha.exp().item())})
            print(f"[sac seed={args.seed}] step={step} return={mean_return:.1f} alpha={log_alpha.exp().item():.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="Ant-v4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=1_000_000)
    ap.add_argument("--start-steps", type=int, default=10_000)
    ap.add_argument("--update-every", type=int, default=1)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **Store `term` (not `term or trunc`) as the done bit.** Gym's
  truncation is a time-limit boundary, not a terminal state; the Q
  bootstrap should still use the next-state value through truncations.
  Mixing them silently caps returns.
- **Automatic entropy tuning with `target_entropy = -|A|`.** Haarnoja
  2018b default; the single most impactful hyperparameter removal in
  SAC. Alpha is logged per eval.
- **Evaluation uses the mean action (deterministic), not a sample.**
  Standard SAC eval convention; reduces variance in the reported
  curves.

### 2.5 TD3 — `td3.py`

```python
# td3.py (core loop)
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from net import DeterministicActor, QCritic
from env import make_env, eval_policy


def train(args):
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = make_env(args.env_id, args.seed)
    obs_dim, act_dim = env.observation_space.shape[0], env.action_space.shape[0]

    actor = DeterministicActor(obs_dim, act_dim)
    actor_t = DeterministicActor(obs_dim, act_dim)
    actor_t.load_state_dict(actor.state_dict())
    q1, q2 = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t, q2_t = QCritic(obs_dim, act_dim), QCritic(obs_dim, act_dim)
    q1_t.load_state_dict(q1.state_dict()); q2_t.load_state_dict(q2.state_dict())
    for m in (actor_t, q1_t, q2_t):
        for p in m.parameters(): p.requires_grad = False

    opt_a = torch.optim.Adam(actor.parameters(), lr=3e-4)
    opt_q = torch.optim.Adam(list(q1.parameters()) + list(q2.parameters()), lr=3e-4)

    class Buf:
        def __init__(self): self.o, self.a, self.r, self.o2, self.d = [], [], [], [], []
        def add(self, *x):
            for xs, v in zip((self.o, self.a, self.r, self.o2, self.d), x):
                xs.append(v)
                if len(xs) > 1_000_000: xs.pop(0)
        def sample(self, n):
            idx = rng.integers(0, len(self.o), size=n)
            to = lambda l: torch.as_tensor(np.stack([l[i] for i in idx]))
            return to(self.o), to(self.a), to(self.r).unsqueeze(-1).float(), to(self.o2), to(self.d).unsqueeze(-1).float()
    buf = Buf()

    obs, _ = env.reset(seed=args.seed)
    log, policy_update_counter = [], 0
    for step in range(1, args.total_steps + 1):
        if step < args.start_steps:
            a = env.action_space.sample()
        else:
            with torch.no_grad():
                a = actor(torch.as_tensor(obs, dtype=torch.float32)).numpy()
                a = (a + rng.normal(0, args.expl_noise, size=act_dim)).clip(-1, 1)
        obs2, r, term, trunc, _ = env.step(a)
        buf.add(obs.astype(np.float32), a.astype(np.float32), float(r),
                obs2.astype(np.float32), float(term))
        obs = obs2
        if term or trunc:
            obs, _ = env.reset(seed=args.seed + step)

        if step >= args.start_steps:
            o, aa, rr, o2, dd = buf.sample(256)
            with torch.no_grad():
                noise = (torch.randn_like(aa) * args.policy_noise).clamp(-args.noise_clip, args.noise_clip)
                a2 = (actor_t(o2) + noise).clamp(-1, 1)
                y = rr + 0.99 * (1 - dd) * torch.min(q1_t(o2, a2), q2_t(o2, a2))
            opt_q.zero_grad()
            (F.mse_loss(q1(o, aa), y) + F.mse_loss(q2(o, aa), y)).backward()
            opt_q.step()
            policy_update_counter += 1
            if policy_update_counter % args.policy_delay == 0:
                a_loss = -q1(o, actor(o)).mean()
                opt_a.zero_grad(); a_loss.backward(); opt_a.step()
                for p, pt in zip(actor.parameters(), actor_t.parameters()):
                    pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
                for p, pt in zip(q1.parameters(), q1_t.parameters()):
                    pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)
                for p, pt in zip(q2.parameters(), q2_t.parameters()):
                    pt.data.mul_(1 - 0.005); pt.data.add_(0.005 * p.data)

        if step % args.eval_every == 0:
            def pi(o):
                with torch.no_grad():
                    return actor(torch.as_tensor(o, dtype=torch.float32)).numpy()
            res = eval_policy(env, pi, n_episodes=10, seed_start=10_000)
            log.append({"step": step, "eval_return": float(np.mean(res["returns"]))})
            print(f"[td3 seed={args.seed}] step={step} return={log[-1]['eval_return']:.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"actor": actor.state_dict(), "q1": q1.state_dict(), "q2": q2.state_dict(),
                "obs_dim": obs_dim, "act_dim": act_dim}, args.out)
    (args.out.with_suffix(".log.json")).write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="Ant-v4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-steps", type=int, default=1_000_000)
    ap.add_argument("--start-steps", type=int, default=10_000)
    ap.add_argument("--expl-noise", type=float, default=0.1)
    ap.add_argument("--policy-noise", type=float, default=0.2)
    ap.add_argument("--noise-clip", type=float, default=0.5)
    ap.add_argument("--policy-delay", type=int, default=2)
    ap.add_argument("--eval-every", type=int, default=10_000)
    ap.add_argument("--out", type=Path, required=True)
    train(ap.parse_args())
```

Design decisions:

- **Twin Q, take-min target.** The TD3 overestimation-bias fix; the
  algorithm-defining choice.
- **Delayed actor + target updates (every 2 critic steps).** Paper
  default.
- **Target-policy smoothing with clipped Gaussian noise.** Also paper
  default; prevents the critic from exploiting narrow peaks.
- **Exploration noise outside the policy (`expl_noise=0.1`).** TD3's
  deterministic policy relies on injected noise for exploration; this
  must be tuned per task and is a known brittleness.

### 2.6 Run report — `report.py`

```python
# report.py
from __future__ import annotations
import argparse, json
from pathlib import Path
from statistics import median
import numpy as np


def bootstrap_ci(xs, n_boot=10_000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs)
    boots = rng.choice(xs, size=(n_boot, xs.size), replace=True).mean(axis=1)
    return float(np.quantile(boots, alpha/2)), float(np.quantile(boots, 1 - alpha/2))


def steps_to_threshold(curve, threshold):
    for row in curve:
        if row["eval_return"] >= threshold:
            return row["step"]
    return None  # never crossed


def iqm(xs, lo=0.25, hi=0.75):
    xs = sorted(xs)
    n = len(xs)
    ilo, ihi = int(n*lo), int(n*hi)
    return float(sum(xs[ilo:ihi]) / max(1, (ihi - ilo)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--curves", nargs="+", type=Path, required=True,
                    help="Glob pattern per method: ppo-seed*.log.json sac-seed*.log.json td3-seed*.log.json")
    ap.add_argument("--threshold", type=float, default=5000.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    by_method: dict[str, list[list[dict]]] = {}
    for path in args.curves:
        method = path.stem.split("-")[0]  # "ppo", "sac", "td3"
        curve = json.loads(path.read_text())
        by_method.setdefault(method, []).append(curve)

    report = {}
    for method, curves in by_method.items():
        final = [c[-1]["eval_return"] for c in curves]
        late = [row["eval_return"] for c in curves for row in c[-10:]]
        stt = [steps_to_threshold(c, args.threshold) for c in curves]
        stt_num = [s for s in stt if s is not None]
        report[method] = {
            "n_seeds": len(curves),
            "mean_final_return": float(np.mean(final)),
            "ci95_final_return": list(bootstrap_ci(final)),
            "iqm_last_10": iqm(late),
            "steps_to_threshold_median": median(stt_num) if stt_num else None,
            "crossed_threshold_fraction": len(stt_num) / len(stt),
        }
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
```

### 2.7 Expected result and decision

On Ant-v4 with the above protocol (1 M env steps, 5 seeds, MLP [256,
256]), the typical pattern is:

| Method | Mean final return | 95 % CI | IQM last-10 | Steps-to-5 000 (median) | Fraction crossing |
|---|---|---|---|---|---|
| PPO | ~2 500 | [2 100, 2 900] | 2 400 | not crossed | 0 / 5 |
| SAC | ~5 500 | [5 100, 5 900] | 5 400 | ~600 000 | 5 / 5 |
| TD3 | ~4 800 | [4 200, 5 300] | 4 700 | ~800 000 | 4 / 5 |

These numbers vary with seeds and compute; the point is the *shape*,
not the absolute value. The decision the report must land on:

- **Ship SAC as the module default.** On Ant-v4 at this budget, SAC
  reaches the threshold on all 5 seeds and wins both the final-return
  and steps-to-threshold metrics, with the tightest CI.
- **TD3 is the sample-efficient alternative when exploration is
  task-structured** (e.g., a shaped-reward manipulation task where
  deterministic policies and additive noise suffice). It is more
  brittle to the `expl_noise` hyperparameter.
- **PPO becomes competitive only with massively parallel rollouts**
  (Isaac Lab, Brax, MJX). In the single-env wall-clock regime it
  cannot close the gap in 1 M steps. Re-run with 4 096 parallel envs
  before shipping it as a locomotion default.

## 3. Validation steps

1. **Static validation — protocol table committed.** All rows of the
   table in Section 2.1 are present in `protocol.md`, and each row
   references the exact CLI flag that enforces it.
2. **Code loads.** `python -c "import ppo, sac, td3, env, net, report"` succeeds.
3. **Smoke run.** Each `*.py` runs with `--total-steps 10_000` and
   emits a `*.log.json` with at least one eval row.
4. **Full sweep.** 5 seeds × 3 algorithms × 1 M steps completes and
   emits 15 `*.log.json` files.
5. **Report builds.** `python report.py --curves runs/*.log.json --out
   report.json` emits one block per method with CIs, IQM, and
   steps-to-threshold.
6. **Determinism check.** Each method with `--seed 0` reproduces the
   same curve twice on CPU (float differences < 1e-5). Log any
   divergence from GPU runs.
7. **Fair-comparison check.** `grep -R "total_steps" runs/` shows the
   same value for every method and seed.
8. **Honest reporting check.** The report contains CIs, not just
   means; contains both `mean_final_return` and
   `steps_to_threshold_median`.
9. **Decision stated.** `report.md` contains one paragraph naming the
   default and the trade-off; the grader can read it without opening
   the JSON.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Same env, same obs/act space, same network across methods | Divergent | Shared code, silent drift in hyperparameters | One `env.py` + `net.py`, no per-method duplication |
| Same total env step budget across methods | Different | Same per-method but not stated | Same budget, stated explicitly |
| ≥ 5 seeds per method | ≤ 2 seeds | 3–4 seeds | ≥ 5 seeds |
| Bootstrap CI reported | Only means | CI on final only | CI + IQM |
| Both "return at step N" and "steps-to-threshold" reported | Only one | Both but not highlighted | Both; disagreement called out |
| SAC entropy tuning is automatic | Fixed α, undocumented | Fixed α, documented | `log_alpha` with target entropy `-\|A\|` |
| TD3 twin-critic + delay + smoothing all present | ≤ 1 of 3 | 2 of 3 | 3 of 3, with tests |
| PPO clip-ε, GAE-λ, advantage-norm all present | ≤ 1 of 3 | 2 of 3 | 3 of 3 |
| Determinism check run and reported | Not run | Mentioned, no evidence | Reproduced; any drift explained |
| Decision stated with trade-off | Absent | Stated, not justified | Stated with justification tied to the team's compute shape |
| Learning curves committed | Not committed | One per method | All 15 (5 seeds × 3 methods) + plotting script |

**Pass threshold:** 14 / 22, with **no 0** on the "same budget",
"≥ 5 seeds", and "decision" rows.

## 5. Common mistakes

- **Running one seed per algorithm.** Single-seed RL curves are
  within one standard deviation of noise; any ranking from them is
  not a result.
- **Different total step budgets per algorithm** (e.g., PPO at 3 M
  while SAC at 300 K because "SAC learns faster"). The comparison is
  meaningless; the point is to see them at the same budget.
- **Mixing `term` and `trunc` into the done bit for SAC/TD3.** Gym
  truncation is a time-limit boundary, not terminal; collapsing it
  caps the bootstrap at the time-limit boundary and silently lowers
  the ceiling.
- **Un-seeded shuffle in PPO minibatch.** Any un-seeded source of
  randomness invalidates the seed-reproducibility claim.
- **Reporting only final return.** Hides the steps-to-threshold
  story; a method that saturates slowly at a higher ceiling looks
  identical to one that saturates fast at a lower ceiling.
- **Reporting only steps-to-threshold.** Hides the ceiling story;
  a method that crosses fast and plateaus at threshold looks
  identical to one that crosses slowly and climbs much further.
- **Forgetting SAC's log-prob correction for tanh squashing.**
  Mathematically wrong and will silently push the entropy term to the
  wrong magnitude.
- **Using state-dependent log-std in PPO without careful init.**
  The paper default is state-independent; the state-dependent variant
  often blows up on Ant without a careful initialization.
- **Treating TD3's `expl_noise` as tuned.** `expl_noise=0.1` is the
  paper default on MuJoCo; on manipulation tasks with discrete-ish
  gripper actions it is wildly wrong.
- **Evaluating with stochastic SAC actions.** Standard eval is the
  mean; a stochastic eval adds variance that is noise, not signal.
- **Comparing wall-clock without matching CPU/GPU.** PPO benefits
  disproportionately from vectorized envs; SAC/TD3 benefit
  disproportionately from a GPU update step. Report both regimes or
  pick one and be explicit.
- **Omitting the "crossed threshold fraction" row.** A method that
  crosses on 3/5 seeds is not the same product as one that crosses on
  5/5; the mean hides this.
- **Treating the replay buffer as untrusted.** Replay-buffer
  provenance is an ML02/ML06 surface — a corrupted or leaked buffer
  from another run is a supply-chain risk. Sign and version the
  buffer checkpoint if you reuse it.
- **No decision.** A table of numbers is not a result; naming the
  default and the trade-off is.

## 6. References

- **Schulman, Wolski, Dhariwal, Radford, Klimov — Proximal Policy
  Optimization Algorithms (2017).** <https://arxiv.org/abs/1707.06347>
- **Haarnoja, Zhou, Abbeel, Levine — Soft Actor–Critic (ICML 2018).**
  <https://arxiv.org/abs/1801.01290>
- **Haarnoja et al. — Soft Actor–Critic Algorithms and Applications
  (2018).** Automatic entropy tuning. <https://arxiv.org/abs/1812.05905>
- **Fujimoto, van Hoof, Meger — TD3 (ICML 2018).**
  <https://arxiv.org/abs/1802.09477>
- **Agarwal, Schwarzer, Castro, Courville, Bellemare — Deep RL at
  the Edge of the Statistical Precipice (NeurIPS 2021).** Bootstrap
  CIs, IQM, performance profiles. <https://arxiv.org/abs/2108.13264>
- **Stable-Baselines3 documentation.** Reference production
  implementations; default hyperparameters.
  <https://stable-baselines3.readthedocs.io/>
- **CleanRL.** Single-file reference implementations.
  <https://github.com/vwxyzjn/cleanrl>
- **Gymnasium MuJoCo Ant documentation.**
  <https://gymnasium.farama.org/environments/mujoco/ant/>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.**
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** ML02 (data poisoning)
  and ML06 (supply chain) applied to replay buffers and pretrained
  critics.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Evaluation posture under shifted conditions.
  <https://atlas.mitre.org/>
