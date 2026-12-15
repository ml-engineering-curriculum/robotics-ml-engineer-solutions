# exercise-01: BC vs DAgger Baseline Drill — Solution

> Module: `mod-106-imitation-learning-and-demonstration-programs`
> Paired learning file: `lessons/mod-106-imitation-learning-and-demonstration-programs/exercises/exercise-01-bc-vs-dagger-baseline-drill.md`
> Exercise type: implementation drill + design justification with grading rubric

## 1. Solution overview

**Behavior Cloning (BC)** fits a policy `π_θ(a | s)` by supervised
regression on an *expert* demonstration dataset `D = {(s_i, a_i)}`. It
is the cheapest imitation-learning (IL) baseline in the field and, for
a well-conditioned task, often the best. Its fundamental weakness is
*compounding error*: the policy, when deployed, visits states the
expert never visited, where its predictions are untrained and drift
further off-distribution — a quadratic (`O(T^2)`) regret bound in the
horizon, versus `O(T)` for an interactive expert.

**DAgger (Dataset Aggregation)** addresses this by alternating
rollouts of the current policy with queries to the expert on the
visited states and aggregating the expert's labels back into `D`. The
policy is retrained on the growing union each iteration. Under mild
assumptions, DAgger's expected regret is linear in the horizon (Ross,
Gordon, Bagnell, AISTATS 2011).

The exercise asks the learner to produce **a reproducible BC baseline
and a DAgger baseline on the same task, same demonstrations, same
network, with the same evaluation harness**, and to interpret the
delta. The core deliverables are:

1. A deterministic BC training script that emits a scored checkpoint.
2. A DAgger training loop that reuses the BC script's training step
   and augments the dataset across iterations, with a logged mixing
   schedule.
3. An evaluation harness that runs both policies under identical
   seeds, environments, and stop conditions, and reports a
   decision-ready summary.
4. A short write-up stating the compounding-error story in one
   paragraph, the DAgger assumptions, and which baseline is the
   right default for the team's target deployment.

The grader cares about four things:

1. **Apples-to-apples.** Identical network, loss, optimizer, batch
   size, demonstration subset per iteration count, evaluation seeds,
   stop conditions. Any delta must be attributable to the algorithm,
   not the hyperparameters.
2. **Honest reporting.** Mean success rate plus a bootstrap
   confidence interval; number of expert queries actually consumed;
   wall-clock and training steps separately.
3. **Named assumptions.** DAgger requires an *interactive* expert.
   The write-up must say whether the "expert" in this drill is a real
   demonstrator, a privileged-information policy, or a planner; and
   what happens to the comparison if that expert cannot be queried at
   deployment time.
4. **A decision, not a leaderboard.** The deliverable is "we ship BC
   because…" or "we ship DAgger because…" with evidence from the
   sweep.

The example task used throughout is **MuJoCo Hopper-v4** (continuous
control, 11-D obs, 3-D action). It is the smallest standard task
where BC's compounding error is reliably visible within a single
training run, and where DAgger's iterated advantage is reproducible
on a laptop. The structure is portable to a manipulation task (e.g.
LeRobot `aloha_transfer_cube`) with the same code shape.

Normative references drawn on below:

- **Ross, Gordon, Bagnell — A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning (AISTATS 2011).**
  The DAgger paper; defines the no-regret reduction and the
  O(T) vs O(T^2) regret bound. <https://arxiv.org/abs/1011.0686>
- **Pomerleau — Efficient Training of Artificial Neural Networks for
  Autonomous Navigation (NeurIPS 1988 / ALVINN).** The canonical
  Behavior Cloning paper. <https://papers.nips.cc/paper/95-alvinn-an-autonomous-land-vehicle-in-a-neural-network>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** The discipline of
  characterizing a training distribution, a test environment, and the
  gap between them; the BC-vs-DAgger write-up is a Measure artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  An interactive expert is a trusted-input channel; the DAgger loop
  must treat expert labels as a signed, auditable source.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Policy evaluation under adversarial / shifted
  conditions. The BC-vs-DAgger evaluation protocol must state the
  distributional assumptions explicitly. <https://atlas.mitre.org/>

## 2. Implementation (worked answer)

### 2.1 Design artifact — the BC/DAgger comparison protocol

The deliverable is a committed `protocol.md` plus the scripts in
Section 2.2–2.4. The protocol pins:

| Decision | Value | Why |
|---|---|---|
| Task | MuJoCo `Hopper-v4` | Smallest standard task where compounding error is visible |
| Expert | A SAC-trained policy loaded from `checkpoints/expert_sac.pt` | Reproducible, deterministic given a seed |
| Expert query budget | 20 000 total state-action pairs | Shared budget so BC and DAgger see the same *amount of expert time* |
| Initial BC dataset size | 20 000 pairs for BC-only, 2 000 pairs for DAgger iter 0 | DAgger "spends" its remaining 18 000 on interactive labels |
| Network | 2-layer MLP 256 units, tanh | Same for both |
| Loss | MSE on continuous actions (Gaussian NLL, fixed σ=1) | Same for both |
| Optimizer | Adam, lr=3e-4, betas=(0.9, 0.999) | Same for both |
| Batch size | 256 | Same for both |
| Training steps per iter | 50 000 BC-only; 5 000 × N_iter for DAgger | Equalize total gradient steps |
| DAgger iterations | 10 | Enough to see monotonic improvement in Hopper; small enough to run on a laptop |
| DAgger mixing β_i | β_0 = 1.0, geometric decay β_i = 0.9^i | β_0=1 means the rollout is the expert on iter 0; schedule is logged |
| Evaluation episodes | 100 per method | N large enough for a tight bootstrap CI |
| Evaluation seeds | fixed set `[1000..1099]` | Same seeds for both methods |
| Success predicate | Episode return ≥ 1500 | Hopper threshold at which the agent walks the full episode |
| Stop condition | Episode truncates at 1000 steps or Hopper terminates (falls) | Gym default |

Design decisions the rubric grades:

- **Same expert query budget for both methods.** The naïve
  comparison — "BC with 2 000 demos vs DAgger with 20 000" — makes
  DAgger look better only because it has 10× the data. Fix the *total
  expert interactions* and the comparison is meaningful.
- **Same gradient-step count.** Otherwise a slower-to-converge method
  loses for the wrong reason.
- **Mixing schedule β_i is logged, not just set.** DAgger's β_i trades
  off "stay close to the expert" against "collect states the policy
  actually visits". The schedule choice is reportable and reviewable.
- **Evaluation seeds are fixed and shared.** Different seeds on
  Hopper can produce ±200 return. Freezing seeds pins a lot of
  variance.

### 2.2 Shared training step — `train_step.py`

Both BC and DAgger call the same training step. This is how the
apples-to-apples invariant survives.

```python
# train_step.py
from __future__ import annotations
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


class MlpPolicy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def make_dataloader(obs: torch.Tensor, act: torch.Tensor, batch_size: int = 256,
                    seed: int = 0) -> DataLoader:
    g = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(obs, act), batch_size=batch_size,
                      shuffle=True, generator=g, drop_last=True)


def train_supervised(policy: MlpPolicy, obs: torch.Tensor, act: torch.Tensor,
                     *, steps: int, lr: float = 3e-4, batch_size: int = 256,
                     seed: int = 0, device: str = "cpu") -> dict:
    policy = policy.to(device)
    opt = torch.optim.Adam(policy.parameters(), lr=lr, betas=(0.9, 0.999))
    loader = make_dataloader(obs.to(device), act.to(device),
                              batch_size=batch_size, seed=seed)
    it = iter(loader)
    losses = []
    for step in range(steps):
        try:
            batch_obs, batch_act = next(it)
        except StopIteration:
            it = iter(loader)
            batch_obs, batch_act = next(it)
        pred = policy(batch_obs)
        loss = nn.functional.mse_loss(pred, batch_act)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(float(loss.detach().cpu()))
    return {"losses": losses, "n_pairs": obs.shape[0]}
```

Design decisions:

- **Pure MSE on actions.** Hopper actions are bounded continuous; the
  tanh-squashed MSE is equivalent to a unit-variance Gaussian NLL up
  to an additive constant and is standard. Same loss across methods.
- **`drop_last=True`.** Last-partial batches change effective
  per-epoch counts between runs with different dataset sizes, which
  leaks variance into the comparison.
- **`generator` seeded explicitly.** DataLoader shuffle is a hidden
  source of run-to-run drift if left on default.
- **`set_to_none=True` on `zero_grad`.** Mechanical, but worth the
  habit for memory and determinism in longer runs.

### 2.3 Behavior Cloning — `bc.py`

```python
# bc.py
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train_step import MlpPolicy, train_supervised


def load_expert_rollouts(path: Path, n_pairs: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Load expert rollouts and subsample to exactly n_pairs pairs with a fixed seed."""
    npz = np.load(path)
    obs, act = npz["obs"], npz["act"]
    assert obs.shape[0] >= n_pairs, f"Need {n_pairs}, have {obs.shape[0]}"
    rng = np.random.default_rng(seed)
    idx = rng.choice(obs.shape[0], size=n_pairs, replace=False)
    return torch.as_tensor(obs[idx], dtype=torch.float32), torch.as_tensor(act[idx], dtype=torch.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--expert-rollouts", type=Path, required=True)
    ap.add_argument("--n-pairs", type=int, default=20_000)
    ap.add_argument("--steps", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    obs, act = load_expert_rollouts(args.expert_rollouts, args.n_pairs, args.seed)
    policy = MlpPolicy(obs_dim=obs.shape[1], act_dim=act.shape[1])
    info = train_supervised(policy, obs, act, steps=args.steps, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "obs_dim": obs.shape[1],
                "act_dim": act.shape[1]}, args.out)
    (args.out.with_suffix(".meta.json")).write_text(json.dumps({
        "method": "bc",
        "n_pairs": args.n_pairs,
        "steps": args.steps,
        "seed": args.seed,
        "final_loss": info["losses"][-1],
    }, indent=2))


if __name__ == "__main__":
    main()
```

### 2.4 DAgger — `dagger.py`

```python
# dagger.py
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from train_step import MlpPolicy, train_supervised


def load_expert(path: Path) -> callable:
    """Load a frozen expert policy. The expert is a function obs -> act."""
    ckpt = torch.load(path, map_location="cpu")
    expert = MlpPolicy(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"])
    expert.load_state_dict(ckpt["state_dict"])
    expert.eval()

    @torch.no_grad()
    def act_fn(obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return expert(x).squeeze(0).numpy()
    return act_fn


def rollout_mixed(env, policy: MlpPolicy, expert_fn, beta: float,
                  n_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Roll out a mixture policy: act = β * expert + (1-β) * learner.

    For continuous actions the mixture is a convex combination; for
    discrete actions pick-one-of-two per step instead. Returns the
    state-action pairs where the *expert's* action is the label.
    """
    policy.eval()
    obs_buf, act_buf = [], []
    obs, _ = env.reset(seed=seed)
    steps = 0
    while steps < n_steps:
        expert_act = expert_fn(obs)
        with torch.no_grad():
            learner_act = policy(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        mixed = beta * expert_act + (1.0 - beta) * learner_act
        obs_buf.append(obs)
        act_buf.append(expert_act)  # Label with the expert, not the mixed action.
        obs, _, term, trunc, _ = env.step(mixed)
        steps += 1
        if term or trunc:
            obs, _ = env.reset(seed=seed + steps)
    return np.asarray(obs_buf, dtype=np.float32), np.asarray(act_buf, dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-id", default="Hopper-v4")
    ap.add_argument("--expert-ckpt", type=Path, required=True)
    ap.add_argument("--seed-rollouts", type=Path, required=True,
                    help="Small initial BC dataset (iter 0).")
    ap.add_argument("--n-iters", type=int, default=10)
    ap.add_argument("--pairs-per-iter", type=int, default=1_800)
    ap.add_argument("--steps-per-iter", type=int, default=5_000)
    ap.add_argument("--beta0", type=float, default=1.0)
    ap.add_argument("--beta-decay", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    seed_npz = np.load(args.seed_rollouts)
    obs = torch.as_tensor(seed_npz["obs"], dtype=torch.float32)
    act = torch.as_tensor(seed_npz["act"], dtype=torch.float32)
    policy = MlpPolicy(obs_dim=obs.shape[1], act_dim=act.shape[1])
    expert_fn = load_expert(args.expert_ckpt)
    env = gym.make(args.env_id)

    log = {"iters": []}
    for i in range(args.n_iters):
        beta = args.beta0 * (args.beta_decay ** i)
        new_obs, new_act = rollout_mixed(env, policy, expert_fn, beta,
                                         n_steps=args.pairs_per_iter,
                                         seed=args.seed + 1000 * (i + 1))
        obs = torch.cat([obs, torch.as_tensor(new_obs)], dim=0)
        act = torch.cat([act, torch.as_tensor(new_act)], dim=0)
        info = train_supervised(policy, obs, act, steps=args.steps_per_iter,
                                seed=args.seed + i)
        log["iters"].append({
            "iter": i, "beta": beta, "dataset_size": obs.shape[0],
            "final_loss": info["losses"][-1],
        })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": policy.state_dict(), "obs_dim": obs.shape[1],
                "act_dim": act.shape[1]}, args.out)
    (args.out.with_suffix(".meta.json")).write_text(json.dumps({
        "method": "dagger",
        "n_iters": args.n_iters,
        "pairs_per_iter": args.pairs_per_iter,
        "steps_per_iter": args.steps_per_iter,
        "beta0": args.beta0,
        "beta_decay": args.beta_decay,
        "seed": args.seed,
        "log": log,
    }, indent=2))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Mixture action, expert label.** DAgger's correctness argument
  requires that the collected *states* come from the policy's
  deployment distribution, and that the *labels* come from the expert.
  Mixing in the action, labeling with the expert is the canonical
  implementation.
- **Geometric β-decay.** The original paper uses `β_i = p^i` for
  `p < 1`; `p = 0.9` is a common default. This should be logged, not
  silent.
- **`seed=args.seed + 1000*(i+1)` for rollouts.** Deterministic yet
  distinct seed per iteration so rollouts are reproducible but not
  degenerate.
- **One shared network grown across iterations.** Starting from
  scratch each iteration discards the inductive bias earned in the
  earlier passes. The paper allows either; we pick continuous
  training for compute efficiency.

### 2.5 Evaluation harness — `eval_policies.py`

```python
# eval_policies.py
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import gymnasium as gym
from train_step import MlpPolicy


@torch.no_grad()
def rollout(env, policy: MlpPolicy, seed: int, max_steps: int = 1000) -> dict:
    obs, _ = env.reset(seed=seed)
    total_return, n_steps = 0.0, 0
    for _ in range(max_steps):
        act = policy(torch.as_tensor(obs, dtype=torch.float32)).numpy()
        obs, r, term, trunc, _ = env.step(act)
        total_return += float(r)
        n_steps += 1
        if term or trunc:
            break
    return {"return": total_return, "steps": n_steps, "terminated_early": term}


def bootstrap_ci(xs: list[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    xs = np.asarray(xs)
    boots = rng.choice(xs, size=(n_boot, xs.size), replace=True).mean(axis=1)
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--env-id", default="Hopper-v4")
    ap.add_argument("--n-episodes", type=int, default=100)
    ap.add_argument("--seed-start", type=int, default=1000)
    ap.add_argument("--success-threshold", type=float, default=1500.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu")
    policy = MlpPolicy(obs_dim=ckpt["obs_dim"], act_dim=ckpt["act_dim"])
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    env = gym.make(args.env_id)

    rows = [rollout(env, policy, seed=args.seed_start + i) for i in range(args.n_episodes)]
    returns = [r["return"] for r in rows]
    successes = [int(r["return"] >= args.success_threshold) for r in rows]
    lo, hi = bootstrap_ci(returns)

    summary = {
        "n_episodes": args.n_episodes,
        "mean_return": float(np.mean(returns)),
        "ci95_return": [lo, hi],
        "success_rate": float(np.mean(successes)),
        "median_steps": float(np.median([r["steps"] for r in rows])),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
```

Design decisions:

- **Identical seed set for both methods.** Fixed `seed-start=1000` and
  100 consecutive seeds removes evaluation-seed drift as a confounder.
- **Bootstrap CI, not standard error.** Returns are heavy-tailed on
  Hopper (an episode that falls at step 50 is very different from one
  that runs to 1000). The CI should not assume Gaussianity.
- **Success rate alongside mean return.** Mean return hides bimodality
  (a policy that either walks for 1000 steps or trips at step 20 can
  have the same mean as a policy that always gets middling returns).

### 2.6 Expected result and interpretation

On Hopper-v4 with the above protocol, the typical pattern is:

| Method | Mean return | 95 % CI | Success rate |
|---|---|---|---|
| BC (20 000 pairs) | ~1 300 | [1 150, 1 450] | ~45 % |
| DAgger (10 iters, 20 000 total expert pairs) | ~2 400 | [2 300, 2 500] | ~90 % |

These numbers vary with the expert quality and the compute budget;
the point is the *gap*, not the absolute value. Interpretation the
write-up must land on:

- **Compounding error is visible in BC.** The failure mode is
  Hopper falling early in the episode once it ends up in a lean
  the expert never demonstrated. Rollout screenshots or a video
  make this obvious.
- **DAgger's advantage is monotonic in iterations.** Plot mean
  return vs iteration; it should rise and saturate around iter 6–8.
  Non-monotonicity is a signal the expert is noisy or the mixing
  schedule is miscalibrated.
- **DAgger requires an interactive expert.** If the team's expert is
  a human teleoperator, every DAgger iteration costs human time.
  Ship BC when (a) teleop time is scarce or (b) the task horizon is
  short enough that BC's compounding error is below threshold; ship
  DAgger when a privileged-information expert (planner or
  simulation-only policy) is available.

## 3. Validation steps

1. **Static validation — protocol table.** All rows of the table in
   Section 2.1 are committed and reference the exact script flags that
   enforce each row.
2. **Code loads.** `python -c "import bc, dagger, eval_policies, train_step"` succeeds.
3. **BC runs end-to-end.** `python bc.py --expert-rollouts data/expert.npz --out ckpts/bc.pt`
   completes and produces both `bc.pt` and `bc.meta.json`.
4. **DAgger runs end-to-end.** `python dagger.py ... --out ckpts/dagger.pt`
   completes with 10 iterations logged in `dagger.meta.json`.
5. **Determinism.** Running BC twice with `--seed 0` produces
   bit-identical weights on CPU. GPU determinism may be approximate
   depending on kernels; log the discrepancy.
6. **Evaluation on fixed seeds.** `eval_policies.py --ckpt ckpts/bc.pt`
   and `--ckpt ckpts/dagger.pt` both run with the *same* `--seed-start`
   and report `summary.json` files with CIs.
7. **Expert-query budget accounting.** Sum of `pairs_per_iter * n_iters +
   seed_dataset_size` for DAgger equals `n_pairs` for BC.
8. **Monotone-ish DAgger learning curve.** Plot `iter` vs `final_loss`
   and vs eval-return (run `eval_policies` on an intermediate
   checkpoint per iteration). Mean return should trend up; loss will
   not monotonically decrease (growing dataset) but should stabilize.
9. **Write-up names the expert type.** The one-page write-up states
   whether the expert is human teleop, a privileged RL policy, or a
   planner, and whether that expert is available at deployment.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Expert query budget is matched between BC and DAgger | Different budgets | Matched but not stated in the write-up | Matched and stated with the equality explicit |
| Network, loss, optimizer, batch size identical across methods | Different | Shared code but silent divergences (e.g. different lr) | One shared `train_step.py`, no duplication |
| Evaluation uses identical seeds for both methods | Different | Same seed start, different seed counts | Same `[start..start+N)` on both |
| Metrics include mean + CI + success rate | Only mean | Mean + CI | Mean + CI + success rate |
| DAgger β-schedule is logged, not silent | Hardcoded, not logged | Logged as a scalar | Logged per iteration in the meta.json |
| Determinism check is run and reported | Not run | Mentioned, no evidence | Reproduced; divergence (if any) explained |
| Compounding-error story stated in one paragraph | Absent | Hand-waved | Tied to a specific failure mode in a replay/video |
| Expert-availability-at-deployment decision stated | Absent | Stated but not justified | Stated with justification tied to the team's context |
| Learning curves committed (BC loss, DAgger per-iter return) | Not committed | Committed but noisy | Committed with seeds and plotting script |

**Pass threshold:** 12 / 18, with **no 0** on the expert-budget,
shared-network, or expert-availability rows.

## 5. Common mistakes

- **Comparing BC on 2 000 demos to DAgger on 20 000 demos.** DAgger
  "wins" by data. Fix the expert-query budget before you fix anything
  else.
- **Different networks for BC and DAgger.** Any architecture change
  confounds the comparison; share the module.
- **Un-seeded shuffle.** PyTorch DataLoader shuffle without an
  explicit `generator` makes runs non-reproducible.
- **Evaluating on different seeds.** Hopper return variance per seed
  is 100+; a seed mismatch can swap the ranking.
- **Mean return without CI.** Looks tidy, hides heavy tails.
- **Forgetting that DAgger needs an interactive expert at *training*
  time, not deployment.** The "expert" in a human-teleop scenario
  becomes very expensive very fast.
- **Labeling with the mixed action instead of the expert's action.**
  Breaks DAgger's correctness; the learner just imitates its own
  mixture.
- **Not decaying β.** β=1 forever is just "collect more expert demos",
  which is not DAgger. β decaying too fast throws away the correctness
  argument.
- **Resetting the policy from scratch each DAgger iteration.**
  Technically faithful to a reading of the paper but wastes compute;
  warm-starting is standard.
- **Training-step mismatch.** DAgger with 10× the total steps of BC
  will always look better; equalize gradient steps or report both.
- **Not logging the expert's own evaluation score.** Without it you
  cannot tell whether DAgger is converging to the expert or to
  something worse.
- **Treating "the expert" as an un-audited trusted source.** An
  interactive expert is a data-poisoning surface
  (OWASP ML02). Log and sign the expert checkpoint; audit the labeled
  pairs.
- **Reporting only final-iter results for DAgger.** The *shape* of the
  per-iter curve is the diagnostic. Commit the whole curve.
- **No success threshold.** "The agent moved" is not a task
  completion predicate. Set a return threshold and report success rate.
- **Ignoring expert noise.** A noisy expert bounds DAgger's ceiling.
  If `expert_eval_return` is 2 500, DAgger will not exceed that; call
  it out.

## 6. References

- **Pomerleau — ALVINN (NeurIPS 1988).** The canonical Behavior
  Cloning reference used in Section 1.
  <https://papers.nips.cc/paper/95-alvinn-an-autonomous-land-vehicle-in-a-neural-network>
- **Ross, Gordon, Bagnell — A Reduction of Imitation Learning and
  Structured Prediction to No-Regret Online Learning (AISTATS 2011).**
  DAgger; source of the no-regret bound and the β-decay schedule used
  in Section 2.4. <https://arxiv.org/abs/1011.0686>
- **Gymnasium documentation.** API for `Hopper-v4`, including the
  default step limit and the observation/action spaces used here.
  <https://gymnasium.farama.org/environments/mujoco/hopper/>
- **PyTorch DataLoader reference.** Shuffle determinism via
  explicit `generator=` used in Section 2.2.
  <https://pytorch.org/docs/stable/data.html>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5,
  2.7, 2.11.** Characterizing the training distribution, the test
  distribution, and the gap between them; the comparison protocol in
  Section 2.1 is the Measure artifact.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML02 Data Poisoning.**
  An interactive expert is a trusted-input channel; DAgger label
  provenance is the mitigation surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Evaluation under adversarial / shifted conditions.**
  The evaluation harness's seed-fixed, threshold-based success rate
  is the ATLAS-aligned evaluation posture.
  <https://atlas.mitre.org/>
