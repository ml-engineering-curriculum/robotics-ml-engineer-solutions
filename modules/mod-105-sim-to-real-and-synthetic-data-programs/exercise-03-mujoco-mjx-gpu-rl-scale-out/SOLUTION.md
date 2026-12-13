# exercise-03: MuJoCo MJX GPU RL Scale-Out — Solution

> Module: `mod-105-sim-to-real-and-synthetic-data-programs`
> Paired learning file: `lessons/mod-105-sim-to-real-and-synthetic-data-programs/exercises/exercise-03-mujoco-mjx-gpu-rl-scale-out.md`
> Exercise type: implementation drill (MJX env + vmapped rollout + Brax PPO wiring) with scale-out and performance checklist

## 1. Solution overview

**MuJoCo MJX** is the JAX port of MuJoCo. It takes the same MJCF
models and the same mathematical semantics as the C MuJoCo, but
compiles them to XLA so that every step runs as a pure
`jit`/`vmap`/`pmap`-able function on GPU or TPU. The sim-to-real
value proposition is: you can afford to train with **billions** of
physics steps and much wider domain randomization than CPU MuJoCo
allows, from a single workstation GPU.

The exercise asks the learner to **scale a single MuJoCo task
end-to-end on MJX**:

1. Load an MJCF (or convert from URDF) and verify it runs under both
   CPU MuJoCo and MJX with equivalent results.
2. Define a `vmap`-able environment: state transitions, reward, done,
   and reset are pure functions of a `(state, action, key)` tuple.
3. Wire a Brax-style PPO trainer (or any JAX RL library that consumes
   MJX envs) and demonstrate near-linear scaling as `num_envs` grows.
4. Run a scale-out benchmark and report throughput (steps/s), GPU
   memory, and policy convergence curves.
5. Capture the performance and reproducibility gotchas — this is
   where most teams lose weeks on the way to 1B steps.

The grader cares about four things:

1. **MJX and CPU MuJoCo agree on the single-step dynamics within
   tolerance.** If they disagree, nothing downstream matters.
2. **The env step is pure and `vmap`-able.** Hidden Python state,
   `np.random`, or non-jit-friendly branches kill scaling.
3. **Scaling is reported with a ceiling, not just a number.**
   `steps/s` at `num_envs = 1k, 4k, 16k, 64k` with GPU memory and
   wall-clock to a fixed reward threshold.
4. **The config is reproducible.** MJX version, JAX version, CUDA /
   XLA flags, and random seeds are logged.

The example task used throughout is **"keep a 2-DoF planar arm's
end-effector within 5 cm of a randomized target point"** — the same
smallest-useful task the module uses elsewhere. It is intentionally
tiny so the scale-out is bottlenecked by pipeline, not physics.

Normative references drawn on below:

- **MuJoCo documentation — MJX section.** The authoritative API and
  caveats. <https://mujoco.readthedocs.io/en/stable/mjx.html>
- **Google DeepMind Brax.** The standard JAX PPO/APG trainer MJX
  pairs with. <https://github.com/google/brax>
- **Freeman et al., Brax — A Differentiable Physics Engine for Large
  Scale Rigid Body Simulation (2021).** Motivates the GPU-parallel
  training pattern. <https://arxiv.org/abs/2106.13281>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7.** The reproducibility and
  scaling evidence belongs in the Measure function's artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>

## 2. Implementation (worked answer)

### 2.1 Directory layout

```
mjx_planar_reach/
├── assets/
│   └── planar_arm.xml                 # MJCF; 2-DoF arm + target site
├── env.py                             # MJX env (pure JAX)
├── wrappers.py                        # Brax-style wrapper
├── train_ppo.py                       # Brax PPO entrypoint
├── bench.py                           # scale-out throughput harness
└── configs/
    ├── env.yaml
    └── train.yaml
```

### 2.2 `assets/planar_arm.xml` — MJCF

```xml
<mujoco model="planar_arm">
  <option timestep="0.005" integrator="implicitfast" gravity="0 0 -9.81"/>
  <compiler angle="radian" autolimits="true"/>
  <default>
    <joint damping="0.1" armature="0.01"/>
    <geom friction="0.6 0.005 0.0001" density="1000" rgba="0.6 0.6 0.9 1"/>
  </default>

  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.9 0.9 0.9 1"/>

    <body name="base" pos="0 0 0.1">
      <geom type="cylinder" size="0.05 0.1"/>

      <body name="link1" pos="0 0 0.1">
        <joint name="shoulder" type="hinge" axis="0 0 1" range="-3.141 3.141"/>
        <geom type="capsule" size="0.03" fromto="0 0 0  0.30 0 0"/>

        <body name="link2" pos="0.30 0 0">
          <joint name="elbow" type="hinge" axis="0 0 1" range="-2.5 2.5"/>
          <geom type="capsule" size="0.025" fromto="0 0 0  0.25 0 0"/>

          <site name="tool" pos="0.25 0 0" size="0.01"/>
        </body>
      </body>
    </body>

    <site name="target" pos="0.4 0.0 0.1" size="0.01" rgba="0 1 0 1"/>
  </worldbody>

  <actuator>
    <motor joint="shoulder" ctrlrange="-1 1" gear="20"/>
    <motor joint="elbow"    ctrlrange="-1 1" gear="15"/>
  </actuator>
</mujoco>
```

Design decisions:

- **`integrator="implicitfast"`.** MJX's recommended default for most
  tasks; stable under contact and far faster than the default `Euler`.
- **`autolimits="true"`.** Joint `range` attributes act as true
  constraints without requiring a separate `<joint limit>` block.
- **`ctrlrange="-1 1"` with `gear`.** Policy outputs normalized
  actions; the gear de-normalizes. Keeps the policy numerics stable
  and the sim side readable.
- **Tiny site, not a free body, for the target.** The target is a
  rendering landmark; its position is set per-episode in Python, not
  simulated. A free body would waste physics work.

### 2.3 `env.py` — a `vmap`-able environment

```python
"""MJX environment for the planar arm reach task."""
from __future__ import annotations
import functools
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
from mujoco import mjx


# ---------------------------------------------------------------------------
# Model (loaded once, shared across devices)
# ---------------------------------------------------------------------------

_MODEL_PATH = Path(__file__).parent / "assets" / "planar_arm.xml"
_MJ_MODEL = mujoco.MjModel.from_xml_path(str(_MODEL_PATH))
_MJX_MODEL = mjx.put_model(_MJ_MODEL)

# Policy decimation: 4 physics steps per RL step at timestep 0.005 s => 50 Hz policy.
_FRAME_SKIP = 4

# Indices resolved once, not inside the step.
_SHOULDER_QPOS_IDX = _MJ_MODEL.jnt_qposadr[
    _MJ_MODEL.joint("shoulder").id
]
_ELBOW_QPOS_IDX = _MJ_MODEL.jnt_qposadr[
    _MJ_MODEL.joint("elbow").id
]
_TOOL_SITE_IDX = _MJ_MODEL.site("tool").id
_TARGET_SITE_IDX = _MJ_MODEL.site("target").id


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

from typing import NamedTuple


class State(NamedTuple):
    data: mjx.Data            # MJX Data struct
    target_xy: jp.ndarray     # (2,)
    step_count: jp.ndarray    # int32 scalar
    key: jax.Array            # PRNGKey


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def _sample_target(key) -> jp.ndarray:
    """Target uniform in reachable annulus [0.15, 0.50]."""
    k1, k2 = jax.random.split(key)
    radius = 0.15 + 0.35 * jax.random.uniform(k1)
    theta = (2 * jp.pi) * jax.random.uniform(k2)
    return jp.array([radius * jp.cos(theta), radius * jp.sin(theta)])


def _tool_xy(data: mjx.Data) -> jp.ndarray:
    return data.site_xpos[_TOOL_SITE_IDX, :2]


def _observation(data: mjx.Data, target_xy: jp.ndarray) -> jp.ndarray:
    qpos = data.qpos
    qvel = data.qvel
    tool_xy = _tool_xy(data)
    rel_target = target_xy - tool_xy
    return jp.concatenate([qpos, qvel * 0.1, rel_target])


def _reward(data: mjx.Data, action: jp.ndarray, target_xy: jp.ndarray) -> jp.ndarray:
    tool_xy = _tool_xy(data)
    dist = jp.linalg.norm(tool_xy - target_xy)
    shaping = jp.exp(-(dist ** 2) / (0.1 ** 2))
    action_cost = 1e-3 * jp.sum(action ** 2)
    return shaping - action_cost


def _done(data: mjx.Data, step_count: jp.ndarray) -> jp.ndarray:
    # Time-out only; failure terminations elided in this smallest example.
    return step_count >= 100     # 100 steps @ 50 Hz = 2 s.


# ---------------------------------------------------------------------------
# Env interface
# ---------------------------------------------------------------------------

@jax.jit
def reset(key) -> State:
    key, k_target, k_init = jax.random.split(key, 3)
    data = mjx.make_data(_MJX_MODEL)
    # Randomize initial joint pos within ±0.3 rad of zero.
    q_init = 0.3 * (2 * jax.random.uniform(k_init, (2,)) - 1)
    qpos = data.qpos.at[_SHOULDER_QPOS_IDX].set(q_init[0])
    qpos = qpos.at[_ELBOW_QPOS_IDX].set(q_init[1])
    data = data.replace(qpos=qpos, qvel=jp.zeros_like(data.qvel))
    data = mjx.forward(_MJX_MODEL, data)   # realize site positions
    target_xy = _sample_target(k_target)
    return State(data=data, target_xy=target_xy,
                 step_count=jp.int32(0), key=key)


@jax.jit
def step(state: State, action: jp.ndarray):
    def body(data, _):
        data = data.replace(ctrl=action)
        data = mjx.step(_MJX_MODEL, data)
        return data, None

    data, _ = jax.lax.scan(body, state.data, None, length=_FRAME_SKIP)
    step_count = state.step_count + 1
    obs = _observation(data, state.target_xy)
    reward = _reward(data, action, state.target_xy)
    done = _done(data, step_count)
    new_state = State(data=data, target_xy=state.target_xy,
                      step_count=step_count, key=state.key)
    return new_state, obs, reward, done


@functools.partial(jax.jit, static_argnames=("num_envs",))
def vmap_reset(key, num_envs: int) -> State:
    keys = jax.random.split(key, num_envs)
    return jax.vmap(reset)(keys)


vmap_step = jax.jit(jax.vmap(step))
```

Design decisions (what the rubric grades):

- **`reset` and `step` are pure functions of their arguments.** No
  module-level mutation, no Python RNG, no `print`. `jax.jit`
  tolerates nothing else.
- **`jax.lax.scan` for frame-skip.** A Python `for _ in range(4)`
  works but unrolls into 4 copies of the computation graph; `scan`
  compiles once and iterates.
- **Indices resolved at module load.** `_MJ_MODEL.joint("shoulder").id`
  inside the jitted function would re-resolve on every trace.
- **`vmap_reset` and `vmap_step` are *module-level* jitted.**
  Jitting inside the training loop re-traces every call and produces
  the classic "scaling collapse past N envs" bug.
- **`num_envs` as a `static_argnames` on reset only.** Scan step is
  purely vmapped; `num_envs` lives in the batch axis, not the static
  config.

### 2.4 Brax-style wrapper

Brax expects an env object with `.reset(key)` and
`.step(state, action)` returning a `State` with `.obs`, `.reward`,
`.done`, `.metrics`. The wrapper is thin:

```python
# wrappers.py
from __future__ import annotations
import jax
import jax.numpy as jp
from brax.envs.base import Env, State as BraxState

import env as mjx_env


class PlanarReachEnv(Env):
    @property
    def observation_size(self) -> int:
        return 6    # qpos(2) + qvel(2) + rel_target(2)

    @property
    def action_size(self) -> int:
        return 2

    def reset(self, rng: jax.Array) -> BraxState:
        s = mjx_env.reset(rng)
        obs = mjx_env._observation(s.data, s.target_xy)
        return BraxState(
            pipeline_state=s,
            obs=obs,
            reward=jp.float32(0.0),
            done=jp.float32(0.0),
            metrics={},
            info={},
        )

    def step(self, state: BraxState, action: jax.Array) -> BraxState:
        s_prev = state.pipeline_state
        s, obs, reward, done = mjx_env.step(s_prev, action)
        return BraxState(
            pipeline_state=s,
            obs=obs,
            reward=reward.astype(jp.float32),
            done=done.astype(jp.float32),
            metrics={},
            info=state.info,
        )
```

Design decisions:

- **`done` is a float, not a bool.** Brax uses `done` as a mask; the
  float form multiplies cleanly with returns.
- **`metrics` empty by default.** Fill it with task-specific signals
  (distance to target, action magnitude) only once training-loop
  logging consumes them. Dead metrics inflate compile time.

### 2.5 PPO training entrypoint

```python
# train_ppo.py
import jax
from brax.training.agents.ppo import train as ppo_train

from wrappers import PlanarReachEnv


def main():
    env = PlanarReachEnv()
    _, params, _ = ppo_train(
        environment=env,
        num_timesteps=200_000_000,
        num_envs=4096,
        batch_size=1024,
        num_minibatches=32,
        episode_length=100,
        unroll_length=20,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=5e-3,
        normalize_observations=True,
        reward_scaling=1.0,
        seed=0,
    )
    return params


if __name__ == "__main__":
    import pickle
    pickle.dump(main(), open("ppo_params.pkl", "wb"))
```

Design decisions:

- **`normalize_observations=True`.** Running mean/std normalization
  is the standard PPO add-on. Without it, convergence is 3–5×
  slower on this task.
- **`num_envs=4096` default.** Fits comfortably on a single modern
  GPU; the scale-out benchmark in Section 2.6 explores the full
  curve.
- **`episode_length == _done cutoff`.** Brax's PPO expects horizon
  length to match the env's time-out. Mismatches silently break
  bootstrapping.

### 2.6 Scale-out benchmark harness

```python
# bench.py
import time
import jax
import jax.numpy as jp

import env as mjx_env


def throughput(num_envs: int, steps: int = 500, warmup: int = 50) -> dict:
    key = jax.random.PRNGKey(0)
    state = mjx_env.vmap_reset(key, num_envs)
    action = jp.zeros((num_envs, 2))

    # Warmup: compile + first-step overhead.
    for _ in range(warmup):
        state, _, _, _ = mjx_env.vmap_step(state, action)
    # Make sure the warmup actually finished.
    jax.block_until_ready(state.data.qpos)

    start = time.time()
    for _ in range(steps):
        state, _, _, _ = mjx_env.vmap_step(state, action)
    jax.block_until_ready(state.data.qpos)
    elapsed = time.time() - start

    return {
        "num_envs": num_envs,
        "steps": steps,
        "env_steps": num_envs * steps,
        "elapsed_s": elapsed,
        "steps_per_s": num_envs * steps / elapsed,
    }


if __name__ == "__main__":
    import json
    results = [throughput(n) for n in (256, 1024, 4096, 16_384, 65_536)]
    print(json.dumps(results, indent=2))
```

Design decisions:

- **`warmup` loop before timing.** The first few calls pay for JIT
  compilation; timing them is noise.
- **`jax.block_until_ready`** before and after the timed region.
  JAX dispatch is asynchronous; without it you time dispatch, not
  the device.
- **`num_envs` grows geometrically.** Linear scaling's breakdown is
  always at a doubling boundary (GPU memory, launch overhead,
  warp occupancy). The curve is the diagnostic.

Representative output shape (numbers are illustrative; actual values
depend on GPU and MJX version — run the benchmark to fill in):

```
num_envs    env steps/s      GPU mem (MiB)
256         ~X                ~Y
1024        ~X                ~Y
4096        ~X                ~Y
16384       ~X                ~Y
65536       ~X                ~Y         <- memory cap, or linear-scale knee
```

Note: the exact throughput numbers are hardware- and version-specific;
the benchmark produces them on the deployment GPU and the solution's
audit step is to commit the measured table.

### 2.7 Reproducibility log

The training run must emit a `run.yaml` containing:

```yaml
mjx_version: ...
mujoco_version: ...
jax_version: ...
jaxlib_version: ...
cuda_version: ...
xla_flags: ${XLA_FLAGS}
device: ${JAX_DEVICE_NAME}
seed: 0
num_envs: 4096
num_timesteps: 200000000
git_sha: ...
mjcf_sha256: ...        # hash of planar_arm.xml
config_sha256: ...      # hash of train.yaml and env.yaml
```

Any one of these fields missing will make the run unreproducible six
months from now. The `mjcf_sha256` row in particular catches the
common "I edited the XML and forgot" failure mode.

### 2.8 CPU-MJX parity check

Before trusting any of the above, confirm CPU MuJoCo and MJX agree
on single-step dynamics. The parity test rolls the same initial
state and action sequence through both and compares joint positions.

```python
# parity_test.py
import numpy as np
import mujoco
from mujoco import mjx


def test_single_step_parity(atol: float = 1e-4) -> None:
    mj = mujoco.MjModel.from_xml_path("assets/planar_arm.xml")
    data_cpu = mujoco.MjData(mj)
    mjx_model = mjx.put_model(mj)
    data_gpu = mjx.make_data(mjx_model)

    actions = np.random.default_rng(0).uniform(-1, 1, size=(100, 2))

    for a in actions:
        # CPU
        data_cpu.ctrl[:] = a
        mujoco.mj_step(mj, data_cpu)
        # GPU
        data_gpu = data_gpu.replace(ctrl=a)
        data_gpu = mjx.step(mjx_model, data_gpu)
        assert np.allclose(data_gpu.qpos, data_cpu.qpos, atol=atol), (
            f"qpos drift CPU={data_cpu.qpos} MJX={np.asarray(data_gpu.qpos)}"
        )
```

MJX is bit-for-bit deterministic for a given MJX version but
*not* identical to CPU MuJoCo — floating-point ops are reordered
by XLA, integrator implementations differ, and some constraint
solvers have different numerics. A tolerance of `1e-4` on `qpos` is
generous for this task; actual tolerance depends on integrator and
task (look for guidance in the MJX docs under "numerical differences
between MuJoCo and MJX"). If the parity test fails, the MJCF is
using features MJX does not yet support — check the MJX "supported
features" page before proceeding.

## 3. Validation steps

1. **CPU/MJX parity.** `pytest parity_test.py`; qpos drift under the
   declared tolerance for 100 random steps.
2. **Single-env JIT trace.** `jax.make_jaxpr(mjx_env.step)` produces a
   closed form with no `pjit` or Python control flow dependent on
   input values.
3. **`vmap_step` scales.** `throughput(num_envs=4096)` returns
   steps/s at least 10× `throughput(num_envs=256)`. If not, the step
   is not actually vmapped.
4. **Scale-out table committed.** `bench.py` run on the training GPU,
   output written to `bench_results.json` and included in the PR.
5. **GPU memory within budget.** `nvidia-smi` shows RSS at steady
   state below the device cap at the selected `num_envs`.
6. **Training convergence.** Full training run reaches a committed
   reward threshold (e.g., mean episode return > 70 on this task)
   within the committed timestep budget.
7. **Checkpoint reproducibility.** Reload `ppo_params.pkl`; roll a
   deterministic trajectory; result bit-identical modulo JAX's
   documented non-determinism caveats (`XLA_FLAGS=--xla_gpu_deterministic_ops=true`).
8. **`run.yaml` complete.** All eleven fields populated; CI check
   grep's for empty fields.
9. **MJCF features supported.** Running under MJX does not emit
   "feature X not yet implemented" warnings. If it does, note the
   feature and open a tracking issue.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| MJCF loads under both MuJoCo and MJX; parity test passes within declared tolerance | Parity not tested | Tested but fails or atol undeclared | Tested, passes, atol justified |
| `reset` and `step` are pure JAX functions, `jit`-traceable, with no Python side effects | Python state in step | Most pure, one mutation remains | Pure, `jax.make_jaxpr` clean |
| `vmap_reset` / `vmap_step` module-level jitted, not re-jitted in training loop | Re-jitted per call | Jitted but inside the trainer | Module-level + `static_argnames` correct |
| Brax PPO (or equivalent) runs end-to-end on the env | Not wired | Runs but crashes at reset | Trains to committed reward threshold |
| Scale-out benchmark harness exists and is used | No harness | Harness exists, not run | Harness run, table committed, scaling knee identified |
| `run.yaml` captures every reproducibility field (Section 2.7) | No log | Partial log | All eleven fields with SHA pins |
| `block_until_ready` + warmup in throughput measurement | Not used (timing dispatch only) | One or the other | Both; measurements stable |
| MJX "unsupported feature" warnings triaged | Ignored warnings | Warnings logged, not addressed | Warnings addressed or feature explicitly deferred with a tracking issue |

**Pass threshold:** 12 / 16, **no 0** on the parity-test, `vmap`,
or reproducibility rows.

## 5. Common mistakes

- **Jitting inside the training loop.** Every call retraces. Scaling
  looks fine for 1 env and collapses at 100. Jit at module level.
- **Python `for` loop for frame-skip.** Unrolls into N copies of the
  step graph and blows up compile time. Use `jax.lax.scan`.
- **Reading site/joint indices inside the jitted step.** Indices
  must be concrete; resolve them at module load.
- **Non-pure env (e.g., `np.random.uniform` inside `reset`).**
  Breaks determinism and vmap. Use `jax.random.split` and thread a
  key through the state.
- **No warmup before timing.** The first call pays for JIT. Timings
  look pessimistic; scaling looks sublinear even when it is linear.
- **No `block_until_ready`.** Timed region measures dispatch, not
  computation. Numbers can be 100× too optimistic.
- **Different `episode_length` in env vs PPO config.** Bootstrap
  math goes wrong; convergence suffers. Pin from a single source.
- **Using `jax.random.uniform` on a key you forgot to split.**
  Every env rolls the identical trajectory. The scale-out looks
  perfect and the learner learns nothing.
- **MJCF features not supported by MJX used anyway.** MJX silently
  stubs out features it does not yet implement (e.g., some contact
  primitives, some solver options). The sim runs but is wrong.
  Check the "MJX supported features" docs.
- **No parity test.** MJX and MuJoCo are close, not identical. Code
  that silently depends on CPU-MuJoCo's integrator behavior can
  train in MJX and fail on MuJoCo rollout.
- **No `mjcf_sha256` in the run log.** The XML silently changed; the
  reproduced run has different physics. Hash the MJCF.
- **Batch size > GPU memory.** Program allocates, swaps, dies.
  Benchmark harness exposes the knee.
- **Determinism flag off.** `XLA_FLAGS=--xla_gpu_deterministic_ops=true`
  not set, two runs with same seed differ. Keep deterministic for
  reproduction, flip off only for max throughput.
- **CPU-only JAX installed.** `pip install jax[cuda12]` not run, or
  `jaxlib` mismatched with CUDA. Sim runs on CPU at 1 / 100 the
  throughput. `jax.devices()` on startup catches this.
- **No scale-out table.** "I trained at 4096 envs" is not evidence
  of scale-out. The table is.

## 6. References

- **MuJoCo MJX documentation — overview and supported features.**
  Authoritative reference for the API, the determinism caveats, and
  the list of features not yet supported.
  <https://mujoco.readthedocs.io/en/stable/mjx.html>
- **MuJoCo (C) documentation.** The CPU reference semantics compared
  against in the parity test.
  <https://mujoco.readthedocs.io/en/stable/overview.html>
- **Google Brax.** The JAX RL library whose PPO runner is used in
  `train_ppo.py`. <https://github.com/google/brax>
- **Freeman et al., Brax — A Differentiable Physics Engine for
  Large Scale Rigid Body Simulation (2021).** Argument for GPU-
  parallel training; sets the throughput expectations referenced in
  the scale-out benchmark. <https://arxiv.org/abs/2106.13281>
- **JAX documentation — vmap, pjit, jit, and determinism.** The
  numerical-reproducibility caveats referenced in Section 2.7 and
  the parity tolerance.
  <https://jax.readthedocs.io/en/latest/>
- **Schulman et al., Proximal Policy Optimization Algorithms (2017).**
  Hyperparameters in `train_ppo.py` follow the PPO conventions.
  <https://arxiv.org/abs/1707.06347>
- **NIST AI Risk Management Framework (AI RMF 1.0) — Measure 2.5 and
  2.7.** Scaling evidence and reproducibility pins belong in the
  Measure-function artifacts.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10 — ML06 AI Supply Chain
  Attacks.** The `run.yaml` SHA pins (MJCF, config, JAX, MJX) are
  the mitigation for a compromised dependency silently retraining
  on a different model. <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS — Model-Build artifacts.** Pinning the simulator
  version and MJCF hash ties the trained policy to a specific
  training environment for post-incident forensics.
  <https://atlas.mitre.org/>
