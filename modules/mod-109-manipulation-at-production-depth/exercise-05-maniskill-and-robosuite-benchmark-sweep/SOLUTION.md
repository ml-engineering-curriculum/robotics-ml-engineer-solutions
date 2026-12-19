# exercise-05: ManiSkill and RoboSuite Benchmark Sweep — Solution

> Module: `mod-109-manipulation-at-production-depth`
> Paired learning file: `lessons/mod-109-manipulation-at-production-depth/exercises/exercise-05-maniskill-and-robosuite-benchmark-sweep.md`
> Exercise type: implementation drill — run two benchmarks, same baseline, honest report

## 1. Solution overview

ManiSkill and RoboSuite are the two open-source simulated
manipulation benchmarks a practitioner has to know by name. They
are *not* interchangeable — they model different scenes, use
different simulators, and assume different action spaces — and a
team that only runs on one is one benchmark away from a surprise
in production. The exercise asks the learner to run a *matched
baseline* on both and produce an honest head-to-head report.

Deliverables the learner commits:

1. A **benchmark configuration** (`config.md`) pinning the
   installed versions, the subset of tasks selected from each
   benchmark, and the shared protocol (seeds, rollouts, metrics,
   env step budget).
2. A **training recipe** (`train.md`) — one policy class
   (behaviour cloning on demo data, or PPO, or diffusion policy;
   the learner picks one) applied *identically* to both
   benchmarks. The recipe pins hyperparameters, the demo source,
   and the hardware.
3. A **results report** (`results.md`) — a single comparison
   table with per-task success rate ± 95 % CI on both
   benchmarks, plus a wall-clock table (train hours, eval
   hours, sim steps per second).
4. A **gap analysis** (`gap_analysis.md`) — explicit prose about
   where ManiSkill and RoboSuite differ (simulator, action
   space, scene distribution, reward shape) and *why* a policy
   that does well on one can fail on the other.
5. A **decision artifact** (`decision.md`) — which benchmark the
   team should use for its own pre-release gating, with OWASP /
   NIST risks.

The grader cares about four things:

1. **A matched protocol.** Same policy class, same training
   budget, same evaluation protocol on both benchmarks. A
   submission that compares different policies on the two
   benchmarks is comparing apples and oranges and fails the
   protocol rubric row.
2. **Honest wall-clock reporting.** Simulator throughput is a
   dominant cost; the report must include sim-step-per-second
   measurements (not just success rates).
3. **Gap analysis that goes beyond "they are different."** The
   learner must name the simulator (SAPIEN vs. MuJoCo), the
   default action space (delta-end-effector vs. operational-space
   controller vs. joint velocity), and at least one scene-level
   divergence.
4. **Primary-source grounding.** Every claim cites the paper or
   the project README.

Normative references drawn on below:

- **Mu et al. — ManiSkill2: A Unified Benchmark for Generalizable
  Manipulation Skills (ICLR 2023).** The ManiSkill2 paper;
  task list; evaluation protocol; SAPIEN simulator.
  <https://arxiv.org/abs/2302.04659>  <https://maniskill2.github.io/>
- **Tao et al. — ManiSkill3: GPU Parallelized Robotics Simulation
  and Rendering (2024/2025).** ManiSkill3; expanded task set
  and GPU-parallel SAPIEN.
  <https://arxiv.org/abs/2410.00425>  <https://maniskill.ai/>
- **`haosulab/ManiSkill` repository.** Reference implementation.
  <https://github.com/haosulab/ManiSkill>
- **Zhu et al. — RoboSuite: A Modular Simulation Framework and
  Benchmark for Robot Learning (2020, maintained
  2023–2024).** The RoboSuite paper + framework.
  <https://arxiv.org/abs/2009.12293>  <https://robosuite.ai/>
- **`ARISE-Initiative/robosuite` repository.** Reference
  implementation; MuJoCo-based.
  <https://github.com/ARISE-Initiative/robosuite>
- **Fan et al. — MimicGen: A Data Generation System for Scalable
  Robot Learning (CoRL 2023).** Used by many practitioners to
  bulk-generate RoboSuite / ManiSkill demos for BC baselines.
  <https://arxiv.org/abs/2310.17596>
- **Todorov et al. — MuJoCo.** The simulator under RoboSuite.
  <https://mujoco.org/>
- **SAPIEN.** The simulator under ManiSkill.
  <https://sapien.ucsd.edu/>
  <https://arxiv.org/abs/2003.08515>
- **NIST AI RMF 1.0 — Measure 2.5, 2.7, 2.11.** Characterization
  of the evaluation distribution and the deployment gap.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML02, ML06, ML10.** Benchmark releases
  are supply-chain artifacts; weights are supply-chain artifacts;
  demos are a poisoning surface.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Supply-chain + evaluation-evasion mapping.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Configuration — `config.md`

```markdown
# Benchmark configuration

## Environment
- OS: Ubuntu 22.04 LTS
- Python: 3.10
- CUDA: 12.x
- GPU: 1 × A100 80 GB (training); 1 × RTX 4090 (eval)

## Benchmark installs (pinned)
- `maniskill == <pin-latest-at-run-time>` (see release notes)
- `sapien == <matching-sapien-pin>`
- `robosuite == <pin-latest-at-run-time>`
- `mujoco == <matching-mujoco-pin>`
- `mimicgen == <optional-pin>` if used for demo generation

> Replace each `<pin-...>` with the actual version pulled on the
> submission day; `pip freeze > pins.txt` and commit the file
> alongside this config.

## Task subset (identical count on both sides)
From ManiSkill (6 tasks):
- `PickCube-v1`
- `StackCube-v1`
- `PushT-v1`
- `TurnFaucet-v1`
- `OpenCabinetDoor-v1`
- `PegInsertionSide-v1`
<!-- needs-research: confirm exact task names + version suffixes
     for the pinned ManiSkill release --\>

From RoboSuite (6 tasks):
- `Lift`
- `Stack`
- `PickPlaceCan`
- `NutAssemblyRound`
- `Door`
- `Wipe`
<!-- needs-research: confirm exact environment class names for
     the pinned robosuite release; the learner's test suite will
     surface any name drift --\>

## Shared evaluation protocol
- 3 training seeds (0, 1, 2) per task per benchmark.
- 100 evaluation rollouts per (task, seed) at the end of
  training.
- Rollout step budget: equal to the environment's default
  `max_episode_steps` (do not lengthen; the protocol is the
  benchmark's).
- Success predicate: the environment's built-in `success` /
  `reward == R_max` predicate (RoboSuite) or `info["success"]`
  (ManiSkill). Cite the per-benchmark definition in `config.md`.
- Metric: mean task success rate per (task, seed) over 100
  rollouts; aggregate via per-task mean ± Wilson 95 % CI across
  3 seeds.
```

### 2.2 Training recipe — `train.md`

```markdown
# Matched training recipe

Choose one policy class. For this solution the baseline is
**behaviour cloning on scripted / MimicGen demos**, same recipe
on both benchmarks.

## Demo generation
- ManiSkill: use the environment's built-in scripted-demo
  generator or the released demo dataset per task; 100 demos
  per task.
- RoboSuite: use MimicGen (Fan et al., 2023) to amplify ~10
  human demos into ~100 scripted demos per task, or use the
  RoboSuite-published demos where available.
- Record all demos in the benchmark's native HDF5 format (both
  benchmarks ship a `teleop` tool).

## Policy class
- Transformer BC (small, ~5 M parameters):
    * Input per step: proprio + task-ID one-hot + last-frame
      wrist image (if available).
    * Output: next action in the benchmark's default action
      space.
- Chunk length: 16 steps (both benchmarks use ~50 Hz control,
  so chunk-16 = 0.32 s).

## Hyperparameters (same on both benchmarks)
- Optimizer: AdamW, lr 1e-4, wd 1e-6.
- Batch size: 128.
- Training steps: 100 000 per (task, seed).
- Scheduler: cosine with 1 000 warm-up steps.
- Mixed precision: bf16.

## Hardware budget
- Train: 1 × A100 for ~2 hours per (task, seed). Total:
  2 h × 6 tasks × 3 seeds × 2 benchmarks = 72 h on one A100
  (parallelize across multiple A100s for faster turnaround).
- Eval: 1 × RTX 4090 for ~30 min per (task, seed).

## Determinism
- Set Python, NumPy, PyTorch, CUDA deterministic seeds.
- Log `env.unwrapped.sim.model.opt.timestep` (RoboSuite) and
  `env.unwrapped.sim.timestep` (ManiSkill) so the time
  discretization is recorded.
```

### 2.3 Results report — `results.md`

```markdown
# Head-to-head results

## Task-level success

| Benchmark | Task | mean | 95 % CI |
|---|---|---|---|
| ManiSkill | PickCube-v1 | <fill> | <fill> |
| ManiSkill | StackCube-v1 | <fill> | <fill> |
| ManiSkill | PushT-v1 | <fill> | <fill> |
| ManiSkill | TurnFaucet-v1 | <fill> | <fill> |
| ManiSkill | OpenCabinetDoor-v1 | <fill> | <fill> |
| ManiSkill | PegInsertionSide-v1 | <fill> | <fill> |
| RoboSuite | Lift | <fill> | <fill> |
| RoboSuite | Stack | <fill> | <fill> |
| RoboSuite | PickPlaceCan | <fill> | <fill> |
| RoboSuite | NutAssemblyRound | <fill> | <fill> |
| RoboSuite | Door | <fill> | <fill> |
| RoboSuite | Wipe | <fill> | <fill> |

## Wall-clock

| Quantity | ManiSkill | RoboSuite |
|---|---|---|
| Sim steps / second (single env) | <fill> | <fill> |
| Sim steps / second (vectorized N=16) | <fill> | <fill> |
| Training hours per (task, seed) | <fill> | <fill> |
| Eval hours per (task, seed) | <fill> | <fill> |

> Replace `<fill>` with numbers from the run. The grader expects
> the numbers to be plausibly from the actual benchmark
> installation pinned in `config.md`; wildly implausible numbers
> (e.g. 10 M steps/s on a single env) are an automatic fail.
```

### 2.4 Gap analysis — `gap_analysis.md`

```markdown
# Where ManiSkill and RoboSuite diverge

## Simulator
- ManiSkill uses **SAPIEN** (UCSD); SAPIEN 2 and SAPIEN 3 are
  GPU-accelerated and ray-traced.
- RoboSuite uses **MuJoCo** (via `mujoco` Python bindings).
- Contact models differ: MuJoCo uses soft-contact with
  configurable constraint solvers; SAPIEN uses PhysX with a
  different contact model.
- Implication: identical URDF + identical scripted demos can
  produce different trajectories; a BC policy trained on one
  will inherit that simulator's contact bias.

## Action space (default)
- ManiSkill: a "normalized" action space keyed to the task;
  `PickCube-v1` defaults to delta-end-effector + gripper; other
  tasks use joint position or velocity (per task metadata).
- RoboSuite: a controller stack (JOINT_POSITION,
  JOINT_VELOCITY, OSC_POSE, OSC_POSITION, IK_POSE, etc.); the
  user chooses per environment.
- Implication: a "the policy outputs 7-D actions" statement is
  ambiguous across benchmarks — the 7-D vector means different
  physical things.

## Scene distribution
- ManiSkill emphasizes **articulated objects** (cabinets,
  faucets) and household manipulation; many tasks require
  constraint-respecting contact.
- RoboSuite emphasizes **tabletop block-and-peg-style tasks**
  and the classic benchmark set from behaviour-cloning papers.
- Implication: a policy that is articulation-strong may be
  tabletop-weak, and vice versa.

## Reward / success
- ManiSkill's `info["success"]` is task-specific and documented
  per task.
- RoboSuite's success is typically a reward threshold or an
  explicit `self._check_success()` method on the environment
  class.
- Implication: a cross-benchmark aggregate must *not* sum raw
  reward; aggregate on success-rate only, as the shared
  protocol does.

## Reset / initial-state distribution
- Both benchmarks randomize object initial poses within a
  task-specific uniform box.
- RoboSuite also exposes "placement initializers" that let the
  user shape the distribution; ManiSkill's randomization is
  mostly task-coded.
- Implication: when porting demos, verify the demo set covers
  the eval distribution; a demo set collected on a tighter
  initializer will not pass the eval's wider initializer.

## Takeaway
A matched protocol across both benchmarks still has *simulator*
as a free variable. The right framing of the cross-benchmark
delta is not "which benchmark is harder?" but "where does the
policy's assumption about contact break?"
```

### 2.5 Decision artifact — `decision.md`

```markdown
# Which benchmark should we use for pre-release gating?

> Owner: <learner>
> Date: <YYYY-MM-DD>
> Status: proposal

## Context
- Product cell: <bin-picking / kitting / assembly / mobile
  manipulation>.
- Real rig: <arm model, gripper, camera placement>.
- Compute budget: <GPU-hours per week>.
- Release cadence: <nightly / weekly>.

## Three options

### Option A — RoboSuite as the gating benchmark
- Pros: Long history in the BC / imitation literature;
  OpenSuite-compatible; MimicGen integrates cleanly.
- Pros: MuJoCo is well-understood; contact bias is documented
  in many papers.
- Cons: Scene distribution is tabletop-centric; weaker on
  articulated-object tasks.

### Option B — ManiSkill as the gating benchmark
- Pros: Articulated-object tasks are closer to many real-world
  pick-and-place products (cabinets, drawers, faucets).
- Pros: ManiSkill3's GPU-parallel SAPIEN gives much higher sim
  throughput.
- Cons: Newer tooling; some version drift between releases
  (hence the `<pin-latest-at-run-time>` in config.md).

### Option C — Both, with ManiSkill as the primary and
### RoboSuite as a cross-check on tabletop skills
- Pros: Catches simulator-specific regressions (a policy that
  over-fits one simulator's contact model will fail the cross-
  check).
- Cons: 2× compute; 2× engineer-time to maintain.

## Recommendation
Pick **Option X** because: <three sentences tying product cell,
compute, and release cadence>.

## Named risks
- NIST AI RMF Measure 2.7: simulator is the test environment;
  a policy that passes sim but fails on-rig is a Measure-2.7
  gap. Mitigate with a small on-rig acceptance-test suite that
  gates sim-passing policies.
- NIST AI RMF Measure 2.11: single-benchmark gating under-
  samples the real task distribution; explicitly sample across
  ≥ 2 benchmarks for release gating.
- OWASP ML02: sim demos can be silently corrupted if a
  scripted-demo generator is edited without review. Mitigate
  with a signed demo manifest.
- OWASP ML10: pinned benchmark artifacts must be SHA-256-pinned
  (not just version-pinned) because a `0.15.0` release can be
  silently re-uploaded.
- MITRE ATLAS — Evasion: an adversary with access to the demo
  pipeline can insert inputs that make the eval pass while the
  real robot fails. Mitigate with reproducible demo generation
  and offline replay tests.
```

## 3. Validation steps

1. **Pins check.** `config.md` lists explicit version pins for
   both benchmarks, both simulators, and (if used) MimicGen.
2. **Protocol-match check.** The same seeds, the same rollout
   count, the same step budget, and the same success predicate
   source apply to both benchmarks.
3. **Results-table check.** Both benchmarks appear in a single
   table; each row has a 95 % CI (Wilson or equivalent
   Bernoulli).
4. **Wall-clock check.** `results.md` reports sim-steps-per-
   second for a single env and for a vectorized env on *both*
   benchmarks.
5. **Gap-analysis check.** `gap_analysis.md` names the
   simulator, the action-space default, the scene distribution,
   the success/reward definition, and the reset distribution —
   five rows minimum.
6. **Reproducibility check.** The grader clones the submission
   directory and runs the commands in `train.md`; the pinned
   versions install cleanly.
7. **No-apples-to-oranges check.** The policy class, chunking,
   and training budget are *identical* across benchmarks. Any
   difference is called out explicitly.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All five artifacts (`config`, `train`, `results`, `gap_analysis`, `decision`) present | ≤ 3 | 4 | All 5 |
| Pinned versions for benchmarks and simulators | None | Partial | Both benchmarks + both simulators pinned |
| Matched training / eval protocol across benchmarks | Different protocols | Partially matched | Identical policy class, chunking, seeds, rollouts, step budget |
| Per-task mean ± 95 % CI reported for both benchmarks | None / point estimates | One benchmark CI | Both benchmarks CI |
| Wall-clock (sim throughput, train hours) for both benchmarks | Missing | One axis | Both axes |
| Gap analysis names ≥ 5 divergences (simulator, action space, scene, success, reset) | ≤ 2 | 3–4 | ≥ 5 |
| Decision picks one option, ≥ 2 risks mapped to OWASP / NIST / ATLAS | No decision | Decision without risks | Full memo |
| Primary-source citations only | Blog posts present | Mixed | Only paper + repo + project site |

**Pass threshold:** 12 / 16, with **no 0** on the
"matched protocol" and "gap analysis" rows.

## 5. Common mistakes

- **Comparing different policy classes across benchmarks.**
  "BC on ManiSkill vs. PPO on RoboSuite" is not a benchmark
  comparison; it's a policy comparison with simulator confound.
- **Reporting success rate without a confidence interval.** A
  single point estimate over 100 rollouts on 3 seeds has a real
  CI; omitting it misstates the measurement.
- **Treating success rate as the only metric.** Simulator
  throughput can make a benchmark unusable even at 100 %
  success rate.
- **Ignoring the action-space difference.** The same "7-D
  action" means different things on the two benchmarks; a
  policy architecture must declare which space it targets.
- **Pinning only the Python package.** Benchmark releases
  depend on simulator versions that can shift independently;
  pin both.
- **Omitting demo provenance.** If the policy class is BC, the
  demo source is as much a part of the recipe as the model;
  document it per benchmark.
- **Using a per-benchmark success predicate without citing it.**
  Each benchmark defines success differently; cite the file +
  function.
- **Taking the "faster simulator" claim on faith.** ManiSkill3's
  GPU-parallel SAPIEN is faster in principle; the learner must
  measure it in their own environment before quoting.
- **No `<!-- needs-research: ... -->` markers.** If the learner
  cannot verify a task name or an exact version suffix, they
  must mark it, not guess.
- **One-seed training.** A one-seed run is not a measurement.

## 6. References

- Mu et al. — ManiSkill2 (ICLR 2023).
  <https://arxiv.org/abs/2302.04659>
- ManiSkill2 project page. <https://maniskill2.github.io/>
- Tao et al. — ManiSkill3 (2024/2025).
  <https://arxiv.org/abs/2410.00425>
- ManiSkill project. <https://maniskill.ai/>
- `haosulab/ManiSkill`. <https://github.com/haosulab/ManiSkill>
- Zhu et al. — RoboSuite (2020).
  <https://arxiv.org/abs/2009.12293>
- RoboSuite project page. <https://robosuite.ai/>
- `ARISE-Initiative/robosuite`.
  <https://github.com/ARISE-Initiative/robosuite>
- Fan et al. — MimicGen (CoRL 2023).
  <https://arxiv.org/abs/2310.17596>
- MuJoCo. <https://mujoco.org/>
- SAPIEN. <https://sapien.ucsd.edu/>  <https://arxiv.org/abs/2003.08515>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
