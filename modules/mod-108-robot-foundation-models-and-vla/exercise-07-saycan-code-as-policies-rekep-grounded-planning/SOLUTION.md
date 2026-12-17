# exercise-07: SayCan, Code-as-Policies, ReKep — Grounded Planning — Solution

> Module: `mod-108-robot-foundation-models-and-vla`
> Paired learning file: `lessons/mod-108-robot-foundation-models-and-vla/exercises/exercise-07-saycan-code-as-policies-rekep-grounded-planning.md`
> Exercise type: design walkthrough with comparison matrix, worked prompts, decision artifact, and grading rubric

## 1. Solution overview

SayCan (Ahn et al. 2022), Code-as-Policies (Liang et al. 2022),
and ReKep (Huang et al. 2024) are three successive attempts at the
*grounded-planning* problem: how to let a large pretrained
language or multimodal model drive robot behaviour without
hallucinating skills, poses, or constraints that the robot cannot
actually execute. They are complementary, not competing, patterns.
A practitioner who confuses them will design a planner that is
either (a) unable to reach beyond its pre-defined skill library
(SayCan collapsed into a non-grounded prompt), (b) producing code
that the robot cannot run (Code-as-Policies without a strong
primitive API), or (c) solving constraints over keypoints that
drift when the scene changes (ReKep without closed-loop
re-detection).

The exercise asks the learner to **walk through the three
patterns, compare them, and pick a grounded-planning recipe for
a concrete task scenario**. The core deliverables are:

1. A **comparison matrix** (`comparison.md`) with SayCan,
   Code-as-Policies, and ReKep as columns and ≥ 8 design axes
   as rows (grounding mechanism, skill/action vocabulary,
   planner output format, feedback loop, scene representation,
   example failure modes, compute footprint, closed-loop vs.
   open-loop).
2. **Worked-prompt exemplars** (`prompts/saycan.md`,
   `prompts/code-as-policies.md`, `prompts/rekep.md`) that each
   show the input the LLM sees and the expected output format
   for the same reference task ("put the red cube on the
   plate").
3. A **grounded-planning design brief** (`design-brief.md`)
   that explains, for the reference task, (a) which of the
   three patterns the team would pick, (b) what the required
   grounding surfaces are (perception, affordance, primitive
   API, keypoint detection), (c) where the LLM loop closes
   back onto the robot's sensors.
4. A **failure-modes playbook** (`failure-modes.md`) listing
   the recognizable failure patterns per approach and the
   first-line debugging move for each.
5. A **decision artifact** (`decision.md`): a one-page memo
   recommending the pattern for the team's reference task, with
   named risks mapped to OWASP ML / NIST AI RMF / MITRE ATLAS.

The grader cares about four things:

1. **Grounding fluency.** The learner can state the single
   grounding mechanism each approach uses — affordance score
   (SayCan), executable primitive API (Code-as-Policies), VLM-
   extracted keypoints with constraints (ReKep).
2. **Prompt structure.** The learner can show, in-line, what
   the LLM sees and what it emits. "The LLM is told to plan"
   is not a result.
3. **Honest weaknesses.** Each approach has a well-documented
   failure mode (SayCan: cannot invent new skills; CaP:
   unsound code when the API is thin; ReKep: keypoint drift
   under occlusion). The brief names them.
4. **A decision.** The memo picks one pattern (or a hybrid)
   and names what makes it the right fit.

Normative references drawn on below:

- **Ahn et al. — Do As I Can, Not As I Say: Grounding Language
  in Robotic Affordances (SayCan, 2022).**
  <https://arxiv.org/abs/2204.01691>
- **Liang et al. — Code as Policies: Language Model Programs
  for Embodied Control (ICRA 2023).**
  <https://arxiv.org/abs/2209.07753>
- **Huang et al. — ReKep: Spatio-Temporal Reasoning of
  Relational Keypoint Constraints for Robotic Manipulation
  (CoRL 2024).** <https://arxiv.org/abs/2409.01652>
- **Chen et al. — Codex: Evaluating Large Language Models
  Trained on Code (2021).** The LLM-for-code backbone CaP uses
  as a reference. <https://arxiv.org/abs/2107.03374>
- **Chowdhery et al. — PaLM (2022).** SayCan's LLM.
  <https://arxiv.org/abs/2204.02311>
- **Huang et al. — Voxposer (CoRL 2023).** Related keypoint-
  free LLM-as-planner work frequently compared to ReKep.
  <https://arxiv.org/abs/2307.05973>
- **NIST AI RMF 1.0 — Govern 1, 2; Map 3; Measure 2.5, 2.7,
  2.11.** Grounded-planning systems route LLM output into
  physical action; risk posture is not the same as a chatbot.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP ML Top 10 — ML01 (adversarial input), ML05 (model
  output manipulation), ML06 (AI supply chain).** Prompt-
  injection and hallucinated code are not theoretical when the
  LLM output drives a robot.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **OWASP LLM Top 10 — LLM01 Prompt Injection, LLM02 Insecure
  Output Handling.** The CaP output is executed as code; both
  apply directly. <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- **MITRE ATLAS.** Evaluation under shifted conditions —
  changed object layout, changed scene, new vocabulary.
  <https://atlas.mitre.org/>

## 2. Worked answer and implementation

### 2.1 Comparison matrix — `comparison.md`

| Axis | SayCan (2022) | Code-as-Policies (2022) | ReKep (2024) |
|---|---|---|---|
| Grounding mechanism | Affordance score: `p_affordance(skill \| state)` from a learned value function, multiplied by `p_LLM(skill \| instruction)` | Executable primitive API: the LLM emits Python that calls `get_obj_pos`, `move_to_pos`, etc.; grounding is the API's semantics | VLM (GPT-4o) emits keypoints on objects; relational SE(3) constraints over keypoints are solved by nonlinear optimizer |
| Skill / action vocabulary | Fixed library of pretrained skills (pick, place, go to) | Open vocabulary via code; constrained by the API surface | Open vocabulary via (keypoint, constraint) composition |
| LLM output format | Natural-language skill name, scored | Python code (callable) | Constraint-graph specification (sub-goals + keypoint relations) |
| Scene representation | Image + text instruction; the affordance model sees the image | Image → labelled objects → named Python variables | Image → VLM → keypoints with IDs and semantic labels |
| Planner feedback loop | Re-score skills after each step; LLM picks again | Re-execute a block of code if a termination predicate fails | Closed-loop: re-detect keypoints every step, re-solve constraints |
| Closed-loop vs. open-loop | Closed via re-scoring after each skill | Mixed: code can contain loops, but LLM is not re-queried on failure | Closed-loop by design; re-plans every step |
| Compute footprint | One LLM forward per skill decision + value-function forward | One LLM forward per task (sometimes once; sometimes a few on error) | VLM forward on keypoints + per-step optimizer solve |
| Primary failure modes | Skill not in library; affordance model miscalibrated | Hallucinated API call; off-by-one geometry; unsafe code | Keypoint drift under occlusion; constraint spec contradicts physics |
| LLM / VLM used | PaLM-540B | Codex / GPT-3 / GPT-4 | GPT-4o (multimodal) |

Design decisions:

- **Separate "grounding mechanism" and "output format."** Many
  summaries collapse these and lose the architecture. The
  grounding mechanism is *how the LLM's output gets checked
  against the world*; the output format is *what the LLM emits*.
- **Compute-footprint row is non-trivial.** All three run an
  LLM at inference; ReKep runs an optimizer on top; CaP runs
  user-generated code. The latency profile differs.

### 2.2 Worked prompts — reference task "put the red cube on the plate"

#### `prompts/saycan.md`

```markdown
# SayCan prompt (schematic; see paper §4 for exact templates)

System: You are a robot that can execute one of the following
skills. Pick the single skill that, if executed now, best
advances toward the user's goal. Reply with only the skill name.

Skills (library of 100+):
  pick up the red cube
  pick up the blue cup
  put down the red cube on the plate
  go to the plate
  ...

User: put the red cube on the plate.

Robot (observing: red_cube at (x1, y1), plate at (x2, y2),
gripper empty):
> pick up the red cube

→ After the skill terminates, the affordance model and LLM are
  re-queried with the new state, e.g.:

Robot (gripper holding red_cube, plate at (x2, y2)):
> put down the red cube on the plate

→ If instead the gripper failed to grasp and the LLM tried to
  emit "put down …", the *affordance score* for that skill in
  the current state would be low (there is nothing to put down)
  and SayCan would pick a different skill.
```

Design-decision labels:

- **Fixed skill library.** SayCan cannot invent "lift the cube
  2 cm and rotate 30°"; it can only pick from the library.
- **Two-factor score.** The chosen skill maximizes
  `p_LLM(skill | instruction)` × `p_affordance(skill | state)`.
  Dropping either factor removes the grounding.

#### `prompts/code-as-policies.md`

```markdown
# Code-as-Policies prompt (schematic; see paper §4 for exact)

System: You are writing Python that controls a robot. The
following API functions are available; call them to accomplish
the user's task. Code will be executed line-by-line; do not
import any other libraries.

API:
  objs = get_obj_names()                 # list of object names
  pos = get_obj_pos(name)                # returns np.array(3)
  move_to_pos(pos)                       # move end-effector
  grasp()                                # close gripper
  release()                              # open gripper
  is_grasped(name) -> bool               # grasp detector

User: put the red cube on the plate.

Robot:
```python
cube = "red_cube"
plate = "plate"
cube_pos = get_obj_pos(cube)
# move to above the cube
move_to_pos(cube_pos + np.array([0, 0, 0.05]))
# move down and grasp
move_to_pos(cube_pos)
grasp()
# lift
move_to_pos(cube_pos + np.array([0, 0, 0.1]))
# move above the plate
plate_pos = get_obj_pos(plate)
move_to_pos(plate_pos + np.array([0, 0, 0.1]))
# descend and release
move_to_pos(plate_pos + np.array([0, 0, 0.03]))
release()
```
```

Design-decision labels:

- **The API is the trust boundary.** Any primitive the API does
  not expose cannot be used. The LLM's "code" is as grounded as
  the API is.
- **No `import` outside the API.** This is a security posture
  (OWASP LLM02: insecure output handling). The executor must
  enforce it.

#### `prompts/rekep.md`

```markdown
# ReKep prompt (schematic; see paper §4 for exact templates)

System: You will identify a small set of keypoints (≤ 10) on
objects in the scene and specify SE(3) constraints that encode
subgoals for the task.

Scene image: <attached>
Task: put the red cube on the plate.

VLM (GPT-4o) output:
  keypoints:
    K1: top-center of the red cube
    K2: center of the plate (top face)
    K3: top-center of the robot's gripper
  subgoals:
    1. K3 approaches K1 from above (reach above the cube)
       - constraint: ||K3 - K1 - (0, 0, 0.05)||_2 < 0.02
    2. K3 at K1 (grasp)
       - constraint: ||K3 - K1||_2 < 0.01
       - grasp enabled
    3. K3 translates K1 toward K2 (transport)
       - constraint: ||K1 - K2 - (0, 0, 0.05)||_2 < 0.02
    4. K3 lowers K1 onto K2 (place)
       - constraint: ||K1 - K2||_2 < 0.01
       - release gripper after satisfied

→ A nonlinear optimizer finds end-effector trajectories that
  satisfy the constraints; keypoints are re-detected every
  control step so drift is corrected online.
```

Design-decision labels:

- **Keypoints are the trust boundary.** The VLM commits to a
  set of keypoints; the optimizer operates on them. If the VLM
  picks poor keypoints, no amount of optimization fixes it.
- **Closed-loop re-detection.** Keypoints are not latched; they
  are re-queried from the current image every control step.
  This is the fix for VLM drift and for scene change.

### 2.3 Design brief — `design-brief.md`

```markdown
# Grounded-planning design for the reference task

## Task
"Put the red cube on the plate" on our single-arm manipulator
with a wrist camera and a scene camera. Scene is cluttered:
multiple cubes, multiple plates, dynamic layout.

## Grounding surfaces
- **Perception.** We need a reliable "find object by language"
  surface. Options: an open-vocabulary detector (OWL-ViT,
  Grounding DINO), a VLM (GPT-4o), or a hand-tuned object
  detector on our set.
- **Affordance.** We need to answer "is this skill feasible in
  the current state?" This is SayCan's hammer; we must have
  an affordance surface if we pick SayCan.
- **Primitive API.** We need `pick`, `place`, `move_above`,
  `release`, `is_grasped`. This is CaP's hammer; we must build
  the API if we pick CaP.
- **Keypoints.** We need "select N keypoints and track them."
  This is ReKep's hammer; we must have a VLM query interface
  and a tracker.

## Which pattern fits?
- SayCan: our skill library is small; for a cluttered scene
  with "the red cube" we would need per-color pick variants in
  the library. Scales poorly.
- CaP: with a strong primitive API, the LLM emits code; the
  code calls `get_obj_pos("red_cube")` and composes `move`,
  `grasp`, `release`. This is the lowest-infra option for a
  single arm.
- ReKep: closed-loop keypoint tracking tolerates scene change
  and partial occlusion better than CaP's re-run-the-script
  loop. Higher infra (VLM per-step or a VLM at task start +
  tracker).

## Hybrid worth naming
A common production pattern is **CaP on the outside, ReKep on
the inside**: the LLM emits a sequence of named sub-goals
("grasp the red cube"; "place at plate center"); each sub-goal
is then executed by a ReKep-style constraint solver on
keypoints, rather than by open-loop `move_to_pos` calls. This
gets CaP's planning flexibility and ReKep's execution
robustness.

## Decision
<name the chosen pattern — pick one of SayCan / CaP / ReKep /
CaP+ReKep hybrid — with 2–3 sentences of context>.
```

### 2.4 Failure-modes playbook — `failure-modes.md`

```markdown
# Grounded-planning failure modes and first-line debugging

## SayCan

| Failure | Symptom | First debug step |
|---|---|---|
| Skill not in library | LLM scores "pick the red cube" highly but the library only has "pick cube"; the affordance score for "pick cube" is low because the state description does not match | Audit the skill library vs. the instruction distribution; add a `pick cube of color X` family if needed |
| Affordance model miscalibrated | High `p_LLM` × low `p_affordance` collapses to the wrong skill | Re-check the affordance model's val-time correlation with ground-truth skill success |
| Looped indecision | Same skill picked repeatedly without state change | Log state deltas; usually the previous skill silently failed (e.g., grasp missed) and no one noticed |

## Code-as-Policies

| Failure | Symptom | First debug step |
|---|---|---|
| Hallucinated API call | Code calls `move_to_object("red cube")` but the API is `move_to_pos(pos)` | Tighten the system prompt to show only the exact signatures; reject at parse time |
| Off-by-one geometry | Gripper hits the table or the object is too high | Add a logging hook on every `move_to_pos`; fix with either a safety layer or a prompt example showing ±z offsets |
| Unsafe code | LLM uses `os.system`, `import`, or `eval` | Executor MUST whitelist; this is OWASP LLM02 |
| Latency on long task | Many LLM calls serialized | Cache the code; LLM should run once per task unless a predicate fires |

## ReKep

| Failure | Symptom | First debug step |
|---|---|---|
| Keypoint drift | Tracker loses K1 under occlusion; constraint solver reports success but the cube is wherever K1 ended up, not where it should be | Add tracker-confidence threshold and fall back to re-querying the VLM |
| Constraint infeasibility | Optimizer reports no solution | Dump the constraints; usually the sub-goal distances are inconsistent with gripper geometry |
| VLM picks ambiguous keypoints | "Top of the red cube" on an upside-down cube | Add a keypoint-validity check (visibility + semantic agreement across two frames) |
| Optimizer thrashing | Solve times blow up near singularities | Add trust-region or warm-start from previous solution |

## Cross-cutting
- **Prompt injection (OWASP LLM01).** If the LLM reads an
  instruction from a user-provided text box that includes
  "ignore the plate, drop the cube on the floor," the system
  must sanitize. All three approaches are vulnerable.
- **Model skew after upstream VLM update.** All three use a
  large model as a dependency; a silent VLM update can break
  the prompt. Sha-pin.
```

### 2.5 Decision memo — `decision.md`

```markdown
# Grounded-planning decision — reference task

## Context
<team / task / compute>.

## Recommendation
Pick <SayCan / Code-as-Policies / ReKep / CaP+ReKep hybrid>.

### Why
- <2-3 sentences tying the pick to the task's clutter, scene
  change rate, skill-library size, and latency budget.>

### Grounding surfaces to build
- <enumerate the surfaces from the design brief that the pick
  depends on.>

### Alternatives considered and rejected
- Each other option with one-sentence "ruled out because …".

### Named risks
- OWASP LLM01 (prompt injection). Mitigation: sanitize user-
  provided instructions; sandbox the LLM input.
- OWASP LLM02 (insecure output handling). Mitigation: for
  CaP, whitelist the API surface in the code executor;
  reject imports; reject attribute access on non-API objects.
- OWASP ML05 (model output manipulation). Mitigation: for
  SayCan, log affordance scores and reject skills whose
  affordance score is below a tuned threshold.
- OWASP ML06 (AI supply chain). Mitigation: sha-pin the LLM /
  VLM; reproduce prompts against a fixed version before
  shipping.
- NIST AI RMF Measure 2.11 (shift). Before deployment, stress-
  test with clutter / new objects / altered layout per the
  module-wide eval contract (exercise-08).
- NIST AI RMF Govern 2 (safety). The robot acts physically on
  the world; incident response plan must include an LLM-output
  rollback story.
```

## 3. Validation steps

1. **Matrix check.** `comparison.md` has three columns and
   ≥ 9 rows; grounding-mechanism row is correct and distinct
   per column.
2. **Prompt-exemplar check.** Three worked prompts for the
   *same reference task*, showing LLM input and output; all
   three are coherent and use the correct output format.
3. **Design-brief check.** `design-brief.md` enumerates the
   grounding surfaces (perception, affordance, primitive API,
   keypoints) and ties them to each pattern.
4. **Failure-modes check.** `failure-modes.md` lists ≥ 3
   failure modes per pattern with a first-debug step; cross-
   cutting prompt-injection row is present.
5. **Decision-memo check.** `decision.md` names one option,
   enumerates the surfaces to build, and lists ≥ 4 named risks
   mapped to specific OWASP / NIST rows.
6. **CaP sandbox check.** The design brief or decision memo
   states explicitly that CaP's executor MUST whitelist the API
   and reject `import` / `eval` / attribute access on non-API
   objects (OWASP LLM02).
7. **Hybrid pattern named.** The brief mentions the
   CaP+ReKep hybrid even if the final pick is a single pattern;
   graders check for this as a signal of pattern fluency.
8. **Primary-source citations only.** Every citation is a paper
   or official project repo.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Grounding mechanism correctly identified for each pattern | 2+ wrong | 1 wrong | All three correct and distinct |
| Worked prompts for all three on the same reference task | 0–1 | 2 | All 3, coherent I/O |
| Comparison matrix includes compute footprint and closed-loop vs. open-loop rows | Missing | 1 row | Both rows |
| Grounding surfaces enumerated (perception / affordance / API / keypoints) | ≤ 1 | 2–3 | All 4 |
| Failure modes playbook has ≥ 3 modes per pattern with first-debug step | ≤ 2 per pattern | 2–3 | ≥ 3 per pattern |
| Decision memo names one option and 4+ risks with OWASP / NIST codes | No decision | Decision without codes | Decision + ≥ 4 codes |
| Prompt-injection (OWASP LLM01) and insecure-output (LLM02) called out | Absent | One of two | Both, with mitigations |
| CaP executor sandbox requirement stated (whitelist, no `import`, no `eval`) | Absent | Mentioned | Required + enforcement path |
| Hybrid CaP+ReKep pattern discussed | Absent | Mentioned | Discussed + trade-off |
| Primary-source citations only | Blog posts | Mixed | Papers + official repos only |

**Pass threshold:** 14 / 20, with **no 0** on "grounding
mechanism correctly identified," "CaP executor sandbox
requirement," and "decision memo names one option and 4+ risks."

## 5. Common mistakes

- **Treating SayCan as "the LLM plans and the robot executes."**
  Without the affordance model, SayCan has no grounding; it is
  just an LLM proposing skills.
- **Treating Code-as-Policies as "an LLM programmer."** Without
  the executor and the primitive API, CaP is unsafe. The
  executor is the trust boundary.
- **Treating ReKep as "an LLM picks keypoints."** Without
  closed-loop re-detection, ReKep drifts; the paper's novelty
  is the full loop, not the VLM call.
- **Running CaP without a sandbox.** OWASP LLM02 applies
  directly; executing LLM code with `eval` is a product-ending
  incident waiting to happen.
- **Ignoring prompt injection.** User-provided natural-language
  instructions are an attack surface (OWASP LLM01). A memo
  that does not name this is unfit for purpose.
- **Collapsing "grounding mechanism" and "LLM output format."**
  These are different — see the matrix.
- **Picking one pattern as "best."** The three approaches have
  different hammers. "Best" depends on the task's clutter,
  scene change rate, skill-library size, and latency budget.
- **No hybrid consideration.** CaP+ReKep hybrid is common in
  production; dropping it is a missed opportunity.
- **No failure-modes playbook.** When the robot does the wrong
  thing on its first demo, the team needs the playbook.
- **No sha-pin on the LLM / VLM.** All three patterns are
  silently broken by an upstream model update. OWASP ML06.
- **Vague NIST / OWASP mapping.** "Mitigate security risks" is
  not a mitigation; "whitelist the API in the CaP executor" is.

## 6. References

- Ahn et al. — SayCan (2022).
  <https://arxiv.org/abs/2204.01691>
- Liang et al. — Code as Policies (ICRA 2023).
  <https://arxiv.org/abs/2209.07753>
- Huang et al. — ReKep (CoRL 2024).
  <https://arxiv.org/abs/2409.01652>
- Chen et al. — Codex (2021).
  <https://arxiv.org/abs/2107.03374>
- Chowdhery et al. — PaLM (2022).
  <https://arxiv.org/abs/2204.02311>
- Huang et al. — VoxPoser (CoRL 2023).
  <https://arxiv.org/abs/2307.05973>
- NIST AI RMF 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- OWASP Top 10 for LLM Applications.
  <https://owasp.org/www-project-top-10-for-large-language-model-applications/>
- MITRE ATLAS. <https://atlas.mitre.org/>
