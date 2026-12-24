# exercise-02: ROS 2 Real-Time and PREEMPT_RT Recipe — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-02-ros2-realtime-and-preempt-rt-recipe.md`
> Exercise type: implementation recipe + measurement plan + grading rubric

## 1. Solution overview

A production ROS 2 robot — whether that is a 7-DoF manipulator arm,
a quadruped locomotion stack, or a mobile-manipulation platform —
must run at least one *hard-real-time* control loop: a periodic
callback that reads sensors, computes a command, and ships it to
actuators within a bounded cycle time, every cycle, forever. On
Linux the lever that buys bounded worst-case latency is the
**PREEMPT_RT** patchset (now largely merged into the mainline
kernel as of 6.12), combined with careful CPU isolation, a
real-time-friendly DDS middleware, memory-preallocated ROS 2
callbacks, and a measurement harness that actually proves the
system meets its budget. Guessing here is professional malpractice.
Every number in this recipe is one the learner **measures on their
own target hardware**, not one they copy from a slide.

This exercise asks the learner to produce a reference recipe that
a new teammate — joining a robotics team on a Monday — can use to
stand up a reproducible real-time ROS 2 control stack by end of
week. The recipe is a series of small, stubborn facts about Linux
scheduling, ROS 2 middleware, and how a neural-network policy from
exercise-01 (a TRT engine deployed on a Jetson) plugs into that
stack **without poisoning the control loop**. The over-arching
design decision is the **slow policy, fast controller** split:
inference runs on a non-RT worker thread, the RT control loop
reads the latest policy output from a lock-free queue and
interpolates. The RT loop never waits on the GPU.

Deliverables the learner commits:

1. A **kernel recipe** (`kernel.md`) that names the kernel package
   / branch, the `GRUB_CMDLINE_LINUX` boot parameters (`isolcpus=`,
   `nohz_full=`, `rcu_nocbs=`, `irqaffinity=`), the governor and
   SMT settings, and the IRQ-affinity script. Must distinguish
   PREEMPT_RT from PREEMPT_DYNAMIC and from the SCHED_DEADLINE /
   SCHED_FIFO policies the application uses on top.
2. A **ROS 2 configuration bundle** (`ros2/`): a chosen DDS
   middleware (Cyclone DDS is the default here), the Cyclone XML
   profile pinning threads and buffers, the `ros2_control`
   controller-manager launch file, QoS profiles for control
   topics, and the `realtime_tools` idioms (`RealtimePublisher`,
   `RealtimeBuffer`) that prevent `malloc` in the RT path.
3. A **latency measurement recipe** (`latency.md`) that pins the
   `cyclictest` command line, the LTTng / `ros2 trace` tracepoints,
   and a reporting template mapping each cycle-budget line item
   (sensor read → ROS 2 ingress → control callback → `ros2_control`
   write → actuator ingress) to a measured latency with min /
   mean / p99 / p99.9 / max. No invented numbers; the template is
   a form to fill in.
4. A **policy-integration recipe** (`policy_integration.md`) that
   plugs an ML policy into the RT loop without breaking
   determinism: inference on a SCHED_OTHER worker, SPSC lock-free
   ring buffer into the RT callback, linear interpolation between
   the last two policy outputs, and a staleness watchdog.
5. A **decision artifact** (`decision.md`) answering the question
   **"Is PREEMPT_RT worth the maintenance cost for this product,
   or does our control rate (say 50 Hz) survive on a stock kernel
   with careful scheduling?"** Opinionated, team-specific,
   with named risks.

The grader cares about five things:

1. **PREEMPT_RT vs policy vs middleware is not conflated.** Those
   are three independent layers: the *kernel* buys preemption;
   the *scheduler policy* (SCHED_FIFO or SCHED_DEADLINE on the
   control thread) buys *you* preemption; DDS buys deterministic
   middleware. A recipe that only sets `chrt --fifo 90` on a stock
   kernel is not real-time, it is just louder.
2. **Measured, not guessed.** Every latency number in the
   reporting template is tagged with the exact `cyclictest` or
   `ros2 trace` command used to obtain it. "99.9-percentile
   < 100 µs on a quiet system" is the *target* a reviewer looks
   for; the learner's artifact must show their *measured* number.
3. **Memory preallocation in the RT path.** `malloc`, `new`, any
   STL container growth, any log line, any file I/O in the
   periodic callback is a rubric fail. The `realtime_tools`
   idioms exist for exactly this and must be visible.
4. **Policy inference does not run in the RT thread.** The ML
   model is explicitly a SCHED_OTHER worker. The RT loop reads
   via a lock-free queue, interpolates, and continues on policy
   staleness; it does not block.
5. **An opinion on the maintenance trade-off.** PREEMPT_RT is a
   kernel supply-chain commitment (OWASP ML06 reads for kernels
   too). The decision artifact names it.

Normative references drawn on throughout; full URLs in §6:
Linux Foundation / kernel.org PREEMPT_RT wiki; kernel
admin-guide `kernel-parameters` (`isolcpus=`, `nohz_full=`,
`rcu_nocbs=`, `irqaffinity=`); `rt-tests` (`cyclictest`,
`hackbench`); ROS 2 Real-Time Working Group design docs; ROS 2
Jazzy docs (QoS, RMW); `ros2_control` docs with `realtime_tools`;
Eclipse Cyclone DDS and eProsima Fast DDS; NIST AI RMF 1.0
(Measure 2.5, Manage 2.3); OWASP ML Top 10 (ML06); MITRE ATLAS.

## 2. Worked answer and implementation

### 2.1 Kernel and boot-time configuration — `kernel.md`

The recipe below assumes an Ubuntu 22.04 or 24.04 host (ROS 2
Humble or Jazzy respectively). Adapt package names for other
distributions; the boot parameters are generic. **These values
are a starting point — the learner reruns `cyclictest` after each
change and keeps the configuration they measured best on their
hardware.**

```markdown
# Real-time kernel recipe — ROS 2 Jazzy on x86_64 or aarch64

## 1. Choose a real-time kernel

Three Linux preemption flavors matter:

- **PREEMPT_NONE / PREEMPT_VOLUNTARY** — stock server / desktop
  kernels. Kernel code is preemptible only at cooperative points;
  worst-case latency under load is milliseconds and effectively
  unbounded. Not for a robot control loop.
- **PREEMPT_DYNAMIC** (mainline ≥ 5.12). Runtime-selectable via
  `preempt=` boot parameter (`none` / `voluntary` / `full`).
  `full` is close to the old `PREEMPT` option, **not** RT; it
  still has non-preemptible spinlocks and non-threaded IRQs.
  Useful for staging; not for shipping.
- **PREEMPT_RT** (patchset at
  <https://www.kernel.org/pub/linux/kernel/projects/rt/>; largely
  merged into mainline as of 6.12 — see
  <https://wiki.linuxfoundation.org/realtime/start>). Converts
  most spinlocks into sleeping mutexes, threads IRQs, makes the
  kernel fully preemptible. Target worst-case latencies on tuned
  hardware are single- to low-tens of microseconds.

On Ubuntu 22.04 / 24.04: `linux-image-realtime` from Canonical's
Ubuntu Pro realtime archive, or build from the `linux-rt` tree.
Verify: `uname -a` must contain `PREEMPT_RT`. If it does not,
nothing below buys real-time behaviour.

## 2. Reserve CPUs for the control loop

Assume an 8-core target. Reserve cores 2 and 3 for the RT
application; leave 0, 1, 4–7 for housekeeping, kernel threads,
ROS 2 non-RT work, policy inference, logging.

Append to `GRUB_CMDLINE_LINUX_DEFAULT`:

    isolcpus=2,3 nohz_full=2,3 rcu_nocbs=2,3 irqaffinity=0,1,4-7 \
    rcu_nocb_poll processor.max_cstate=1 intel_idle.max_cstate=0 \
    idle=poll mce=off audit=0 nosoftlockup

Then `sudo update-grub && sudo reboot`. Primary source for every
flag: the kernel admin-guide `kernel-parameters` doc
(<https://www.kernel.org/doc/html/latest/admin-guide/kernel-parameters.html>).

What each flag buys:
- `isolcpus=2,3` — remove from the scheduler balancer; only
  explicit affinity places tasks here.
- `nohz_full=2,3` — suppress the periodic timer tick when one
  task is running on the CPU; needs at least one housekeeping
  CPU remaining tick-full.
- `rcu_nocbs=2,3` — offload RCU callbacks; prevents RCU softirq
  storms on the RT cores.
- `irqaffinity=0,1,4-7` — default affinity for new IRQs (does
  not move existing ones; see the pinning script below).
- `processor.max_cstate=1 intel_idle.max_cstate=0 idle=poll` —
  disable deep C-states; `idle=poll` spins the isolated cores
  and raises power draw dramatically.

## 3. Pin IRQs, disable SMT and frequency scaling

A systemd oneshot writes the housekeeping mask into every
`/proc/irq/*/smp_affinity`. Disable Hyper-Threading / AMD SMT
in BIOS or offline sibling CPUs — the sibling thread is a
noise source the isolated thread cannot control. Set the
`performance` governor on cores 2–3 with
`cpupower -c 2,3 frequency-set -g performance`.

## 4. Lock down memory limits

`/etc/security/limits.d/99-realtime.conf`:

    @realtime   -   rtprio      99
    @realtime   -   memlock     unlimited

The application calls `mlockall(MCL_CURRENT | MCL_FUTURE)` at
startup (<https://man7.org/linux/man-pages/man2/mlockall.2.html>).

## 5. Pick the application scheduler policy

The kernel is PREEMPT_RT; the application still asks for a
scheduling class
(<https://man7.org/linux/man-pages/man7/sched.7.html>):

- **SCHED_FIFO** (`chrt --fifo 80`) — classic real-time priority.
  Vulnerable to priority inversion; shared mutexes MUST be
  `PTHREAD_PRIO_INHERIT`.
- **SCHED_DEADLINE** — EDF with a (runtime, deadline, period)
  triple; the kernel refuses oversubscription
  (<https://docs.kernel.org/scheduler/sched-deadline.html>).
  Correct choice when the budget is known.
- **SCHED_OTHER** — everything else (logging, policy inference,
  GUI).

Assignment for a 500 Hz control loop:
- Control thread: SCHED_FIFO 80, CPU 2.
- controller-manager housekeeping: SCHED_FIFO 50, CPU 3.
- DDS RX / TX kthreads: SCHED_FIFO 60, CPU 3 (via Cyclone XML).
- Policy inference worker: SCHED_OTHER, CPUs 4–7.
- Logging, rosbag, `rviz2`: SCHED_OTHER, CPUs 0, 1, 4–7.
```

Design decisions that are easy to get wrong:

- **`isolcpus=` alone is not isolation.** It stops the scheduler
  from balancing *onto* the isolated core, but it does not
  prevent `kworker`, timers, `ksoftirqd`, or IRQs from firing on
  it. `nohz_full=`, `rcu_nocbs=`, and the IRQ-pinning script are
  all load-bearing. Omitting any of them leaves measurable
  latency spikes in `cyclictest`.
- **Priority inversion is a real bug, not a theoretical one.**
  Any mutex shared between the RT control thread and a
  SCHED_OTHER thread must be a priority-inheritance mutex
  (`pthread_mutexattr_setprotocol(..., PTHREAD_PRIO_INHERIT)`).
  `std::mutex` on glibc is *not* PI by default.
- **Hyper-threading off is often not negotiable.** Even one
  cycle of a sibling thread doing floating-point work blows the
  isolated sibling's `cyclictest` number out by tens of
  microseconds. Measure both and keep the win.

### 2.2 ROS 2 middleware and executor configuration — `ros2/`

ROS 2 abstracts the middleware behind the RMW (ROS middleware)
layer. The two production DDS vendors are **Cyclone DDS**
(Eclipse) and **Fast DDS** (eProsima). Both are listed and
supported by the ROS 2 Real-Time Working Group. The default this
recipe picks is Cyclone DDS, because its default thread model is
simpler to pin and its configuration XML is shorter, but Fast
DDS is a valid choice with the equivalent profile.

```bash
# Select the RMW once per shell (or export it from a systemd EnvironmentFile)
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

See
<https://docs.ros.org/en/jazzy/How-To-Guides/Working-with-multiple-RMW-implementations.html>
for the full list and installation names.

**Cyclone DDS profile** (`ros2/cyclonedds.xml`, pointed at by
`CYCLONEDDS_URI`) — the load-bearing elements are pre-sized
socket buffers and scheduled-threads:

```xml
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain id="any">
    <General>
      <Interfaces><NetworkInterface name="eno1"/></Interfaces>
      <AllowMulticast>spdp</AllowMulticast>
    </General>
    <Internal>
      <SocketReceiveBufferSize>10MiB</SocketReceiveBufferSize>
      <SocketSendBufferSize>10MiB</SocketSendBufferSize>
      <Threads>
        <Thread name="recv">
          <Scheduling><Class>realtime</Class><Priority>60</Priority></Scheduling>
          <StackSize>2MiB</StackSize>
        </Thread>
        <Thread name="dq.builtins">
          <Scheduling><Class>realtime</Class><Priority>50</Priority></Scheduling>
        </Thread>
      </Threads>
    </Internal>
  </Domain>
</CycloneDDS>
```

Reference: Cyclone DDS configuration guide at
<https://cyclonedds.io/docs/cyclonedds/latest/config/config_file_reference.html>.

**QoS for control topics.** The control topic
(`/joint_states_cmd`) is a strict-latest-sample topic published
at the control rate; it must survive network blips (reliable)
but there is no history to replay (volatile, depth 1), and the
sample must be delivered within one control period or it is
useless (deadline). Per
<https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html>:

```cpp
rclcpp::QoS control_qos(rclcpp::KeepLast(1));
control_qos
    .reliable()
    .durability_volatile()
    .deadline(std::chrono::milliseconds(2))     // for a 500 Hz loop
    .liveliness(rclcpp::LivelinessPolicy::Automatic)
    .liveliness_lease_duration(std::chrono::milliseconds(100));
```

The matching subscription uses the mirror QoS; a mismatch
silently drops the connection and is the second most common
deployment bug.

**`ros2_control` controller-manager.** The controller-manager
owns the RT loop; its periodic `update()` is what `cyclictest`
will later measure as application-level cycle jitter.

```yaml
# ros2/controller_manager.yaml
controller_manager:
  ros__parameters:
    update_rate: 500           # Hz
    use_sim_time: false
    joint_trajectory_controller:
      type: joint_trajectory_controller/JointTrajectoryController

joint_trajectory_controller:
  ros__parameters:
    joints: [joint_1, joint_2, joint_3, joint_4, joint_5, joint_6, joint_7]
    command_interfaces: [effort]
    state_interfaces:   [position, velocity]
```

Launch it with its main thread pinned and elevated:

    taskset -c 2 chrt --fifo 80 \
      ros2 run controller_manager ros2_control_node \
        --ros-args --params-file ros2/controller_manager.yaml

Reference: <https://control.ros.org/master/doc/ros2_control/controller_manager/doc/userdoc.html>.

**Preallocation and the `realtime_tools` idioms.** Inside the
periodic `update()`, `malloc` must not happen. Two tools in
`realtime_tools` (<https://github.com/ros-controls/realtime_tools>)
make this tractable:

- `realtime_tools::RealtimePublisher<MsgT>` — wraps a
  non-real-time publisher; the RT thread calls `trylock()` and
  writes into a preallocated message buffer, and a lower-priority
  publishing thread actually serialises and sends. If the lower
  thread falls behind, the RT thread skips rather than blocks.
- `realtime_tools::RealtimeBuffer<T>` — a lock-free SWMR buffer
  for shuttling data between a non-RT writer (e.g. a command
  subscriber) and the RT reader (the `update()` callback). This
  is the standard idiom for "the trajectory came from a
  SCHED_OTHER thread; the RT loop just reads the latest."

A reviewer greps the controller source for `new`, `malloc`,
`std::vector::push_back`, `std::string` operator+, `std::cout`,
`RCLCPP_INFO`, and any file I/O inside `update()`; any hit is a
failure.

**Executor choice.** ROS 2 has several executors; for the
`ros2_control` controller-manager the recipe above already uses
the dedicated main thread (not an `rclcpp` executor callback).
For auxiliary RT nodes, the Real-Time Working Group documents
the `StaticSingleThreadedExecutor` and the experimental
`events_executor` as better than the default
`SingleThreadedExecutor`, which allocates per-callback. See
<https://design.ros2.org/articles/realtime_proposal.html> and
the RT WG at <https://ros-realtime.github.io/>.

### 2.3 Latency measurement and reporting template — `latency.md`

**The recipe must be measured on the target, not assumed.** The
template below is a form the learner fills with numbers from
their own hardware.

```markdown
# Real-time latency report — <robot name>

## 0. Hardware under test
- CPU, RAM, NIC, kernel `uname -a` (must contain `PREEMPT_RT`),
  boot `/proc/cmdline` verbatim, distro / ROS 2 distro / DDS.

## 1. Kernel baseline — `cyclictest`

Three runs: quiet, `stress-ng` load, `hackbench` load.

    sudo taskset -c 2 chrt --fifo 99 cyclictest \
        --mlockall --priority=99 --interval=1000 \
        --loops=100000000 --histogram=400 --quiet \
        --output=cyclictest_<load>.hist

Fill, per isolated core:

| Core | Load      | min µs | avg µs | p99.9 µs | max µs |
|------|-----------|--------|--------|----------|--------|
| 2    | quiet     | __     | __     | __       | __     |
| 2    | stress-ng | __     | __     | __       | __     |
| 2    | hackbench | __     | __     | __       | __     |

A common *target* on well-tuned x86 is p99.9 < 100 µs under
hackbench; on Jetson Orin NX it is typically higher. The learner
reports what they measured and justifies the budget against the
cycle time — no universal number.
See <https://wiki.linuxfoundation.org/realtime/documentation/howto/tools/rt-tests>.

## 2. Application-level cycle jitter — `ros2 trace`

    ros2 trace --session-name cm_jitter \
        --list-ust-events ros2:*rcl* ros2:*rclcpp* \
        -- ros2 launch my_robot_bringup robot.launch.py

Analyse with `tracecompass` or `ros2_tracing` analysis
(<https://github.com/ros2/ros2_tracing>). Report the
`(actual - nominal)` distribution for `update()` over a 30-min
loaded run:

| nominal (ms) | mean | p99 | p99.9 | max | #(>1.5× nominal) |
|--------------|------|-----|-------|-----|------------------|
| 2.0          | __   | __  | __    | __  | __               |

## 3. Cycle-budget line items (control path)

| Stage                        | Instrument            | min | p99 | p99.9 | Budget (µs) |
|------------------------------|-----------------------|-----|-----|-------|-------------|
| Sensor read (hw_interface)   | hw_iface tracepoint   | __  | __  | __    | 200         |
| ROS 2 subscription ingress   | rclcpp callback tp    | __  | __  | __    | 200         |
| Controller `update()`        | realtime_tools tp     | __  | __  | __    | 1000        |
| Command publish → hw         | hw_iface tracepoint   | __  | __  | __    | 400         |
| Slack                        | —                     | —   | —   | —     | 200         |
| **Total**                    |                       |     |     |       | **2000**    |

Any line item whose p99 exceeds its budget is a rework item;
slack is deliberate.

## 4. Pass / fail

Product requirement for this robot:
- p99.9 cycle jitter ≤ 400 µs (20 % of cycle).
- No missed cycle in a 1-hour loaded run.
- `cyclictest` p99.9 on isolated cores ≤ 100 µs (adjust per
  hardware).

Report PASS / FAIL + the §1–3 numbers that support the call.
```

### 2.4 Integrating an ML policy with the RT loop — `policy_integration.md`

The TRT engine from exercise-01 is the *slow policy*; the
`ros2_control` controller is the *fast controller*. They must
not share a thread.

```markdown
# Policy integration — slow-policy, fast-controller split

## Threads and scheduling

- `rt_control`  — SCHED_FIFO 80, CPU 2. Owns the 500 Hz
  `update()`. Reads one SPSC ring; interpolates; emits command.
- `policy_worker` — SCHED_OTHER, CPUs 4–7. Owns the TRT engine.
  Reads latest observation from `obs_q`; writes into
  `policy_output_q`.
- `logger` — SCHED_OTHER, CPUs 4–7.

## Data flow

    sensor hw ──► rt_control.update() ──► cmd hw
                      │                 ▲
                      │ (every N cycles)│ latest (interp between
                      ▼                 │   prev_out, cur_out)
              obs_q (SPSC) ──► policy_worker ──► policy_output_q (SPSC)
                                      │
                                      └─► TRT engine (~10–30 ms)

- `obs_q` and `policy_output_q` are single-producer /
  single-consumer lock-free ring buffers (e.g.
  `boost::lockfree::spsc_queue`, `moodycamel::ReaderWriterQueue`).
- `rt_control` never blocks. If `policy_output_q` is empty it
  reuses the last output; a staleness counter arms the
  watchdog below.

## Interpolation

A 50 Hz policy under a 500 Hz controller: for cycle time `t`,
linearly interpolate between the previous and current policy
outputs,

    alpha = clamp((t - t_prev) / max(1 ms, t_cur - t_prev), 0, 1)
    u_t   = (1 - alpha) * u_prev + alpha * u_cur

then clamp `u_t` to the actuator safe envelope. Both operations
are O(1) and allocation-free.

## Staleness watchdog

    if now - policy_output_q.latest_timestamp() > T_stale:
        state = DEGRADED
        RealtimePublisher.tryPublish(diagnostic)  # non-blocking
        u_t = safe_default()        # hold-position for arms,
                                    # zero-velocity + damping for legs

`T_stale` is at most one inference period plus a margin cycle.
For a 50 Hz policy, start at 30 ms and tune from measured
inference latency.

## What the RT loop MUST NOT do
- Call into CUDA runtime, `libtorch`, `libonnxruntime`, TRT API.
- Hold a mutex also held by `policy_worker` (even a PI mutex is
  a scheduling perturbation).
- Log via `RCLCPP_INFO` / `std::cout` on the non-degraded path.
- Allocate.

## Safety angle
- **NIST AI RMF Measure 2.5 (valid and reliable).** The
  staleness watchdog is the valid-and-reliable control for the
  ML component; a policy whose output cannot be verified fresh
  is not valid in that cycle.
- **NIST AI RMF Manage 2.3 (incident response).** A DEGRADED
  transition publishes a diagnostic; the robot does not
  silently continue on stale control.
- **OWASP ML06 (AI supply chain).** The TRT engine is a binary
  from exercise-01's pipeline; the **kernel package is also
  supply chain** — a kernel upgrade that regresses `cyclictest`
  breaks control as surely as a bad engine. Both pin versions.
- **MITRE ATLAS — scheduling-starvation DoS.** A buggy or
  hostile co-tenant pinned to cores 2 / 3 can force missed
  cycles. Cgroup `cpuset` + `isolcpus` on cores 2 / 3 defend
  this; the threat model is written down.
```

### 2.5 Decision artifact — `decision.md`: when PREEMPT_RT is worth the cost

```markdown
# PREEMPT_RT — do we run it, or ship on a stock kernel?

## Context
- 7-DoF collaborative arm, 500 Hz torque control, 50 Hz policy.
- x86_64 industrial PC, 8 cores, 32 GB ECC RAM; co-located
  Jetson AGX Orin for ML inference.
- Ubuntu 24.04 + ROS 2 Jazzy. Team: 2 engineers.

## Three options

**A — PREEMPT_RT with full isolation (this recipe).**
Pros: bounded worst-case, p99.9 cycle jitter < 400 µs reachable;
policy inference cannot stall control.
Cons: kernel pin to maintain; CVE backports lag mainline; a
kernel regression is a safety regression; Ubuntu Pro or
self-built kernel is a procurement item.

**B — Stock kernel + aggressive `SCHED_FIFO` + cpuset.**
Pros: no kernel pin; simpler ops.
Cons: cyclictest worst-case under load is routinely
milliseconds; acceptable only when the control rate is slow
enough (rule-of-thumb ≤ 100 Hz; measure).

**C — Xenomai / RTAI co-kernel.**
Pros: tighter worst-case on some hardware.
Cons: separate userspace API; not supported by `ros2_control`
or any ROS 2 RMW. Out of scope here.

## Recommendation

Ship **A**. A dropped cycle at 500 Hz torque control is a felt
impulse on the end-effector, which breaks the ISO 10218 /
TS 15066 power-and-force limiting assumptions (see exercise-04).
The maintenance cost is accepted in writing: kernel package and
TRT engine SHA are both pinned in the deployment manifest; CI
runs `cyclictest` and the application jitter harness on a
bench-model on every kernel bump; the incident playbook treats
a jitter regression as a safety regression and gates release.

## Named risks
- **OWASP ML06 (AI supply chain) — kernel edition.** Pin.
- **NIST AI RMF Measure 2.5.** The RT harness *is* the
  valid-and-reliable control for the kernel component.
- **NIST AI RMF Manage 2.3.** A jitter regression triggers
  the same incident response as a policy regression.
- **MITRE ATLAS — scheduling-starvation DoS.** Guest workloads
  on the IPC run under a cgroup that excludes cores 2 / 3; CI
  enforces this.

## Open questions
- Do we also run the Jetson on an RT kernel? (NVIDIA ships
  Jetson Linux without the full PREEMPT_RT merge.)
- If we lift control to 1 kHz, does this recipe hold or do we
  need a microcontroller co-processor on the arm?
```

## 3. Validation steps

1. **File inventory check.** `ls` on the submission shows
   `kernel.md`, `ros2/cyclonedds.xml`, `ros2/controller_manager.yaml`,
   `latency.md`, `policy_integration.md`, `decision.md`. Missing
   file = automatic fail.
2. **Kernel verified.** `kernel.md` includes the exact
   `uname -a` output from the target, which **contains
   `PREEMPT_RT`**. If it does not, the rest of the submission is
   decorative.
3. **Boot cmdline literal.** `kernel.md` reproduces the verbatim
   `/proc/cmdline` and matches `isolcpus=`, `nohz_full=`,
   `rcu_nocbs=`, and `irqaffinity=` for the same isolated CPU
   set.
4. **IRQ pinning verified.** A snippet like
   `for i in /proc/irq/[0-9]*/smp_affinity_list; do echo "$i $(cat $i)"; done`
   is in the artifact and shows no IRQ landing on the RT cores.
5. **DDS profile actually loaded.** The submission shows the
   environment variable `CYCLONEDDS_URI` (or Fast DDS
   equivalent) pointing at the profile XML, and a
   `ps -eLo pid,tid,cls,rtprio,psr,comm | grep -E 'recv|ddsi'`
   capture showing the DDS threads pinned and `SCHED_FIFO`.
6. **`cyclictest` numbers present and replicable.** Three
   histogram files (quiet, stress-ng, hackbench) are either
   attached or referenced, and the summary table in
   `latency.md` has non-empty numeric entries, not placeholders.
7. **`ros2 trace` jitter numbers present.** Application-level
   `update()` jitter table has measured p99 / p99.9 / max.
   Without this, the recipe only proves the kernel is RT, not
   that the application is.
8. **No malloc in `update()`.** `grep -nE 'new |malloc|push_back|\
   RCLCPP_INFO|std::cout|std::ofstream' controllers/*.cpp`
   restricted to the body of `update()` returns no hits. Where
   `RealtimePublisher` / `RealtimeBuffer` is used, the pattern
   matches `realtime_tools::` and uses `trylock()`.
9. **Policy worker is SCHED_OTHER.** `ps -eLo ... policy_worker`
   capture shows `TS` (SCHED_OTHER), not `FF`. If the policy
   thread is `SCHED_FIFO`, the recipe is wrong.
10. **Staleness watchdog is tested.** The submission includes a
    unit or integration test that force-stalls the policy worker
    (e.g. a `SIGSTOP` on the thread) and asserts that the
    controller enters DEGRADED and publishes a diagnostic within
    the configured `T_stale`.
11. **QoS matches.** The publisher and subscriber control-topic
    QoS profiles are identical in reliability, durability, and
    deadline. A `ros2 topic info -v /joint_states_cmd` capture
    confirms the match on both sides.
12. **Decision artifact present and opinionated.** `decision.md`
    names one option (A, B, or C) *as the chosen one* with
    named risks tied to NIST / OWASP / MITRE; "it depends" is
    not an answer.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Kernel is actually PREEMPT_RT | Stock kernel | RT kernel claimed but no `uname` evidence | `uname -a` contains `PREEMPT_RT`, archived in the artifact |
| Boot parameters explicit | No cmdline | Some flags, no CPU mask | `isolcpus=`, `nohz_full=`, `rcu_nocbs=`, `irqaffinity=` all named with consistent CPU sets |
| IRQ pinning script shipped and verified | No script | Script but no `smp_affinity` check | Script + `smp_affinity_list` capture showing no IRQ on RT cores |
| DDS profile with thread pinning | No profile | Profile without thread section | Profile with thread class / priority + runtime capture |
| ros2_control used with RealtimePublisher / RealtimeBuffer | Direct `rclcpp::Publisher` in `update()` | `realtime_tools` used in some paths | All RT ↔ non-RT transitions go through `realtime_tools` idioms |
| No malloc in `update()` | Obvious `new` / log calls | Ambiguous paths | Grep-clean + reviewed |
| `cyclictest` numbers measured | No cyclictest | Only quiet run | Quiet + stress-ng + hackbench, with p99.9 and max per core |
| Application jitter measured with ros2 trace / LTTng | Not measured | Measured but not reported per-stage | Cycle-budget line items with min / p99 / p99.9 |
| Policy on SCHED_OTHER with SPSC queue | Policy in RT thread | Policy on separate thread, blocking queue | SCHED_OTHER worker, lock-free SPSC, staleness watchdog, interpolation |
| Decision artifact opinionated with risks | No decision | Decision without risks | Decision + ≥ 3 named risks (NIST / OWASP / MITRE) + maintenance commitments |

**Pass threshold:** 14 / 20, with **no 0** on the "Kernel is
actually PREEMPT_RT," "No malloc in `update()`," and "Policy on
SCHED_OTHER with SPSC queue" rows.

## 5. Common mistakes

- **Running `chrt --fifo 90` on a stock kernel and calling that
  "real-time."** `SCHED_FIFO` on `CONFIG_PREEMPT_VOLUNTARY` gives
  you priority over userspace, not over the kernel. Worst-case
  latency is still unbounded. The kernel flavor is the primary
  real-time lever; the scheduling class is secondary.
- **Confusing PREEMPT_DYNAMIC with PREEMPT_RT.** `preempt=full`
  on a mainline kernel (dynamic preemption) is *not* RT. It
  still has non-preemptible spinlocks and non-threaded IRQs.
  Verify with `uname -a` containing `PREEMPT_RT`.
- **`isolcpus=` without `nohz_full=` and `rcu_nocbs=`.** The
  isolated CPU still receives timer ticks and RCU callbacks;
  `cyclictest` max latency will routinely exceed a millisecond
  from these alone. All three flags are a set.
- **Hyper-threading enabled on isolated cores.** The sibling
  thread is a noise source the isolated thread cannot control.
  Disable SMT in BIOS or offline siblings.
- **Priority inversion via `std::mutex`.** A low-priority
  SCHED_OTHER thread holds a lock the RT thread wants; glibc
  `pthread_mutex_t` is non-PI by default. Use
  `PTHREAD_PRIO_INHERIT` on every shared mutex, or better, do
  not share mutexes — use lock-free queues.
- **`malloc` in the periodic callback.** Logging, building a
  message, `std::vector::push_back`, `std::string` concatenation,
  even some `rclcpp` paths allocate. Preallocate; use
  `RealtimePublisher`; measure with `mallopt(M_PERTURB, ...)` or
  LTTng `malloc` probes if unsure.
- **Policy inference in the RT thread.** A 10 ms TRT inference
  in a 2 ms cycle is an immediate miss. Every cycle. Inference
  must be on a SCHED_OTHER worker.
- **Blocking queue between RT and non-RT.** `std::queue` + a
  `std::condition_variable` makes the RT thread sleep; sleeping
  in the RT path is the bug the queue was supposed to prevent.
  Use `boost::lockfree::spsc_queue` or equivalent.
- **No staleness watchdog on policy output.** If the policy
  dies silently, the controller happily reuses the last output
  forever. The watchdog must declare DEGRADED and publish a
  diagnostic.
- **QoS mismatch between publisher and subscriber.** Any
  mismatch in reliability / durability / deadline means the
  subscription silently never connects; `ros2 topic info -v`
  catches this, `ros2 topic hz` does not.
- **Reporting only the mean `cyclictest` number.** Mean is not
  the real-time metric; worst-case (max, and p99.9 as a
  proxy under load) is. A mean of 5 µs with a max of 3 ms is a
  failed system.
- **Forgetting `mlockall`.** Without `mlockall(MCL_CURRENT |
  MCL_FUTURE)`, memory can be paged out and a page fault inside
  the RT path costs milliseconds.
- **Treating the kernel as "not supply chain."** OWASP ML06
  typically speaks about model dependencies; the kernel is also
  a dependency. A silent kernel bump is as dangerous as a
  silent model bump. Pin and gate it.
- **Running the ROS 2 Logger at default priority on an RT
  system.** `rcl_logging_spdlog` can stall on disk flush; route
  it to a SCHED_OTHER sink or disable it on the RT path.

## 6. References

- Linux Foundation / `kernel.org` — Real-Time Linux wiki.
  <https://wiki.linuxfoundation.org/realtime/start>
- Linux kernel — scheduler documentation.
  <https://docs.kernel.org/scheduler/>
  (in particular `sched-rt-group.rst`, `sched-deadline.rst`)
- Linux kernel admin-guide — kernel parameters.
  <https://www.kernel.org/doc/html/latest/admin-guide/kernel-parameters.html>
- `rt-tests` project — `cyclictest`, `hackbench`, `pi_stress`.
  <https://wiki.linuxfoundation.org/realtime/documentation/howto/tools/rt-tests>
  <https://web.git.kernel.org/pub/scm/utils/rt-tests/rt-tests.git/>
- `mlockall(2)` — Linux manual page.
  <https://man7.org/linux/man-pages/man2/mlockall.2.html>
- `sched(7)` — scheduling policies.
  <https://man7.org/linux/man-pages/man7/sched.7.html>
- ROS 2 design — Real-Time background and proposal.
  <https://design.ros2.org/articles/realtime_background.html>
  <https://design.ros2.org/articles/realtime_proposal.html>
- ROS 2 Real-Time Working Group.
  <https://ros-realtime.github.io/>
- ROS 2 documentation (Jazzy) — QoS, RMW selection.
  <https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Quality-of-Service-Settings.html>
  <https://docs.ros.org/en/jazzy/How-To-Guides/Working-with-multiple-RMW-implementations.html>
- `ros2_control` documentation.
  <https://control.ros.org/>
- `realtime_tools` — `RealtimePublisher`, `RealtimeBuffer`.
  <https://github.com/ros-controls/realtime_tools>
- `ros2_tracing` — LTTng-based tracing for ROS 2.
  <https://github.com/ros2/ros2_tracing>
- Eclipse Cyclone DDS — configuration reference.
  <https://cyclonedds.io/docs/cyclonedds/latest/config/config_file_reference.html>
- eProsima Fast DDS — documentation.
  <https://fast-dds.docs.eprosima.com/>
- NIST AI Risk Management Framework 1.0.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS. <https://atlas.mitre.org/>
