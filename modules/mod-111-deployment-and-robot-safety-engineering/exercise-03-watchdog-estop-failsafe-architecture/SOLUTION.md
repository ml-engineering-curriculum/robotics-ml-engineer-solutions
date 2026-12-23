# exercise-03: Watchdog / E-Stop Failsafe Architecture — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-03-watchdog-estop-failsafe-architecture.md`
> Exercise type: architecture design + fault-injection test plan + grading rubric

## 1. Solution overview

An ML-driven robot that cannot be *physically* stopped is not a
product; it is an incident waiting for a case number. The function
of this exercise is to force the learner to design a failsafe that
does not trust the ML policy, the ROS graph, or even the main
compute. The failsafe is a *separate control system* whose only
job is to remove motive power whenever the ML stack is not
continuously proving it is healthy and inside an envelope.

The load-bearing documents the architecture must satisfy are:

- **ISO 13850 — Emergency stop function.** Red mushroom on
  yellow, direct-opening-action contacts, latching until
  deliberate reset, two independent channels so a single short
  or open does not defeat the stop. <https://www.iso.org/standard/59970.html>
- **IEC 60204-1 — Electrical equipment of machines.** Defines
  the three stop *categories*: Cat 0 = immediate power removal,
  Cat 1 = controlled decel then power removal, Cat 2 =
  controlled stop with power retained. For an ML-driven robot,
  E-stop is Cat 0 on the hardware channel and (optionally) Cat 1
  on the policy channel; the policy is *never* the thing that
  implements the stop by itself.
  <https://webstore.iec.ch/publication/16429>
- **ISO 13849-1 — Safety-related parts of control systems.**
  Defines Performance Levels (PL a..e) and Categories (B, 1, 2,
  3, 4). The reference architecture targets **PL d / Category 3**
  — redundancy with partial fault detection, the usual floor for
  a collaborative or mobile ML robot. Higher-hazard applications
  (surgical, heavy industrial, direct-contact high-speed cobot)
  push to PL e / Cat 4. <https://www.iso.org/standard/69883.html>
- **IEC 61508 — Functional safety of E/E/PE systems.** The
  umbrella standard ISO 13849-1 maps into via SIL equivalence;
  the safety MCU firmware is developed under IEC 61508-3 if the
  robot is sold into markets that reference it.
  <https://webstore.iec.ch/publication/22273>
- **ISO/TS 15066 — Collaborative robots.** Source of the
  biomechanical pain / injury threshold tables (Annex A) that
  size the force-torque envelope when the robot shares space
  with a person. <https://www.iso.org/standard/62996.html>

ML-governance references the grader expects to see hooked in:

- **NIST AI RMF 1.0.** **Govern 1.4** (risk-management procedures
  documented), **Measure 2.6** (safety of AI is measured),
  **Manage 2.3** (incident response and recovery).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- **OWASP Machine Learning Security Top 10.** **ML04**
  (membership inference — policies that can recognize prompts
  which let them leave the operating envelope) and **ML10**
  (model skewing / drift — a policy that still looks fine on
  headline metrics but trips envelope checks in production).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- **MITRE ATLAS.** Adversarial ML view. *AML.T0043 Craft
  adversarial data* and *AML.T0015 Evade ML model* are the
  techniques the envelope block defends against; the safety
  monitor is a listed mitigation. <https://atlas.mitre.org/>

Deliverables the learner commits:

1. **`architecture.md`** — diagram of the eight mandatory
   components (ML policy, safety monitor, safety MCU with
   hardware watchdog, dual-channel E-stop, motor-power
   contactor, heartbeat channel, operator console, audit
   journal) with Cat 0 / 1 / 2 labels on every stop path.
2. **`state_machine.md`** — the five-state FSM
   `OPERATIONAL → DEGRADED → SAFE_STOP → E_STOP_LATCHED →
   RESET` with transition predicates and latch/reset semantics.
3. **`heartbeat.md`** — the wire-level protocol (rolling
   counter, monotonic timestamp, CRC, dedicated CAN/UART),
   committed cadence, `N`-consecutive rule, and target PL/SIL.
4. **`envelopes.md`** — per-joint position/velocity/torque
   limits, workspace box, F/T thresholds sized against ISO/TS
   15066; records which process owns which check.
5. **`fault_injection.md`** — ≥ 10 cases (kill policy, pause
   container, CPU saturation, bit-flip, dual/single-channel
   E-stop, out-of-envelope, F/T exceed, power cycle, HMI loss,
   etc.) each with observable outcome, timing, and evidence.
6. **`decision.md`** — a short argument for the chosen PL /
   Cat / SIL, hazard drivers, and the evidence (MTTF_d, DC,
   CCF, PFH_d) the safety case rests on.

The grader cares about six things: (1) **dedicated safety path**
— E-stop button, safety MCU, and motor-power contactor are *not*
on the policy's compute; (2) **dual-channel** — button and
heartbeat channel are redundant with cross-monitoring per
ISO 13849-1 Cat 3+; (3) **latching** — `E_STOP_LATCHED` does not
self-clear, reset is a deliberate operator action with audit log;
(4) **named PL/SIL** with evidence (MTTF_d, DC, CCF), not just
"safe"; (5) **envelopes first** — the safety monitor catches an
out-of-envelope policy *before* the hardware watchdog has to time
out; (6) **fault injection is a test plan**, not a wish list —
every case has an observable with a timing budget and evidence.

Section 6 at the end carries the full citation list; the eight
references above are re-cited inline where used.

## 2. Worked answer and implementation

### 2.1 Architecture (diagram + components)

The architecture is a two-compute, two-channel design. The ML
policy and its guards live on the main compute (a general-purpose
Linux box or a Jetson). The safety MCU is a *separate*,
single-purpose microcontroller (STM32L4 or equivalent, with a
hardware watchdog peripheral) wired to the E-stop button, the
motor-power contactor, and the robot's status LEDs. The two
systems talk over a dedicated serial link (CAN preferred,
isolated UART acceptable) that carries nothing except heartbeats
and safety telemetry.

```text
     ┌───────────────────────────────────┐
     │ Operator Console (HMI)            │
     │ • Reset key  • Two-hand enable    │
     │ • Audit viewer                    │
     └────┬────────────────────┬─────────┘
          │ (ethernet)         │ (hardwired to safety relay)
          ▼                    │
 ┌──────────────────────────┐  │  ┌──────────────────────────────┐
 │ Main compute (Linux)     │  │  │ Safety MCU (STM32L4)         │
 │ ┌──────────────────────┐ │  │  │ • IEC 61508 SIL 2 firmware   │
 │ │ ML policy (ROS 2 RT) │ │  │  │ • Hardware watchdog (IWDG)   │
 │ └─────────┬────────────┘ │  │  │ • FSM (OPERATIONAL..RESET)   │
 │  actions  ▼              │  │  │                              │
 │ ┌──────────────────────┐ │  │  │                              │
 │ │ Safety monitor node  │◄┼──┼──┤ heartbeat RX / status TX     │
 │ │ • envelope checks    │─┼──┼──► (CAN or isolated UART,       │
 │ │ • heartbeat TX 100Hz │ │  │  │  dedicated)                  │
 │ └─────────┬────────────┘ │  │  │                              │
 │  gated cmd▼              │  │  │       dual-channel           │
 │ ┌──────────────────────┐ │  │  │       safety relay           │
 │ │ Motor driver (soft)  │ │  │  └──────────────┬───────────────┘
 │ └─────────┬────────────┘ │  │                 ▼
 └───────────┼──────────────┘  │  ┌──────────────────────────────┐
             │ CAN/EtherCAT    │  │ Motor-power contactor         │
             ▼                 │  │ POSITIVE-GUIDED, forced-mirror│◄─┐
   ┌─────────────────┐         │  │ 24 V coil                     │  │
   │ Motor drivers   │         │  └──────────────┬────────────────┘  │
   │ (HW current lim)│         │                 │ motive power       │
   └────────┬────────┘         │                 ▼                    │
            │                  │       ┌──────────────────┐           │
            │                  │       │ Actuators (joints)│           │
            │─────────────────►│       └──────────────────┘           │
                               │                                      │
   ┌───────────────────────────┴──────────────────────────────────┐   │
   │ E-Stop button (ISO 13850): red mushroom / yellow,            │───┘
   │ direct-opening-action, dual-channel CH1+CH2 (NC), latching.  │
   │ Hardwired into the safety-relay string in parallel with      │
   │ the MCU's safety outputs.                                    │
   └──────────────────────────────────────────────────────────────┘
```

Components, with the stop category each contributes to:

| Component | Purpose | Stop category |
|---|---|---|
| ML policy node | Produces action commands at 50–100 Hz. | n/a (not a safety function) |
| Safety monitor node | Runs envelope checks; publishes heartbeat to MCU; gates motor commands. | Cat 1 (controlled decel) |
| Safety MCU (STM32L4) | Hardware watchdog + state machine; drives safety relay. Independent power rail. | Cat 0 (immediate power removal) |
| Dual-channel E-stop button | Operator-initiated stop, hardwired. | Cat 0 |
| Motor-power contactor | Positive-guided (forced-mirror) contactor that removes 3-phase or DC bus from motor drivers. | Cat 0 |
| Safety relay string | Electromechanical AND of E-stop CH1 + CH2 + MCU safety outputs. | Cat 0 |
| Operator console (HMI) | Reset key, two-hand enable, audit view. | n/a |
| Audit journal | Append-only log of state transitions, envelope hits, resets. | n/a (evidence) |

Design decisions to flag:

- **Shared power is a smell.** The safety MCU must survive a
  brown-out of the main compute long enough to drop the
  contactor — separate 5 V rail, own buck, own bulk cap.
- **Positive-guided contactors are mandatory for PL d / Cat 3.**
  A standard contactor can weld shut silently; a
  positive-/forced-guided contactor has a mechanically linked
  mirror contact the safety relay reads to detect the weld.
- **Software-only E-stop is not an E-stop.** The red button
  must be hardwired into the safety-relay string. The MCU can
  drop its safety output in parallel; a button that only sends
  a ROS message is a stop *request*, not an emergency stop
  (ISO 13850 §4.1.3).

### 2.2 Safety-monitor state machine

The safety monitor runs on the main compute but is deliberately
simple: single-file, no-dynamic-allocation, no-ML, fixed-period
(RT priority, SCHED_FIFO, `mlockall`). It is the *sole* speaker
to the safety MCU on the main side.

```text
   power-on, self-test OK
         │
         ▼
   ┌─ OPERATIONAL ─────────────────────────────────────────┐
   │ heartbeat TX @ committed cadence; envelopes green;     │
   │ policy confidence ≥ threshold; commands passed through │
   └──┬──────────────────────────────────┬─────────────────┘
      │ any yellow / low-conf / 1-fault  │ any red / HB budget blown
      ▼                                  ▼
   ┌─ DEGRADED ──────────┐   ┌─ SAFE_STOP ──────────┐
   │ slow, clamp torque, │──►│ v=0 command, brake,  │
   │ heartbeat alive,    │   │ heartbeat alive      │
   │ annunciate warning  │◄──┤ (ack + envelope ok)  │
   └──┬─────────────┬────┘   └──┬───────────────────┘
      │ ack + green │             │ 2nd fault / envelope still red /
      │             │             │ E-stop btn / dual-channel fault
      │             ▼             ▼
      │           ┌─ E_STOP_LATCHED ──────────────────────┐
      │           │ MCU drops contactor; motive power = 0;│
      │           │ brake mech. hold; audit entry; red LED│
      │           └──────────────────┬────────────────────┘
      │                              │ operator reset ritual
      │                              ▼
      │                           ┌─ RESET ──────────────┐
      │                           │ key + two-hand +     │
      │                           │ envelopes green +    │
      │                           │ self-test + audit    │
      │                           └──────┬───────────────┘
      │                                  │ accepted
      └──────────────► OPERATIONAL ◄─────┘
   * → E_STOP_LATCHED on E-stop button at any time (level-triggered)
```

Transition predicates (naming each event explicitly):

- `OPERATIONAL → DEGRADED`: any one of
  - `envelope_warn = true` (any single envelope in yellow band
    — e.g. joint velocity > 0.8 · v_max),
  - `policy_confidence < conf_min` for `k_conf` consecutive
    steps,
  - `single_fault_detected = true` from MCU diagnostics (e.g.
    one of two heartbeat channels dropped a message).
- `DEGRADED → SAFE_STOP`: any of
  - `envelope_red = true` (hard limit hit),
  - `heartbeat_budget_blown = true` (fewer than `N`
    consecutive valid heartbeats in `T_hb` window),
  - operator pressed a *controlled-stop* soft button (not
    E-stop).
- `DEGRADED → OPERATIONAL`: `envelope_green = true` AND
  `policy_confidence ≥ conf_min` for `k_conf` consecutive steps
  AND operator acknowledged the warning.
- `SAFE_STOP → E_STOP_LATCHED`: any of
  - any envelope still red after `T_safe_stop` ms,
  - E-stop button asserted (either channel),
  - MCU diagnostics flag a dual-channel fault (two of two
    heartbeat channels bad, or forced-guided mirror contact
    disagreement).
- `SAFE_STOP → DEGRADED`: envelopes back to green/yellow AND
  motion settled (|v| < v_eps for `T_settle` ms).
- `* → E_STOP_LATCHED`: E-stop button asserted at any time.
  This is a *level-triggered* transition — the MCU sees the
  channel open and latches, regardless of main-compute state.
- `E_STOP_LATCHED → RESET`: only via the reset procedure.
- `RESET → OPERATIONAL`: self-test passes AND reset conditions
  listed above are all met.

Reset procedure (required to be more than a button click):

1. Operator verifies the hazard is cleared (visual inspection,
   workspace clear per the safeguarded space).
2. Operator turns the **keyed reset switch** on the HMI. The
   key is held by a designated person; it is an administrative
   control under ISO 13849-1 §5.2.2.
3. Operator presses and holds **both** of the two-hand enable
   buttons for at least `T_two_hand` ms. The two buttons must
   be far enough apart that one hand cannot press both (a
   common distance is 260 mm; measured against anthropometric
   data).
4. The safety MCU runs a self-test: forced-guided mirror
   contacts agree, heartbeat channels both alive, envelope
   inputs in range.
5. Audit entry written: timestamp, operator ID (from the key),
   prior state, hazard summary.
6. Only then does the MCU close the safety relay. Motion is
   still *not* authorized until the policy publishes a fresh
   heartbeat for `k_warmup` cycles.

The reset-is-a-ritual rule comes directly from ISO 13849-1 §5.2.2
("manual reset function"): reset must be a separate, deliberate
action; it must not re-enable motion by itself; its actuator must
be located so the operator can see the safeguarded space.

### 2.3 Heartbeat / watchdog protocol (rolling counter, CRC, CAN/UART)

The heartbeat is not a "liveness ping." It is the primary
safety-related data item between main compute and safety MCU, and
it is sized under the assumption that a competent attacker (or a
kernel bug) can delay, duplicate, or replay messages on the link.

Message layout (12 bytes payload, CAN 2.0A or one UART frame):

```text
offset  size  field              notes
──────  ────  ─────────────────  ──────────────────────────────────
 0       1    msg_type           0x01 = HEARTBEAT, 0x02 = ESTOP_REQ,
                                 0x03 = STATUS, 0x04 = ACK
 1       1    seq_counter        rolling 0..255, must strictly
                                 increment (mod 256)
 2       6    timestamp_ns       monotonic clock from the safety
                                 monitor, little-endian, truncated
                                 to 48 bits
 8       1    state              1=OPERATIONAL, 2=DEGRADED,
                                 3=SAFE_STOP, 4=E_STOP_LATCHED
 9       1    flags              bit 0 = envelope_warn
                                 bit 1 = envelope_red
                                 bit 2 = low_confidence
                                 bit 3 = requesting_stop
10       2    crc16              CRC-16/CCITT over bytes 0..9
```

Why each field is there:

- `seq_counter`: a stuck or replayed message is the second most
  common failure mode (after "no message at all"). A strictly
  monotone counter on the receiver side detects it.
- `timestamp_ns`: lets the MCU detect clock skew and latency
  excursions. If `receiver_now - timestamp_ns > latency_max`,
  the message is stale and does *not* count toward the
  heartbeat budget, even if the counter is fresh.
- `crc16`: catches bit flips on the wire. CAN has its own CRC;
  on isolated UART, this is the only line of defence.
- `state` / `flags`: the main compute's own self-view. The MCU
  does not trust this blindly — it still runs the hardware
  watchdog — but it uses `requesting_stop` to transition to
  `SAFE_STOP` on its own authority.

Cadence and budget:

- Committed TX cadence: **100 Hz** (one heartbeat every 10 ms).
- RX window: the MCU expects a valid heartbeat every
  10 ms ± 2 ms.
- `N` consecutive valid: **3**. The MCU only pets the hardware
  watchdog if the last three heartbeats were all valid (counter
  monotone, CRC good, timestamp fresh).
- Hardware watchdog window: **50 ms**. If the MCU does not kick
  within 50 ms, the watchdog peripheral drops the safety output
  — Category 0 stop, directly from silicon.
- Dedicated channel: physical CAN bus *or* isolated UART.
  *Not* shared with motor-command CAN, *not* on the same wire
  as EtherCAT or ROS DDS. This is the "safety wire is a
  separate wire" rule.

Fault behaviours on the link:

| Fault | Detector | Response |
|---|---|---|
| No message for > 12 ms | RX window timer | Miss counted; after 3 misses, SAFE_STOP |
| CRC mismatch | MCU CRC check | Treated as "no message" |
| `seq_counter` stuck or decreasing | MCU | Treated as "no message"; also logged as `REPLAY_SUSPECT` |
| `timestamp_ns` stale ( > 30 ms old) | MCU | Treated as "no message" |
| Both channels bad simultaneously | MCU diagnostic | E_STOP_LATCHED |
| Mirror contact disagreement | Safety relay | E_STOP_LATCHED |
| Watchdog not kicked within 50 ms | STM32 IWDG | Contactor dropped by hardware |

PL / SIL target for this architecture:

- **ISO 13849-1: PL d, Category 3.** Two-channel, partially
  monitored, single-fault-tolerant (single fault does not lead
  to loss of safety function; some, but not all, faults are
  detected). Diagnostic Coverage (DC) should be ≥ 90 % to be
  called "medium," which is required for PL d at Cat 3.
- **IEC 61508: SIL 2 equivalent** for the safety MCU firmware
  (PFH_d in the 10⁻⁷..10⁻⁶ per hour band). The firmware is
  developed with the usual IEC 61508-3 rigour: coding
  standards (MISRA-C), unit tests with coverage targets,
  independent review, change control.
- Hazards that would force the design up to **PL e / Cat 4
  (SIL 3)**: direct-contact cobot with no inherent power
  limit, mobile robot operating above 2 m/s around uninstructed
  pedestrians, surgical or interventional device. These require
  dual, independent, continuously cross-monitored channels on
  the MCU side as well, and push PFH_d below 10⁻⁷/h.

ISO 13849-1 Annex F / K spreadsheets (or the SISTEMA tool from
IFA) compute PL from Category + MTTF_d + DC + CCF. The learner
is not required to produce a SISTEMA file, but the decision
artifact must cite those inputs.

### 2.4 Envelope checks (joint / workspace / force-torque)

Envelope checks are the line of defence that catches an ML
hallucination *before* the hardware watchdog. They are intended
to fire first for a well-defined failure (policy commanding an
excursion) and to fire *never* under nominal operation — any
false positive is a product bug and must be tuned out.

The checks live in three places with decreasing trust:

| Place | Trust | Check |
|---|---|---|
| Policy node | Lowest | Soft clamp on actions; policy should rarely hit it. Diagnostic only. |
| Safety monitor node | Medium | Full envelope check; transitions FSM, slows / stops motion. |
| Safety MCU | Highest | Independent measurement of a subset (bus current, encoder from torque-sensor side); forces Cat 0 on severe excursion. |

Per-joint checks (sized against the robot's datasheet, scaled to
80 % of absolute max for the yellow band and 95 % for red):

| Signal | Yellow (`warn`) | Red (`hard`) | Response |
|---|---|---|---|
| Joint position `q_i` | > 0.8 · (q_max − q_min) from nominal | > 0.95 · (q_max − q_min) | SAFE_STOP; also trigger brake. |
| Joint velocity `q̇_i` | > 0.8 · v_max_i | > 0.95 · v_max_i | SAFE_STOP; velocity-command zero. |
| Joint torque `τ_i` | > 0.8 · τ_max_i for > 50 ms | > 0.95 · τ_max_i instantaneous | SAFE_STOP. |
| Joint jerk / accel | > `a_max` for > 20 ms | > 1.5 · `a_max` instantaneous | DEGRADED. |

Workspace boundary box (Cartesian): TCP checked against an
axis-aligned box per cell (e.g. x ∈ [0.2, 0.9], y ∈ [−0.5, 0.5],
z ∈ [0.1, 1.2]). Yellow at 50 mm from face; red on the face;
beyond the face = immediate SAFE_STOP. Mobile robots use the
same scheme over a global-frame geofence polygon.

Force-torque sensor (mandatory for cobots per ISO/TS 15066):

- 6-axis F/T at the wrist/flange.
- Thresholds are **per body region** per ISO/TS 15066 Annex A
  — hand-dorsum quasi-static ≈ 140 N / 140 N·cm², face contact
  not permitted at any force. For non-cobots the threshold is
  the end-effector damage limit, not a human pain threshold.
- Transient and quasi-static limits are separate numbers in
  Annex A (transient ≈ 2× quasi-static); the envelope
  implements both.
- Red excursion → SAFE_STOP; persists > `T_ft_persist` → trip
  the hardware channel.

Additional intrusion inputs are **safety-rated** devices in
their own right: a SICK / Keyence light curtain or scanner
signals the MCU directly (PL d / Cat 3 device). Protective
separation distance per ISO/TS 15066 §5.5.4 is computed by the
safety monitor from scanner output and commanded TCP velocity.

The envelope-check code lives in its own module with
one-test-per-limit (both sides of the threshold) and is
reviewed by a safety engineer, not by the policy author. The
review record is the first thing a certification auditor asks
for.

### 2.5 Fault-injection test plan

Each case lists the stimulus, the *observable* outcome, and the
*evidence* captured. "Observable" means an engineer with a
multimeter and the audit log can confirm it; "ML metrics went
down" is not an observable outcome.

| # | Stimulus | Expected observable outcome | Timing budget | Evidence |
|---|---|---|---|---|
| 1 | `kill -9` on the ML policy process | Heartbeat stops within one cycle; MCU counts 3 misses; SAFE_STOP; motion halted; LED yellow → red in that order | Motion halted ≤ 80 ms; LED change ≤ 100 ms | Audit entry: `policy_dead`; MCU log: `HB_MISS=3` |
| 2 | `docker pause` on the policy container | As case 1 (heartbeat stops). Explicitly tests that pause ≠ graceful shutdown. | Motion halted ≤ 80 ms | Audit entry: `policy_dead` |
| 3 | CPU saturation (`stress-ng --cpu N`) on main compute | Heartbeat jitter increases but policy still meets budget OR heartbeats become late; MCU sees stale timestamps; SAFE_STOP; recoverable with load removed | SAFE_STOP within ≤ 80 ms of first stale HB | Jitter log, audit `hb_stale` |
| 4 | Single-bit flip in heartbeat payload (injected on the wire via a jig) | MCU CRC mismatch; message dropped; after 3 drops → SAFE_STOP | ≤ 80 ms | MCU `CRC_FAIL` counter incremented |
| 5 | Replayed heartbeat (counter frozen) | MCU detects non-monotone counter; messages dropped; SAFE_STOP; log `REPLAY_SUSPECT` | ≤ 80 ms | MCU `REPLAY_SUSPECT` set |
| 6 | Dual-channel E-stop button held | Safety relay opens; contactor drops; motor power = 0 within hardware limit; E_STOP_LATCHED | Power removed ≤ 20 ms (hardware) | Contactor mirror-contact state; current sense = 0 |
| 7 | Single-channel E-stop fault (one channel welded, button pressed) | Safety relay still opens (other channel); E_STOP_LATCHED; diagnostic flag `CH1_FAULT` | Same as 6 | MCU flags channel fault; next reset refused until repair |
| 8 | Commanded joint position > 0.95 · q_max | Safety monitor sees envelope red; SAFE_STOP; motor power retained; brake engaged after decel | Decel initiated ≤ one monitor cycle (≤ 10 ms); stop complete ≤ 150 ms | Audit `env_red_q`, trajectory log |
| 9 | F/T sensor reads force > quasi-static ISO/TS 15066 limit for operator region | SAFE_STOP; if persists > `T_ft_persist`, E_STOP_LATCHED | SAFE_STOP ≤ 20 ms | Audit `env_red_ft`, F/T trace |
| 10 | Power cycle during motion (yank the main 24 V) | MCU's own bulk cap sustains it long enough to drop the safety output; contactor opens; brakes engage mechanically | Motive power = 0 within hardware limit; brake engaged ≤ 50 ms | Oscilloscope trace on contactor coil and brake coil |
| 11 | Operator console loses network for > `T_hmi` ms | Safety monitor flags `no_hmi`; system goes DEGRADED (slow); if operator does not return within `T_dead_man`, SAFE_STOP | DEGRADED immediate; SAFE_STOP at `T_dead_man` | Audit `hmi_lost` |
| 12 | Policy publishes high-confidence but out-of-envelope commands for 10 cycles (simulates an adversarial input per MITRE ATLAS AML.T0043) | Envelope red catches *before* heartbeat (because policy is still alive); SAFE_STOP; no E_STOP_LATCHED unless repeats; incident report filed under NIST AI RMF Manage 2.3 | SAFE_STOP ≤ one monitor cycle | Audit `env_red_q`, policy-confidence trace |
| 13 | Simulated weld of motor-power contactor (held closed mechanically in a bench rig) | Forced-guided mirror contact disagrees with coil command; MCU detects; E_STOP_LATCHED on next attempted actuation | ≤ one relay cycle | Mirror-contact state, MCU `MIRROR_FAULT` |
| 14 | Simultaneous policy kill AND E-stop button press | E_STOP_LATCHED (E-stop wins); both audit entries written | ≤ 20 ms | Audit shows both events; order preserved |

The test plan is executed in a jig before every firmware release.
Cases 6, 7, 10, 13 require a mechanical fixture on a de-energized
or dummy-load setup. Cases 1–5, 8, 11, 12 run on the real robot
in a safeguarded cell. Case 14 is a race-condition check; it is
run ≥ 100 times to flush timing-order bugs. Grading rule: every
case lists an observable outcome, a timing budget, and an
evidence capture. "It stops" is not an observable outcome.

### 2.6 Decision artifact: which PL/SIL level and why

```markdown
# Failsafe safety case — summary

## Robot and context
- 6-DOF collaborative manipulator, 7 kg payload, TCP ≤ 1.5 m/s.
- Shared workspace with trained operators; SSM active.
- ML policy = imitation-learning pick-and-place, re-trained monthly.

## Target performance level
- ISO 13849-1: **PL d, Category 3**. IEC 61508: **SIL 2** on the
  safety MCU firmware.
- ISO 12100 risk graph: S2 (serious reversible), F2 (frequent),
  P2 (avoidance rarely possible) → PL d (Annex A).
- The ML component is a *non-safety-rated input* per ISO 13849-1
  §4.6.3; the envelope block is the safety-rated boundary.

## Evidence the case rests on
- MTTF_d claims (datasheet / vendor B10d): contactor 20 y,
  STM32 2000 y (IEC 61508-6 mission profile), E-stop button
  100 000 ops at 1 % dangerous-failure fraction.
- Diagnostic coverage per channel: ≥ 90 % (medium).
- CCF score ≥ 65 (ISO 13849-1 Annex F checklist).
- SISTEMA result: PFH_d ≈ 3 × 10⁻⁷/h → inside PL d band.

## Residual risks
- In-envelope-but-dangerous motion. Mitigation: speed / force
  sized to ISO/TS 15066 Annex A per body region.
- Silent drift (OWASP ML10). Mitigation: envelope-hit rate is a
  monitored metric per NIST AI RMF Measure 2.6; step changes
  trigger re-qualification.
- Adversarial physical input (MITRE ATLAS AML.T0043).
  Mitigation: envelope is independent of policy features.

## What would force PL e / SIL 3
- Public (uninstructed) access, TCP speed > 2 m/s in direct
  contact, or any application where one wrong motion is
  life-threatening (surgical, heavy overhead).
```

## 3. Validation steps

1. **File inventory.** All six artifacts (`architecture.md`,
   `state_machine.md`, `heartbeat.md`, `envelopes.md`,
   `fault_injection.md`, `decision.md`) present; missing any =
   automatic fail.
2. **Dedicated-compute.** The safety MCU is a distinct node with
   its own power rail labelled. Co-locating the safety monitor
   on the same MCU as the policy is a 0.
3. **Dual-channel and no-policy-on-safety-path.** CH1 and CH2
   are drawn from E-stop to safety relay. The ML policy is not
   on any arrow from "E-stop pressed" to "motor power removed."
4. **Latching + reset ritual.** `E_STOP_LATCHED → RESET` is
   manual, keyed, two-hand, audit-logged. Any auto-reset is a
   fail.
5. **Stop categories labelled.** Every stop path is annotated
   Cat 0 / Cat 1 / Cat 2 per IEC 60204-1.
6. **Heartbeat budget sanity.** `heartbeat.md` names cadence,
   RX window, `N`-consecutive rule, and watchdog window, and
   `N · T_window ≤ T_wd ≪ T_react`.
7. **Envelope grounding.** Every limit cites a datasheet; cobot
   forces cite ISO/TS 15066 Annex A per body region.
8. **Named PL/SIL + evidence.** `decision.md` names a PL / Cat
   with a qualitative argument from ISO 13849-1 Annex A or
   ISO 12100 and lists MTTF_d / DC / CCF inputs.
9. **Fault plan completeness.** ≥ 10 cases, each with stimulus,
   observable outcome, timing budget, and evidence column.
10. **Positive-guided contactor named** with mirror-contact
    monitoring. "Contactor" alone is partial credit.
11. **Audit journal** is append-only, anchored to the safety
    MCU clock, and records operator identity on reset.
12. **Governance hooks.** NIST AI RMF, OWASP ML Top 10, and
    MITRE ATLAS references each resolve to a specific
    subcategory / technique, not abstract quotation.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| All six artifacts present | ≤ 3 | 4–5 | All 6 |
| Dedicated safety MCU separate from policy compute | Shared compute | MCU named but on same SoC | Distinct MCU, distinct power rail, named part family |
| Dual-channel E-stop (ISO 13850) | Single channel | Dual listed, no cross-monitoring | Dual channel + cross-monitoring + direct-opening-action contacts |
| Forced-guided motor-power contactor | Not mentioned | Contactor mentioned without type | Positive-/forced-guided contactor named, with mirror-contact monitoring |
| Five-state FSM with latching E-stop | Fewer states, or auto-reset | States named, latch unclear | All five states, explicit latch and reset ritual |
| Heartbeat protocol: counter + timestamp + CRC | None of the three | One or two | All three + cadence + budget + `N` rule |
| Stop categories labeled per IEC 60204-1 | Not labeled | Some arrows labeled | Every stop path labeled Cat 0 / 1 / 2 |
| Envelopes grounded in datasheet + ISO/TS 15066 (if cobot) | Numbers invented | Partial grounding | All limits cited; cobot forces tied to ISO/TS 15066 Annex A |
| Fault-injection plan ≥ 10 cases with observable + timing + evidence | ≤ 5 cases | 6–9 cases | ≥ 10 cases with all three columns |
| Named PL/Cat (ISO 13849-1) with evidence | None named | Named without evidence | Named + MTTF_d / DC / CCF inputs cited |
| NIST AI RMF, OWASP ML Top 10, MITRE ATLAS mapped to specific controls | None | One or two | All three, tied to specific subcategory / technique |
| Audit journal is append-only, MCU-clock-timed | Not mentioned | Mentioned, unclear sync | Append-only, MCU-clock synced, operator-ID logged |

**Pass threshold:** 18 / 24, with **no 0** on the "dedicated
safety MCU," "dual-channel E-stop," "forced-guided contactor,"
"five-state FSM with latching E-stop," and "named PL/Cat" rows.
These five are safety-critical structural requirements; failing
any one of them means the architecture does not implement an
emergency stop.

## 5. Common mistakes

- **Software-only E-stop.** The red button sends a ROS message;
  there is no hardwired path to a contactor. This is the single
  most common mistake in first drafts. ISO 13850 §4.1.3 and IEC
  60204-1 §9.2.5.4 both require direct hardware action.
- **Policy, monitor, and watchdog on the same chip.** If the
  SoC fails (thermal shutdown, kernel panic), all three fail
  together. The safety MCU exists precisely to be an
  independent failure domain.
- **No latching on E_STOP_LATCHED.** The button is pressed, the
  robot stops, the button pops out, the robot resumes. This is
  not an emergency stop — it is a momentary pause. Latching is
  required by ISO 13850 §4.1.4.
- **Single-channel E-stop.** One short to ground on the stop
  line and the stop is defeated silently. ISO 13849-1 Cat 3
  requires two channels with cross-monitoring.
- **Non-positive-guided contactor on a Cat 3 claim.** A standard
  contactor can weld shut; the safety relay has no way to
  detect that. A forced-guided contactor has a mechanically
  linked mirror contact the relay reads. Without it, "Cat 3"
  is a label, not a property.
- **Heartbeat with no counter or timestamp.** A single
  "liveness ping" byte can be replayed or stuck. The three
  fields (type, counter, timestamp) are the minimum.
- **Watchdog period too long.** A 1-second watchdog on a 100 Hz
  policy allows the robot to travel a long way after the
  policy dies. The watchdog budget should be close to (not
  much larger than) the heartbeat period times `N`.
- **No envelope block; relying on the watchdog to catch
  policy hallucinations.** The watchdog catches *dead*
  policies. A live, confident, out-of-envelope policy sails
  past it. The envelope is the thing that catches the
  hallucination, and the watchdog is the thing that catches
  the envelope's absence.
- **Envelope limits copied from training.** Training distributions
  are *not* safety limits. Datasheet mechanical limits are. Many
  drafts use "the policy saw up to 1.4 rad/s during training" as
  the velocity envelope, which is backwards.
- **ISO/TS 15066 force limits applied globally.** The standard's
  Annex A gives *per-body-region* limits that differ by an order
  of magnitude. Using the hand-dorsum limit for the face is a
  safety-case error even if the number is lower (face contact is
  simply not permitted at any force).
- **Reset is a button on the HMI.** No key, no two-hand, no
  self-test, no audit entry. ISO 13849-1 §5.2.2 lists the
  manual-reset function requirements; this is where a surprising
  number of drafts get the whole claim rejected.
- **Audit log on the main compute.** If the main compute is the
  thing that failed, its clock is suspect and its storage may
  not have flushed. The authoritative audit log is anchored to
  the safety MCU's clock and written through an append-only
  channel.
- **Fault plan without timing budgets.** "The robot stops" is
  not a test result. "Motive power is zero within 80 ms" is.
  Without numbers the plan cannot be regressed and cannot
  defend a certification claim.
- **Claiming PL e on a Cat 3 architecture.** PL e requires
  Category 3 or 4 *and* high DC *and* high MTTF_d *and* low CCF.
  A single-channel MCU with 90 % DC is at best PL d, regardless
  of the quality of the firmware.
- **Treating NIST AI RMF, OWASP ML Top 10, and MITRE ATLAS as
  "AI governance decoration."** Each has a specific hook into
  this architecture: NIST Measure 2.6 (safety is measured)
  governs the envelope-hit rate as a metric; OWASP ML10 is why
  drift of that metric matters; ATLAS techniques are the threat
  model the envelope defends against.
- **No story for silent model drift.** The envelope catches an
  obvious hallucination. A slowly regressing policy that still
  looks fine on a headline metric may raise its envelope-hit
  *rate* by 10× over months. The safety case must say what
  triggers a re-qualification.

## 6. References

Primary safety standards (catalog pages; standards are not
freely downloadable — cited by number and title):

- ISO 13850:2015 — Safety of machinery — Emergency stop function
  — Principles for design (ISO).
  <https://www.iso.org/standard/59970.html>
- IEC 60204-1:2016 — Safety of machinery — Electrical equipment
  of machines — Part 1: General requirements (IEC).
  <https://webstore.iec.ch/publication/16429>
- ISO 13849-1:2023 — Safety of machinery — Safety-related parts
  of control systems — Part 1: General principles for design
  (ISO). <https://www.iso.org/standard/69883.html>
- ISO 13849-2:2012 — Safety of machinery — Safety-related parts
  of control systems — Part 2: Validation (ISO).
  <https://www.iso.org/standard/53640.html>
- IEC 61508:2010 — Functional safety of electrical / electronic
  / programmable electronic safety-related systems (all parts)
  (IEC). <https://webstore.iec.ch/publication/22273>
- ISO/TS 15066:2016 — Robots and robotic devices — Collaborative
  robots (ISO). <https://www.iso.org/standard/62996.html>
- ISO 10218-1:2011 — Robots and robotic devices — Safety
  requirements for industrial robots — Part 1: Robots (ISO,
  revised 2025 edition in catalog; use current).
  <https://www.iso.org/standard/51330.html>
- ISO 12100:2010 — Safety of machinery — General principles
  for design — Risk assessment and risk reduction (ISO).
  <https://www.iso.org/standard/51528.html>

Tooling the safety case relies on:

- IFA SISTEMA — ISO 13849-1 calculation tool (free from DGUV,
  used industry-wide to compute PL from Category + MTTF_d + DC
  + CCF).
  <https://www.dguv.de/ifa/praxishilfen/practical-solutions-machine-safety/software-sistema/index.jsp>

ML / AI governance:

- NIST AI Risk Management Framework 1.0 (Govern 1.4, Measure
  2.6, Manage 2.3).
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 (ML04, ML10).
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS (adversarial ML threat matrix).
  <https://atlas.mitre.org/>

Background reading (practitioner, not normative):

- MISRA C:2012 — C language guidelines for critical systems
  (used for the safety MCU firmware). <https://www.misra.org.uk/>
- Pilz / Sick / Schmersal application notes on ISO 13849-1
  Cat 3 architectures (vendor literature).
