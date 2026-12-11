# exercise-04: Multi-Modal Fusion — RGB / Depth / IMU / Tactile with Calibration + Sync + Latency Budget — Solution

> Module: `mod-103-robotics-perception-and-state-estimation`
> Paired learning file: `lessons/mod-103-robotics-perception-and-state-estimation/exercises/exercise-04-multi-modal-fusion-rgb-depth-imu-tactile.md`
> Exercise type: design (calibration + sync + latency budget artefacts) with runnable sync-math reference

## 1. Solution overview

The exercise asks for a *production-quality design* for a four-modality
perception front-end — **RGB**, **depth**, **IMU**, **tactile** — that
answers three questions a reviewer must be able to grade:

1. **Calibration.** What is calibrated, against what, how often, with
   what acceptance test?
2. **Time synchronisation.** How are the four streams aligned to a
   common clock, and what residual timing error can the downstream
   consumer assume?
3. **Latency budget.** From sensor exposure start to the moment the
   fused observation reaches the policy, what is each leg's wall time,
   and what happens when any leg misses?

The worked answer below gives:

- A concrete sensor rig specification (the reference rig a reviewer can
  reason about even without hardware).
- A calibration playbook that names the standard open-source tools and
  the specific transform each produces.
- A time-sync protocol with explicit assumptions and a short Python
  reference that implements the common "closest-neighbour in a jitter
  window with hard cutoff" alignment used in most VIO front-ends.
- A latency budget expressed as a table with per-stage p50 / p99
  numbers, plus a degradation policy for when a leg is late or
  missing.
- A rubric and a common-mistakes section covering the failures that
  bite production stacks.

Why these four modalities together: RGB gives dense appearance, depth
gives metric structure at short range, IMU gives high-rate motion
between camera frames, tactile gives *contact* which neither vision nor
IMU can distinguish from near-contact. Any manipulation stack past a
proof-of-concept needs all four or an explicit justification for
dropping one.

## 2. Implementation (worked answer)

### 2.1 Reference sensor rig (freeze this before touching anything else)

| Modality | Example sensor class | Native rate | Native clock | Notes |
|---|---|---|---|---|
| RGB | Global-shutter colour camera (e.g., Basler ace / FLIR Blackfly) | 30 – 90 Hz | PTP-slaved or free-running + hardware trigger | Prefer global shutter for robotics; rolling shutter forces per-row motion compensation |
| Depth | Active stereo or ToF (e.g., Intel RealSense D4xx, Luxonis OAK, Kinect Azure) | 15 – 60 Hz | Device clock | Depth is *always* aligned to one RGB frame — document which |
| IMU | 6-DoF (gyro + accel) at 200 – 1000 Hz (e.g., MPU-9250, Xsens MTi, BMI270) | 200 – 1000 Hz | Device clock, slaved to host at receive time | Must be the highest-rate source; everything else interpolates to it or vice versa |
| Tactile | Capacitive / piezoelectric / vision-based (e.g., GelSight, DIGIT, bus-reader resistive grids) | 30 – 1000 Hz | Driver-provided or host-stamped on arrival | Measurement model is contact force + local shear; *not* a dense image unless vision-based |

Declare, before any code:

- The **body frame** (usually `base_link` or `tool0`).
- The **time reference** (prefer PTP across the harness, fall back to
  a single host wall clock with monotonic boot-time offsets recorded).
- The **transport** (DDS QoS profile for ROS 2 topics, or named shared
  memory for the hot path).

### 2.2 Calibration playbook

Calibration is a stack of transforms. Each is produced by one tool and
has one acceptance test.

| Calibration | Tool (official source) | Produces | Acceptance test |
|---|---|---|---|
| **Intrinsics** (RGB & depth) | `camera_calibration` (ROS 2) or Kalibr | $K$, distortion ($k_1 k_2 p_1 p_2 k_3$ or Kannala-Brandt), per-camera | Reproject checkerboard corners; mean reprojection error < 0.3 px |
| **Depth↔RGB extrinsic + intrinsic** | Vendor tool (Intel RealSense SDK, Azure Kinect SDK) or Kalibr | $T_{RGB \leftarrow D}$, aligned depth | Align a known planar object; depth plane fit residual < 2 mm at 0.5 m |
| **Camera↔IMU extrinsic + time offset** | **Kalibr** (`calibrate_imu_camera`) | $T_{C \leftarrow I}$, $t_d$ (camera-stamp-minus-IMU-stamp), gyro/accel noise densities | Run `allan_variance_ros` → verify white-noise and bias-instability estimates match Kalibr's used values to the same decade |
| **Robot end-effector↔Camera (hand-eye)** | MoveIt 2 hand-eye-calibration or `easy_handeye` | $T_{E \leftarrow C}$ (eye-in-hand) or $T_{B \leftarrow C}$ (eye-to-hand) | Move to 10 known poses; back-project a marker and check pixel error < 5 px at 0.5 m |
| **Tactile sensor origin + gain** | Vendor + task-specific contact rig | $T_{E \leftarrow T}$, force/torque sensitivity | Press a known mass against a planar surface; measured normal force within 5 % of gravity-expected |

Freeze the transforms into the URDF (or an external TF publisher) and
check them into the repo under a `calibration/` directory with the raw
log, the tool version, and the acceptance-test output. Calibration that
cannot be reproduced on request is not a calibration.

Re-calibration cadence (for the production envelope):

- **Intrinsics**: on new camera, on lens change, on each site
  re-installation. Monthly audit of reprojection error from a fixed
  target.
- **Camera↔IMU**: whenever the rig is reassembled; audit when the
  VIO pose-graph starts showing scale drift.
- **Hand-eye**: on each arm maintenance, including bearing / flange
  swap.
- **Tactile zero/gain**: per power-on (zero) and per task class (gain
  verification against a reference mass).

### 2.3 Time synchronisation

The guarantee the perception front-end owes the policy is:

> For every observation delivered at time $t$ the policy can assume all
> fused modalities refer to the world state between $t - \Delta$ and
> $t$, with $\Delta$ documented.

To meet it, in order of preference:

1. **Hardware triggering.** The RGB camera triggers the depth camera
   (or they share a trigger from the host), and the IMU is sampled
   from the same precision clock (PTP or a dedicated timing device).
   This drives per-frame $\Delta$ to microseconds. The only option
   that is correct when the robot moves fast.
2. **PTP across the DDS fabric.** Every box clocks itself off a
   grandmaster; sensors stamp their samples from their local PTP-slave
   clock. Residual $\Delta$ is sub-millisecond on a quiet LAN; worse
   under load, which is why QoS reservations matter.
3. **Software stamp at receipt + offset estimation.** The IMU is
   relatively high-rate so the host receive-time is close to the
   sensor time. For RGB / depth, software stamping introduces USB
   transport jitter (up to ~20 ms). `message_filters` + a Kalibr-
   estimated time delay $t_d$ is the standard correction.

The reference implementation below is the alignment path used when
option 3 is in play — closest-neighbour-in-window alignment of RGB,
depth, and tactile to IMU timestamps, with a hard cutoff that *drops*
observations rather than extrapolating.

### 2.4 File: `sync_align.py` — runnable reference for the sync math

```python
"""Closest-neighbour multi-modal sync with a hard jitter window.

For each IMU sample at time t_imu, emit a fused observation
    (t_imu, rgb @ t_rgb, depth @ t_depth, tactile @ t_tactile)
only if every modality has a sample within WINDOW_S of t_imu after the
calibration time-offset is applied. Otherwise drop the observation.

This is the standard "ApproximateTime" semantics used in
message_filters, but spelled out so the acceptance test can run
without ROS.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np

WINDOW_S = 0.010        # 10 ms default — tune per rig
DROP_BUDGET = 0.02      # drop at most 2 % of observations; otherwise error


@dataclass
class Stream:
    name: str
    timestamps: np.ndarray            # monotonic, seconds
    offset_s: float = 0.0             # Kalibr time-delay to subtract


def closest_within(stream: Stream, t: float, window: float) -> int | None:
    """Return the index into stream whose (adjusted) timestamp is nearest
    to `t`, or None if no sample is within `window` seconds."""
    ts = stream.timestamps - stream.offset_s
    idx = int(np.searchsorted(ts, t))
    # Compare the candidate and its predecessor; one of them is the closest.
    candidates = []
    if idx < ts.size:
        candidates.append(idx)
    if idx > 0:
        candidates.append(idx - 1)
    best = min(candidates, key=lambda i: abs(ts[i] - t))
    if abs(ts[best] - t) <= window:
        return best
    return None


def align_to_imu(imu: Stream, others: Iterable[Stream],
                 window_s: float = WINDOW_S):
    """Yield (t, {name: idx}) for every imu sample where every other stream
    has a sample within the window. Drop the rest. Yields the fused index
    tuple, not the payloads — the caller decides what to materialise."""
    dropped = 0
    kept = 0
    for i, t in enumerate(imu.timestamps):
        idxs = {}
        ok = True
        for s in others:
            j = closest_within(s, t, window_s)
            if j is None:
                ok = False
                break
            idxs[s.name] = j
        if ok:
            kept += 1
            yield t, {imu.name: i, **idxs}
        else:
            dropped += 1
    total = kept + dropped
    if total == 0:
        raise RuntimeError("No samples in the IMU stream")
    drop_rate = dropped / total
    if drop_rate > DROP_BUDGET:
        raise RuntimeError(
            f"Drop rate {drop_rate:.1%} exceeds budget {DROP_BUDGET:.1%}. "
            f"Check time offsets or widen WINDOW_S. "
            f"dropped={dropped} kept={kept}")
    return kept, dropped


# ---------------------------------------------------------------------------
# Example: synthetic streams with a known 7 ms camera-vs-IMU offset and
# occasional 15 ms USB stalls.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    rng = np.random.default_rng(0)
    t0 = 0.0
    duration = 2.0

    imu_hz = 400
    rgb_hz = 30
    depth_hz = 30
    tactile_hz = 100

    imu = Stream("imu", np.arange(0, duration, 1 / imu_hz))
    rgb = Stream("rgb",
                 np.arange(0, duration, 1 / rgb_hz)
                 + 0.007                             # true 7 ms camera delay
                 + rng.normal(0, 0.0005, int(duration * rgb_hz)),
                 offset_s=0.007)                     # Kalibr estimate
    depth = Stream("depth",
                   np.arange(0, duration, 1 / depth_hz)
                   + 0.007
                   + rng.normal(0, 0.0005, int(duration * depth_hz)),
                   offset_s=0.007)
    tactile = Stream("tactile",
                     np.arange(0, duration, 1 / tactile_hz)
                     + rng.normal(0, 0.0002, int(duration * tactile_hz)))

    # Inject 3 USB stalls on RGB (15 ms late each).
    stall_ids = rng.choice(rgb.timestamps.size, size=3, replace=False)
    rgb.timestamps[stall_ids] += 0.015

    pairs = list(align_to_imu(imu, [rgb, depth, tactile], window_s=0.010))
    print(f"fused observations: {len(pairs)}")
```

### 2.5 Latency budget

A latency budget is a *contract*, not a benchmark. The RMLE owes the
policy a *p99* figure, not a p50 figure.

| Stage | Who runs it | Typical p50 | Typical p99 | Budget (one leg) |
|---|---|---|---|---|
| Sensor exposure + readout | Camera | 5 – 20 ms | 20 – 40 ms | 30 ms |
| Transport (USB/GigE/CSI) | Driver | 1 – 5 ms | 10 – 20 ms | 20 ms |
| Debayer + colour pipeline (RGB) | Camera driver | 2 – 5 ms | 10 ms | 10 ms |
| Depth align to RGB | Device SDK | 2 – 8 ms | 15 ms | 15 ms |
| ROS 2 transport + QoS queueing | DDS | 1 – 3 ms | 10 – 20 ms | 20 ms |
| Sync + rectify + undistort | Front-end node | 2 – 5 ms | 10 ms | 10 ms |
| Model inference (vision) | Front-end node | 5 – 20 ms | 30 – 50 ms | 50 ms |
| Fusion math (filter / factor graph step) | Front-end node | 1 – 5 ms | 10 ms | 10 ms |
| **End-to-end (one frame)** | Pipeline | **25 – 60 ms** | **90 – 150 ms** | **≤ 150 ms** |

Treat the numbers above as *typical ranges* — not guarantees — until
you measure on your rig. Record the actual numbers in your submission.

Degradation policy (document and implement before shipping):

- **One leg late within window.** Do not extrapolate. Drop the
  observation; let the IMU-only propagator carry the state forward.
- **One leg missing for > 100 ms.** Transition the fallback arbiter
  (see mod-101/exercise-02) to the next cautious mode; stop producing
  policy-consumable observations with that modality's bit set.
- **Tactile missing during contact-phase skills.** This is a *hard
  stop*; the policy must transition to a safe pose or a tele-op
  hand-off. Do not silently continue — tactile is the only modality
  that disambiguates near-contact from contact.
- **RGB + depth both missing for > 1 frame.** Promote IMU propagation
  to the pose source; mark the observation stream as *degraded* for
  downstream consumers to see. A VIO back-end can carry on for
  seconds; a VLA policy consuming RGB cannot and must stop.

### 2.6 Interface the consumer sees

The downstream contract is deliberately boring — a single struct per
fused observation, versioned, with a clock and a flags field:

```yaml
observation_v1:
  schema_version: 1
  t_ref_ns: 1735574400123000000       # source clock — same as IMU
  frame:                              # body frame of the pose below
    id: base_link
  pose:                               # from the filter / VIO back-end
    xyz_m: [x, y, z]
    quat_xyzw: [qx, qy, qz, qw]
    cov_6x6: [...]                    # row-major
  modalities:
    rgb:      { present: true, t_ns: ..., seq: ..., stale_ms: 2.1 }
    depth:    { present: true, t_ns: ..., seq: ..., stale_ms: 2.3 }
    imu:      { present: true, t_ns: ..., seq: ..., stale_ms: 0.4 }
    tactile:  { present: true, t_ns: ..., seq: ..., stale_ms: 1.7, contact: true, f_n: 3.4 }
  degraded_flags: []                  # e.g., ["rgb_dropped_frame"]
```

Two non-obvious choices:

- `stale_ms` is per-modality and is the policy's *only* insight into
  how fresh each leg is. Collapsing to one timestamp loses this.
- `degraded_flags` is a list, not a bitmask, so the policy can log
  human-readable degradation causes without maintaining an enum map
  in parallel.

See [exercise-05](../exercise-05-perception-contract-handoff-to-policy-layer)
for the full handoff contract this slots into.

### 2.7 Required artifact: submission package (what to produce)

1. The sensor-rig table filled in for your actual (or chosen) rig.
2. A calibration log directory with: the Kalibr output file(s),
   the Allan-variance plot, the hand-eye calibration log, the tactile
   zero/gain record, each with tool version and raw data.
3. The time-sync protocol you chose (hardware trigger / PTP / software),
   with the measured $\Delta$ window.
4. A latency-budget table measured on-rig for your worst sequence
   (a fast reaching motion, or rapid yaw if mobile).
5. The degradation-policy document (one page, the four cases above
   covered).
6. A short note on *which calibration decays fastest in your field
   deployments* — this is the question safety reviewers ask.

## 3. Validation steps

1. **Calibration reproduces.** Any engineer can re-run `kalibr_calibrate_imu_camera`
   on your logged bag and produce transforms within tolerance of the
   checked-in ones.
2. **Allan-variance sanity.** The IMU parameters Kalibr used match
   `allan_variance_ros`'s empirical estimates within a factor of 2
   (not a decade off).
3. **Sync drop rate.** Run `sync_align.py` on a 60-second logged bag
   with your actual WINDOW_S. Drop rate < 2 %. If it is higher, either
   `offset_s` is wrong or the window is tighter than your jitter.
4. **Latency measurement.** Run a known-exposure LED that blinks on
   software trigger; measure photon-to-observation round-trip with a
   fast photodiode. End-to-end p99 ≤ 150 ms on the reference rig.
5. **Degradation path.** Pull the USB cable on the RGB camera at a
   known time; confirm the observation stream sets
   `modalities.rgb.present = false` within one IMU period and raises
   `degraded_flags = ["rgb_absent"]` within 100 ms.
6. **Tactile liveness.** Press the gripper into a known mass; confirm
   `contact: true` within one tactile period and that the recorded
   normal force matches gravity expectation within 5 %.
7. **Clock skew check.** Compare per-modality `stale_ms` histograms
   over 10 minutes; medians should be close to zero *after* the
   calibration offset is applied. A nonzero median is a stale
   calibration offset.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| Sensor-rig table with rates, clocks, body frame declared | Missing | Partial table, clocks not named | All four modalities with native rates and clock references |
| Calibration playbook names tool and acceptance test per transform | Prose only | Some tools named | Each calibration has tool + transform + acceptance test, with cadence |
| Time-sync protocol stated with rationale | Not stated | Mentioned | One of {hardware trigger, PTP, software + Kalibr $t_d$} chosen with justification |
| Sync drops instead of extrapolating late frames | Extrapolates | Drops without a drop-rate guard | Drops with an explicit `DROP_BUDGET` guard and a diagnostic |
| Latency budget split by stage with p50 **and** p99 | p50 only or missing | p50 and p99 for end-to-end only | Per-stage p50 and p99; end-to-end ≤ 150 ms on reference rig |
| Degradation policy covers the four cases | Absent | Two cases | All four (one leg late, missing > 100 ms, tactile during contact, RGB+depth both missing) |
| Observation-v1 contract named, versioned, with per-modality `stale_ms` | Prose only | Struct given but unversioned | Versioned, per-modality freshness, `degraded_flags` |
| Measured on-rig — not quoted from this document | Quoted only | Half quoted, half measured | All numbers from your own rig or a named public dataset |

**Pass threshold:** 12 / 16 and no 0 on the time-sync, degradation-policy,
or latency-budget rows.

## 5. Common mistakes

- **Leaving the Kalibr time delay on the table.** Off-by-5-ms camera-
  vs-IMU alignment looks fine at rest and silently destroys VIO
  accuracy under fast motion. Always estimate $t_d$ and apply it.
- **Collapsing to a single timestamp per observation.** Downstream
  loses the ability to distinguish "RGB is stale" from "IMU is stale";
  consumers end up forcing the whole pipeline into the slowest
  modality's envelope.
- **Extrapolating late frames.** Any policy that trusts an extrapolated
  observation as if it were measured is one bad gyro bias away from a
  dangerous command. Drop, don't extrapolate.
- **No hard contact handling for tactile.** If tactile drops during a
  contact-phase skill, the policy's model of the world instantly
  diverges from reality. This must be a stop condition, not a log
  line.
- **Latency "budget" that is actually a benchmark.** A table of p50
  numbers tells you nothing about tail behaviour. Budgets must have
  p99 (or p99.9 if the application is safety-critical).
- **Hand-eye calibration that silently decays.** Flange swaps and
  arm maintenance invalidate hand-eye without any obvious signal.
  Record the cadence; audit against a fixed marker rig weekly if the
  robot does maintenance.
- **Treating ApproximateTime filters as "good enough".** The
  `message_filters::ApproximateTime` policy in ROS is a best-effort
  heuristic; it does not enforce a drop budget, does not know about
  your Kalibr offset, and will happily deliver frames that violate
  your window. Use it as an input, verify the output.
- **Ignoring PTP under network load.** PTP accuracy degrades under
  DDS discovery storms and under heavy mesh traffic; measure under
  realistic load, not on a quiet bench.
- **Saving a monolithic calibration YAML instead of per-tool logs.**
  When a reviewer asks "how did you get this transform", a single
  `calibration.yaml` is an answer; the Kalibr log, Allan plot, and
  hand-eye residuals are evidence.

## 6. References

- Furgale, P., Rehder, J., Siegwart, R. "Unified Temporal and Spatial
  Calibration for Multi-Sensor Systems." *IROS 2013*. The paper behind
  Kalibr's joint IMU–camera calibration with time delay.
  <https://doi.org/10.1109/IROS.2013.6696514>
- Kalibr — official source (ETH Zurich ASL).
  <https://github.com/ethz-asl/kalibr>
- `allan_variance_ros` — IMU noise characterisation tool used in the
  playbook above.
  <https://github.com/ori-drs/allan_variance_ros>
- ROS 2 `message_filters` API (ApproximateTime policy).
  <https://docs.ros.org/en/humble/p/message_filters/>
- Intel RealSense SDK 2.0 (vendor source for depth-RGB device-level
  calibration and alignment).
  <https://github.com/IntelRealSense/librealsense>
- GelSight — vision-based tactile sensing reference. The GelSight
  group publishes device plans and a research summary at MIT Media
  Lab / Harvard. Cite the project home page as the practitioner
  reference.
  <https://www.gelsight.com/>
- IEEE 1588 — Precision Time Protocol (standard).
  <https://standards.ieee.org/standard/1588-2019.html>
- NIST, *AI Risk Management Framework (AI RMF 1.0)*. The *Measure*
  function requires versioned, auditable observations; the *Manage*
  function requires documented degradation paths. Both are enforced
  by the `observation_v1` contract and the degradation policy above.
  <https://www.nist.gov/itl/ai-risk-management-framework>
- OWASP Machine Learning Security Top 10 — sensor-spoofing and data
  poisoning are categories a multi-modal front-end must reason about;
  the degraded-flags channel is where such detections surface for the
  policy.
  <https://owasp.org/www-project-machine-learning-security-top-10/>
- MITRE ATLAS — adversarial techniques on perception (e.g., evasion
  via adversarial physical patches) that justify flagging rather than
  silently accepting out-of-distribution observations.
  <https://atlas.mitre.org/>
