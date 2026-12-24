# exercise-01: TensorRT + torch.export Policy Deploy on Jetson — Solution

> Module: `mod-111-deployment-and-robot-safety-engineering`
> Paired learning file: `lessons/mod-111-deployment-and-robot-safety-engineering/exercises/exercise-01-tensorrt-torch-export-policy-deploy-on-jetson.md`
> Exercise type: implementation walkthrough + decision artifact + grading rubric

## 1. Solution overview

The modern production path from a trained PyTorch robot policy to a
Jetson binary has three legs, each with a canonical primary-source
toolchain:

- **`torch.export`** produces a captured, side-effect-free
  `ExportedProgram` saved as a `.pt2` artifact. This is the PyTorch 2
  deployment API that replaces `torch.jit.trace` / `torch.jit.script`
  for new work; the captured graph is the recommended input to
  downstream compilers such as TensorRT.
  See [`torch.export` tutorial](https://pytorch.org/docs/stable/export.html).
- **`torch.onnx.export(..., dynamo=True)`** lowers the exported graph
  to ONNX via the TorchDynamo-based exporter, which consumes an
  `ExportedProgram` directly and preserves the shape and control-flow
  metadata the legacy tracer dropped.
  See [TorchDynamo-based ONNX exporter](https://pytorch.org/docs/stable/onnx_dynamo.html).
- **NVIDIA TensorRT** builds a serialized engine from the ONNX graph
  for a specific GPU SKU + TRT version, with FP16 and INT8 calibration
  options.
  See [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html).

The learner is shipping an actor with the shape conventions of the
upstream RL training recipe for legged locomotion: a 56-D observation
(body velocities, projected gravity, commanded velocity, joint
positions, joint velocities, previous action, adaptation latent), a
12-D joint-space action, and a small temporal encoder (1-D CNN or
GRU) that produces the adaptation latent from an `(H, obs_tail)`
history buffer. The target is NVIDIA Jetson Orin NX (or Orin AGX) on
JetPack 6; the policy must step at 50–100 Hz with worst-case latency
inside one control period and must produce numerically-equivalent
actions to the PyTorch reference on a held-out validation batch.

Deliverables:

1. A **recipe** (`recipe.md`) and `export.py` that walks a `.pt`
   checkpoint through `torch.export` → `.pt2` →
   `torch.onnx.export(..., dynamo=True)` → `.onnx` → `trtexec` →
   `.engine`, with FP32 / FP16 / INT8 variants and a calibration
   manifest.
2. A **container plan** — a `Dockerfile` based on NVIDIA's
   `l4t-jetpack` (or `l4t-pytorch`) for the Jetson target, plus a
   host-side build container matching the on-device TRT version.
   A mismatch between host build and device runtime is the single
   most common deployment failure.
3. A **benchmark + parity script** (`benchmark.py`) that runs
   PyTorch-eager, ONNX Runtime, and TRT on the same validation
   batch and asserts numerical tolerance (≤ 1e-3 for FP32, ≤ 1e-2
   for FP16, task-dependent for INT8) plus an on-device latency
   distribution whose p99 is strictly less than one policy step.
4. A **deployment inference wrapper** (`policy_trt.py`) that loads
   the `.engine`, allocates pinned host buffers and device bindings
   once, drives inference on a dedicated CUDA stream, and exposes
   an `act(obs) -> action` with bounded jitter.
5. A **safety / supply-chain decision artifact** (`decision.md`)
   that names the compiled-engine supply-chain risk (OWASP ML06),
   the model-serving tampering vector (MITRE ATLAS), and the
   deployment-env validity control (NIST AI RMF 2.5 / 2.7), and
   picks FP16 or INT8 with named trade-offs.

The grader cares about five things:

1. **`torch.export` was actually used.** No fallback to
   `torch.jit.trace` or `torch.jit.script`; the `.pt2` artifact must
   exist and must be the input to the ONNX step.
2. **JetPack version alignment is explicit.** The `Dockerfile` names
   the exact JetPack release (e.g. `nvcr.io/nvidia/l4t-jetpack:r36.x`)
   and the engine is built against the same TRT major.minor as the
   device. A TRT engine built for a different TRT version or GPU SKU
   **will not load**; this is documented behaviour. See
   [TensorRT versioning](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#compatibility).
3. **Accuracy parity is measured, not asserted.** The benchmark
   compares PyTorch vs ONNX Runtime vs TRT on a shared batch with
   explicit tolerances per precision mode.
4. **The inference wrapper is zero-allocation on the hot path.**
   Pinned host buffers and device bindings are allocated at engine
   load; `act()` touches only `memcpy_async`, `execute_async_v3`, and
   a stream sync.
5. **The safety discussion is normative, not decorative.** The
   decision artifact cites OWASP, ATLAS, and NIST controls by ID and
   names concrete artifacts that implement them (engine SHA256,
   JetPack pin, calibration manifest).

Normative references (full links in §6): NVIDIA TensorRT Developer
Guide, TensorRT Python API, `trtexec`, JetPack, L4T containers,
PyTorch `torch.export`, PyTorch `torch.onnx` Dynamo exporter, ONNX,
`torch_tensorrt`, OWASP ML Top 10, MITRE ATLAS, NIST AI RMF 1.0.

## 2. Worked answer and implementation

### 2.1 Export recipe (torch.export → ONNX → TensorRT)

The recipe is one file, `export.py`, that is idempotent and
deterministic given the same input checkpoint. Each stage emits a
file whose name includes a SHA256 fingerprint of its input, so the
whole pipeline is content-addressable and auditable.

The *policy module* exported is a thin `nn.Module` wrapper whose
`forward(obs, history) -> action` is the *only* method that gets
captured. All training-only code (reward shaping, value head,
observation normalizer *mutations*, replay buffers) is stripped from
the deployment graph. Observation normalization *statistics* (mean,
std) are baked in as frozen buffers, because a graph that reads
state from a live normalizer object is a supply-chain hazard — the
deployed engine then depends on another artifact that is not pinned.

```python
# export.py — torch.export → ONNX → TRT
import hashlib
import pathlib
import subprocess

import torch
from torch.export import export, Dim

from policy import DeployPolicy  # 56-D obs, 12-D act, GRU/1D-CNN encoder

CKPT = pathlib.Path("artifacts/policy.pt")
OUT = pathlib.Path("artifacts/")
OUT.mkdir(parents=True, exist_ok=True)

def sha(p: pathlib.Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]

# -------- 1. Build the deployment module ----------------------------
policy = DeployPolicy.from_checkpoint(CKPT).eval()
for p in policy.parameters():
    p.requires_grad_(False)

# Example inputs drive the export. For a locomotion policy at a
# fixed control rate, obs is static-shape (1, 56) and the history
# buffer is (1, H, D_enc). We mark only the batch dim as dynamic.
B = Dim("batch", min=1, max=8)
obs = torch.zeros(1, 56)
hist = torch.zeros(1, policy.history_len, policy.enc_input_dim)

# -------- 2. torch.export -> .pt2 -----------------------------------
ep = export(
    policy,
    args=(obs, hist),
    dynamic_shapes={"obs": {0: B}, "history": {0: B}},
)
pt2 = OUT / "policy.pt2"
torch.export.save(ep, pt2)

# -------- 3. ONNX via TorchDynamo exporter --------------------------
onnx_path = OUT / f"policy.{sha(pt2)}.onnx"
torch.onnx.export(
    ep,                       # ExportedProgram, not an nn.Module
    (obs, hist),
    onnx_path.as_posix(),
    dynamo=True,
    input_names=["obs", "history"],
    output_names=["action"],
    opset_version=18,
)

# -------- 4. TensorRT engine via trtexec ---------------------------
engine_fp16 = OUT / f"policy.{sha(onnx_path)}.fp16.engine"
subprocess.check_call([
    "trtexec",
    f"--onnx={onnx_path}",
    f"--saveEngine={engine_fp16}",
    "--fp16",
    "--minShapes=obs:1x56,history:1xHxD",
    "--optShapes=obs:1x56,history:1xHxD",
    "--maxShapes=obs:8x56,history:8xHxD",
    "--useCudaGraph",
    "--noTF32",             # make FP32 fallback deterministic
])
```

Deliberate choices:

- **`torch.export` runs on the deployment module, not the training
  policy.** Value heads, mutating observation normalizers, and
  auxiliary losses must stay out of the engine; `DeployPolicy` is
  the thinnest possible forward.
- **Dynamic shapes are expressed via `Dim`.** The Dynamo exporter
  honours the `ExportedProgram`'s shape constraints and rejects
  inputs that violate them — strictly better than the legacy
  tracer's silent shape-baking.
- **FP32 fallback is forced deterministic (`--noTF32`).** On Ampere
  and later, `trtexec` promotes FP32 matmuls to TF32 by default,
  which breaks bit-exact parity against a CUDA PyTorch run. See
  [TensorRT precision modes](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision).
- **CUDA graphs are enabled.** For a small MLP at 50–100 Hz the
  per-launch kernel overhead dominates over GEMM time.

For INT8, the engine needs a calibration dataset. The calibrator
reads `(obs, history)` tensors saved from a validation rollout in
simulation:

```python
import tensorrt as trt

class Int8Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, batches, cache="calib.cache"):
        super().__init__()
        self.batches = iter(batches)
        self.cache = pathlib.Path(cache)
        self.dev_obs = None
        self.dev_hist = None

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        try:
            obs, hist = next(self.batches)
        except StopIteration:
            return None
        # copy into pre-allocated device buffers, return pointers
        ...
        return [int(self.dev_obs), int(self.dev_hist)]

    def read_calibration_cache(self):
        return self.cache.read_bytes() if self.cache.exists() else None

    def write_calibration_cache(self, data):
        self.cache.write_bytes(data)
```

The calibration manifest (`calib.manifest.json`) records the seed,
the environment distribution, the batch count, and a SHA256 of the
tensor file. **Calibration data is a supply-chain artifact** —
poisoning it produces a quantized engine that misbehaves on
in-distribution inputs (OWASP ML02). The manifest exists so a
reviewer can reproduce the calibrator byte-for-byte.

**When to prefer `torch_tensorrt` over the explicit ONNX path.**
`torch_tensorrt` compiles an `ExportedProgram` directly into a
TensorRT-backed `torch.fx` graph, which is simpler when every op is
supported and the runtime is Python and already loads `torch`. The
explicit ONNX path is preferred when the runtime is a C++ process
linking `libnvinfer` without `libtorch` (common on Jetson), when the
engine must be audited as an opaque binary artifact, or when custom
plugins are easier to express in ONNX. See
[`torch_tensorrt`](https://github.com/pytorch/TensorRT).

### 2.2 Container / JetPack alignment

The JetPack release on the Jetson *is* the ABI contract. CUDA, cuDNN,
and TensorRT are shipped as a bundle by JetPack, and engines are
pinned to a specific TRT major.minor plus GPU SKU; the TensorRT docs
explicitly say engines are **not** portable across TRT versions or
GPU SKUs. See
[TensorRT compatibility](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#compatibility).

The container plan is two images:

- A **build image** on x86_64 (host), matching the Jetson JetPack's
  TRT major.minor, used for CI and for ONNX → engine builds.
  NVIDIA publishes `nvcr.io/nvidia/tensorrt` images with pinned
  versions.
- A **device image** on `linux/arm64` based on `l4t-jetpack` (or
  `l4t-pytorch` if PyTorch is needed on-device for parity checks),
  carrying the exact CUDA / cuDNN / TRT from that JetPack.

```dockerfile
# Dockerfile.jetson — runtime image on Jetson Orin
ARG L4T_TAG=r36.4.0
FROM nvcr.io/nvidia/l4t-jetpack:${L4T_TAG}

# Runtime deps only; no build-essential, no nvcc on-device.
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-numpy \
        libnvinfer-dev libnvinfer-plugin-dev \
    && rm -rf /var/lib/apt/lists/*

# Pinned to the TRT major.minor that ships with this L4T tag.
# No pip install of tensorrt — use the L4T system package.
RUN python3 -m pip install --no-cache-dir \
        "pycuda==2024.1" \
        "onnxruntime==1.19.*"   # optional, parity-check only

WORKDIR /opt/policy
COPY policy_trt.py benchmark.py ./
# Engine and calibration cache are mounted read-only at runtime,
# not baked, so we can rotate them without rebuilding the image.
ENTRYPOINT ["python3", "-m", "policy_trt"]
```

Three rules:

1. **Never `pip install tensorrt` on Jetson.** The `tensorrt` Python
   bindings must come from the JetPack-shipped `python3-libnvinfer`
   so the loaded shared library matches the kernel / driver stack.
   The pip wheel targets x86_64 and installs a mismatched library.
2. **Pin the base image tag.** `l4t-jetpack:r36.4.0` is pinned;
   `:latest` is not. The release tag is the single source of truth
   for the TRT ABI. See [JetPack release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/index.html).
3. **Engine ships as a separate artifact, not inside the image.**
   The image is a runtime (code + system libs); engine, calibration
   cache, and checksum are mounted at startup. This decouples CVE
   patch cadence from model update cadence and keeps the compiled
   artifact content-addressable.

The host container cross-builds the engine with `trtexec` against a
TRT version matched to the device; `sha256(engine)` is recorded in a
manifest alongside the `.onnx` and `.pt2` SHAs and the JetPack tag.
The on-robot runtime verifies that manifest before loading.

### 2.3 Accuracy-parity and latency benchmark

The benchmark asserts two things on the same validation batch:

- **Numerical parity** across PyTorch-eager, ONNX Runtime, and
  TensorRT, at a tolerance chosen by precision mode.
- **Latency distribution** on the Jetson, with a p99 budget of one
  policy step. For a 50 Hz controller that is 20 ms; for 100 Hz it
  is 10 ms. The *reported* numbers must come from the device, not
  the host — dev-machine latency is not evidence.

```python
# benchmark.py — parity + latency on-device
import json
import time
import numpy as np
import torch
import onnxruntime as ort
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401

VAL = np.load("artifacts/val_batch.npz")  # obs: (N, 56), history: (N, H, D)
OBS = VAL["obs"].astype(np.float32)
HIST = VAL["history"].astype(np.float32)

# --- 1. PyTorch-eager reference --------------------------------------
policy = torch.load("artifacts/policy.pt", map_location="cuda").eval()
with torch.inference_mode():
    a_pt = policy(torch.from_numpy(OBS).cuda(),
                  torch.from_numpy(HIST).cuda()).cpu().numpy()

# --- 2. ONNX Runtime -------------------------------------------------
sess = ort.InferenceSession("artifacts/policy.onnx",
                            providers=["CUDAExecutionProvider"])
a_ort = sess.run(["action"], {"obs": OBS, "history": HIST})[0]

# --- 3. TensorRT -----------------------------------------------------
logger = trt.Logger(trt.Logger.WARNING)
with open("artifacts/policy.fp16.engine", "rb") as f, \
     trt.Runtime(logger) as rt:
    engine = rt.deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()

# Allocate device buffers
d_obs  = cuda.mem_alloc(OBS.nbytes)
d_hist = cuda.mem_alloc(HIST.nbytes)
d_act  = cuda.mem_alloc(OBS.shape[0] * 12 * 4)  # 12-D float32 action
cuda.memcpy_htod(d_obs, OBS)
cuda.memcpy_htod(d_hist, HIST)

for name, ptr in (("obs", d_obs), ("history", d_hist), ("action", d_act)):
    ctx.set_tensor_address(name, int(ptr))
ctx.set_input_shape("obs", OBS.shape)
ctx.set_input_shape("history", HIST.shape)

stream = cuda.Stream()
ctx.execute_async_v3(stream.handle)
a_trt = np.empty((OBS.shape[0], 12), dtype=np.float32)
cuda.memcpy_dtoh_async(a_trt, d_act, stream)
stream.synchronize()

# --- 4. Parity assertions -------------------------------------------
def check(name, ref, got, atol):
    diff = np.abs(ref - got).max()
    assert diff <= atol, f"{name} drift {diff:.2e} > {atol:.0e}"

check("ort_vs_pt_fp32", a_pt, a_ort, atol=1e-3)
check("trt_vs_pt_fp16", a_pt, a_trt, atol=1e-2)

# --- 5. Latency distribution ----------------------------------------
N = 2000
# Warmup
for _ in range(50):
    ctx.execute_async_v3(stream.handle)
stream.synchronize()
# Single-sample timing — this is what the controller sees
ctx.set_input_shape("obs", (1, 56))
ctx.set_input_shape("history", (1, HIST.shape[1], HIST.shape[2]))
times_ms = []
for _ in range(N):
    t0 = time.perf_counter_ns()
    ctx.execute_async_v3(stream.handle)
    stream.synchronize()
    times_ms.append((time.perf_counter_ns() - t0) / 1e6)
p50, p99 = np.percentile(times_ms, [50, 99])
budget_ms = 1000.0 / 100.0  # 100 Hz target
assert p99 < budget_ms, f"p99 {p99:.3f} ms exceeds {budget_ms} ms budget"

json.dump(
    {"p50_ms": p50, "p99_ms": p99, "budget_ms": budget_ms, "n": N},
    open("artifacts/latency.json", "w"),
    indent=2,
)
```

Three things to flag: **tolerance budgets are modal** (FP32 ORT vs
FP32 PyTorch ≤ 1e-3; FP16 TRT vs FP32 PyTorch ≤ 1e-2; INT8 requires
a *behavioural* parity check, not just elementwise drift);
**latency is measured single-sample** with warmup (CUDA init, graph
capture, first-execute JIT) since batching is misleading for a
control policy; and **p99 is the target, not the mean** — concrete
numbers are platform-specific and must be measured and reported on
the actual device, not estimated from desktop GPU figures.

### 2.4 Deployment inference wrapper

`policy_trt.py` is the file the on-robot process imports. It is
zero-allocation on the hot path — every host buffer is pinned at
construction, every device binding is set once, the CUDA stream is
reused forever, and `act()` touches only async memcpy + async
execute + stream wait.

```python
# policy_trt.py
import hashlib
import json
import pathlib

import numpy as np
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401
import tensorrt as trt

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class TRTPolicy:
    def __init__(self, engine_path: str, manifest_path: str,
                 obs_dim: int = 56, act_dim: int = 12,
                 history_len: int = 50, enc_dim: int = 45):
        engine_path = pathlib.Path(engine_path)
        manifest = json.loads(pathlib.Path(manifest_path).read_text())
        # Pin: the manifest is what proves this engine matches the policy
        # SHA that was signed off. Reject on mismatch.
        got = hashlib.sha256(engine_path.read_bytes()).hexdigest()
        if got != manifest["engine_sha256"]:
            raise RuntimeError("engine SHA mismatch vs manifest")

        with trt.Runtime(TRT_LOGGER) as rt_:
            self.engine = rt_.deserialize_cuda_engine(engine_path.read_bytes())
        self.ctx = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        # Fixed shape: controller uses batch 1 per step.
        self.obs_shape = (1, obs_dim)
        self.hist_shape = (1, history_len, enc_dim)
        self.act_shape = (1, act_dim)
        self.ctx.set_input_shape("obs", self.obs_shape)
        self.ctx.set_input_shape("history", self.hist_shape)

        # Pinned host buffers (page-locked -> async DMA eligible)
        self.h_obs = cuda.pagelocked_empty(self.obs_shape, dtype=np.float32)
        self.h_hist = cuda.pagelocked_empty(self.hist_shape, dtype=np.float32)
        self.h_act = cuda.pagelocked_empty(self.act_shape, dtype=np.float32)

        # Device bindings: allocate once, bind once, never rebind.
        self.d_obs = cuda.mem_alloc(self.h_obs.nbytes)
        self.d_hist = cuda.mem_alloc(self.h_hist.nbytes)
        self.d_act = cuda.mem_alloc(self.h_act.nbytes)
        self.ctx.set_tensor_address("obs", int(self.d_obs))
        self.ctx.set_tensor_address("history", int(self.d_hist))
        self.ctx.set_tensor_address("action", int(self.d_act))

        # Warm up: first execute is slower (lazy kernel init).
        for _ in range(16):
            self.ctx.execute_async_v3(self.stream.handle)
        self.stream.synchronize()

    def act(self, obs: np.ndarray, history: np.ndarray) -> np.ndarray:
        # Fill pinned buffers in place — no reallocation.
        np.copyto(self.h_obs, obs.reshape(self.obs_shape))
        np.copyto(self.h_hist, history.reshape(self.hist_shape))
        cuda.memcpy_htod_async(self.d_obs, self.h_obs, self.stream)
        cuda.memcpy_htod_async(self.d_hist, self.h_hist, self.stream)
        self.ctx.execute_async_v3(self.stream.handle)
        cuda.memcpy_dtoh_async(self.h_act, self.d_act, self.stream)
        self.stream.synchronize()
        return np.array(self.h_act[0], copy=True)
```

Review notes:

- **Manifest verification is the constructor's first step.** The
  engine file is content-addressed against the signed manifest;
  mismatch refuses load. This is the MITRE ATLAS "model serving
  tampering" control — a swapped engine (insider threat, rootkit,
  buggy update) is caught before the robot moves.
- **Pinned host memory.** `pagelocked_empty` enables async DMA;
  `np.empty` forces a synchronous staging copy in the driver.
- **`execute_async_v3` with a dedicated stream.** TRT 10 uses
  `set_tensor_address` + `execute_async_v3`; the older
  `execute_v2(bindings=[...])` is deprecated. See
  [IExecutionContext](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/ExecutionContext.html).
- **`stream.synchronize()` at the end of `act()`**, not a deferred
  event. The controller needs the action now; there is no outer
  loop body to overlap with.
- **Batch size pinned to 1 in production.** The dynamic-batch option
  exists for the benchmark, not for the controller.

If the policy shares the GPU with a vision model, bind each to its
own `cudaStream_t` and `IExecutionContext`, and avoid holding the
Python GIL across stream sync.

### 2.5 Decision artifact: FP16 vs INT8 vs FP32 for a safety-relevant policy

```markdown
# Deployment precision — FP16 vs INT8 vs FP32

## Context
- Policy: 56-D obs, 12-D act, GRU encoder.
- Target: Jetson Orin NX, JetPack 6 (TRT 10.x).
- Control rate: 100 Hz; p99 budget 10 ms end-to-end.
- Safety classification: policy outputs pass through a hand-written
  torque / rate limiter before the motor driver. The limiter is the
  safety-relevant barrier; any output inside its envelope is safe.

## Options

### FP32
Pros: bit-exact against the training reference (modulo TF32);
simplest audit story.
Cons: no Jetson tensor-core path; highest p99.

### FP16
Pros: tensor-core path on Orin; parity tolerance ≤ 1e-2 against
FP32 is routinely achievable for a small policy without re-training.
Cons: numerically distinct from the training graph; closed-loop
behaviour must be re-validated in sim (NIST AI RMF Measure 2.5:
test-environment validity for the *deployed* precision mode).

### INT8
Pros: throughput and memory-bandwidth gains; valuable when the GPU
is shared with a vision backbone.
Cons:
- Needs a calibration set — a data-supply artifact (OWASP ML02);
  poisoning it produces a quantized engine that misbehaves on
  in-distribution inputs.
- Quantization-aware training is strongly preferred over PTQ when
  small output drift changes contact dynamics. See
  [TensorRT INT8 calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#enable_int8_c).
- Behavioural parity (closed-loop sim reward) must be reported,
  not just elementwise action drift.

## Decision
Ship **FP16** initially. INT8 is a Phase-2 optimization, blocked on
(a) an audited calibration manifest, (b) a closed-loop
behavioural-parity gate, and (c) a torque-limiter regression suite
that catches quantization-induced excursions.

## Named risks (controls)
- **OWASP ML06 (AI supply chain).** The engine is a compiled
  artifact pinned to GPU SKU + TRT version + JetPack release.
  Treat as any binary artifact: signed manifest, SHA256 pinning,
  build provenance.
- **OWASP ML02 (data poisoning).** Applies to INT8 calibration
  data; manifest records seed, distribution, and tensor-file SHA.
- **MITRE ATLAS — model serving tampering.** Runtime wrapper
  rejects engines whose SHA does not match the signed manifest.
- **NIST AI RMF Measure 2.5 / 2.7.** Deployed precision changes
  the operating envelope; test-environment validity must be
  re-established for every precision mode shipped.
```

## 3. Validation steps

1. **Artifact inventory.** `ls artifacts/` contains `policy.pt2`,
   `policy.<sha>.onnx`, `policy.<sha>.fp16.engine`,
   `calib.manifest.json`, `manifest.json`. Missing file = fail.
2. **`torch.export` was used.** Grep for `torch.jit.trace` /
   `torch.jit.script`; any hit is a fail.
3. **ONNX exporter is the Dynamo backend.** `export.py` passes
   `dynamo=True` and consumes an `ExportedProgram`.
4. **JetPack tag is pinned.** Concrete `L4T_TAG` (e.g. `r36.4.0`);
   host-build TRT version matches the L4T release.
5. **Parity check passes for FP32 and FP16.** `benchmark.py` runs
   to completion; asserts hold; `latency.json` reports p50, p99,
   budget.
6. **Latency measured on the Jetson.** JSON names host (e.g.
   `jetson-orin-nx`) and JetPack tag. Desktop GPU numbers rejected.
7. **Wrapper is zero-allocation on the hot path.** `act()` has no
   `np.empty`, no `mem_alloc`, no `set_input_shape`, no
   `set_tensor_address`.
8. **Manifest verification before engine load.** Wrapper SHAs the
   engine and compares to `manifest.json` *before*
   `deserialize_cuda_engine`. Load-then-check is a TOCTOU fail.
9. **Pinned host buffers** via `pagelocked_empty`.
10. **INT8 calibration provenance.** If INT8 is submitted,
    `calib.manifest.json` names seed, policy checkpoint,
    environment distribution, batch count, and tensor-file SHA.
11. **Decision artifact names controls.** `decision.md` cites
    OWASP ML06 (and ML02 if INT8), MITRE ATLAS, NIST AI RMF
    Measure 2.5 / 2.7, each tied to a concrete artifact.
12. **No `pip install tensorrt` on Jetson.** System `libnvinfer-dev`
    from the JetPack apt repo is the only correct path on-device.

## 4. Rubric

| Criterion | 0 — missing | 1 — partial | 2 — complete |
|---|---|---|---|
| `torch.export` used end-to-end | `jit.trace` / `jit.script` only | Mixed, with `torch.export` secondary | `.pt2` is the sole input to the ONNX step |
| ONNX export uses Dynamo exporter | `dynamo=False` or default legacy | `dynamo=True` but on `nn.Module` | `dynamo=True` on `ExportedProgram`, dynamic shapes via `Dim` |
| TensorRT engine build is scripted | Manual GUI / notebook build | `trtexec` with defaults | `trtexec` with explicit precision flags, min/opt/max shapes, CUDA-graph opt-in |
| JetPack / TRT version alignment | No pinning | Device image pinned, host build not | Both pinned; manifest records the pair |
| Container plan is two-image (host build + device runtime) | Single image | Two images but not version-matched | Two images, version-matched, device image avoids `pip install tensorrt` |
| Parity tests cover PyTorch vs ONNX vs TRT | One pair | Two pairs | All three, with tolerance budgets per precision mode |
| Latency is measured on-device | Desktop-GPU numbers | On-device but mean-only | On-device p50 / p99 with named budget and warmup |
| Inference wrapper is zero-allocation | Allocates in `act()` | Mixed; uses `np.empty` host buffers | Pinned host buffers, pre-bound tensor addresses, reused stream |
| Engine manifest + SHA pinning | None | SHA computed but not verified | SHA verified before `deserialize_cuda_engine`; reject on mismatch |
| Decision artifact names controls | Picks a precision mode without citation | Names one control | Names OWASP ML06 + ML02, MITRE ATLAS, NIST AI RMF 2.5/2.7, each tied to an artifact |
| Only primary-source citations | Blog posts | Mixed | Only NVIDIA / PyTorch / ONNX / OWASP / MITRE / NIST / repo |

**Pass threshold:** 16 / 22, with **no 0** on the "torch.export used
end-to-end," "JetPack / TRT version alignment," "latency measured
on-device," and "engine manifest + SHA pinning" rows. These four are
the non-negotiables: without them the deployed artifact is either
unreproducible, unloadable, unmeasured, or unauthenticated.

## 5. Common mistakes

- **Falling back to `torch.jit.trace`.** It silently bakes example
  shapes and drops Python control flow; `torch.export` is the
  deployment API for new work.
  See [`torch.export`](https://pytorch.org/docs/stable/export.html).
- **Exporting the training module.** It drags in value heads, a
  mutating observation normalizer, and auxiliary heads. Export a
  thin `DeployPolicy` whose forward is `obs, history -> action`.
- **`pip install tensorrt` on Jetson.** The pip wheel shadows the
  JetPack system library and produces cryptic symbol errors. Only
  apt-shipped `libnvinfer*` from the JetPack repo is correct
  on-device.
- **Building the engine on a desktop GPU for a Jetson target.**
  TRT engines are not portable across GPU SKUs or TRT versions.
  See [TensorRT compatibility](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#compatibility).
- **No manifest verification before load.** Loading without
  verifying the engine SHA against a signed manifest is the MITRE
  ATLAS "model serving tampering" attack surface.
- **Reporting latency from a desktop GPU.** Orin NX has a distinct
  memory hierarchy, a smaller tensor-core budget, and a different
  thermal envelope; desktop numbers are not evidence.
- **Mean-only latency reporting.** A control loop misses deadlines
  on the tail; report p99.
- **Allocating in `act()`.** `np.empty`, `mem_alloc`,
  `set_input_shape`, or `set_tensor_address` on the hot path adds
  tens of microseconds of jitter and allocator contention. Allocate
  once at construction.
- **Using `execute_v2(bindings=[...])` instead of
  `execute_async_v3`.** The v2 path is deprecated in TRT 10. See
  [TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/ExecutionContext.html).
- **Running INT8 without a calibration manifest.** Calibration data
  is a supply-chain artifact (OWASP ML02); without a manifest the
  engine is not reproducible and cannot be re-certified when the
  training distribution shifts.
- **Treating FP16 as free.** FP16 changes the numerical envelope;
  parity must be re-validated and closed-loop behaviour re-checked
  in sim (NIST AI RMF Measure 2.5).
- **Baking the engine into the container image.** The image is a
  runtime; the engine is a model artifact. Mixing them couples CVE
  patch cadence to model update cadence. Mount the engine at run.
- **No warmup in the benchmark.** First-execute TRT inference is
  slower due to kernel-selection JIT and CUDA-graph capture; without
  warmup the reported numbers overstate steady-state latency.
- **Ignoring determinism flags.** `--noTF32` keeps the FP32 engine
  bit-identical to a reference CUDA PyTorch run; without it matmuls
  are promoted to TF32 on Ampere+ and parity fails.

## 6. References

- [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [NVIDIA TensorRT Python API](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/index.html)
- [TensorRT `IExecutionContext`](https://docs.nvidia.com/deeplearning/tensorrt/api/python_api/infer/Core/ExecutionContext.html)
- [TensorRT `trtexec`](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#trtexec)
- [TensorRT precision modes and INT8 calibration](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#reduced-precision)
- [TensorRT compatibility and versioning](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html#compatibility)
- [NVIDIA JetPack](https://developer.nvidia.com/embedded/jetpack)
- [NVIDIA JetPack release notes](https://docs.nvidia.com/jetson/jetpack/release-notes/index.html)
- [NVIDIA `l4t-jetpack` container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-jetpack)
- [NVIDIA `l4t-pytorch` container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-pytorch)
- [NVIDIA NGC TensorRT container catalog](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tensorrt)
- [PyTorch `torch.export` tutorial](https://pytorch.org/docs/stable/export.html)
- [PyTorch `torch.export` programming model](https://pytorch.org/docs/stable/export.programming_model.html)
- [PyTorch `torch.onnx` (TorchDynamo exporter)](https://pytorch.org/docs/stable/onnx_dynamo.html)
- [ONNX specification](https://onnx.ai/onnx/)
- [`torch_tensorrt` repository](https://github.com/pytorch/TensorRT)
- [OWASP Machine Learning Security Top 10](https://owasp.org/www-project-machine-learning-security-top-10/)
- [MITRE ATLAS](https://atlas.mitre.org/)
- [NIST AI Risk Management Framework 1.0](https://www.nist.gov/itl/ai-risk-management-framework)
