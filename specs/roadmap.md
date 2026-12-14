# Neuriplo Roadmap

> Status: living brownfield roadmap, reviewed on 2026-08-29 against the current
> tree, recent history, and open repository work. Priorities after Phase 3 are a
> working sequence and should be confirmed as delivery evidence accumulates.

This roadmap is scoped to the Neuriplo backend-orchestration library. It favors
thin, independently reviewable phases over broad rewrites.

## Status Key

- **Complete** — the intended repository capability has landed; ongoing
  maintenance may remain.
- **Next** — the next phase to specify and implement.
- **Specified** — a dated feature packet exists and validation is defined;
  implementation has not started. A phase in this state is no longer `Planned`
  (its packet exists) but has not displaced whatever is `Next`.
- **Planned** — ordered but not yet specified as a feature packet.
- **Blocked** — cannot proceed without an identified decision or dependency.

## Roadmap Principles

- Preserve the existing public construction contract unless a feature spec
  explicitly approves and validates a migration.
- Treat runtime version changes as compatibility work, not routine bumps.
- Keep backend registration, setup, versions, generated docs, Docker metadata,
  tests, and CI synchronized.
- Make new runtime paths, providers, plugins, decorators, and fallback modes
  opt-in.
- Never silently fall back across devices, providers, backends, or model
  formats.
- Validate one observable slice before expanding scope.

## Phase 0 — Multi-Backend Foundation

OpenCV 5 stabilization (2026-10-26): explicit engine/device policy and dual-version
real-model CI gate complete; both source-build workflow cells pass 80/80 tests.
Validation tracked in
`2026-10-26-opencv5-validation/validation.md`.

**Status: Complete**

The current foundation includes a shared backend interface, runtime registry,
multi-backend builds, dependency-isolated plugins, typed raw outputs, explicit
lifecycle state, quality tooling, generated backend docs, ORT execution-provider
selection, ExecuTorch delegate workflows, and 14 registered backends including
the DALI preprocessing pipeline.

Ongoing defects in this surface are stabilization work and should be handled as
focused fixes rather than reopening this foundation phase.

## Phase 1 — Backend Metadata Consistency

**Status: Next**

Goal: make backend inventory drift fail early without changing runtime behavior.

Scope:

- Compare `docs/backends.yaml`, `cmake/BackendRegistry.cmake`, setup scripts,
  Docker metadata, test directories, and CI backend identifiers.
- Report the precise missing or conflicting property and owning backend.
- Keep non-selected backend dependencies ignored during normal configuration.
- Document the check and run it in the appropriate local and CI gates.

Exit criteria:

- Adding, removing, or renaming a backend cannot leave the maintained
  inventories silently inconsistent.
- The default `NERT` configure/build/test path and generated-doc check stay
  green.

## Phase 2 — Plugin ABI and Loader Hardening

**Status: Implemented, pending [M-1]** — packet at
`specs/2026-09-22-plugin-abi-loader-hardening/`, branch
`feature/plugin-abi-loader-hardening`. Groups 0–4 and 6 landed, and every
automated check in `validation.md` passes with evidence. It moves to
Complete once the documentation walkthrough ([M-1]) has been run by
someone new to the repository. This does not displace Phase 1 as `Next`.

Goal: make runtime-loaded backends predictable under malformed and incompatible
plugin conditions.

Scope:

- Add focused coverage for ABI mismatch, missing symbols, malformed metadata,
  factory and inference errors, and output-release ownership.
- Verify a broken plugin does not destabilize compiled-in backends or other
  plugins.
- Document packaging layout, dependency discovery, compatibility, and one
  deployment example.

Exit criteria:

- Plugin failure and ownership behavior are executable contract tests.
- A consumer can build and load one documented backend plugin without relying
  on unwritten environment behavior.

## Phase 3 — Device and Fallback Contract

**Status: Planned**

Goal: resolve the public design before changing the shared interface.

Scope:

- Inventory device and accelerator semantics for all 14 registered backends:
  ORT providers, OpenVINO devices, LiteRT and ExecuTorch delegates,
  LibTorch/TensorRT/MIGraphX selection, llama.cpp/GGML offload, OpenCV DNN
  targets, TVM targets, TensorFlow placement, Cactus capabilities, and DALI.
- Specify backend-neutral `EngineOptions` fields for device,
  provider/delegate, and fallback policy.
- Define compatibility behavior for the legacy `bool use_gpu` overload.
- Define strict failure, explicit fallback, logging, and test expectations.
- Resolve the open device and fallback questions documented in
  `docs/ORT_EXECUTION_PROVIDERS.md` without adding an unapproved SDK.

Exit criteria:

- A reviewed feature packet fixes the contract, compatibility rules, and proof
  required for implementation.
- No code or new dependency is introduced as part of the design-only phase.

## Phase 4 — Opt-In Device Semantics

**Status: Planned; depends on Phase 3**

Goal: implement the approved device and fallback contract without breaking
existing callers.

Scope:

- Extend `EngineOptions` in small backend-family increments.
- Preserve CPU defaults and the legacy overload.
- Add provider/delegate parsing, unavailable-device errors, explicit fallback,
  and selection logging tests with each increment.
- Keep SDK acquisition and hardware-specific enablement in separately approved
  feature packets.

Exit criteria:

- Existing consumers retain their current behavior.
- Requested placement and actual selection are observable.
- No backend silently moves work to CPU.

Specified slice (2026-11-09): TensorFlow GPU execution in
`specs/2026-11-09-tensorflow-gpu-remote-tpu/`. This honors the existing
`use_gpu` boolean for `LIBTENSORFLOW`; it does not add the Phase 3 device or
provider fields. Remote TPU execution is outside this repository and is
specified in `neuriplo-infer`, `neuriplo-tasks`, and `neuriplo-platform`.

## Phase 5 — Contract Tests and Model Fixtures

**Status: Planned**

Goal: compare shared behavior across backend families while keeping vendor and
hardware constraints explicit.

Scope:

- Separate contract, backend smoke, model-format, device/provider, and
  performance tests.
- Standardize small deterministic classification and object-detection fixtures
  where supported.
- Add quantized fixtures for runtimes that require or materially benefit from
  them.
- Record manual validation for x86_64, ARM64, NVIDIA GPU, AMD ROCm, and
  hardware-only NPU targets.

Exit criteria:

- Every supported backend has at least one deterministic declared smoke path.
- Metadata shapes and types, batching, invalid inputs, unsupported formats, and
  failure behavior have backend-appropriate coverage.
- Hardware-only checks include exact commands and expected results.

## Phase 6 — Consumer and Release Readiness

**Status: Planned**

Goal: make integration and releases repeatable for `neuriplo-infer` and other
consumers.

Scope:

- Document construction, errors, metadata, buffers, batching, lifecycle, and
  thread-safety as the stable consumer contract.
- Add compiled-in and plugin-backed selection examples.
- Define stable, experimental, deprecated, and hardware-only support tiers.
- Add a release checklist covering the backend matrix, generated docs,
  dependency versions, exclusions, migration notes, and rollback information.

Exit criteria:

- Consumers can select a backend and supported device path without relying on
  undocumented behavior.
- A release can move from `develop` to `master` with a recorded validation
  trail and understandable compatibility notes.

## Phase 7 — Stable Consumer C ABI

**Status: Implemented, pending [M-1]–[M-3]** — packet at
`specs/2026-09-25-consumer-c-abi/`, branch `feature/consumer-c-abi`. Groups
0–6 have landed, and every automated check in `validation.md` passes with
recorded evidence. The phase moves to Complete once three manual checks have
run: the documentation walkthrough, the contract read, and the Unity run on
Windows. It was numbered 7 only because it was added after Phases 3–6 were
written. It does not depend on them.

Goal: let any third-party application — C++ or not — run inference through
neuriplo across compiler, standard-library, and language boundaries.

Scope:

- A versioned C ABI, `include/neuriplo/neuriplo_c.h`, in front of the existing
  host: engine lifecycle, metadata, inference with library-owned results,
  status codes with a thread-local error message, a log callback, and a
  documented thread-safety contract.
- A header-only C++ wrapper over it for third-party C++ applications.
- Install rules and a CMake package (`find_package(neuriplo)`) plus pkg-config.
- ABI stability checks (exported symbol list, struct layouts) and consumer
  proofs in C, C++, and Python `ctypes`; C#/Unity documented and checked
  manually.

Exit criteria:

- A plain-C program, a C++ program, and a Python script each run inference
  against an installed neuriplo package with no access to its source tree.
- The existing C++ API and `neuriplo-infer` are unchanged.

## NERT Track

A parallel track, not a renumbering of Phases 1-6. It delivers the `NERT`
backend: a first-party inference runtime implemented in this repository, aimed
at the slot `OPENCV_DNN` occupies today — a small, self-contained engine with no
vendor SDK underneath. Sequencing against Phase 1 is an open decision recorded
in the Phase N0 packet; Phase 1 first is the cheaper order, because `NERT` is
a new inventory entry with no external SDK version or setup script.

The design reference for the track is OpenCV 5's rewritten `dnn` engine — a
typed operation graph with shape inference, dynamic shapes, constant folding,
and fusion. It is read as a reference for how to structure the graph and the
per-shape plan, and nothing more: the track introduces no dependency on it, and
does not change how `OPENCV_DNN` is built or pinned.

### Phase N0 - CPU Reference Spine

- Status: Implemented, merge on hold (YOLO26-nano runs on `NERT`: 6
  confident rows, min IoU 0.999999 vs `ONNX_RUNTIME`; spec
  `specs/2026-10-01-yolo26-native/`, branch `feature/nert`
  draft PR #46 into `develop`; was #39 on `feature/native-engine-cpu-spine`). Vision-op coverage was pulled forward onto
  the branch per the 2026-10-01 maintainer gate.
- Merge gate (maintainer, 2026-10-10): the branch merges into `develop` only
  once `NERT` implements every operator needed by these neuriplo-tasks
  families: YOLO detection (all supported versions, including SiLU,
  HardSwish, LeakyRelu, Clip and pooling variants); ViT classification;
  RT-DETR, D-FINE, DEIM and RF-DETR; ViTPose; Depth Anything V2; VideoMAE,
  ViViT and TimeSformer; segmentation and pose heads; RAFT; OWLv2 and
  Grounding DINO. Gaussian splatting and VLM (llama.cpp) are outside the
  gate. This supersedes the 2026-10-10 hold-lift proposal.
- Gate lifted (maintainer, 2026-10-10, later the same day): NERT moved to its
  own repository, `olibartfast/nert`; `feature/nert` merges into `develop`
  once Neuriplo consumes NERT as a pinned dependency (packet R4), with NERT
  labelled experimental and `DEFAULT_BACKEND` left at `OPENCV_DNN` at that
  point (superseded by Phase N3 on 2026-10-22). RAFT,
  OWLv2 and Grounding DINO coverage continues in the NERT repository. Backlog and
  evidence: `specs/2026-10-10-native-tasks-op-coverage/` (tiers 1-2 of 5 done
  2026-10-10: YOLO families and transformer encoders).
- Outcome: one classification model runs end to end through `NERT` on CPU,
  with outputs matching `ONNX_RUNTIME` on the same file within a recorded
  tolerance.
- Proves: the whole spine — ONNX parsing, graph IR, static shape inference,
  arena planning, sequential execution, and the backend adapter — before any
  accelerated kernel exists, and produces the reference kernels those kernels
  will be validated against.
- Spec: `specs/2026-09-17-native-engine-cpu-spine/`
  Branch: `feature/nert`

### Phase N1 - CUDA Device Layer

- Status: Planned; depends on N0 and on the vendor-kernel decision in
  `specs/tech-stack.md`
- Outcome: the same model and the same graph plan execute on CUDA, matching the
  CPU reference path within tolerance, with device chosen once at load.
- Proves: the device seam from N0 holds without touching the device-agnostic
  core, and the kernel-table abstraction is sufficient.

### Phase N2 - Vision Op Coverage, Dynamic Shapes, and Fusion

- Status: Planned
- Outcome: the op set covers the detection and ViT-based models actually in use;
  dynamic input and output shapes are supported by re-planning per shape behind
  a plan cache; conv-bias-activation fusion lands as a graph pass with measured
  effect.
- Proves: coverage grows by adding kernels and passes rather than by special
  cases in the executor, and that the per-shape planning seam required in N0
  was sufficient. Scope is vision ops, explicitly not all of ONNX.

### Phase N3 - Default Backend Migration

- Status: Implemented (2026-10-22). On `develop`, `DEFAULT_BACKEND` is
  `NERT`: a bare `cmake -S . -B build` configures and builds it (CMake
  FetchContent at `NERT_VERSION`, CMake 3.16+, and
  `-DFETCHCONTENT_SOURCE_DIR_NERT=<path>` for a local checkout). `OPENCV_DNN`
  remains a first-class backend selected explicitly with
  `-DDEFAULT_BACKEND=OPENCV_DNN` and `libopencv-dev`; it is no longer the
  default and is not part of the default build. On `feature/nert`,
  `DEFAULT_BACKEND` was set to `NERT` by packet D2 on 2026-10-10.
- Packet: [`specs/2026-10-22-default-backend-nert/`](2026-10-22-default-backend-nert/requirements.md).
- Outcome: recorded decision, with migration notes, that `NERT` is
  `DEFAULT_BACKEND` for `develop`, while `OPENCV_DNN` stays available through
  explicit selection.
- Proves: nothing technical; it is a compatibility decision and is specified as
  one.

## MIGraphX precompiled `.mxr` loading — specified

**Status: Specified** — packet at
`specs/2026-12-14-migraphx-mxr-loading/`, branch
`feature/migraphx-mxr-loading`. Implementation has not started.

Goal: make the standalone `MIGRAPHX` backend consume compiled `.mxr` programs
only, mirroring TensorRT's `.engine` boundary: ONNX conversion happens
out-of-band with `migraphx-driver`, and loading plus inference never parse ONNX
or compile at startup.

Scope:

- Load target-specific `.mxr` artifacts (`ref` for CPU, `gpu` with offload copy
  for GPU); reject ONNX, uncompiled, corrupt, or wrong-target artifacts without
  fallback or auto-conversion.
- Preserve metadata and output parity, with the artifact's fixed shapes
  authoritative.
- Convert test fixtures out-of-band, keep CPU-only CI usable, and require GPU
  evidence on a ROCm host.
- Update backend inventory, generated docs, the manual model-format table,
  Docker test flow, and changelog.

Exit criteria: MIGraphX tests pass with `.mxr` only; no ONNX parsing remains in
the backend; CPU and GPU validation evidence recorded; docs and inventory agree
on `.mxr`.

## Specification Rule

Create a dated `specs/YYYY-MM-DD-feature-name/` packet for active work that is
multi-phase, changes public behavior or architecture, or has low reversibility.
The packet contains `requirements.md`, `plan.md`, and `validation.md`, with
validation defined before implementation and evidence recorded after execution.
Small contained fixes may use a concise PR-level specification; trivial fixes
need no packet. Do not create speculative packets for inactive roadmap items or
backfill packets for completed work.

_Revision: 2026-10-22 - Phase N3 implemented: develop now defaults to `NERT`
(CMake FetchContent at `NERT_VERSION`, CMake 3.16+), with `OPENCV_DNN`
retained as an explicit `-DDEFAULT_BACKEND=OPENCV_DNN` option and no longer in
the default build. Validation packet:
`specs/2026-10-22-default-backend-nert/`._

_Revision: 2026-10-10 - renamed the first-party backend again, `NEURIPLO_ENGINE`
to `NERT`, Neuriplo Engine Runtime (maintainer decision; packet R2). `NRT` was rejected because it is
already AWS Neuron's runtime (`libnrt`). The engine library (`engine/`,
`neuriplo_engine`) keeps its name._

_Revision: 2026-10-10 - renamed the first-party backend `NATIVE` to
`NEURIPLO_ENGINE` (maintainer decision; packet R1 in
`specs/2026-10-10-native-tasks-op-coverage/`). The dated packets
`2026-09-17-native-engine-cpu-spine` and `2026-10-01-yolo26-native` keep the
old name as history._

_Revision: 2026-09-27 - Phase 7 implemented; Complete pending the manual
checks [M-1]–[M-3]._

_Revision: 2026-09-25 - added Phase 7 (stable consumer C ABI) with its feature
packet._

_Revision: 2026-09-25 - Phase 2 implemented; Complete pending the [M-1]
documentation walkthrough._

_Revision: 2026-09-22 - added the `Specified` status and moved Phase 2 into it
with its feature packet; Phase 1 remains `Next`._

_Revision: 2026-09-17 - added the Native Engine Track (N0-N3) as a parallel
track without renumbering Phases 1-6; named the track's design reference and
moved dynamic shapes into Phase N2 explicitly._

_Revision: 2026-12-14 - specified MIGraphX precompiled `.mxr` loading in
`specs/2026-12-14-migraphx-mxr-loading/` (TensorRT-style `.mxr`-only model
boundary)._

## SDK base consolidation — in validation

The seven-package extension of the LiteRT pilot is consolidated through the
existing ExecuTorch SDK PR, including OpenVINO and GGML. See
[plan](2026-10-28-prebuilt-sdk-images/plan.md) and
[validation](2026-10-28-prebuilt-sdk-images/validation.md). This phase changes
packaging and CI only; it does not close real-model release validation.

## llama.cpp v1.0.0 VLM compatibility — in validation

The v1.0.0 upgrade updates the mtmd input-length contract, SDK setup and link
behavior, and adds strict Gemma 4 real-fixture coverage. The local CPU
integration, backend build, and test suite passed; Brev validation is tracked in
[`2026-11-13-llamacpp-v1-vlm/validation.md`](2026-11-13-llamacpp-v1-vlm/validation.md).

## TensorRT data-dependent outputs — validated on Jetson Orin

LightGlue requires bounded allocation and runtime output shapes. See [validation](2026-11-07-trt-data-dependent-outputs/validation.md).

## LiteRT dynamic XNNPACK — local validation

The maintainer-selected KNOWN-BAD follow-up enables CPU subgraph reshaping
for dynamic EdgeCrafter conversion graphs. See
[validation](2026-11-04-litert-dynamic-xnnpack/validation.md).
No release or pin update is part of this work.

## Blocked OpenCV / ExecuTorch coverage — local validation

OpenCV 5 now binds typed named graph inputs and preserves integer outputs;
RT-DETR and OWLv2 agree with ORT. The tasks-owned RT-DETRv4 export adapter
removes its vector MatMul restriction without changing model I/O.
Pinned ExecuTorch v1.2.0 builds optimized kernels and selects combined
registration for XNNPACK. Real RF-DETR parity passes. See
[OpenCV validation](2026-11-04-opencv-typed-inputs/validation.md) and
[ExecuTorch validation](2026-11-04-executorch-optimized-kernels/validation.md).
Parallel downstream Slurm reruns await restoration of the existing controller.
