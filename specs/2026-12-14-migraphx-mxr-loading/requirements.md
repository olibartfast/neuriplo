# Requirements — MIGraphX precompiled `.mxr` loading

**Date:** 2026-12-14
**Branch:** `feature/migraphx-mxr-loading` from `develop`
**Roadmap:** [`specs/roadmap.md`](../roadmap.md), section "MIGraphX precompiled `.mxr` loading"
**Status:** Specified, not implemented

## Goal

Make the standalone `MIGRAPHX` backend consume precompiled MIGraphX `.mxr`
programs only, matching the TensorRT boundary: conversion from ONNX happens
out-of-band, and loading plus inference never parse ONNX or compile a graph at
startup.

The backend does **not** export `.mxr`. Tests and operators generate the
compiled artifact with MIGraphX tooling before the backend is constructed.

## In Scope

- [R-1] `MIGraphXInfer` loads a precompiled MIGraphX program (`.mxr`, default
  msgpack format) from the supplied model path through MIGraphX's serialized
  program loader. Construction must not call `parse_onnx` or compile a graph.
- [R-2] Passing a non-MIGraphX file (including `.onnx`), a corrupt or truncated
  file, an uncompiled `.mxr`, or an artifact compiled for a different target
  fails with `ModelLoadException`. The message names the path, the expected
  target, and the `.mxr` generation command. There is no ONNX fallback and no
  automatic conversion.
- [R-3] Input and output metadata is derived from the compiled program and
  matches the equivalent ONNX-backed backend for supported models: input names,
  shapes, dtypes, output names (`output_<index>`), output shapes, and dtypes.
  Compiler-internal parameters must not appear as model inputs.
- [R-4] The compiled artifact's fixed shapes are authoritative. The constructor
  keeps the existing `batch_size` and `input_sizes` parameters for API
  compatibility, but they cannot resize or recompile an `.mxr`. Metadata reports
  the artifact's actual batch dimension and shapes; a conflicting request logs a
  warning and does not claim the requested batch. Dynamic input or output shapes
  remain rejected, as they are today.
- [R-5] `use_gpu` selects the expected execution target. A CPU artifact is
  compiled for the `ref` target; a GPU artifact is compiled for the `gpu` target
  with offload copy enabled. The backend never recompiles for the caller or
  silently runs on a different device than requested.
- [R-6] `get_infer_results` evaluates the loaded compiled program with the
  current input validation, byte-count checks, typed `TensorElement` values,
  shape reporting, timing, and inference accounting preserved. Results for the
  existing MIGraphX fixtures and ResNet-18 match the previous ONNX-backed path
  within the recorded tolerance (exact for synthetic integer/float fixtures).
- [R-7] Tests generate `.mxr` fixtures out-of-band from ONNX with
  `migraphx-driver compile`, configured from `MIGRAPHX_ROOT`, and pass only
  `.mxr` paths to the backend. CPU fixtures are usable in CPU-only CI; GPU
  fixtures are generated on a ROCm-capable host. A missing fixture is reported
  as a skip or a failure, never a false green.
- [R-8] A `NEURIPLO_REQUIRE_MIGRAPHX_TESTS` guard, analogous to
  `NEURIPLO_REQUIRE_TENSORRT_TESTS`, makes a hardware campaign fail when its
  required `.mxr` fixtures cannot be generated.
- [R-9] Documentation and inventory agree with the new boundary:
  `docs/backends.yaml`, regenerated `docs/DEPENDENCY_MANAGEMENT.md` sections,
  the manual backend table in `Readme.md`, the hand-written MIGraphX section,
  `CHANGELOG.md`, and the Docker test image all describe `.mxr` as the only
  accepted runtime format and ONNX as a build/test input only.
- [R-10] No public C++ API, consumer C ABI, plugin ABI, backend registry entry,
  `EngineOptions` field, or other backend changes. Callers keep the same
  construction signature; only the accepted model format changes.

## Out of Scope

- Backend-side export or caching (`.onnx` → `.mxr`) at load time. Conversion is
  an explicit operator/test step, as `trtexec` is for TensorRT.
- Keeping a dual ONNX/`.mxr` dispatch path. Removing ONNX loading is the point of
  the change; a compatibility fallback would hide the migration.
- Automatic recompilation for a new batch, input shape, GPU architecture, ROCm
  version, or MIGraphX version.
- JSON-format MIGraphX programs and non-default serialization formats.
- Changing `MIGRAPHX_VERSION`, ROCm pins, setup scripts, or dependency layout.
- New CI GPU infrastructure. GPU evidence comes from an existing ROCm host or
  the documented AMD Developer Cloud procedure.
- Downstream `neuriplo-infer` documentation edits. The ONNX statement in
  `docs/AMDDeveloperCloud.md` is updated in that repository after the backend
  change is pinned; the downstream build is a validation dependency, not a file
  change in this packet.

## Decisions

- [D-1] **`.mxr` only, TensorRT-style boundary.** The maintainer selected
  precompiled-only over dual-format or auto-cache. Rationale: the backend should
  not hide model-format conversion or pay compile cost at startup. This is a
  deliberate public-behavior migration under the mission's compatibility rule,
  not an incidental break.
- [D-2] **Generation is out-of-band.** `migraphx-driver compile` is the MIGraphX
  analogue of `trtexec`; tests invoke it before constructing the backend.
  Rationale: keeps the runtime backend load-only and avoids requiring a GPU or
  build-time compile step for the library itself.
- [D-3] **Target-specific artifacts are explicit.** CPU (`ref`) and GPU (`gpu`,
  offload copy) artifacts are separate. Rationale: a compiled MIGraphX program
  records its target and context; a mismatched artifact must fail instead of
  running on an unexpected device.
- [D-4] **Artifact shapes win over caller overrides.** This mirrors TensorRT's
  static-engine behavior and prevents metadata from advertising a batch the
  compiled graph cannot execute.
- [D-5] **Keep the backend's public signature.** No `EngineOptions` or C ABI
  change; callers that need conversion run the documented tool. This keeps the
  migration scoped to model-format handling.

## Constraints

- C++17, existing `InferenceInterface` lifecycle and exceptions; no new
  dependency. MIGraphX remains at the pinned `2.12.0` / ROCm `6.4.1` toolchain
  for this packet.
- No silent fallback across model formats or devices. A requested accelerator
  must be used or fail clearly, per `specs/tech-stack.md`.
- `.mxr` files are tied to the MIGraphX program file version, runtime version,
  target, and GPU architecture. Incompatible artifacts must produce an
  actionable load error, not a crash or an implicit recompile.
- `REPO_META.yaml` classifies inference-logic changes as requiring explicit
  human review. This packet is that review artifact; implementation still needs
  maintainer approval before merge.

## Dependencies

- MIGraphX `2.12.0` from ROCm `6.4.1`, including `migraphx-driver` at
  `${MIGRAPHX_ROOT}/bin/migraphx-driver` (verified from the pinned ROCm package
  contents).
- Existing MIGraphX test fixtures: `resnet18.onnx` from
  `backends/migraphx/test/export_onnx_classifier.py`, and the synthetic
  contract graphs from `generate_contract_fixtures.py`.
- Existing CI/image flow in `docker/Dockerfile.migraphx` and
  `scripts/ci/backend_matrices.json`.
- AMD GPU host or AMD Developer Cloud instance for GPU-target generation and
  validation, following `neuriplo-infer/docs/AMDDeveloperCloud.md`.

## Context

- Current backend behavior (`backends/migraphx/src/MIGraphXInfer.cpp:46-88`):
  constructs `migraphx::onnx_options`, calls `migraphx::parse_onnx`, captures
  parameters, compiles to `gpu` or `ref`, and builds metadata from the compiled
  program. This packet removes the parse and compile steps and loads a prepared
  program instead.
- TensorRT precedent: `backends/tensorrt/src/TRTInfer.cpp` opens an `.engine`
  file and calls `deserializeCudaEngine`; no ONNX parser exists on its runtime
  path. `backends/tensorrt/test/generate_trt_engine.sh` builds the engine with
  `trtexec`; `docs/backends.yaml` declares
  `model_format: "TensorRT engine (.engine)"`.
- The current MIGraphX inventory says `model_format: "ONNX only"` in
  `docs/backends.yaml:147`, and `docs/DEPENDENCY_MANAGEMENT.md:146-156` tells
  users the backend accepts ONNX only. Both become wrong with this change.
- The current Docker image generates ONNX fixtures and copies `model_path.txt`;
  the backend then parses ONNX. The new image must generate CPU `.mxr` fixtures
  and keep ONNX only as the generator input. GPU fixtures cannot be compiled at
  image build time on a GPU-less CI runner.
- MIGraphX's default save format is msgpack. `migraphx::save` records the
  program's targets and contexts; `migraphx::load` restores them, so a saved
  compiled program is already compiled. Source inspected at ROCm 6.4.1:
  `src/load_save.cpp`, `src/program.cpp` (`to_value`/`from_value`).
- The current constructor's comment notes that GPU compilation can add internal
  parameters after the public inputs are captured. Loading an already-compiled
  `.mxr` must handle the same distinction when it derives metadata.

## Assumptions

- [A-1] A `.mxr` produced by `migraphx-driver compile ... -o model.mxr` retains
  its compiled target and can be evaluated by `migraphx::load` without another
  `compile`. Basis: `program::from_value` restores `targets` and `contexts` and
  finalizes the module; the driver's `compile` command skips compiling an
  already-compiled program and saves it. Confirm with a CPU probe and a GPU
  probe before changing the loader.
- [A-2] A `ref`-compiled `.mxr` is usable on any host with the matching
  MIGraphX version; a `gpu`-compiled `.mxr` is usable only on a compatible AMD
  architecture. Basis: GPU code objects are serialized binaries. Confirm the
  exact failure mode on a mismatched target during validation.
- [A-3] The pinned ROCm package ships `migraphx-driver` and the final test image
  can call it for fixture generation. Basis: the ROCm 6.4.1 `migraphx` package
  contains `/opt/rocm-6.4.1/bin/migraphx-driver`. Confirm inside the final image.
- [A-4] The existing `resnet18.onnx` and synthetic contract fixtures exercise
  the same public inputs and dtypes after conversion to `.mxr`, so metadata and
  value parity can be compared against the pre-change backend output.

## Open Questions

- [Q-1] Which MIGraphX API should the implementation use to prove the loaded
  program's compiled target matches `use_gpu`? Recommendation: use the native
  program/serialization metadata if it exposes the recorded target; otherwise
  reject artifacts whose target cannot be verified and document the constraint.
  Owner: implementer, resolve in Group 0 before changing the loader.
- [Q-2] Should the test image precompile CPU contract fixtures at image build
  time and compile GPU fixtures on the GPU host, or generate both at test
  runtime? Recommendation: CPU artifacts at image build/test setup, GPU
  artifacts at test runtime on the GPU host, mirroring TensorRT's
  `generate_trt_engine.sh`. Owner: implementer; record in `plan.md` notes.
