# Plan — MIGraphX precompiled `.mxr` loading

Derived from [`requirements.md`](requirements.md). Validation is defined in
[`validation.md`](validation.md) before implementation.

## Group 0 — Probe the artifact and target contract

- [T-1] Probe the pinned toolchain: build `resnet18.onnx` to a `ref` `.mxr` and,
  on a ROCm host, a `gpu` `.mxr` with
  `migraphx-driver compile ... --ref|--gpu --enable-offload-copy -o ...`.
  Record the exact commands, whether `migraphx::load` restores the compiled
  target without another `compile`, and how a wrong-target artifact fails.
  Deliverable: written probe notes in this file.
  - Checks: load each artifact with a small C++ probe; call `get_parameter_shapes()`,
    `get_output_shapes()`, and `eval()`; record output values and failures.
- [T-2] Resolve [Q-1]: identify the MIGraphX API that exposes the loaded
  program's recorded target. If no reliable API exists, adopt the documented
  fallback (reject unverifiable artifacts or require a target-encoded naming
  convention) and record the decision before Group 1.
  Deliverable: [D-6] added to requirements if the plan changes the target-check
  contract.

## Group 1 — Loader and metadata

- [T-3] Replace the ONNX parse/compile constructor path in
  `backends/migraphx/src/MIGraphXInfer.cpp` with the serialized-program load
  path. Remove `migraphx::parse_onnx`, `onnx_options`, and the startup
  `program_.compile(...)` call; no ONNX parsing may remain in
  `backends/migraphx/src`.
  Deliverable: construction loads an `.mxr` and reaches `BackendState::Ready`.
- [T-4] Reject invalid artifacts before accepting the backend: non-MIGraphX
  input, corrupt/truncated file, uncompiled `.mxr`, and a target that does not
  match `use_gpu`. Wrap MIGraphX errors in `ModelLoadException` naming the path,
  expected target, and the documented conversion command.
  Deliverable: negative-path messages and `BackendState::Failed` behavior.
- [T-5] Derive metadata from the loaded program. Preserve input names, shapes,
  dtypes, `output_<index>` names, output shapes, and static-shape rejection.
  Exclude compiler-internal parameters from the public input list. Treat the
  artifact's shapes as authoritative for batch and metadata, preserving the
  existing `batch_size`/`input_sizes` signature with a warning on conflict.
  Deliverable: metadata matches the equivalent ONNX-backed backend.
- [T-6] Keep `get_infer_results` semantics: validate input count and byte sizes,
  bind parameters, evaluate the loaded program, return typed values and shapes,
  and retain timing/accounting behavior. No fallback or recompile on evaluation
  failure.
  Deliverable: inference parity for all existing MIGraphX fixtures.

## Group 2 — Fixture generation and tests

- [T-7] Add `backends/migraphx/test/generate_migraphx_mxr.sh`, configured with
  `@MIGRAPHX_ROOT@` and `@ONLY`, that converts an ONNX fixture to a target-
  specific `.mxr` using `migraphx-driver compile`. Support `ref` and `gpu`
  (with `--enable-offload-copy`), fail with a clear message when the driver is
  missing, and make CPU generation usable without a GPU.
  Deliverable: repeatable fixture generation from the build tree.
- [T-8] Update `MIGraphXInferTest.cpp` to resolve or generate per-target
  fixtures (`resnet18_cpu.mxr`, `resnet18_gpu.mxr`) and construct the backend
  with `.mxr` only. Add the `NEURIPLO_REQUIRE_MIGRAPHX_TESTS` guard and negative
  tests for `.onnx`, corrupt/uncompiled `.mxr`, missing file, and target
  mismatch. GPU tests must skip only when hardware is unavailable, not when the
  CPU artifact is mistaken for the GPU one.
  Deliverable: focused test binary green with CPU artifacts and skippable
  GPU-only cases.
- [T-9] Update `generate_contract_fixtures.py`, `MIGraphXInputContractTest.cpp`,
  and the test CMake wiring so contract fixtures are converted to target-
  specific `.mxr` before `MIGraphXInfer` is constructed. Keep ONNX only as the
  generator input. Preserve the mixed-int64, mixed-int32, and integer-output
  coverage, and add a metadata comparison against the expected fixture shapes
  and dtypes.
  Deliverable: parameterized CPU/GPU contract suite consumes `.mxr` only.
- [T-10] Update or replace `backends/migraphx/test/generate_model.sh` and
  `docker/Dockerfile.migraphx` so the image provides CPU `.mxr` fixtures (and
  the generator script), keeps ONNX solely as model-provider input, and runs
  the contract and integration tests from the image. GPU artifacts are generated
  on the ROCm host at test time, not during image build.
  Deliverable: Docker image test command exercises `.mxr` loading.

## Group 3 — Documentation and inventory

- [T-11] Update `docs/backends.yaml` to declare the MIGraphX compiled program
  format and its generation source; run `python3 scripts/gen_backend_docs.py`
  and commit the regenerated `docs/DEPENDENCY_MANAGEMENT.md` sections.
  Deliverable: generated inventory has no ONNX-only claim.
- [T-12] Update the manual `Readme.md` backend table and the hand-written
  MIGraphX section in `docs/DEPENDENCY_MANAGEMENT.md`: `.mxr` is the runtime
  format; ONNX is a conversion input; include CPU and GPU `migraphx-driver`
  commands and the version/target compatibility warning.
  Deliverable: operator-facing conversion instructions.
- [T-13] Add the `CHANGELOG.md` entry and update the roadmap section status
  from Specified to implemented/validated only after the checks run. Record the
  downstream `neuriplo-infer` follow-up (update
  `docs/AMDDeveloperCloud.md`'s ONNX statement and re-run app validation after
  the pin moves) as a separate tracked task.
  Deliverable: release notes and integration pointer.

## Group 4 — Verification and review

- [T-14] Run every automated check in `validation.md` on CPU fixtures, then on
  a ROCm host with `NEURIPLO_REQUIRE_MIGRAPHX_TESTS=1` for GPU fixtures.
  Deliverable: evidence table filled with commands, dates, and results.
- [T-15] Run the downstream `neuriplo-infer` MIGraphX build/test against this
  branch (when the pin is available) and perform the documented manual
  conversion walkthrough.
  Deliverable: cross-repo result recorded or explicitly marked not run.
- [T-16] Traceability review: every `R-` has at least one `V-`/`M-`, every
  check names its requirement, and no ONNX runtime path remains.
  Deliverable: merge-ready packet with deviations recorded.

## Notes

- Group 0 resolves artifact-target behavior before code changes; if the probe
  contradicts [A-1] or [A-2], update requirements, plan, and validation in this
  branch before continuing.
- GPU fixture generation and GPU inference both require a ROCm-capable host.
  CPU-only environments must report those checks as skipped or not run, never
  green.
- This packet does not change `MIGRAPHX_VERSION`, ROCm, CMake registry entries,
  public headers, the consumer C ABI, or the plugin ABI.
