# Validation — MIGraphX precompiled `.mxr` loading

Written before implementation. Execute from this file; an unrun or hardware-
unavailable check is recorded as not run, never as a pass.

## Automated Checks

Run from the repository root on a machine with the pinned ROCm/MIGraphX
toolchain (or inside the MIGraphX test image):

```bash
cmake -S . -B build-mgx \
  -DDEFAULT_BACKEND=MIGRAPHX \
  -DBUILD_INFERENCE_ENGINE_TESTS=ON \
  -DMIGRAPHX_ROOT=/opt/rocm
cmake --build build-mgx --parallel "$(nproc)"
```

- [ ] [V-1] → [R-1]: static inspection shows no ONNX parser or startup compile
  remains in the backend:
  `! grep -RnE 'parse_onnx|onnx_options|program_\.compile' backends/migraphx/src`
  and the source loads through MIGraphX's serialized program loader.
- [ ] [V-2] → [R-1], [R-6], [R-10]: configure/build is green and the full
  MIGraphX test set passes:
  `ctest --test-dir build-mgx --output-on-failure -R 'MIGraphX|Contract|CApi|Plugin'`.
- [ ] [V-3] → [R-2]: negative tests prove `ModelLoadException` with path,
  expected target, and `.mxr` guidance for `.onnx`, corrupt/truncated file,
  uncompiled `.mxr`, missing file, and target mismatch; no fallback runs.
- [ ] [V-4] → [R-3]: metadata comparison for ResNet-18 and the synthetic
  fixtures shows identical input names/shapes/dtypes, `output_<index>` names,
  output shapes/dtypes, and no compiler-internal parameters exposed as inputs.
- [ ] [V-5] → [R-4]: requesting a different batch/input size than the compiled
  artifact does not recompile or reshape; metadata reports the artifact's actual
  batch and shapes, and the mismatch warning is observable.
- [ ] [V-6] → [R-5]: a `ref` artifact is rejected for `use_gpu=true` and a
  `gpu` artifact is rejected for `use_gpu=false`; no inference runs on the
  wrong target.
- [ ] [V-7] → [R-6]: CPU-reference inference on generated `.mxr` fixtures matches
  the pre-change ONNX-backed outputs: synthetic integer/float contract fixtures
  exactly; ResNet-18 logits within the recorded tolerance (expected ≤1e-5 for a
  compiled program's math, record the measured value).
- [ ] [V-8] → [R-7]: `generate_migraphx_mxr.sh` converts the ONNX fixtures to
  target-specific `.mxr` using `migraphx-driver` from `MIGRAPHX_ROOT`; tests pass
  only `.mxr` paths to `MIGraphXInfer`; CPU fixtures work without a GPU.
- [ ] [V-9] → [R-8]: with `NEURIPLO_REQUIRE_MIGRAPHX_TESTS=1`, a missing or
  ungeneratable fixture fails instead of skipping; without the guard, the
  skip reason names the missing artifact/hardware.
- [ ] [V-10] → [R-9]: documentation and menu checks pass:
  `python3 scripts/gen_backend_docs.py --check`; inspect `Readme.md`,
  `docs/DEPENDENCY_MANAGEMENT.md`, `docs/backends.yaml`, `CHANGELOG.md`, and
  `docker/Dockerfile.migraphx` for `.mxr`-only runtime wording and conversion
  commands.
- [ ] [V-11] → [R-10]: public C++ API/consumer C ABI/plugin ABI/engine-option
  tests and symbol/layout checks are unchanged (`ctest` subset above).
- [ ] [V-12] → [R-1], [R-10]: repository quality checks pass:
  `./scripts/quality/format.sh --check`, cppcheck on touched C++, and
  `git diff --check`.
- [ ] [V-13] → [R-7]: Docker image build (or equivalent container test) produces
  the CPU `.mxr` fixture and the image's test command exercises the backend with
  `.mxr` only.

## Manual Checks

- [ ] [M-1] → [R-5], [R-6], [R-7]: on a ROCm-capable AMD host, generate the GPU
  `.mxr` with `migraphx-driver compile resnet18.onnx --gpu
  --enable-offload-copy -o resnet18_gpu.mxr`, run the contract suite and
  `MIGraphXInferTest` with `NEURIPLO_REQUIRE_MIGRAPHX_TESTS=1`, and compare
  outputs with the CPU-reference/ONNX baseline. Record GPU architecture, ROCm
  and MIGraphX versions, commands, and results.
- [ ] [M-2] → [R-2], [R-9]: on a clean ROCm install, follow the documented
  conversion commands from `docs/DEPENDENCY_MANAGEMENT.md`; confirm a wrong-
  version or wrong-target `.mxr` produces an actionable error and never runs
  silently.
- [ ] [M-3] → [R-9], [R-10]: downstream `neuriplo-infer` builds with this branch
  and runs a MIGraphX task using `.mxr`; record whether the app pin needs a
  follow-up update to `docs/AMDDeveloperCloud.md`.

## Acceptance Commands

```bash
cmake -S . -B build-mgx \
  -DDEFAULT_BACKEND=MIGRAPHX \
  -DBUILD_INFERENCE_ENGINE_TESTS=ON \
  -DMIGRAPHX_ROOT=/opt/rocm
cmake --build build-mgx --parallel "$(nproc)"
./build-mgx/backends/migraphx/test/generate_migraphx_mxr.sh \
  resnet18.onnx ref build-mgx/backends/migraphx/test/resnet18_cpu.mxr
ctest --test-dir build-mgx --output-on-failure -R MIGraphX
python3 scripts/gen_backend_docs.py --check
./scripts/quality/format.sh --check
```

## Evidence Log

| ID | Command/Check | Result | Date | Notes |
|----|---------------|--------|------|-------|
| V-1 | static no-parse check | pending | — | |
| V-2 | build + focused ctest | pending | — | |
| V-3 | negative load paths | pending | — | |
| V-4 | metadata parity | pending | — | |
| V-5 | batch/shape authority | pending | — | |
| V-6 | target mismatch | pending | — | |
| V-7 | inference parity | pending | — | |
| V-8 | fixture generation | pending | — | |
| V-9 | require-tests guard | pending | — | |
| V-10 | docs/inventory check | pending | — | |
| V-11 | ABI/API checks | pending | — | |
| V-12 | format/lint | pending | — | |
| V-13 | Docker image flow | pending | — | |
| M-1 | AMD GPU hardware run | pending | — | needs ROCm host |
| M-2 | clean-install walkthrough | pending | — | needs ROCm host |
| M-3 | downstream app run | pending | — | after pin/downstream follow-up |

## Deviations

- None yet. Record any probe result that changes [A-1]–[A-4] or the target
  contract before implementation proceeds.

## Definition of Done (integration)

- [ ] Every automated and manual check executed or explicitly marked not run
      with the reason and owner.
- [ ] Every `R-` is traced to validation evidence; every check names its `R-`.
- [ ] Spec, code, roadmap status, CHANGELOG, generated docs, and Docker test
      flow agree in the same branch.
- [ ] No ONNX runtime parsing, no auto-conversion, no cross-target fallback,
      and no unapproved dependency or version change remain.
