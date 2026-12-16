# Dependency Management for neuriplo

This document describes the dependency management system for the neuriplo library.
Backend metadata is maintained in [`docs/backends.yaml`](backends.yaml).
Run `python3 scripts/gen_backend_docs.py` to regenerate all auto-generated sections.

## Supported backends

<!-- GEN:backend-overview -->
| Backend ID | Name | Version | Arch | GPU |
|---|---|---|---|---|
| `OPENCV_DNN` | OpenCV DNN | `5.0.0` | x86_64, ARM64 | no |
| `ONNX_RUNTIME` | ONNX Runtime | `1.28.0` | x86_64, ARM64 | no |
| `LIBTORCH` | LibTorch | `2.14.0` | x86_64, ARM64 | no |
| `LIBTENSORFLOW` | TensorFlow C++ | `2.19.0` | x86_64, ARM64 | no |
| `TENSORRT` | TensorRT | `11.2.1.2` | x86_64 only | yes |
| `OPENVINO` | OpenVINO | `2026.3.0` | x86_64, ARM64 | no |
| `GGML` | GGML | `v1.0.0` | x86_64, ARM64 | no |
| `TVM` | Apache TVM | `0.22.0` | x86_64, ARM64 | no |
| `MIGRAPHX` | MIGraphX | `2.12.0` | x86_64 only | yes |
| `CACTUS` | Cactus | `v1.14` | ARM64 only | no |
| `LLAMACPP` | llama.cpp | `v1.0.0` | x86_64, ARM64 | no |
| `EXECUTORCH` | ExecuTorch | `v1.2.0` | x86_64, ARM64 | no |
| `LITERT` | LiteRT | `2.19.0` | x86_64, ARM64 | no |
| `DALI` | NVIDIA DALI | `2.2.0` | x86_64 only | yes |
| `NERT` (default) | NERT (Neuriplo Engine Runtime, experimental) | `v0.2.0` | x86_64, ARM64 | no |
| `XSE` | XSE (XLA Serving Engine, experimental) | `main-2026-11` | x86_64 only | no |
<!-- /GEN:backend-overview -->

## Architecture

### Backend Registry and Version Management

The CMake backend registry is the single source of truth for all supported
backend IDs and their CMake metadata:

- `cmake/BackendRegistry.cmake` — supported `DEFAULT_BACKEND` values, CMake
  modules, test directories, and version-variable mapping.
- `versions.env` — pinned dependency versions for all backends.
- `cmake/versions.cmake` — reads `versions.env` and validates that every
  registered backend has a version entry.

```text
versions.env                pins one version per dependency
      |
      v
cmake/versions.cmake        reads the pins, checks every registered backend has one
      |
      v
scripts/*.sh                source versions.env, so setup and CMake never disagree
```

The check runs on every configure (`cmake -S . -B build`) and prints a
`Backend-Version Validation FAILED` warning naming any registered backend that
has no version entry. To add a backend, follow
[Adding an Inference Backend](ADDING_BACKEND.md).

### Dependency Validation

`cmake/DependencyValidation.cmake` validates at configure time:

- **System dependencies**: glog, minimum CMake version
- **OpenCV**: validated only when `OPENCV_DNN` is among the requested backends.
- **Selected backend only**: the `DEFAULT_BACKEND` is validated; others are
  ignored.
- **GPU support**: CUDA presence checked for GPU-enabled backends.
- **Installation completeness**: required headers and libraries must exist.
- **Version drift**: the version *inside* an installation is compared against
  the pin in `versions.env`, and a mismatch is reported as a warning naming the
  version the build will actually use.

#### Version drift and version stamps

A dependency directory's name is not evidence of what is in it. Several
`*_DIR` paths carry no version at all, and any of them can be redirected with
`-D<DEP>_DIR`, so validation reads the version out of the installation itself:

| Backend | Read from |
| --- | --- |
| TensorRT | `include/NvInferVersion.h` |
| LibTorch | `build-version` |
| ONNX Runtime | `VERSION_NUMBER` |
| OpenVINO | `runtime/version.txt` |
| GGML, TVM, Cactus, llama.cpp, ExecuTorch, LiteRT | `neuriplo-version.txt` |

The last row is the source-built group. Upstream leaves nothing behind that
names a version, so `scripts/lib/version_stamp.sh` writes `neuriplo-version.txt`
into the install directory, recording the `versions.env` pin the tree was built
from. It is written only after the build and install succeed, so a stamp always
describes a usable installation.

**If you add a source-built backend**, source the helper in its setup script,
gate the "already installed?" check on `neuriplo_stamp_matches`, and call
`neuriplo_write_stamp` after a successful install. Checking only that a library
file exists is what let these installations drift: any past build answers that
question yes, so bumping the pin in `versions.env` silently did nothing.

An installation predating the stamp is reported as unstamped rather than assumed
current, and is rebuilt with `FORCE=true`. Setup scripts never replace a
mismatched installation on their own — they say what they found and stop, since
replacing one deletes a working tree.

### Setup Scripts

#### Unified dispatcher

```bash
./scripts/setup_dependencies.sh --backend <BACKEND_NAME>
```

`<BACKEND_NAME>` is one of the IDs in the [Supported backends](#supported-backends)
table above.  The dispatcher sources `versions.env` and delegates to the
corresponding `scripts/setup_<backend>.sh`.

#### Individual backend scripts

Each backend has a dedicated script that can also be called directly:

```bash
./scripts/setup_onnx_runtime.sh
./scripts/setup_libtorch.sh
./scripts/setup_openvino.sh
./scripts/setup_libtensorflow.sh
./scripts/setup_ggml.sh
./scripts/setup_tvm.sh
./scripts/setup_executorch.sh          # builds from source
./scripts/setup_cactus.sh              # ARM64 host required
./scripts/setup_llamacpp.sh
./scripts/setup_migraphx.sh            # requires ROCm
# TensorRT requires a manual download first — see Manual Installation below
```

### GGUF-native backends

Two GGUF-oriented backends provide LLM and multimodal inference:

- `CACTUS`: Cactus runtime — prompt bytes in, generated text out.
  **ARM64 only** — the library uses ARM NEON intrinsics unconditionally and
  cannot be compiled on x86_64. Tested targets: Jetson Orin, Raspberry Pi 5.
- `LLAMACPP`: llama.cpp — GGUF LLM and multimodal inference.

```bash
./scripts/setup_cactus.sh              # ARM64 host required
./scripts/setup_llamacpp.sh
```

### MIGraphX

MIGraphX ships as part of ROCm — there is no separate source build.

- neuriplo's MIGraphX backend accepts **ONNX** model files only.
- PyTorch models must be exported to ONNX before use.
- Requires an AMD GPU with ROCm support.

```bash
./scripts/setup_migraphx.sh            # installs migraphx + migraphx-dev from apt
```

Docker test image on a ROCm-capable host:

```bash
docker build --rm -t neuriplo:migraphx -f docker/Dockerfile.migrachx .
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add video neuriplo:migraphx
```

## Usage

### Quick start

```bash
# 1. Install backend dependencies
./scripts/setup_dependencies.sh --backend ONNX_RUNTIME

# 2. Export environment variables written by the setup script
source $HOME/dependencies/setup_env.sh

# 3. Configure and build
cmake -B build -DDEFAULT_BACKEND=ONNX_RUNTIME -DBUILD_INFERENCE_ENGINE_TESTS=ON
cmake --build build

# 4. Run tests
ctest --test-dir build --output-on-failure
```

### Configuration Options

#### CMake variables

Static variables:

| Variable | Default | Purpose |
|---|---|---|
| `DEFAULT_BACKEND` | `NERT` | Backend compiled in and used by `setup_inference_engine`; set an explicit ID to opt out |
| `BUILD_INFERENCE_ENGINE_TESTS` | `ON` | Build GTest executables |
| `DEPENDENCY_ROOT` | `$HOME/dependencies` | Root for installed backends |

NERT is the default backend but is not a system dependency. `cmake/Nert.cmake`
declares it with `FetchContent` at the release tag pinned by `NERT_VERSION` and
builds it from source as a static library, so a bare configure needs CMake
3.16+ and either network access to `olibartfast/nert` or
`-DFETCHCONTENT_SOURCE_DIR_NERT=/path/to/nert`, which uses a local checkout and
fetches nothing. The default NERT build does not require or link OpenCV.
Opting into OpenCV DNN with `-DDEFAULT_BACKEND=OPENCV_DNN` uses the system
OpenCV development package instead and does not run FetchContent.

Per-backend install-path overrides:

<!-- GEN:cmake-dir-variables -->
| Variable | Default path |
|---|---|
| `ONNX_RUNTIME_DIR` | `$DEPENDENCY_ROOT/onnxruntime-linux-x64-gpu-<ver>` |
| `LIBTORCH_DIR` | `$DEPENDENCY_ROOT/libtorch` |
| `TENSORFLOW_DIR` | `$DEPENDENCY_ROOT/tensorflow` |
| `TENSORRT_DIR` | `$DEPENDENCY_ROOT/TensorRT-<ver>` |
| `OPENVINO_DIR` | `$DEPENDENCY_ROOT/openvino_<ver>` |
| `GGML_DIR` | `$DEPENDENCY_ROOT/ggml` |
| `TVM_DIR` | `$DEPENDENCY_ROOT/tvm` |
| `MIGRAPHX_ROOT` | `/opt/rocm` |
| `CACTUS_DIR` | `$DEPENDENCY_ROOT/cactus` |
| `LLAMACPP_DIR` | `$DEPENDENCY_ROOT/llamacpp` |
| `EXECUTORCH_DIR` | `$HOME/dependencies/executorch` |
| `LITERT_DIR` | `$DEPENDENCY_ROOT/litert` |
| `DALI_DIR` | `$DEPENDENCY_ROOT/dali` |
| `XSE_DIR` | `$DEPENDENCY_ROOT/xse` |
<!-- /GEN:cmake-dir-variables -->

Per-backend version overrides (default from `versions.env`):

<!-- GEN:cmake-version-variables -->
| Variable | Current value in `versions.env` |
|---|---|
| `OPENCV_VERSION` | `5.0.0` |
| `ONNX_RUNTIME_VERSION` | `1.28.0` |
| `PYTORCH_VERSION` | `2.14.0` |
| `TENSORFLOW_VERSION` | `2.19.0` |
| `TENSORRT_VERSION` | `11.2.1.2` |
| `OPENVINO_VERSION` | `2026.3.0` |
| `GGML_VERSION` | `v1.0.0` |
| `TVM_VERSION` | `0.22.0` |
| `MIGRAPHX_VERSION` | `2.12.0` |
| `CACTUS_VERSION` | `v1.14` |
| `LLAMACPP_VERSION` | `v1.0.0` |
| `EXECUTORCH_VERSION` | `v1.2.0` |
| `LITERT_VERSION` | `2.19.0` |
| `DALI_VERSION` | `2.2.0` |
| `NERT_VERSION` | `v0.2.0` |
| `XSE_VERSION` | `main-2026-11` |
<!-- /GEN:cmake-version-variables -->

#### Environment variables written by setup scripts

After running any `setup_*.sh` script, source `$HOME/dependencies/setup_env.sh`
to export:

<!-- GEN:env-variables -->
```bash
export DEPENDENCY_ROOT="$HOME/dependencies"
export ONNX_RUNTIME_DIR="$DEPENDENCY_ROOT/onnxruntime-linux-x64-gpu-1.28.0"
export LIBTORCH_DIR="$DEPENDENCY_ROOT/libtorch"
export TENSORFLOW_DIR="$DEPENDENCY_ROOT/tensorflow"
export TENSORRT_DIR="$DEPENDENCY_ROOT/TensorRT-11.2.1.2"
export OPENVINO_DIR="$DEPENDENCY_ROOT/openvino_2026.3.0"
export GGML_DIR="$DEPENDENCY_ROOT/ggml"
export TVM_DIR="$DEPENDENCY_ROOT/tvm"
export MIGRAPHX_ROOT="/opt/rocm"
export CACTUS_DIR="$DEPENDENCY_ROOT/cactus"
export LLAMACPP_DIR="$DEPENDENCY_ROOT/llamacpp"
export EXECUTORCH_DIR="$HOME/dependencies/executorch"
export LITERT_DIR="$DEPENDENCY_ROOT/litert"
export DALI_DIR="$DEPENDENCY_ROOT/dali"
export XSE_DIR="$DEPENDENCY_ROOT/xse"
export LD_LIBRARY_PATH="\
$ONNX_RUNTIME_DIR/lib:\
$LIBTORCH_DIR/lib:\
$TENSORFLOW_DIR/lib:\
$TENSORRT_DIR/lib:\
$OPENVINO_DIR/runtime/lib/intel64:\
$GGML_DIR/lib:\
$TVM_DIR/build:\
$MIGRAPHX_ROOT/lib:\
$CACTUS_DIR/lib:\
$LLAMACPP_DIR/lib:\
$EXECUTORCH_DIR/lib:\
$LITERT_DIR/lib:\
$DALI_DIR:\
$XSE_DIR/lib:\
$LD_LIBRARY_PATH"
```
<!-- /GEN:env-variables -->

```bash
export PATH="$OPENVINO_DIR/bin:$TVM_DIR/bin:$PATH"
export PYTHONPATH="$TVM_DIR/python:$PYTHONPATH"
```

## Supported Platforms

### Linux (Ubuntu/Debian) — x86_64
- All backends except CACTUS (ARM NEON intrinsics — ARM64 only).
- Recommended Ubuntu version: 24.04 (required for ExecuTorch).

### Linux (Ubuntu/Debian) — ARM64 (aarch64)
- All backends including CACTUS.
- Tested targets: Jetson Orin, Raspberry Pi 5.

### Linux (CentOS/RHEL/Fedora)
- Basic support; uses yum/dnf. May require additional configuration.

### Windows (x64, MSVC)
- GitHub Actions builds `OPENCV_DNN` and `ONNX_RUNTIME` on Windows with
  Ninja and MSVC; the `ONNX_RUNTIME` job also runs the test suite under `ctest`.
  The public headers additionally compile as a standalone project with glog
  and no OpenCV installed, so consumers who do not build `OPENCV_DNN` do not
  need OpenCV at all.
- Other backends are not validated by Windows CI.
- The setup scripts are bash-only; on Windows install dependencies manually
  (the CI jobs use vcpkg and the ONNX Runtime release archive).

## Manual Installation

Use the setup scripts when possible. The entries below cover cases that require
extra steps or have no automated installer.

**OpenCV DNN** — OpenCV 5.0.0 is the recommended release; OpenCV 4.6+
remains supported. Select a source-built 5.x installation with
`-DOpenCV_DIR=<prefix>/lib/cmake/opencv5`. The selected OpenCV installation
provides the runtime; on Linux, make a non-system install visible to the loader
with `export LD_LIBRARY_PATH=<prefix>/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}`
(or configure its directory through the system loader). `OPENCV_VERSION` declares the recommended version and
`OPENCV_MIN_VERSION` declares the compatibility floor. OpenCV 5 uses the CPU
DNN engine and does not load Darknet `.weights` models.

The adapter explicitly selects `ENGINE_AUTO` on OpenCV 5: OpenCV tries its new
engine and can fall back to its classic engine for model compatibility. Upstream
`OPENCV_FORCE_DNN_ENGINE` overrides still apply. Neuriplo rejects `use_gpu=true`
on OpenCV 5 before model loading, including CPU-only builds, so a requested GPU
cannot silently become CPU inference. Use `use_gpu=false`; classic-engine GPU
selection is not exposed by this adapter. OpenCV 4 CUDA behavior is unchanged.

The `OpenCV compatibility` workflow builds both the declared minimum (4.6.0)
and recommended release (5.0.0) from source. Each runs a checked-in ONNX ReLU
fixture through real inference and checks values, dimensions, and raw FP32
buffers; no model download or mock fallback is involved. The optional classifier
suite may use mocks only when no `model_path.txt` was supplied. A missing,
empty, or unloadable supplied classifier is a test failure.

The tiny fixture can be regenerated with `onnx==1.22.0` using
`python3 backends/opencv-dnn/test/fixtures/generate.py`. Building and running
the tests uses the committed fixture and does not require Python ONNX.
See the upstream [OpenCV 4 to 5 migration guide](https://github.com/opencv/opencv/wiki/OpenCV-4-to-5-migration)
for changes outside this adapter, including image processing and video I/O.

For the compatible distribution package:

```bash
sudo apt-get install -y libopencv-dev libopencv-contrib-dev
```

**ONNX Runtime**:
```bash
./scripts/setup_onnx_runtime.sh
```

**LibTorch**:
```bash
./scripts/setup_libtorch.sh
```

PyTorch publishes LibTorch as separate CPU and CUDA builds, and which one is
installed decides device placement: with a CPU-only build
`torch::cuda::is_available()` is false, so the backend runs on the CPU whatever
`use_gpu` was set to, and the only symptom is that inference is slow. The script
therefore picks the variant deliberately — it keeps the family of an existing
installation (a CUDA LibTorch is never replaced by a CPU one as a side effect of
an upgrade), and otherwise selects the newest CUDA build PyTorch publishes for
this release that the local driver supports when CUDA is wanted. Without an
existing variant, no driver capability reported by `nvidia-smi` means CPU is
selected, even if `nvcc` is installed. An existing CUDA build with no detected
driver instead requires an explicit variant decision; failed CUDA download
probes do not silently switch to CPU. Which CUDA builds exist differs per release — 2.14.0 ships
`cu126`, `cu130` and `cu132` but no `cu128` or `cu131` — so the choice is made against what the
server actually publishes rather than derived from the local CUDA version.

Override it explicitly with `LIBTORCH_VARIANT`:

```bash
LIBTORCH_VARIANT=cu130 ./scripts/setup_libtorch.sh   # a specific CUDA build
LIBTORCH_VARIANT=cpu   ./scripts/setup_libtorch.sh   # deliberately CPU-only
```

The variant is reported at configure time as `LibTorch build: <version>+<variant>`,
and a CPU-only installation on a machine with CUDA available is warned about.

**GGML**:
```bash
./scripts/setup_ggml.sh
```

**TensorRT** — requires a working CUDA installation:
```bash
./scripts/setup_tensorrt.sh
```
The script downloads and extracts the `TENSORRT_VERSION` pinned in `versions.env`
into `$HOME/dependencies/TensorRT-<VERSION>`, using the same tarball URL as
`docker/Dockerfile.tensorrt`.

TensorRT ships a separate build per CUDA line, and a build for CUDA 13 will not
run against a CUDA 12 toolkit. `CUDA_VERSION` in `versions.env` is the line the CI
images use; the script prefers the CUDA it detects locally via `nvcc` and reports
when the two differ. Override it explicitly with `TRT_CUDA_VERSION`:

```bash
TRT_CUDA_VERSION=12.9 ./scripts/setup_tensorrt.sh
```

To use an installation that is already on disk, point the build at it with
`-DTENSORRT_DIR=/path/to/TensorRT-<VERSION>`; CMake reads the real version out of
`NvInferVersion.h` and warns when it differs from the one declared in
`versions.env`.

**OpenVINO**:
1. Download from [Intel Developer Zone](https://www.intel.com/content/www/us/en/developer/tools/openvino-toolkit/download.html).
2. Extract to `$HOME/dependencies/openvino_<VERSION>`.
3. Run: `./scripts/setup_openvino.sh`

**TensorFlow**:
1. Run: `./scripts/setup_libtensorflow.sh`
2. Alternative pip path: `./scripts/setup_tensorflow_pip.sh`

TensorFlow is CPU by default. GPU execution is opt-in and requires both a
GPU-enabled build/runtime and `use_gpu=true` at engine construction; a GPU
request that cannot see a device fails the load instead of falling back to CPU.
The CPU Docker image is the default. Build the GPU image from the pinned
CUDA/cuDNN runtime (TensorFlow 2.19 is tested against CUDA 12.5 / cuDNN 9.3;
the pinned image provides CUDA 12.6.1 / cuDNN 9.3.0 and stays within CUDA 12.x
minor-version compatibility):

```bash
docker build -t neuriplo:libtensorflow-gpu \
  --build-arg TF_BASE_IMAGE=nvidia/cuda:12.6.1-cudnn-runtime-ubuntu24.04 \
  --build-arg TF_GPU=1 \
  -f docker/Dockerfile.libtensorflow .
```

At run time the host must provide the NVIDIA driver through the NVIDIA Container
Toolkit (`--gpus all`); the image supplies CUDA and cuDNN. For a bare-metal pip
install, `./scripts/setup_tensorflow_pip.sh --gpu` validates the driver and the
CUDA 12.x / cuDNN 9.x libraries before installing. The CI job only builds the
GPU image on a GPU-free runner, so no live GPU result is asserted here.

**ExecuTorch** — no pre-built binaries; built from source:

```bash
./scripts/setup_executorch.sh [--install-dir <path>]
```

Or use the Docker image (recommended — handles all Python build deps):

```bash
docker build --rm -t neuriplo:executorch -f docker/Dockerfile.executorch .
```

> **Note**: do **not** delete the `cmake-out` build directory after installing.
> `ExecuTorchTargets.cmake` references build-tree paths that must remain
> accessible when neuriplo is configured.

The setup script and Docker image build ExecuTorch with the XNNPACK delegate
(`-DEXECUTORCH_BUILD_XNNPACK=ON`). Configure neuriplo with `-DEXECUTORCH_DELEGATE`
(`xnnpack` default, or `portable`) — see [EXECUTORCH_DELEGATES.md](EXECUTORCH_DELEGATES.md).

**Cactus** (ARM64 only):

```bash
./scripts/setup_cactus.sh [--install-dir <path>]
# or build the Docker image:
./scripts/build_cactus.sh
```

**llama.cpp**:

```bash
./scripts/setup_llamacpp.sh [--install-dir <path>]
```

**MIGraphX** — requires ROCm:

```bash
./scripts/setup_migraphx.sh
```

**TVM** — built from source:
```bash
./scripts/setup_tvm.sh
```
For full build options see [TVM Backend Build Guide](TVM_BUILD_GUIDE.md) and
the [upstream installation guide](https://tvm.apache.org/docs/install/from_source.html).

## Troubleshooting

**Missing dependency after setup**:
```bash
./scripts/setup_dependencies.sh --backend <BACKEND_NAME> --force
```

**Version conflict** — override in CMake:
```bash
cmake -B build -DDEFAULT_BACKEND=LIBTENSORFLOW -DTENSORFLOW_VERSION=2.18.0
```

**CUDA not found**:
```bash
nvcc --version
nvidia-smi
```

**ExecuTorch cmake error** (`extension_evalue_util` not found):
The `cmake-out` directory from the ExecuTorch source build was deleted.
Re-run `setup_executorch.sh` or rebuild the Docker image — and do not clean
the build directory afterwards.

**Cactus fails on x86_64**:
Expected — Cactus requires an ARM64 host. Use a Jetson Orin or Raspberry Pi 5,
or run the Docker image on an ARM64 machine.

**Validation error message**:
```
[ERROR] TensorFlow not found at /home/user/dependencies/tensorflow
Please ensure the inference backend is properly installed or run the setup script.
```

## Testing Integration

### Local CI simulation

Replay any CI job locally before pushing:

```bash
act push --job build-executorch --dryrun   # inspect resolved steps
act push --job build-executorch --verbose  # full run
```

See [LOCAL_CI.md](LOCAL_CI.md) for installation and per-job examples.

### Automated testing

```bash
./scripts/test_backends.sh --backend <BACKEND_NAME>   # single backend
./scripts/test_backends.sh                             # all backends
./scripts/run_complete_tests.sh                        # full suite + report
./scripts/validate_test_system.sh                      # preflight check
```

### Test models per backend

<!-- GEN:test-models-table -->
| Backend | Model format | How it is obtained |
|---|---|---|
| OpenCV DNN | ONNX, Darknet (OpenCV 4.x only) | `scripts/setup_test_models.sh` |
| ONNX Runtime | ONNX | `scripts/model_downloader.py` |
| LibTorch | TorchScript (.pt), AOTInductor (.pt2) | `backends/libtorch/test/generate_model.sh` |
| TensorFlow C++ | SavedModel | auto-generated at test runtime (Keras ResNet-50) |
| TensorRT | TensorRT engine (.engine) | converted from ONNX at test time |
| OpenVINO | IR (.xml / .bin) | `backends/openvino/test/generate_model.sh` |
| GGML | GGUF (F32) | `scripts/convert_onnx_to_gguf.py` from `resnet18-v1-7.onnx` (model stage of `docker/Dockerfile.ggml`) |
| Apache TVM | compiled TVM module | `backends/tvm/test/generate_model.sh` |
| MIGraphX | ONNX only | `backends/migraphx/test/generate_model.sh` |
| Cactus | GGUF | downloaded by Dockerfile or mock fallback |
| llama.cpp | GGUF | downloaded by Dockerfile or mock fallback |
| ExecuTorch | .pte | `backends/executorch/test/export_executorch_classifier.py` |
| LiteRT | .tflite | manual or app-provided `.tflite` model |
| NVIDIA DALI | .dali | serialized offline by `export/dali/generate_yolo_pipeline.py` |
| NERT (Neuriplo Engine Runtime, experimental) | ONNX | fixture exported by the ResNet-18 provisioning step (plan.md [T-27a]) |
| XSE (XLA Serving Engine, experimental) | XLA SavedModel bundle (StableHLO + Orbax checkpoint) | exported via `xla_saved_model.save()` from JAX/Flax/Keras or PyTorch via torchax |
<!-- /GEN:test-models-table -->

### DALI pipeline metadata and validation

The caller batch size and the serialized pipeline's `max_batch_size` must both
be one. `input_sizes` describes external inputs; the optional `|out=3x640x640`
suffix is only a pre-inference hint for output zero. `|outnames=A,B,...` must
provide exactly one name per pipeline output.

The generator imports `nvidia.dali`, while `scripts/setup_dali.sh`
extracts only the C++ files. Generate deployment artifacts in a temporary
Python environment that installs the same version from `versions.env`:

```bash
source versions.env
python3 -m venv /tmp/neuriplo-dali-generator
/tmp/neuriplo-dali-generator/bin/pip install \
    --extra-index-url https://pypi.nvidia.com \
    "nvidia-dali-cuda120==${DALI_VERSION}"
/tmp/neuriplo-dali-generator/bin/python \
    export/dali/generate_yolo_pipeline.py \
    --size 640 --output yolo_pre_640.dali
```

Generate and consume a serialized pipeline with the same DALI version. The
native serialization API is not a stable cross-version format.

Declare `output_dtype` and `output_ndim` when serializing pipelines. The YOLO
preprocessing generator declares FP32 CHW and INT64 `(height, width)` outputs.
For older artifacts without output datatype declarations, construction and
inference remain supported, but metadata retrieval raises `InferenceException`
until one successful inference. Regenerate metadata-first deployments with
explicit declarations, or warm up with valid inputs before requesting metadata.
No hidden inference is performed by metadata retrieval.

After successful inference, every output reports its actual datatype and
batch-inclusive shape, superseding shape hints. Failed requests retain the last
successful metadata. Both result APIs preserve UINT8, INT32, INT64 and FP32;
other output datatypes are rejected. Outputs are copied into host byte buffers.

Generate artifacts and compile/run their C++ consumer in the same NVIDIA image:

```bash
bash backends/dali/test/run_container_tests.sh
```

This offline gate requires the image to exist locally, an NVIDIA GPU with Docker
GPU support, `/usr/src/googletest`, and glog/gflags development headers. It mounts
host sources and headers read-only, compiles the actual backend inside the image,
and rejects skipped tests. Results default to `build-release-dali-container/`.
`TRITON_IMAGE`, `DALI_TEST_OUTPUT_DIR`, `GTEST_SOURCE_DIR`, `GLOG_INCLUDE_DIR`,
and `GFLAGS_INCLUDE_DIR` override those defaults. The default Triton 26.08 image
contains DALI 2.2.0, matching the dependency pin. Do not mix
serialized artifacts, custom plugins, and C libraries from different versions.

## Contributing

When adding new inference backends, use
[Adding an Inference Backend](ADDING_BACKEND.md) as the checklist. Keep the
backend ID and CMake metadata in `cmake/BackendRegistry.cmake`; this document
should only include backend-specific operational notes that users need at setup
time.

## Available Scripts

### Dependency setup

<!-- GEN:setup-scripts-table -->
| Script | Backend / purpose |
|---|---|
| `setup_dependencies.sh` | Unified dispatcher — delegates to the script below for the chosen `--backend` |
| _(none)_ | OpenCV DNN — system package — no script needed |
| `setup_onnx_runtime.sh` | ONNX Runtime |
| `setup_libtorch.sh` | LibTorch |
| `setup_libtensorflow.sh` | TensorFlow C++ — alternative pip path via `setup_tensorflow_pip.sh` |
| `setup_tensorrt.sh` | TensorRT — manual NVIDIA download required first |
| `setup_openvino.sh` | OpenVINO |
| `setup_ggml.sh` | GGML |
| `setup_tvm.sh` | Apache TVM — builds from source — see TVM_BUILD_GUIDE.md |
| `setup_migraphx.sh` | MIGraphX — installs from ROCm apt repo — requires ROCm |
| `setup_cactus.sh` | Cactus — **ARM64 only** — fails fast on x86_64 |
| `setup_llamacpp.sh` | llama.cpp |
| `setup_executorch.sh` | ExecuTorch — builds from source — do not delete cmake-out after install |
| `setup_litert.sh` | LiteRT — formerly TensorFlow Lite - builds from TensorFlow source |
| `setup_dali.sh` | NVIDIA DALI — GPU preprocessing, not an inference engine - extracts the C++ distribution from the nvidia-dali wheel |
| _(none)_ | NERT (Neuriplo Engine Runtime, experimental) — experimental first-party engine, fetched from olibartfast/nert by CMake at the pinned release tag; no script needed |
| _(none)_ | XSE (XLA Serving Engine, experimental) — experimental, requires building openxla/xla-serving from source; no official releases yet |
| `build_cactus.sh` | Build the Cactus Docker image (ARM64 only) |
<!-- /GEN:setup-scripts-table -->

### Testing

| Script | Purpose |
|---|---|
| `test_backends.sh` | Build and run tests for one or all backends |
| `run_complete_tests.sh` | Full test suite with result aggregation |
| `validate_test_system.sh` | Validate test system setup |
| `setup_test_models.sh` | Download / generate test models for all backends |
| `model_downloader.py` | Download individual test models |
| `analyze_test_results.sh` | Parse and summarise test result XML files |

### Model conversion

The GGML backend loads GGUF only: an artifact whose extension is not `.gguf`
is rejected before parsing.

| Script | Purpose |
|---|---|
| `convert_onnx_to_gguf.py` | Convert an ONNX model to GGUF (F32 tensors) for the GGML backend |

## Typed LibTorch input artifacts

TorchScript archives can lose input scalar types during serialization. Neuriplo
reads a preserved graph dtype or the `neuriplo_input_dtypes.txt` extra file and
rejects inputs whose dtype is unknown. It does not infer a type from the model
name or assume FP32 for missing metadata.

The libtorch backend selects its runtime from the model path: a `.pt2` file
(case-insensitive) is an AOTInductor package; every other path is TorchScript.
The formats are not interchangeable and the loader does not fall back.

Export with the actual example tensors using
[`scripts/lib/torchscript_metadata.py`](../scripts/lib/torchscript_metadata.py):

```python
from lib.torchscript_metadata import save_torchscript, aoti_metadata

# Run from the repository's scripts directory or add it to PYTHONPATH.
save_torchscript(traced_module, "model.pt", example_inputs)

# exported_program comes from torch.export.export with the real input signature.
torch._inductor.aoti_compile_and_package(
    exported_program,
    package_path="model.pt2",
    inductor_configs={"aot_inductor.metadata": aoti_metadata(exported_program)},
)
```

The AOTInductor helper captures dtypes and static contiguous input shapes from
the compiler graph. The loader checks `input_sizes` against the compiled shapes
before running a probe. Dynamic or non-contiguous AOTI input contracts are
explicitly rejected by this helper. Existing artifacts without this metadata
need re-export; changing a filename or passing a dtype override does not repair
an unknown contract.

Use the PyTorch release pinned in `versions.env`, matching the C++ SDK. The
legacy fixture launcher accepts `PYTHON_BIN` for that Python environment and
`--output-dir` for its generated files; it no longer uses an unpinned Docker
image. These exporter and synthetic component checks do not establish real-model
or full task/backend matrix correctness.

## Reusable LibTorch CI dependencies

The SDK publisher builds `ghcr.io/olibartfast/neuriplo/libtorch-deps:<PYTORCH_VERSION>-cpu`
from the `libtorch_install` target. This Linux x86-64 CPU image contains the
LibTorch C++ archive, matching Python CPU Torch exporter environment, compiler
prerequisites and clang-tidy. It contains no model weights or project build.

All LibTorch CI matrix jobs resolve this image using the PyTorch pin from
`versions.env`. If the registry is unavailable, the complete `base` source stage
remains available. Local Docker builds use that source stage by default. To reuse
a previously built dependency image locally:

```bash
docker build --file docker/Dockerfile.libtorch --target libtorch_install \
  --tag neuriplo-libtorch-deps:local .
docker build --file docker/Dockerfile.libtorch --target builder \
  --build-arg BASE_IMAGE=neuriplo-libtorch-deps:local \
  --tag neuriplo-libtorch-builder:local .
```

Reuse checks the SDK's native `build-version`, required libraries/configuration,
and Python Torch's actual version. A native C++20 tensor smoke test also checks
the linked runtime's compiled configuration. A mismatched version or compute platform
fails explicitly. The CPU image must not be supplied for a CUDA SDK request.
Dependency reuse avoids repeated installation; clang-tidy still analyzes the
current sources and is not skipped.
