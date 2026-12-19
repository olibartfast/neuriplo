# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.11.5] - 2026-12-19

### Changed
- Build, CI, SDK base-image, and documentation references now use the `neuriplo` GitHub organization.
- SDK base images publish to and are consumed from `ghcr.io/neuriplo/neuriplo/...`.
- CMake `FetchContent` fetches `nert` from `github.com/neuriplo/nert`.

## [0.11.4] - 2026-11-28

### Validated
- Full RF-DETR detection loader in the GGML backend (`GGMLInfer.cpp`
  RF-DETR dispatch, fixed batch-1 560px): DINOv2-S backbone (global
  attention in blocks 2/5/8) + C2f projector + neck encoder tower +
  top-300 selection + 3-layer deformable decoder + head, exposed
  app-facing as `dets [1,300,4]` + `labels [1,300,91]` (intermediates
  follow for parity tests). `GgufRfdetrDecoderLayer12Parity` green
  (L1/L2 norm3 max `3.91e-02`/`2.57e-02`, budget `1e-1`);
  `GgufRfdetrHeadParity` green (dets max `2.10e-02`, labels top-1
  **300/300**). App gate in neuriplo-infer (`--type=rfdetr`,
  `data/dog.jpg`): exit 0, detections identical to ORT. Numbers in
  `specs/2026-11-16-rfdetr-gguf/validation.md` (S-1–S-3, S-5).
- Full RF-DETR-seg loader in the GGML backend (seg dispatch on
  `segmentation_head.bias`, fixed batch-1 432px): 12-block DINOv2-S
  backbone (global attention in blocks 3/6/9) + C2f projector + neck +
  top-200 selection + 4-layer deformable decoder + head + mask branch
  (bilinear Resize 36→108, 4x depthwise blocks, spatial 1x1 proj,
  query MLP, Einsum + bias → masks `[1,200,108,108]`), exposed
  app-facing as `dets` + `masks` + `labels`. `GgufRfdetrSegHeadParity`
  green (dets max `1.19e-02`, labels top-1 **200/200**, masks max
  `4.47e-01` / mean `2.59e-02`). Native exact `depthwise_conv3x3` op
  (`GGMLOpsParity.DepthwiseConv3x3Seg` max `2.38e-07`; ggml_conv_2d is
  ~1e-3 off here and the mask branch amplifies it coherently). App
  gate in neuriplo-infer (`--type=rfdetrseg`, `data/dog.jpg`): exit 0,
  mask IoU 1.0 vs ORT on every kept instance. Numbers in
  `specs/2026-11-16-rfdetr-gguf/validation.md` (S-4, S-5).

### Removed
- ONNX-subset frontend (`backends/ggml/src/GGMLOnnx.{hpp,cpp}`) and
  multi-input/multi-output graph executor (`backends/ggml/src/GGMLGraph`)
  plus their fixtures and tests: strict-GGUF-only decision, the GGML backend
  loads `.gguf` weights only (written by
  `scripts/convert_onnx_to_gguf.py`) and rejects any other extension.
  Native helpers (`GGMLOps`) and their parity tests stay.

### Added
- `scripts/convert_onnx_to_gguf.py` carries FLOAT graph-Constant tensors as
  well as initializers, and recognizes the RF-DETR 91-class head contract
  (`class_embed.bias` plus a 2D `[256,91]` class weight). The backend
  topology is landed (see Validated above); app-facing outputs lead with
  `dets`/`labels` so the stock `RfDetrPostprocessor` applies.
- Reusable GGML transformer op helpers (`backends/ggml/src/GGMLOps.{hpp,cpp}`):
  LayerNorm, erf-GELU, MatMul/Linear, single-head scaled dot-product
  attention, I32 row Gather, and TopK indices. Op-level and tiny-block parity
  tests are in `GGMLOpsParityTest`; full RT-DETR graph execution remains
  blocked on multi-input/INT64 support and a generic ONNX-subset importer.
- YOLOv8n-seg path for the `GGML` backend: the loader now returns every graph
  output (detection `[1,116,8400]` plus prototype masks `[1,32,160,160]`) and
  builds the cv4 mask-coefficient head and proto branch from real weights.
  ORT parity on gray/zeros/gradient: `output0` max-cell agreement and
  max-abs-diff ~1.5e-3, `output1` max-abs-diff ~1.7e-3 (adopted 1e-2).
- YOLOv8n detection path for the `GGML` backend: full CSP stem + C2f + SPPF +
  PAN + decoupled head + in-graph DFL from real weights, returning the raw
  `[1,84,8400]` tensor. ORT parity: max-cell agreement on gray/zeros/gradient
  inputs, max-abs-diff ~2e-3 vs adopted 1e-2 tolerance.
- Real ResNet18 classifier path for the `GGML` backend: `GGMLInfer` parses a
  GGUF (F32) weight file produced by `scripts/convert_onnx_to_gguf.py`, builds
  the full stem + 8-block + GAP + FC graph with BatchNorm folded at load, and
  returns computed logits. ORT parity on identical inputs: top-5 exact,
  max-abs-diff ~6e-06 (tolerance 1e-3). `use_gpu=true` now fails fast instead
  of silently running CPU; backend-buffer allocation failure is fatal.
- Optional TensorFlow GPU image: `docker/Dockerfile.libtensorflow` accepts
  `TF_BASE_IMAGE` and `TF_GPU=1` to build from a pinned CUDA/cuDNN runtime while
  the CPU image stays the default, and `scripts/setup_tensorflow_pip.sh --gpu`
  validates the NVIDIA driver and CUDA 12.x / cuDNN 9.x libraries. A
  `use_gpu=true` request with no visible GPU device now fails the load with
  `ModelLoadException` instead of silently running on CPU. The GPU image build
  path is added; no live GPU run is claimed.

### Fixed
- Harden the GGUF loader against malformed tensor metadata: reject wrapping
  tensor offsets/end ranges, overflowed element counts, zero-length names and
  duplicate rank entries before allocating or reading tensor data. Regression
  fixtures cover malformed offsets/dimensions, duplicate ranks, zero-sized
  initializers and tensor names longer than 64 characters.
- Support data-dependent TensorRT outputs with bounded buffers, concrete runtime shapes, truthful dynamic metadata, empty tensors and safe context reloads.

- Bind OpenCV 5 graph inputs by their real names, shapes and dtypes; preserve
  INT64 inputs and integer output tensors for RT-DETR and open-vocabulary models.
- Build ExecuTorch optimized CPU kernels and link their combined registration
  target for XNNPACK SDKs; avoid duplicate runtime registration in backend tests.
- Enable XNNPACK subgraph reshaping in LiteRT CPU inference so reconverted
  EdgeCrafter outputs match ONNX; own the delegate until interpreter destruction
  and keep runtime/delegate archives in one link rescan group.

## [0.11.3] - 2026-10-30

### Added
- Prebuilt ExecuTorch SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/executorch-deps:<EXECUTORCH_VERSION>` in the
  standalone EXECUTORCH build job, falling back to the full source build.
  `docker/Dockerfile.executorch` accepts the same image via `BASE_IMAGE` and
  skips clone/requirements/compilation through the shared version stamp.
- Prebuilt TensorFlow SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/tensorflow-deps:<TENSORFLOW_VERSION>` and
  compiles only neuriplo itself, falling back to the full pip-based install.
  `docker/Dockerfile.libtensorflow` accepts the same image via `BASE_IMAGE`
  and skips the pip install and library staging on version-stamp match.
- Prebuilt OpenVINO SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/openvino-deps:<OPENVINO_VERSION>` and compiles
  only neuriplo itself, falling back to the full source build when the pull
  fails. `docker/Dockerfile.openvino` accepts the same image via `BASE_IMAGE`
  for local reuse.
- Prebuilt llama.cpp SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/llamacpp-deps:<LLAMACPP_VERSION>` and compiles
  only neuriplo itself, falling back to the full source build when the pull
  fails. `docker/Dockerfile.llamacpp` accepts the same image via `BASE_IMAGE`
  for local reuse.
- Prebuilt GGML SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/ggml-deps:<GGML_VERSION>` and compiles only
  neuriplo itself, falling back to the full source build. `docker/Dockerfile.ggml`
  accepts the same image via `BASE_IMAGE` and skips the source build through
  the shared version stamp.
- Prebuilt LiteRT SDK base image on GHCR: CI resolves
  `ghcr.io/olibartfast/neuriplo/litert-deps:<LITERT_VERSION>` and compiles
  only neuriplo itself, falling back to the full source build when the pull
  fails. `docker/Dockerfile.litert` accepts the same image via `BASE_IMAGE`
  for local reuse.
- Prebuilt TVM SDK base image on GHCR (`tvm-deps:<TVM_VERSION>`), same
  pull-or-fallback scheme; `docker/Dockerfile.tvm` skips the source clone
  when a matching version stamp is present.

### Fixed
- Preserve TVM source dependencies when a prebuilt SDK pull fails; skip compilation when its version stamp matches.
- Publish each TorchScript graph input's real scalar type in the LibTorch public metadata instead of advertising every input as FP32, so auxiliary INT32/INT64/BOOL tensors are packed with their actual datatype. Untyped graph inputs keep the previous FP32 default with an explicit warning until the exporter records dtypes.

- Report LiteRT image inputs in the NCHW layout consumed by the backend and translate requested image sizes to native NHWC, preventing metadata-driven preprocessing from transposing twice.

## [0.11.2] - 2026-10-28

### Fixed
- Reject OpenCV DNN buffers with invalid dimensions or mismatched Float32 byte counts, including the batch dimension, before creating a blob.
- Keep the TensorFlow Docker runtime at the declared version instead of upgrading it transitively through unused tensorflow-hub; fail tests when a supplied real model cannot load.
- Preserve full OpenVINO input rank and static text-query counts; reject undersized input buffers before binding host memory.
- Transpose LiteRT image inputs using their actual element byte width, including UInt8.
- Advertise TensorFlow input datatypes and reject unsupported ranks or mismatched input byte sizes.

## [0.11.1] - 2026-10-26

### Fixed
- Reject OpenCV 5 GPU requests even on CPU-only builds before loading a model;
  explicitly select the AUTO engine for CPU inference.
- Fail classifier tests when a supplied model cannot load instead of using mocks.

### Added
- OpenCV 4.6/5.0 source-build CI matrix with mandatory real ONNX value, shape,
  raw-buffer, and OpenCV 5 rejection tests.

## [0.11.0] - 2026-10-25

### Changed
- Declare OpenCV 5.0.0 as the recommended OpenCV DNN release, separately
  from the supported minimum of 4.6.0. OpenCV 4.x remains compatible; 5.x
  uses the CPU DNN engine and requires ONNX instead of Darknet weights.
- **Default backend: NERT**, replacing OpenCV DNN for a bare configure.
  NERT is an experimental, correctness-first ONNX runtime, pinned to released
  `v0.2.0`. The default build requires CMake 3.16+, glog, and network access
  for FetchContent or `-DFETCHCONTENT_SOURCE_DIR_NERT=<path>`; it needs neither
  OpenCV nor a vendor SDK. Supported ONNX operator/schema forms cover opsets 11+.
- **Migration:** use a fresh build directory or `cmake --fresh` (CMake 3.24+)
  to clear cached backend selections. To retain OpenCV DNN, configure with
  `-DDEFAULT_BACKEND=OPENCV_DNN` and install its dependencies. Rebuild NERT
  consumers for the updated graph/node layouts. The consumer C ABI and
  exported C symbol set remain unchanged.
- `NEURIPLO_BACKENDS` includes the compiled default unless `DEFAULT_BACKEND`
  is explicitly overridden. CPU remains the NERT default; CUDA is opt-in
  with `NEURIPLO_NERT_CUDA=ON`, and GPU requests never silently fall back to CPU.
- Runtime pins and tooling: TensorRT 11.2.1.2 (CUDA 13.3 distribution,
  CUDA 13.4.1 toolkit), ONNX Runtime 1.28.0, OpenVINO 2026.3.0,
  LibTorch 2.14.0 and DALI 2.2.0. Download/archive handling is updated;
  OpenVINO conversion uses the `openvino` wheel and `ovc`.
- LibTorch-enabled builds require C++20; other builds remain C++17.
  AOTInductor packages must be exported by the matching PyTorch release.

### Added
- LibTorch AOTInductor `.pt2` loading/export alongside TorchScript, with explicit
  input shapes and CPU/CUDA device matching.
- NERT adapter and model-parity coverage for the supported YOLO, transformer,
  depth and pose exports. Typed float32/int64/bool outputs are preserved.
- Backend-scoped CI matrices and strict warning/sanitizer coverage for the
  default NERT library and engine targets. The NERT fixture test registers
  only when `NERT_FIXTURE` is supplied; registered tests fail on missing fixtures.

### Fixed
- NERT host warning flags are scoped to C++ so the CUDA build also works with
  `WERROR=ON`.
- Plugin dtype validation no longer evaluates malformed enum representations,
  preserving rejection diagnostics without UBSan invalid-enum reports.
- NERT loading and shape/movement fixes cover repeated value-info entries,
  GatherElements strides, unconsumed outputs, Reshape targets and broadcasting.

### Known limitations
- NERT remains experimental and correctness-first. Frozen-model task deviations
  are documented in NERT's release evidence; they are not raw-output equality
  or production-performance guarantees.
- Full-catalog native AMD/ROCm parity and persistent AMD GPU CI are accepted
  known missing coverage in NERT 0.2.0. Earlier AMD checks predate its latest
  Sign/Split fixes; HIP/NVIDIA evidence is not native AMD validation.

## [0.10.0] - 2026-10-03

### Fixed
- Plugin loader: plugin metadata is validated before use. A null layer
  array, null name, null shape with `ndim > 0`, rank above the host bound, or
  unknown `element_type` rejects the backend with a diagnostic naming the
  plugin path, the layer and the field. Before, these were undefined
  behaviour, and an unknown dtype was silently treated as Float32.
- Plugin loader: plugin outputs are validated before they are read. Null
  pointers, negative dimensions, an unknown dtype, and a `size_bytes` that is
  not exactly element size × shape product throw
  `InferenceExecutionException` instead of being dereferenced. An unknown
  dtype no longer yields an empty element vector in the variant view.
- Plugin loader: `release_outputs` is called exactly once for every
  successful `infer`, including when the host rejects the outputs or the copy
  throws. Before, those paths leaked plugin memory.
- Plugin loader: descriptor lookup is thread-safe. `find_plugin_backend`
  locks, its pointers stay valid across later loads, and
  `get_plugin_backends()` returns a snapshot rather than a reference to a
  vector that a concurrent load could reallocate.

### Added
- First-party `NATIVE` backend: an ONNX loader with a typed graph IR, static
  shape inference, a liveness-based arena memory planner, CPU reference
  kernels (Conv/Gemm/MatMul/Add/Relu/MaxPool/ReduceMean/Reshape), a sequential
  executor, and the `InferenceInterface` adapter. The adapter is validated
  elementwise against `ONNX_RUNTIME` on the ResNet-18 fixture (max abs diff
  3.15e-05, budget 1e-4); a GPU request is rejected in this phase.
- Consumer C ABI, `include/neuriplo/neuriplo_c.h` (`NEURIPLO_C_API_VERSION`
  1): a stable, versioned entry point that any language or toolchain can use.
  It covers the engine lifecycle, backend listing, metadata views, inference
  with library-owned results, status codes with a thread-local error message,
  a log callback, and a documented thread-safety contract. Calls to
  `neuriplo_infer` on one engine are serialised by a per-engine lock.
- Header-only C++ wrapper, `include/neuriplo/neuriplo.hpp`: move-only
  `neuriplo::Engine` and `neuriplo::Result` over the C ABI, with errors
  thrown as `neuriplo::Error` on the application's side.
- Install rules and packaging: `cmake --install`, a CMake package
  (`find_package(neuriplo)`, target `neuriplo::neuriplo`), and a relocatable
  `neuriplo.pc`. `NEURIPLO_INSTALL` defaults to ON only for a top-level
  build.
- ABI and consumer checks: `scripts/abi/check_symbols.sh` compares the
  exported symbols against `scripts/abi/neuriplo_c.symbols`, and
  `test/consumer/run.sh` runs C, C++, pkg-config, and Python `ctypes`
  consumers against an installed prefix. Two new CI jobs, `capi-consumer`
  and `capi-tsan`, run them.
- `docs/C_API.md`: lifecycle, ownership, errors, threading, logging,
  versioning, and examples in C, C++, Python, and C#/Unity.
- `PluginAbiContractTest`: plugin ABI contract suite with first-party,
  dependency-free fixture plugins. It is built and run in every configuration
  (no vendor SDK), and covers load-time rejections, malformed metadata and
  outputs, release ownership, concurrency, and isolation.
- `docs/PLUGIN_BACKENDS.md`: packaging layout, dependency discovery,
  versioning policy, the host validation contract, and a deployment example.

## [0.9.1] - 2026-09-11

### Fixed
- `TensorRT`: device buffers are keyed by tensor name instead of assumed
  all-inputs-first positional indexing. TensorRT does not guarantee that the
  engine's I/O enumeration groups inputs before outputs, while every buffer
  read, address assignment, and importantly the new `get_infer_results_raw()`
  copy did. Interleaved-enumeration engines copied from another tensor's
  device buffer; these engines now read from their own allocations. Engines
  with conventional input-then-output enumeration are unaffected, and all eight
  TensorRT GPU tests pass.
- `TensorRT`: reinitialization now stages replacement resources and preserves
  the working engine when loading or allocating the replacement fails.
  `initializeBuffers()` also rebuilds `InferenceMetadata` for the replacement
  engine and restores the previous metadata if replacement fails, so metadata
  no longer describes the engine from the initial construction.
- `DALI`: advertise external inputs as Int8/Bool where applicable rather than
  silently falling back to Float32, and reject input types with no metadata
  representation instead of advertising them as Float32.
- `DALI`: unnamed outputs are addressed positionally (`output0`, ...) in
  metadata instead of fabricating `preprocessed`/`IMAGE_SHAPE` names for any
  pipeline. Use `|outnames=` for semantic names. Consumers that matched
  `preprocessed`/`IMAGE_SHAPE` in unspecified-pipeline metadata must switch to
  `outnames=` or positional names. The `kPreprocessedOutputName` and
  `kImageShapeOutputName` constants remain available for source compatibility,
  but no longer name runtime metadata.
- `DALI`: reject rank-1 dynamic inputs whose byte count is not a multiple of
  the element type's size, and reject declared shapes that overflow a signed
  element count before DALI receives them.
- `setup_dependencies.sh`: the DALI install honors `-r/--root` by forwarding
  the dependency root into `setup_dali.sh`; generated env blocks add `$DALI_DIR`
  to the shared-library search path, where `setup_dali.sh` actually places
  `libdali.so`, rather than a nonexistent `lib/` subdirectory.
- DALI output 1 documentation now matches the generator's `(H, W)` shape,
  while backend setup and pipeline generation live in the dependency guide.
  Deployment artifacts are generated with the DALI version pinned in
  `versions.env`.

## [0.9.0] - 2026-09-10

### Added
- Spec-driven project constitution under `specs/`: mission, technical
  boundaries, a status-bearing roadmap, and the three-document feature-packet
  workflow for new or actively changing phases.
- `DALI` backend: hosts a serialized NVIDIA DALI pipeline in-process through
  the DALI C API, pure C++ at inference time. Not an inference engine -- it
  fills the same `InferenceInterface` slot so a serving pipeline can chain
  GPU preprocessing (nvJPEG decode, letterbox, normalize) ahead of a model
  such as a TensorRT engine. Feed it encoded image bytes; it returns the
  preprocessed tensor plus an `IMAGE_SHAPE` output carrying the source
  dimensions, which downstream postprocessing needs to map results back onto
  the original frame. Enable with `-DDEFAULT_BACKEND=DALI` (or add `DALI` to
  `NEURIPLO_BACKENDS`) and `-DDALI_DIR=<dir>`; pipelines are authored offline
  with `export/dali/generate_yolo_pipeline.py`, which reproduces the
  neuriplo-tasks YOLO letterbox exactly (centered padding, zero fill,
  `antialias=False`). Both `libdali.so` and `libdali_operators.so` are linked,
  and `daliInitOperators()` is called at first use -- without either, every
  pipeline fails at run time with `No schema found for operator
  "decoders__Image"`.
- `DALI` backend: postprocessing pipelines. The backend now discovers whatever
  external sources a pipeline declares and feeds them in order, so a
  postprocessing stage that consumes model outputs works the same way as
  preprocessing. GPU preprocessing, inference, and postprocessing can be chained,
  but the current byte-buffer interface still copies outputs to host memory
  between stages; this is not a zero-copy device-to-device interface.
  `model_path` carries optional suffixes: `|plugin=<lib.so>` for custom DALI
  operator plugins, `|out=CxHxW` for the declared output shape, and
  `|outnames=A,B,...` for named positional outputs. Pipelines are serialized
  inside the NVIDIA container (`export/dali/generate_pipelines.sh`) rather
  than a host virtualenv, since a serialized pipeline and its operator plugin
  are tied to one DALI version. The source-dimensions tensor is now INT64
  (height, width).
- Windows/MSVC CI coverage: an OPENCV_DNN build job, an ONNX_RUNTIME build job
  with `ctest`, and a standalone public-headers project built with glog only,
  where OpenCV is never installed, proving the public headers compile without
  OpenCV and without relying on it for transitive `std` headers.

### Changed
- `TensorRT` backend: implements `get_infer_results_raw()` instead of
  inheriting the default, which routed through `get_infer_results()` and
  materialised one 16-byte `std::variant` per output scalar before
  re-serialising it. For a YOLO26m-seg engine that was ~2.6M scalars, roughly
  42 MB of variant vector built and walked twice per inference. Outputs are now
  copied device-to-host straight into the destination byte buffer. Measured on
  an RTX 3060 Laptop through neuriplo-kserve-runtime, server-side, same engine
  and same frames: an all-CPU pre/post ensemble went 148.0 -> 123.5 ms, GPU
  preprocessing 123.6 -> 78.7 ms, and full GPU pre+post 70.9 -> 26.8 ms
  (2.65x). Detections are unchanged -- a 50-frame agreement run reproduced the
  recorded baseline exactly (701 reference, 739 candidate, 641 matched).
- `TensorRT` backend: the per-inference CUDA stream is RAII-owned and
  explicitly synchronised after `enqueueV3` rather than leaking on the binding
  error paths and relying on the legacy default stream to synchronise for it.
- `TensorRT` backend: reported tensor shapes keep the batch dimension, for
  inputs and outputs alike. The backend previously dropped it, so a model
  served through TensorRT advertised `[3,H,W]` where the ONNX Runtime backend
  advertised `[1,3,H,W]`, and any client valid against one backend was
  rejected with HTTP 400 "invalid shape for input" against the other. The
  engine's own leading dimension is authoritative; when it is dynamic, the
  configured batch size is reported. Consumers must stop prepending an extra
  batch dimension to reported TensorRT shapes and update rank assumptions;
  constructor `input_sizes` still exclude the batch dimension.
- Public headers no longer include OpenCV, even transitively. OpenCV belongs
  to the `OPENCV_DNN` backend alone: it is linked only from that backend's
  CMake branch, the test suite builds its inputs without OpenCV, and the
  includes the headers used to lean on OpenCV for are provided explicitly.
  Consumers must now include and link OpenCV directly when they use it.
- `OPENCV_DNN` backend: builds against OpenCV 4.6+ and 5.x. OpenCV 5 removes
  legacy importers including Darknet, Caffe, and Torch; use OpenCV 4.x or
  convert affected models to ONNX. Its default DNN engine is CPU-only, so
  CUDA-enabled OpenCV 5 builds reject GPU requests rather than silently
  ignoring them; pass `use_gpu=false` or use OpenCV 4.x for CUDA inference.
- Dependency validation checks installed-version metadata where available
  rather than trusting directory names, and warns about drift from the
  `versions.env` pin. Source-built backends use a `neuriplo-version.txt`
  stamp written only after a successful build and install, so bumping a pin
  no longer silently reuses a stale installation. GGML, llama.cpp, Cactus,
  and ExecuTorch setup stage new installs before replacing the old ones;
  this is not a transactional-install guarantee for every setup script.
- LibTorch setup picks the CUDA or CPU build deliberately: it keeps the family
  of an existing installation, otherwise selects the newest CUDA build
  published for the pinned PyTorch release that the local driver supports,
  when CUDA is wanted. With no existing variant and no driver capability
  reported by `nvidia-smi`, it selects CPU even if a CUDA toolkit is installed.
  An existing CUDA installation with no detected driver instead requires an
  explicit decision; failed CUDA download probes do not silently select CPU.
  Override with `LIBTORCH_VARIANT` (a CPU-only build runs on CPU regardless
  of `use_gpu`).

### Fixed
- `DALI`: reject serialized pipelines with maximum batch sizes other than one,
  decode INT32/INT64 legacy results without loss, and report every output's
  actual datatype and batch-inclusive shape. Output-name counts are checked.
  Older pipelines without datatype declarations require a successful inference
  before metadata retrieval; regenerate metadata-first deployments with explicit
  `output_dtype` declarations. The preprocessing generator supplies them.
- `DALI` integration test: expect the current preprocessing generator's INT64
  `(height, width)` output rather than the obsolete three-element INT32 shape.
- `OPENCV_DNN` integration test: pass the fixture's input dimensions when
  constructing the backend, so a valid model does not fall back to mock
  inference because the dimensions were omitted.
- `DALI` backend: reject an external input whose declared shape needs more
  bytes than the supplied buffer holds. `daliSetExternalInput` takes no
  destination length, so this previously became an out-of-bounds read inside
  the library with no diagnostic. The output copy is likewise redzone-checked,
  because `daliOutputCopy` has the same no-length signature and a
  `daliTensorSize` that under-reported would corrupt the heap silently.
- `ONNX_RUNTIME`: an installed runtime older than the build headers now raises
  a named `ModelLoadException` instead of faulting on the first ONNX Runtime
  call past every catch clause (the C++ API table pointer is a null deref
  before then). The Windows runtime DLLs are also staged where the loader
  looks first, so version mismatches are rejected rather than depending on
  PATH order.
- `TensorRT`: the logger outlives the runtime, engine and execution context;
  `createInferRuntime()` stores only a reference, and a function-local logger
  died with the function that created it, so the next TensorRT diagnostic
  called through a freed vtable. `TRTInfer` is also non-copyable: its
  destructor frees every device buffer, and the implicit copy would have
  freed them twice.
- Windows: a test executable that fails before it can report (missing DLL,
  fault in static initialisation) no longer hangs the CI job for hours --
  error dialogs are suppressed and the test step runs under a bounded
  timeout.

## [0.8.0] - 2026-06-14

### Added
- LiteRT now registers custom TensorFlow Lite kernels required by models that
  depend on non-builtin TFLite operators.

### Fixed
- OpenVINO and ExecuTorch backends handle ecdet dual-input models without
  hard-coded model-name assumptions, keeping backend setup model-agnostic.

## [0.7.0] - 2026-06-13

### Added
- Tensor datatype metadata: `TensorDtype` enum and datatype fields on
  `InferenceMetadata`; ONNX Runtime and TensorRT backends report real tensor
  datatypes from model metadata instead of assuming float32.
- Plugin metadata ABI v2: `neuriplo_layer_info_t` now carries
  `element_type`, so dlopen plugins preserve non-FP32 tensor datatypes across
  the host boundary (`NEURIPLO_PLUGIN_ABI_VERSION` bumped to 2).

## [0.6.0] - 2026-06-12

### Added
- Multi-backend builds: the `NEURIPLO_BACKENDS` CMake list compiles several
  backends into one library, with runtime lookup through
  `BackendRuntimeRegistry` (`get_registered_backends`,
  `find_backend_registration`) and a new `EngineOptions` overload of
  `setup_inference_engine` for explicit backend selection. Single-backend
  `DEFAULT_BACKEND` builds are unchanged.
- dlopen backend plugins behind a stable C ABI
  (`include/neuriplo/plugin_abi.h`): per-backend
  `libneuriplo_backend_<id>.so` targets via `NEURIPLO_PLUGIN_BACKENDS`, a
  generic plugin shim over existing backend factories, and an
  `RTLD_LOCAL` host loader with ABI version checks and
  `NEURIPLO_PLUGIN_DIR` discovery. Plugin dependency conflicts (e.g.
  llama.cpp + GGML) are isolated per plugin.
- Raw typed-buffer output API: `RawOutputTensor{dtype, bytes, shape}` and
  `InferenceInterface::get_infer_results_raw`, letting consumers receive
  outputs as typed contiguous bytes instead of per-element `TensorElement`
  variants. ONNX Runtime and OpenCV-DNN override the raw path; the default
  implementation adapts `get_infer_results()` so all other backends keep
  working unchanged.
- Optional ccache support to speed up non-release builds.
- Library roadmap (`specs/roadmap.md`) and the ORT execution-provider guide
  (`docs/ORT_EXECUTION_PROVIDERS.md`).

### Changed
- `setup_inference_engine` no longer lets vendor exceptions (e.g.
  `cv::Exception` from an unreadable or unparseable model) propagate to the
  caller: every load failure is logged and surfaces as a `nullptr` return,
  matching the contract already used for `InferenceException`. Consumers that
  caught vendor exception types around engine setup must switch to checking
  the returned pointer (neuriplo-infer adapted in its v0.6.1).

### Fixed
- GGML backend frees its backend handle on constructor failure.
- Hardened backend failure paths and plugin builds when consumed as a
  subdirectory.
- CI reliability: reclaim runner disk before backend image builds, retry
  Docker Buildx bootstrap on registry flakes, and suppress an ONNX Runtime
  internal leak in LeakSanitizer runs.

## [0.5.0] - 2026-06-07

### Added
- Design-pattern-driven backend architecture: Abstract Factory per backend
  (`IBackendRuntimeFactory` plus a `*RuntimeFactory` for each of the 13 backends),
  a `BackendRuntimeRegistry` for runtime factory lookup, and a `ModelRunner` bridge
  over `InferenceInterface`.
- Backend decorators (`CachingBackend`, `LoggingBackend`, `ProfilingBackend`,
  `QuantizedBackend`) layered on a shared `BackendDecorator` base.
- Explicit backend lifecycle/state model (`BackendState`) wired across all backends,
  with lifecycle hooks added to `InferenceInterface`.
- Tensor-conversion abstractions (`ITensorConverter`, `HostTensorConverter`,
  `IAllocator`) and a dedicated patterns test suite (`PatternsTest.cpp`).
- Local code-quality tooling: clang-format, clang-tidy, cppcheck, and sanitizer
  scripts under `scripts/quality/`, pre-commit/pre-push git hooks, and
  `docs/CODE_QUALITY.md` plus `docs/ARCHITECTURE.md`.

### Changed
- `setup_inference_engine` now constructs backends through the Abstract Factory
  while preserving its existing signature and `unique_ptr<InferenceInterface>`
  return type (cross-repo contract with neuriplo-infer unchanged).
- Documentation now references the renamed sibling repositories
  (`vision-inference` → `neuriplo-infer`, `vision-core` → `neuriplo-tasks`) in
  `Readme.md` and `docs/ARCHITECTURE.md`.

### Fixed
- Backend load failures now set a `Failed` state and throw `ModelLoadException`
  instead of calling `std::exit(1)`, making failures observable to callers.
- Registered `TVMRuntimeFactory` in `setup_inference_engine` and corrected
  `ModelRunner` Failed-state handling and decorator cache keys.

## [0.4.0] - 2026-05-28

### Added
- LiteRT backend integration for `.tflite` FlatBuffer models, including CMake
  registration, setup script, Docker/CI coverage, and GTest smoke coverage.

### Changed
- Backend test orchestration, reports, validation scripts, and dependency docs
  now include ExecuTorch and LiteRT in the supported backend matrix.

### Fixed
- LiteRT backend now transposes NCHW input data to NHWC before model inference,
  matching the pattern used by the TensorFlow backend. Without this, vision
  models silently produce garbage because channel and spatial dimensions are
  swapped but byte counts match.

## [0.3.0] - 2026-05-21

### Added
- Configurable ONNX Runtime execution providers via `NEURIPLO_ORT_EP`, with CMake
  build gates for TensorRT, OpenVINO, MIGraphX, QNN, XNNPACK, CANN, and Vitis AI EPs
- ExecuTorch delegate selection for `xnnpack` and `portable`, including matching
  `.pte` export flow and delegate documentation
- ExecuTorch v1.2.0 backend for PyTorch edge inference
- llama.cpp multimodal VLM support via libmtmd
- MIGraphX AMD ROCm graph inference backend
- Cactus GGUF-native text generation backend (ARM64 / Jetson support)
- Auto-generated backend list sections from `backends.yaml`
- Setup scripts for Cactus, llama.cpp, and MIGraphX (`scripts/setup_*.sh`)
- `TROUBLESHOOTING.md` with CI/inference debugging patterns
- Pre-commit act hook and pre-push clang-format / docs-sync checks

### Changed
- Centralized backend registry metadata in `cmake/BackendRegistry.cmake`
- Complete rewrite of `docs/DEPENDENCY_MANAGEMENT.md`

### Fixed
- llama.cpp backend lifecycle, template loading, and test stability
- llama.cpp chat-template API migration to b9049 / b9085
- `llama_kv_cache_clear` replaced with `llama_memory_clear` after upstream removal
- `-march=native` removed / guarded by architecture to support ARM/aarch64 CI
- ExecuTorch cmake `configure_file` using `COPYONLY` for `generate_model.sh`
- Cactus x86_64 guard and ARM arch-detection build fixes
- Pinned `GGML_VERSION=v0.11.0`, `LLAMACPP_VERSION=b9049`, `CACTUS_VERSION=v1.14`
- libmtmd linking in LLAMACPP cmake and Dockerfile validation
- CI disk-space failures in LibTensorFlow and LibTorch Docker builds

## [0.2.0] - 2026-03-31

### Changed
- Expanded CI coverage across CPU backends and TensorRT-related lint/build checks
- Added canonical `VERSION` and `CHANGELOG.md` release metadata on `develop`

### Fixed
- Sanitizer and `-Werror` build issues across backend test and mock code
- OpenVINO AddressSanitizer failures caused by `libtbbbind` deep-bind conflicts
- TensorRT Docker build handling for non-GPU environments

## [0.1.0] - 2026-03-02

### Added
- Unified inference backend abstraction (`InferenceInterface`)
- Backend implementations: OpenCV DNN, ONNX Runtime, LibTorch, TensorRT, OpenVINO, LibTensorFlow, GGML, TVM
- Centralized backend version management via `versions.env`
- CMake-based backend selection and linking (`SelectBackend`, `LinkBackend`)
- Dependency validation framework (`DependencyValidation.cmake`)
- FindTensorFlow CMake module
- Docker CI with matrix strategy for CPU backends
- Docker build files for all backends
- GTest-based test suite
- Git-flow branch policy enforcement via GitHub Actions

[Unreleased]: https://github.com/neuriplo/neuriplo/compare/v0.11.5...HEAD
[0.11.5]: https://github.com/neuriplo/neuriplo/compare/v0.11.4...v0.11.5
[0.11.3]: https://github.com/neuriplo/neuriplo/compare/v0.11.2...v0.11.3
[0.11.2]: https://github.com/neuriplo/neuriplo/compare/v0.11.1...v0.11.2
[0.11.1]: https://github.com/neuriplo/neuriplo/compare/v0.11.0...v0.11.1
[0.11.0]: https://github.com/neuriplo/neuriplo/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/neuriplo/neuriplo/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/neuriplo/neuriplo/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/neuriplo/neuriplo/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/neuriplo/neuriplo/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/neuriplo/neuriplo/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/neuriplo/neuriplo/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/neuriplo/neuriplo/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/neuriplo/neuriplo/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/neuriplo/neuriplo/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/neuriplo/neuriplo/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/neuriplo/neuriplo/releases/tag/v0.1.0
