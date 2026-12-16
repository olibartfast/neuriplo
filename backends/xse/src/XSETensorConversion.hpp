#pragma once

#include "InferenceInterface.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Dependency-free tensor/metadata seam for the XSE backend.
//
// Everything in this header is expressed in terms of neuriplo's types and
// standard C++; it does not include XLA, IFRT, Abseil, or any XSE header. The
// production adapter (XSEInfer.cpp) maps the upstream signature/dtype/host-
// buffer APIs onto these structures, while unit tests exercise shape
// resolution, dtype mapping, metadata generation, and byte conversion without
// an XSE installation.

// The subset of IFRT element types that neuriplo can represent losslessly.
// Int8 and Bool widen on the TensorElement path (Int8 -> int32_t,
// Bool -> uint8_t), matching HostTensorConverter's documented convention.
enum class XseDType { Float32, Int32, Int64, UInt8, Int8, Bool };

// One upstream signature argument after mapping away IFRT types. `shape` uses
// std::nullopt for dimensions that are dynamic in the exported model.
struct XseArgSpec {
    bool has_signature_name = false;
    std::string name;
    XseDType dtype = XseDType::Float32;
    std::vector<std::optional<int64_t>> shape;
};

// Resolved input metadata/plan used to construct host buffers and validate
// caller bytes. Always has concrete positive dimensions.
struct XseInputPlan {
    bool has_signature_name = false;
    std::string name;
    XseDType dtype = XseDType::Float32;
    std::vector<int64_t> shape;
};

// Resolved output metadata/plan. Dynamic output dimensions are retained as -1
// until the runtime buffer supplies the concrete shape.
struct XseOutputPlan {
    bool has_signature_name = false;
    std::string name;
    XseDType dtype = XseDType::Float32;
    std::vector<int64_t> shape;
};

// Human-readable dtype name used in error messages and tests.
const char* xse_dtype_name(XseDType dtype) noexcept;

// Size of one element in host memory for a supported XSE dtype.
size_t xse_dtype_byte_size(XseDType dtype);

// Metadata datatype tag for the shared InferenceMetadata contract.
TensorDataType xse_metadata_dtype(XseDType dtype);

// RawOutputTensor datatype tag. Int8 widens to INT32 and Bool maps to UINT8
// so the raw path matches get_infer_results()'s TensorElement decoding.
TensorDtype xse_raw_dtype(XseDType dtype);

// Validates a shape and computes its byte count. Rejects negative dimensions
// (including unresolved -1 placeholders) and multiplication overflow.
size_t xse_checked_byte_count(const std::vector<int64_t>& shape, size_t element_bytes);

// Computes the byte count for a shape using the dtype's element size.
size_t xse_checked_byte_count(const std::vector<int64_t>& shape, XseDType dtype);

// Resolves the input plan from the pipeline signature and the optional caller
// supplied input_sizes override (one entry per input; an empty override entry
// means "use the signature's static shape"). Static signature dimensions must
// agree with a supplied override; every dynamic dimension must be fixed by the
// override. Throws ModelLoadException on any mismatch or unresolved input.
std::vector<XseInputPlan> xse_build_input_plan(const std::vector<XseArgSpec>& inputs,
                                               const std::vector<std::vector<int64_t>>& input_sizes);

// Resolves output plans from the pipeline signature in signature order.
// Synthesizes stable names for unnamed signatures, rejects duplicate names and
// empty signatures. Throws ModelLoadException.
std::vector<XseOutputPlan> xse_build_output_plan(const std::vector<XseArgSpec>& outputs);

// Converts a raw host buffer's bytes into TensorElement values according to
// `shape` and `dtype`. Throws InferenceExecutionException when the byte count
// does not match the shape/dtype.
std::vector<TensorElement> xse_decode_typed(XseDType dtype, const std::vector<int64_t>& shape,
                                            const std::vector<uint8_t>& raw);

// Converts a raw host buffer's bytes into a RawOutputTensor. The resulting
// dtype/shape/bytes follow xse_raw_dtype()'s widening rules and are byte-for-
// byte consistent with xse_decode_typed(). Throws InferenceExecutionException
// when the byte count does not match the shape/dtype.
RawOutputTensor xse_decode_raw(XseDType dtype, const std::vector<int64_t>& shape, const std::vector<uint8_t>& raw);
