#include "XSETensorConversion.hpp"

#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

constexpr int64_t kDynamicDim = -1;

std::vector<int64_t> static_output_shape(const XseArgSpec& spec) {
    std::vector<int64_t> shape;
    shape.reserve(spec.shape.size());
    for (const std::optional<int64_t>& dim : spec.shape) {
        if (!dim.has_value()) {
            shape.push_back(kDynamicDim);
        } else {
            shape.push_back(*dim);
        }
    }
    return shape;
}

void require_supported_dtype(XseDType dtype, const char* role, const std::string& name) {
    switch (dtype) {
    case XseDType::Float32:
    case XseDType::Int32:
    case XseDType::Int64:
    case XseDType::UInt8:
    case XseDType::Int8:
    case XseDType::Bool:
        return;
    }
    throw ModelLoadException(std::string("XSE ") + role + " '" + name + "' has unsupported dtype " +
                             xse_dtype_name(dtype));
}

bool is_allowed_dynamic_shape(const XseArgSpec& spec) {
    // An empty ArgShape represents a scalar, not an unknown rank, matching
    // XSE's ToArgShape() which returns an empty vector for an empty known-rank
    // shape. All dimensions in `shape` are therefore either concrete or
    // explicitly dynamic.
    (void)spec;
    return true;
}

} // namespace

const char* xse_dtype_name(XseDType dtype) noexcept {
    switch (dtype) {
    case XseDType::Float32:
        return "f32";
    case XseDType::Int32:
        return "s32";
    case XseDType::Int64:
        return "s64";
    case XseDType::UInt8:
        return "u8";
    case XseDType::Int8:
        return "s8";
    case XseDType::Bool:
        return "pred";
    }
    return "unknown";
}

size_t xse_dtype_byte_size(XseDType dtype) {
    switch (dtype) {
    case XseDType::Float32:
        return sizeof(float);
    case XseDType::Int32:
        return sizeof(int32_t);
    case XseDType::Int64:
        return sizeof(int64_t);
    case XseDType::UInt8:
        return sizeof(uint8_t);
    case XseDType::Int8:
        return sizeof(int8_t);
    case XseDType::Bool:
        return sizeof(uint8_t);
    }
    throw std::runtime_error("unsupported XSE dtype");
}

TensorDataType xse_metadata_dtype(XseDType dtype) {
    switch (dtype) {
    case XseDType::Float32:
        return TensorDataType::Float32;
    case XseDType::Int32:
        return TensorDataType::Int32;
    case XseDType::Int64:
        return TensorDataType::Int64;
    case XseDType::UInt8:
        return TensorDataType::UInt8;
    case XseDType::Int8:
        return TensorDataType::Int8;
    case XseDType::Bool:
        return TensorDataType::Bool;
    }
    throw std::runtime_error("unsupported XSE dtype");
}

TensorDtype xse_raw_dtype(XseDType dtype) {
    switch (dtype) {
    case XseDType::Float32:
        return TensorDtype::FP32;
    case XseDType::Int32:
        return TensorDtype::INT32;
    case XseDType::Int64:
        return TensorDtype::INT64;
    case XseDType::UInt8:
        return TensorDtype::UINT8;
    case XseDType::Int8:
        // TensorDtype carries no INT8 tag. Widen to int32 to match the
        // TensorElement path rather than reinterpreting one-byte data.
        return TensorDtype::INT32;
    case XseDType::Bool:
        return TensorDtype::UINT8;
    }
    throw std::runtime_error("unsupported XSE dtype");
}

size_t xse_checked_byte_count(const std::vector<int64_t>& shape, size_t element_bytes) {
    if (element_bytes == 0) {
        throw InferenceExecutionException("XSE tensor dtype has zero element size");
    }
    const size_t max = std::numeric_limits<size_t>::max();
    size_t elements = 1;
    for (const int64_t dim : shape) {
        if (dim < 0) {
            throw InferenceExecutionException("XSE tensor shape contains an unresolved or negative dimension");
        }
        const size_t extent = static_cast<size_t>(dim);
        if (extent != 0 && elements > max / extent) {
            throw InferenceExecutionException("XSE tensor shape overflows the element count");
        }
        elements *= extent;
    }
    if (element_bytes != 0 && elements > max / element_bytes) {
        throw InferenceExecutionException("XSE tensor shape overflows the byte count");
    }
    return elements * element_bytes;
}

size_t xse_checked_byte_count(const std::vector<int64_t>& shape, XseDType dtype) {
    return xse_checked_byte_count(shape, xse_dtype_byte_size(dtype));
}

std::vector<XseInputPlan> xse_build_input_plan(const std::vector<XseArgSpec>& inputs,
                                               const std::vector<std::vector<int64_t>>& input_sizes) {
    if (inputs.empty()) {
        throw ModelLoadException("XSE pipeline exposes no inputs");
    }
    if (!input_sizes.empty() && input_sizes.size() > inputs.size()) {
        throw ModelLoadException("XSE input_sizes provides " + std::to_string(input_sizes.size()) +
                                 " entries for a pipeline with " + std::to_string(inputs.size()) + " inputs");
    }

    std::vector<XseInputPlan> plans;
    plans.reserve(inputs.size());
    std::set<std::string> seen_names;

    for (size_t i = 0; i < inputs.size(); ++i) {
        const XseArgSpec& spec = inputs[i];
        const std::string name =
            (spec.has_signature_name && !spec.name.empty()) ? spec.name : ("input_" + std::to_string(i));
        require_supported_dtype(spec.dtype, "input", name);
        if (!seen_names.insert(name).second) {
            throw ModelLoadException("XSE pipeline has duplicate input name '" + name + "'");
        }

        const bool has_override = i < input_sizes.size() && !input_sizes[i].empty();
        const std::vector<int64_t>* override_shape = has_override ? &input_sizes[i] : nullptr;

        if (override_shape != nullptr && override_shape->size() != spec.shape.size()) {
            throw ModelLoadException("XSE input '" + name + "' expects rank " + std::to_string(spec.shape.size()) +
                                     " from the model signature, got input_sizes rank " +
                                     std::to_string(override_shape->size()));
        }

        std::vector<int64_t> resolved;
        resolved.reserve(spec.shape.size());
        for (size_t d = 0; d < spec.shape.size(); ++d) {
            if (override_shape != nullptr) {
                const int64_t supplied = (*override_shape)[d];
                if (spec.shape[d].has_value() && *spec.shape[d] != supplied) {
                    throw ModelLoadException("XSE input '" + name + "' dimension " + std::to_string(d) +
                                             " is fixed to " + std::to_string(*spec.shape[d]) +
                                             " by the model signature, but input_sizes supplied " +
                                             std::to_string(supplied));
                }
                resolved.push_back(supplied);
            } else if (spec.shape[d].has_value()) {
                resolved.push_back(*spec.shape[d]);
            } else {
                throw ModelLoadException("XSE input '" + name + "' has a dynamic dimension at index " +
                                         std::to_string(d) + "; pass its full concrete shape in input_sizes");
            }
            if (resolved.back() <= 0) {
                throw ModelLoadException("XSE input '" + name + "' resolves to a non-positive dimension at index " +
                                         std::to_string(d));
            }
        }

        // Validate the total byte size at load so overflow is a load error.
        try {
            (void)xse_checked_byte_count(resolved, spec.dtype);
        } catch (const InferenceExecutionException& ex) {
            throw ModelLoadException("XSE input '" + name + "' has an invalid shape: " + ex.what());
        }

        plans.push_back(XseInputPlan{
            .has_signature_name = spec.has_signature_name && !spec.name.empty(),
            .name = name,
            .dtype = spec.dtype,
            .shape = std::move(resolved),
        });
    }
    return plans;
}

std::vector<XseOutputPlan> xse_build_output_plan(const std::vector<XseArgSpec>& outputs) {
    if (outputs.empty()) {
        throw ModelLoadException("XSE pipeline exposes no outputs");
    }

    std::vector<XseOutputPlan> plans;
    plans.reserve(outputs.size());
    std::set<std::string> seen_names;

    for (size_t i = 0; i < outputs.size(); ++i) {
        const XseArgSpec& spec = outputs[i];
        const bool has_name = spec.has_signature_name && !spec.name.empty();
        const std::string name = has_name ? spec.name : ("output_" + std::to_string(i));
        require_supported_dtype(spec.dtype, "output", name);
        if (!seen_names.insert(name).second) {
            throw ModelLoadException("XSE pipeline has duplicate output name '" + name + "'");
        }

        std::vector<int64_t> shape = static_output_shape(spec);
        for (const int64_t dim : shape) {
            if (dim != kDynamicDim && dim < 0) {
                throw ModelLoadException("XSE output '" + name + "' has a negative static dimension");
            }
        }

        plans.push_back(XseOutputPlan{
            .has_signature_name = has_name,
            .name = name,
            .dtype = spec.dtype,
            .shape = std::move(shape),
        });
    }
    return plans;
}

std::vector<TensorElement> xse_decode_typed(XseDType dtype, const std::vector<int64_t>& shape,
                                            const std::vector<uint8_t>& raw) {
    const size_t expected = xse_checked_byte_count(shape, dtype);
    if (raw.size() != expected) {
        throw InferenceExecutionException("XSE output buffer size mismatch: expected " + std::to_string(expected) +
                                          " bytes for dtype " + xse_dtype_name(dtype) + ", got " +
                                          std::to_string(raw.size()));
    }
    const size_t element_bytes = xse_dtype_byte_size(dtype);
    const size_t count = raw.size() / element_bytes;

    std::vector<TensorElement> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* src = raw.data() + i * element_bytes;
        switch (dtype) {
        case XseDType::Float32: {
            float value = 0.0F;
            std::memcpy(&value, src, sizeof(value));
            out.emplace_back(value);
            break;
        }
        case XseDType::Int32: {
            int32_t value = 0;
            std::memcpy(&value, src, sizeof(value));
            out.emplace_back(value);
            break;
        }
        case XseDType::Int64: {
            int64_t value = 0;
            std::memcpy(&value, src, sizeof(value));
            out.emplace_back(value);
            break;
        }
        case XseDType::UInt8:
            out.emplace_back(static_cast<uint8_t>(src[0]));
            break;
        case XseDType::Int8: {
            int8_t value = 0;
            std::memcpy(&value, src, sizeof(value));
            out.emplace_back(static_cast<int32_t>(value));
            break;
        }
        case XseDType::Bool:
            out.emplace_back(static_cast<uint8_t>(src[0] != 0 ? 1 : 0));
            break;
        }
    }
    return out;
}

RawOutputTensor xse_decode_raw(XseDType dtype, const std::vector<int64_t>& shape, const std::vector<uint8_t>& raw) {
    const size_t expected = xse_checked_byte_count(shape, dtype);
    if (raw.size() != expected) {
        throw InferenceExecutionException("XSE output buffer size mismatch: expected " + std::to_string(expected) +
                                          " bytes for dtype " + xse_dtype_name(dtype) + ", got " +
                                          std::to_string(raw.size()));
    }

    RawOutputTensor out;
    out.dtype = xse_raw_dtype(dtype);
    out.shape = shape;

    switch (dtype) {
    case XseDType::Float32:
    case XseDType::Int32:
    case XseDType::Int64:
    case XseDType::UInt8:
        out.bytes = raw;
        break;
    case XseDType::Bool: {
        out.bytes.resize(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            out.bytes[i] = static_cast<uint8_t>(raw[i] != 0 ? 1 : 0);
        }
        break;
    }
    case XseDType::Int8: {
        const size_t count = raw.size();
        out.bytes.resize(count * sizeof(int32_t));
        for (size_t i = 0; i < count; ++i) {
            int8_t value = 0;
            std::memcpy(&value, raw.data() + i, sizeof(value));
            const int32_t widened = static_cast<int32_t>(value);
            std::memcpy(out.bytes.data() + i * sizeof(int32_t), &widened, sizeof(widened));
        }
        break;
    }
    }
    return out;
}
