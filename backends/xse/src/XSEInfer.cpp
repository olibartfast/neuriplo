#include "XSEInfer.hpp"

#include <absl/container/flat_hash_map.h>
#include <absl/status/status.h>
#include <absl/status/statusor.h>
#include <absl/strings/string_view.h>
#include <absl/types/span.h>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <glog/logging.h>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <xla/python/ifrt/client.h>
#include <xla/python/ifrt/dtype.h>
#include <xla/python/ifrt/shape.h>
#include <xla/tsl/concurrency/future.h>
#include <xla/tsl/platform/threadpool.h>
#include <xla_serving/runtime/core/host_buffer.h>
#include <xla_serving/runtime/core/value.h>
#include <xla_serving/runtime/interpreter/bundle_interpreter.h>
#include <xla_serving/runtime/interpreter/interpreter_create_options.h>
#include <xla_serving/runtime/interpreter/run_options.h>

namespace {

// Helper to create an IFRT client based on the requested device
std::shared_ptr<xla::ifrt::Client> CreateIfrtClient(bool use_gpu) {
    // XSE uses PJRT/IFRT for device execution. For the open-source build:
    // - CPU: uses the CPU PJRT plugin
    // - GPU: uses the CUDA PJRT plugin
    // - TPU: requires libtpu (Cloud TPU only, not supported in OSS)
    //
    // Note: The actual client creation depends on the PJRT plugins available.
    // This is a placeholder that will need to be connected to the actual
    // PJRT client factory based on the build configuration.

    // For now, return nullptr - the actual implementation would use
    // xla::ifrt::ClientFactory or similar to create the appropriate client.
    // In a real integration, this would be:
    // - use_gpu=true: Create CUDA PJRT client
    // - use_gpu=false: Create CPU PJRT client
    return nullptr;
}

// Convert our input tensors (uint8_t bytes) to XSE Values (HostBuffers)
std::vector<xla_serving::Value>
CreateInputValues(const std::vector<std::vector<uint8_t>>& input_tensors,
                  const std::vector<std::vector<int64_t>>& input_shapes,
                  xla_serving::Allocator* allocator = xla_serving::DefaultAllocator::GetInstance()) {

    std::vector<xla_serving::Value> values;
    values.reserve(input_tensors.size());

    for (size_t i = 0; i < input_tensors.size(); ++i) {
        const auto& tensor_bytes = input_tensors[i];
        const auto& shape = (i < input_shapes.size()) ? input_shapes[i] : std::vector<int64_t>{};

        // Determine dtype from the input metadata - for now assume FP32
        // In practice, this should come from the model signature
        xla::ifrt::DType dtype = xla::ifrt::DType(xla::ifrt::DType::Kind::kF32);
        xla::ifrt::Shape ifrt_shape(shape);

        // Create HostBuffer from the input bytes
        // The input is raw bytes, so we need to interpret them correctly
        auto buffer_or = xla_serving::HostBuffer::Create(dtype, ifrt_shape, allocator);
        if (!buffer_or.ok()) {
            LOG(ERROR) << "Failed to create HostBuffer for input " << i << ": " << buffer_or.status();
            throw std::runtime_error("Failed to create input buffer: " + std::string(buffer_or.status().message()));
        }

        xla_serving::HostBuffer buffer = std::move(*buffer_or);

        // Copy the input data into the buffer
        if (!tensor_bytes.empty() && buffer.has_data()) {
            size_t byte_size = tensor_bytes.size();
            size_t buffer_byte_size = buffer.total_storage_bytes();
            if (byte_size != buffer_byte_size) {
                LOG(WARNING) << "Input byte size (" << byte_size << ") doesn't match buffer size (" << buffer_byte_size
                             << ")";
            }
            size_t copy_size = std::min(byte_size, buffer_byte_size);
            std::memcpy(buffer.base(), tensor_bytes.data(), copy_size);
        }

        values.emplace_back(std::move(buffer));
    }

    return values;
}

// Convert XSE output Values to our TensorElement format
std::vector<std::vector<TensorElement>>
ConvertOutputValues(const absl::flat_hash_map<std::string, xla_serving::Value>& output_map) {

    std::vector<std::vector<TensorElement>> all_outputs;
    all_outputs.reserve(output_map.size());

    for (const auto& [name, value] : output_map) {
        if (!value.HasValue()) {
            LOG(WARNING) << "Output '" << name << "' has no value";
            all_outputs.emplace_back();
            continue;
        }

        // Try to get as HostBuffer first (most common for CPU outputs)
        if (value.IsType<xla_serving::HostBuffer>()) {
            const auto& host_buffer = value.Get<xla_serving::HostBuffer>();
            if (!host_buffer.has_data()) {
                all_outputs.emplace_back();
                continue;
            }

            std::vector<TensorElement> output;
            const auto& shape = host_buffer.shape();
            int64_t num_elements = shape.num_elements();

            // Convert based on dtype
            if (host_buffer.dtype().kind() == xla::ifrt::DType::Kind::kF32) {
                auto flat = host_buffer.flat<float>();
                output.reserve(num_elements);
                for (int64_t j = 0; j < num_elements; ++j) {
                    output.push_back(flat(j));
                }
            } else if (host_buffer.dtype().kind() == xla::ifrt::DType::Kind::kF64) {
                auto flat = host_buffer.flat<double>();
                output.reserve(num_elements);
                for (int64_t j = 0; j < num_elements; ++j) {
                    output.push_back(static_cast<float>(flat(j)));
                }
            } else if (host_buffer.dtype().kind() == xla::ifrt::DType::Kind::kS32) {
                auto flat = host_buffer.flat<int32_t>();
                output.reserve(num_elements);
                for (int64_t j = 0; j < num_elements; ++j) {
                    output.push_back(flat(j));
                }
            } else if (host_buffer.dtype().kind() == xla::ifrt::DType::Kind::kS64) {
                auto flat = host_buffer.flat<int64_t>();
                output.reserve(num_elements);
                for (int64_t j = 0; j < num_elements; ++j) {
                    output.push_back(flat(j));
                }
            } else if (host_buffer.dtype().kind() == xla::ifrt::DType::Kind::kU8) {
                auto flat = host_buffer.flat<uint8_t>();
                output.reserve(num_elements);
                for (int64_t j = 0; j < num_elements; ++j) {
                    output.push_back(flat(j));
                }
            } else {
                LOG(WARNING) << "Unsupported output dtype for '" << name << "': " << host_buffer.dtype();
                // Fall back to raw bytes
                absl::string_view raw = host_buffer.raw_data();
                output.reserve(raw.size());
                for (char c : raw) {
                    output.push_back(static_cast<float>(static_cast<uint8_t>(c)));
                }
            }
            all_outputs.push_back(std::move(output));
        } else {
            LOG(WARNING) << "Output '" << name << "' is not a HostBuffer type";
            all_outputs.emplace_back();
        }
    }

    return all_outputs;
}

} // namespace

XSEInfer::XSEInfer(const std::string& model_path, bool use_gpu, size_t batch_size,
                   const std::vector<std::vector<int64_t>>& input_sizes)
    : InferenceInterface{model_path, use_gpu, batch_size, input_sizes},
      create_options_(std::make_unique<xla_serving::InterpreterCreateOptions>()) {

    LOG(INFO) << "Running using XSE (XLA Serving Engine) runtime: " << model_path;

    try {
        setup_interpreter_options(model_path, use_gpu);

        // Create the BundleInterpreter
        auto interpreter_or = xla_serving::BundleInterpreter::Create(std::move(create_options_));
        if (!interpreter_or.ok()) {
            throw std::runtime_error("Failed to create XSE BundleInterpreter: " +
                                     std::string(interpreter_or.status().message()));
        }

        interpreter_ = std::move(*interpreter_or);

        // Load the model
        absl::Status load_status = interpreter_->Load();
        if (!load_status.ok()) {
            throw std::runtime_error("Failed to load XSE model: " + std::string(load_status.message()));
        }

        model_loaded_ = true;

        // Get available pipelines and select the default one
        auto pipeline_names = interpreter_->GetPipelineNames();
        if (pipeline_names.empty()) {
            throw std::runtime_error("No pipelines found in XSE bundle");
        }

        // Prefer 'serving_default' or the first available pipeline
        pipeline_name_ = "serving_default";
        if (std::find(pipeline_names.begin(), pipeline_names.end(), pipeline_name_) == pipeline_names.end()) {
            pipeline_name_ = pipeline_names[0];
        }

        LOG(INFO) << "XSE model loaded successfully. Using pipeline: " << pipeline_name_;

        validate_and_setup_metadata();

        state_ = BackendState::Ready;

    } catch (const std::exception& e) {
        state_ = BackendState::Failed;
        throw;
    }
}

XSEInfer::~XSEInfer() = default;

void XSEInfer::setup_interpreter_options(const std::string& model_path, bool use_gpu) {
    create_options_->model_name = "xse_model";
    create_options_->model_path = model_path;
    create_options_->model_version = 0;

    // Create thread pools for execution
    // Note: In a production build, these should be shared and properly managed
    static tsl::thread::ThreadPool execute_pool(tsl::Env::Default(), "xse_execute", 4);
    static tsl::thread::ThreadPool compute_pool(tsl::Env::Default(), "xse_compute", 4);

    create_options_->execute_worker_thread_pool = &execute_pool;
    create_options_->computation_thread_pool = &compute_pool;

    // Create IFRT client based on device preference
    create_options_->ifrt_client = CreateIfrtClient(use_gpu);
    create_options_->host_ifrt_client = CreateIfrtClient(false); // Host always CPU

    // Platform selection
    if (use_gpu) {
        create_options_->platform_name =
            xla_serving::xla_saved_model_manifest::Platform_Name(xla_serving::xla_saved_model_manifest::Platform::CUDA);
    } else {
        create_options_->platform_name =
            xla_serving::xla_saved_model_manifest::Platform_Name(xla_serving::xla_saved_model_manifest::Platform::CPU);
    }

    // Enable batching by default
    create_options_->enable_batching = true;
    create_options_->lazy_loading_pipelines = false;
}

void XSEInfer::validate_and_setup_metadata() {
    if (!interpreter_ || !model_loaded_) {
        throw std::runtime_error("Interpreter not loaded");
    }

    // Get pipeline signature for metadata
    auto signature_or = interpreter_->GetPipelineSignature(pipeline_name_);
    if (!signature_or.ok()) {
        LOG(WARNING) << "Could not get pipeline signature: " << signature_or.status();
        return;
    }

    const auto& signature = *signature_or;

    // Register input metadata from signature
    for (size_t i = 0; i < signature.input_names.size(); ++i) {
        const std::string& name = signature.input_names[i];
        // Get shape from named tensor types if available
        std::vector<int64_t> shape;
        if (i < input_sizes_.size()) {
            shape = input_sizes_[i];
        } else {
            shape = {-1}; // Dynamic
        }
        inference_metadata_.addInput(name, shape, batch_size_);
    }

    // Register output metadata from signature
    for (size_t i = 0; i < signature.output_names.size(); ++i) {
        const std::string& name = signature.output_names[i];
        std::vector<int64_t> shape = {-1}; // Dynamic output shape
        if (output_shapes_.size() > i) {
            shape = output_shapes_[i];
            if (shape.size() > 0 && shape[0] == 1 && batch_size_ > 1) {
                shape[0] = static_cast<int64_t>(batch_size_);
            }
        }
        inference_metadata_.addOutput(name, shape, batch_size_);
        output_names_.push_back(name);
    }

    // If no named signatures, fall back to positional
    if (signature.input_names.empty() && !input_sizes_.empty()) {
        for (size_t i = 0; i < input_sizes_.size(); ++i) {
            std::string name = "input" + std::to_string(i + 1);
            inference_metadata_.addInput(name, input_sizes_[i], batch_size_);
        }
    }
    if (signature.output_names.empty() && !output_shapes_.empty()) {
        for (size_t i = 0; i < output_shapes_.size(); ++i) {
            std::string name = "output" + std::to_string(i + 1);
            inference_metadata_.addOutput(name, output_shapes_[i], batch_size_);
            output_names_.push_back(name);
        }
    }
}

std::vector<xla_serving::Value> XSEInfer::prepare_inputs(const std::vector<std::vector<uint8_t>>& input_tensors) {
    // Input shapes should be derived from the model signature or input_sizes_
    std::vector<std::vector<int64_t>> shapes;
    for (const auto& input : input_tensors) {
        // For now, infer shape from batch size and input size
        // In practice, this should come from the model signature
        shapes.push_back({static_cast<int64_t>(batch_size_), static_cast<int64_t>(input.size() / batch_size_)});
    }
    return CreateInputValues(input_tensors, shapes);
}

std::vector<std::vector<TensorElement>>
XSEInfer::convert_outputs(const absl::flat_hash_map<std::string, xla_serving::Value>& outputs) {
    return ConvertOutputValues(outputs);
}

std::tuple<std::vector<std::vector<TensorElement>>, std::vector<std::vector<int64_t>>>
XSEInfer::get_infer_results(const std::vector<std::vector<uint8_t>>& input_tensors) {
    if (!model_loaded_ || !interpreter_) {
        throw std::runtime_error("XSE model not loaded");
    }
    if (input_tensors.empty()) {
        throw std::runtime_error("No input tensors provided");
    }

    start_timer();

    try {
        // Prepare inputs
        std::vector<xla_serving::Value> input_values = prepare_inputs(input_tensors);

        // Run inference
        xla_serving::RunOptions run_options;
        auto result_or = interpreter_->RunWithMapReturn(pipeline_name_, absl::MakeConstSpan(input_values),
                                                        {}, // keyword_inputs - empty for positional
                                                        run_options);

        if (!result_or.ok()) {
            throw InferenceExecutionException("XSE inference failed: " + std::string(result_or.status().message()));
        }

        const auto& output_map = *result_or;

        // Convert outputs
        std::vector<std::vector<TensorElement>> all_outputs = convert_outputs(output_map);

        // Generate output shapes
        std::vector<std::vector<int64_t>> all_shapes;
        all_shapes.reserve(all_outputs.size());
        for (const auto& output : all_outputs) {
            all_shapes.push_back({static_cast<int64_t>(output.size())});
        }

        end_timer();
        return std::make_tuple(all_outputs, all_shapes);

    } catch (const InferenceException&) {
        end_timer();
        throw;
    } catch (const std::exception& e) {
        end_timer();
        throw InferenceExecutionException(e.what());
    }
}

std::vector<RawOutputTensor> XSEInfer::get_infer_results_raw(const std::vector<std::vector<uint8_t>>& input_tensors) {
    if (!model_loaded_ || !interpreter_) {
        throw std::runtime_error("XSE model not loaded");
    }
    if (input_tensors.empty()) {
        throw std::runtime_error("No input tensors provided");
    }

    start_timer();

    try {
        // Prepare inputs
        std::vector<xla_serving::Value> input_values = prepare_inputs(input_tensors);

        // Run inference
        xla_serving::RunOptions run_options;
        auto result_or =
            interpreter_->RunWithMapReturn(pipeline_name_, absl::MakeConstSpan(input_values), {}, run_options);

        if (!result_or.ok()) {
            throw InferenceExecutionException("XSE inference failed: " + std::string(result_or.status().message()));
        }

        const auto& output_map = *result_or;

        // Convert to RawOutputTensor format
        std::vector<RawOutputTensor> raw_outputs;
        raw_outputs.reserve(output_map.size());

        for (const auto& [name, value] : output_map) {
            RawOutputTensor tensor;
            tensor.dtype = TensorDtype::FP32; // Default

            if (value.HasValue() && value.IsType<xla_serving::HostBuffer>()) {
                const auto& host_buffer = value.Get<xla_serving::HostBuffer>();
                if (host_buffer.has_data()) {
                    tensor.shape =
                        std::vector<int64_t>(host_buffer.shape().dims().begin(), host_buffer.shape().dims().end());

                    // Set dtype
                    switch (host_buffer.dtype().kind()) {
                    case xla::ifrt::DType::Kind::kF32:
                        tensor.dtype = TensorDtype::FP32;
                        break;
                    case xla::ifrt::DType::Kind::kF64:
                        tensor.dtype = TensorDtype::FP64;
                        break;
                    case xla::ifrt::DType::Kind::kS32:
                        tensor.dtype = TensorDtype::INT32;
                        break;
                    case xla::ifrt::DType::Kind::kS64:
                        tensor.dtype = TensorDtype::INT64;
                        break;
                    case xla::ifrt::DType::Kind::kU8:
                        tensor.dtype = TensorDtype::UINT8;
                        break;
                    default:
                        tensor.dtype = TensorDtype::FP32;
                    }

                    // Copy bytes
                    absl::string_view raw = host_buffer.raw_data();
                    tensor.bytes.assign(raw.begin(), raw.end());
                }
            }

            raw_outputs.push_back(std::move(tensor));
        }

        end_timer();
        return raw_outputs;

    } catch (const InferenceException&) {
        end_timer();
        throw;
    } catch (const std::exception& e) {
        end_timer();
        throw InferenceExecutionException(e.what());
    }
}