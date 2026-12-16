#pragma once
#include "InferenceInterface.hpp"

#include <memory>
#include <string>
#include <vector>

// Forward declarations to avoid pulling in XSE headers in the public header
namespace xla_serving {
class BundleInterpreter;
class Value;
struct InterpreterCreateOptions;
struct RunOptions;
} // namespace xla_serving

// Adapter: exposes the XLA Serving Engine (XSE) C++ runtime through the
// common InferenceInterface contract. Loads an XLA SavedModel bundle directory
// and runs inference via the BundleInterpreter.
class XSEInfer : public InferenceInterface {
  public:
    XSEInfer(const std::string& model_path, bool use_gpu, size_t batch_size,
             const std::vector<std::vector<int64_t>>& input_sizes);

    ~XSEInfer() override;

    std::tuple<std::vector<std::vector<TensorElement>>, std::vector<std::vector<int64_t>>>
    get_infer_results(const std::vector<std::vector<uint8_t>>& input_tensors) override;

    std::vector<RawOutputTensor> get_infer_results_raw(const std::vector<std::vector<uint8_t>>& input_tensors) override;

  private:
    // XSE interpreter and options
    std::unique_ptr<xla_serving::BundleInterpreter> interpreter_;
    std::unique_ptr<xla_serving::InterpreterCreateOptions> create_options_;
    std::string pipeline_name_;

    // Metadata
    bool model_loaded_ = false;

    // Helper methods
    void setup_interpreter_options(const std::string& model_path, bool use_gpu);
    void validate_and_setup_metadata();
    std::vector<xla_serving::Value> prepare_inputs(const std::vector<std::vector<uint8_t>>& input_tensors);
    std::vector<std::vector<TensorElement>>
    convert_outputs(const absl::flat_hash_map<std::string, xla_serving::Value>& outputs);
};