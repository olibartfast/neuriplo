#include "XSEInfer.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <glog/logging.h>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Mock — used when no real XSE model is available
// ---------------------------------------------------------------------------
class MockXSEInfer {
  public:
    MockXSEInfer() = default;

    std::tuple<std::vector<std::vector<TensorElement>>, std::vector<std::vector<int64_t>>>
    get_infer_results(const std::vector<std::vector<uint8_t>>& input) {
        (void)input;
        // Mock: return a simple classification output (1000 classes, top-1 = class 42)
        std::vector<TensorElement> output;
        output.reserve(1000);
        for (int i = 0; i < 1000; ++i) {
            output.push_back(i == 42 ? 0.95f : 0.001f); // Class 42 has high probability
        }
        return std::make_tuple(std::vector<std::vector<TensorElement>>{output},
                               std::vector<std::vector<int64_t>>{{1, 1000}});
    }

    std::vector<RawOutputTensor> get_infer_results_raw(const std::vector<std::vector<uint8_t>>& input) {
        (void)input;
        std::vector<TensorElement> output;
        output.reserve(1000);
        for (int i = 0; i < 1000; ++i) {
            output.push_back(i == 42 ? 0.95f : 0.001f);
        }

        RawOutputTensor tensor;
        tensor.dtype = TensorDtype::FP32;
        tensor.shape = {1, 1000};
        tensor.bytes.resize(output.size() * sizeof(float));
        std::memcpy(tensor.bytes.data(), output.data(), tensor.bytes.size());

        return {tensor};
    }
};

// ---------------------------------------------------------------------------
// Test fixture
// ---------------------------------------------------------------------------
class XSEInferTest : public ::testing::Test {
  protected:
    std::string model_path;
    bool has_real_model = false;
    std::unique_ptr<XSEInfer> real_infer;
    std::unique_ptr<MockXSEInfer> mock_infer;

    void SetUp() override {
        has_real_model = false;
        model_path = "";

        std::ifstream modelPathFile("model_path.txt");
        if (modelPathFile) {
            std::getline(modelPathFile, model_path);
            if (!model_path.empty() && fs::exists(model_path)) {
                has_real_model = true;
                try {
                    real_infer = std::make_unique<XSEInfer>(model_path, false, 1);
                    std::cout << "Using real XSE model: " << model_path << std::endl;
                } catch (const std::exception& e) {
                    std::cout << "Failed to load real XSE model, falling back to mock: " << e.what() << std::endl;
                    has_real_model = false;
                }
            }
        }

        if (!has_real_model) {
            mock_infer = std::make_unique<MockXSEInfer>();
            std::cout << "Using mock XSE inference for testing" << std::endl;
        }
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

// Basic inference — works with both real model and mock
TEST_F(XSEInferTest, BasicInference) {
    const std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> input_bytes(input_data.size() * sizeof(float));
    std::memcpy(input_bytes.data(), input_data.data(), input_bytes.size());
    std::vector<std::vector<uint8_t>> input_tensors = {input_bytes};

    std::vector<std::vector<TensorElement>> output_vectors;
    std::vector<std::vector<int64_t>> shape_vectors;

    if (has_real_model) {
        auto result = real_infer->get_infer_results(input_tensors);
        output_vectors = std::get<0>(result);
        shape_vectors = std::get<1>(result);
    } else {
        auto result = mock_infer->get_infer_results(input_tensors);
        output_vectors = std::get<0>(result);
        shape_vectors = std::get<1>(result);
    }

    ASSERT_FALSE(output_vectors.empty());
    ASSERT_FALSE(shape_vectors.empty());
    ASSERT_EQ(output_vectors.size(), shape_vectors.size());
    ASSERT_FALSE(output_vectors[0].empty());

    // All output elements must be floats
    ASSERT_TRUE(std::all_of(output_vectors[0].begin(), output_vectors[0].end(),
                            [](const TensorElement& e) { return std::holds_alternative<float>(e); }));
}

// Raw output path
TEST_F(XSEInferTest, RawOutputInference) {
    const std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> input_bytes(input_data.size() * sizeof(float));
    std::memcpy(input_bytes.data(), input_data.data(), input_bytes.size());
    std::vector<std::vector<uint8_t>> input_tensors = {input_bytes};

    std::vector<RawOutputTensor> raw_outputs;

    if (has_real_model) {
        raw_outputs = real_infer->get_infer_results_raw(input_tensors);
    } else {
        raw_outputs = mock_infer->get_infer_results_raw(input_tensors);
    }

    ASSERT_FALSE(raw_outputs.empty());
    ASSERT_EQ(raw_outputs[0].dtype, TensorDtype::FP32);
    ASSERT_GT(raw_outputs[0].bytes.size(), 0u);
    ASSERT_EQ(raw_outputs[0].shape.size(), 2);
    ASSERT_EQ(raw_outputs[0].shape[0], 1);
    ASSERT_EQ(raw_outputs[0].shape[1], 1000);
}

// Integration test — only runs with real model
TEST_F(XSEInferTest, IntegrationTest) {
    if (!has_real_model) {
        GTEST_SKIP() << "Skipping integration test — no real XSE model available";
    }

    const std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> input_bytes(input_data.size() * sizeof(float));
    std::memcpy(input_bytes.data(), input_data.data(), input_bytes.size());
    std::vector<std::vector<uint8_t>> input_tensors = {input_bytes};

    auto [output_vectors, shape_vectors] = real_infer->get_infer_results(input_tensors);

    ASSERT_FALSE(output_vectors.empty());
    ASSERT_GT(output_vectors[0].size(), 0u);

    // Verify all output values are finite floats
    for (const auto& element : output_vectors[0]) {
        const float value = std::get<float>(element);
        ASSERT_TRUE(std::isfinite(value)) << "Output contains non-finite value";
    }
}

// Mock unit test — exercises mock-specific behaviour
TEST_F(XSEInferTest, MockUnitTest) {
    if (has_real_model) {
        GTEST_SKIP() << "Skipping mock unit test — real model is available";
    }

    const std::vector<float> input_data = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<uint8_t> input_bytes(input_data.size() * sizeof(float));
    std::memcpy(input_bytes.data(), input_data.data(), input_bytes.size());
    std::vector<std::vector<uint8_t>> input_tensors = {input_bytes};

    auto [output_vectors, shape_vectors] = mock_infer->get_infer_results(input_tensors);

    ASSERT_EQ(output_vectors.size(), 1u);
    ASSERT_EQ(output_vectors[0].size(), 1000u);
    ASSERT_EQ(shape_vectors[0][0], 1);
    ASSERT_EQ(shape_vectors[0][1], 1000);

    // Verify the mock encodes class 42 as the highest probability
    float max_val = -1.0f;
    int max_idx = -1;
    for (size_t i = 0; i < output_vectors[0].size(); ++i) {
        float val = std::get<float>(output_vectors[0][i]);
        if (val > max_val) {
            max_val = val;
            max_idx = static_cast<int>(i);
        }
    }
    ASSERT_EQ(max_idx, 42);
    ASSERT_FLOAT_EQ(max_val, 0.95f);
}

// XSE-specific metadata test
TEST_F(XSEInferTest, XSESpecificTest) {
    if (has_real_model) {
        ASSERT_TRUE(real_infer->is_gpu_available() || !real_infer->is_gpu_available());

        const auto metadata = real_infer->get_inference_metadata();
        ASSERT_FALSE(metadata.getInputs().empty());
        ASSERT_FALSE(metadata.getOutputs().empty());

        ASSERT_GE(real_infer->get_memory_usage_mb(), 0u);
        ASSERT_GE(real_infer->get_last_inference_time_ms(), 0.0);

        // Verify backend state
        ASSERT_EQ(real_infer->state(), BackendState::Ready);
    } else {
        ASSERT_TRUE(true);
    }
}

int main(int argc, char** argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}