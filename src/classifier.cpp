#include "classifier.h"

#include <stdexcept>

#include "activations.h"   // softmax

// Loads everything ONCE, then checks that model, labels and config fit together.
// Failing here, with a clear message, beats wrong answers or a crash later.
Classifier::Classifier(const ClassifierConfig& config)
    : config_(config),
      env_(ORT_LOGGING_LEVEL_WARNING, "ml-execution-engine"),
      session_(env_, config_.model_path.c_str(), Ort::SessionOptions{}),
      labels_(load_labels(config_.labels_path))
{
    if (session_.GetInputCount() != 1 || session_.GetOutputCount() != 1) {
        throw std::invalid_argument("model must have exactly 1 input and 1 output");
    }

    // Names come from the model itself, so nothing is hard-coded.
    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_.GetInputNameAllocated(0, allocator).get();   // copied into std::string
    output_name_ = session_.GetOutputNameAllocated(0, allocator).get();

    // Expect [batch, 3, height, width]. -1 means "any size".
    Ort::TypeInfo input_info = session_.GetInputTypeInfo(0);
    input_shape_ = input_info.GetTensorTypeAndShapeInfo().GetShape();
    if (input_shape_.size() != 4 || input_shape_[1] != 3) {
        throw std::invalid_argument("model input must have shape [batch, 3, height, width]");
    }
    if (input_shape_[0] == -1) input_shape_[0] = 1;   // we always send 1 image

    const std::int64_t crop = config_.preprocess.crop_size;
    if (input_shape_[2] != crop || input_shape_[3] != crop) {
        throw std::invalid_argument("model expects " + std::to_string(input_shape_[2]) + "x" +
                                    std::to_string(input_shape_[3]) + " input, but crop_size is " +
                                    std::to_string(crop));
    }

    // Output is [batch, classes]: every class needs a name.
    Ort::TypeInfo output_info = session_.GetOutputTypeInfo(0);
    const std::int64_t classes = output_info.GetTensorTypeAndShapeInfo().GetShape().back();
    if (classes != static_cast<std::int64_t>(labels_.size())) {
        throw std::invalid_argument("model has " + std::to_string(classes) + " classes, but the labels file has " +
                                    std::to_string(labels_.size()) + " lines");
    }
}

std::size_t Classifier::input_size() const {
    const auto crop = static_cast<std::size_t>(config_.preprocess.crop_size);
    return 3 * crop * crop;
}

// Only the model step: prepared floats -> raw logits.
std::vector<float> Classifier::run(const std::vector<float>& input) {
    if (input.size() != input_size()) {
        throw std::invalid_argument("run: expected " + std::to_string(input_size()) + " floats, got " +
                                    std::to_string(input.size()));
    }

    // Wrap the vector as a tensor. No copy: the tensor points at input's memory.
    // CreateTensor wants a non-const pointer. ORT only READS inputs, so const_cast is safe.
    Ort::MemoryInfo memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info, const_cast<float*>(input.data()), input.size(),
        input_shape_.data(), input_shape_.size());

    const char* input_names[] = {input_name_.c_str()};
    const char* output_names[] = {output_name_.c_str()};
    std::vector<Ort::Value> outputs = session_.Run(
        Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names, 1);

    // Copy the raw scores out into a normal vector.
    const float* data = outputs[0].GetTensorData<float>();
    std::size_t count = outputs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    return std::vector<float>(data, data + count);
}

// The whole pipeline, built from your own functions.
std::vector<Prediction> Classifier::classify(const std::string& image_path, std::size_t k) {
    std::vector<float> input = preprocess_image(image_path, config_.preprocess);
    std::vector<float> probabilities = softmax(run(input));

    std::vector<Prediction> predictions;
    for (std::size_t i : top_k(probabilities, k)) {
        predictions.push_back({i, labels_[i], probabilities[i]});
    }
    return predictions;
}
