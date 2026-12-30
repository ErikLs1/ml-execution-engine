#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include "postprocess.h"
#include "preprocess.h"

struct ClassifierConfig {
    std::string model_path;
    std::string labels_path;
    PreprocessConfig preprocess;
};

class Classifier {
public:
    // Constructor
    explicit Classifier(const ClassifierConfig& config);

    // Class functions
    std::vector<Prediction> classify(const std::string& image_path, std::size_t k = 5);

    std::vector<float> run(const std::vector<float>& input);

    std::size_t input_size() const;

    // No Copies
    Classifier(const Classifier&) = delete;
    Classifier& operator=(const Classifier&) = delete;

private:
    // ORDER MATTERS: members are created top to bottom, and session_ needs env_ to exist first.
    ClassifierConfig config_;
    Ort::Env env_;
    Ort::Session session_;
    std::vector<std::string> labels_;
    std::string input_name_;
    std::string output_name_;
    std::vector<std::int64_t> input_shape_;
};