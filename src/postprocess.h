#pragma once
#include <cstddef>
#include <string>
#include <vector>

struct Prediction {
    std::size_t class_id = 0;
    std::string label;
    float probability = 0.0f;
};

std::vector<std::string> load_labels(const std::string& path);

std::vector<std::size_t> top_k(const std::vector<float>& values, std::size_t k);