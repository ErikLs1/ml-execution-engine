#pragma once
#include <array>
#include <string>
#include <vector>

// HOW to turn an image into model input. Defaults fit ImageNet models such as MobileNetV2.
struct PreprocessConfig {
    int resize_short_side = 256;
    int crop_size = 224;
    std::array<float, 3> mean = {0.485f, 0.456f, 0.406f};   // R, G, B
    std::array<float, 3> stddev = {0.229f, 0.224f, 0.225f};
};

// Image file -> 3 * crop_size * crop_size floats: CHW order, RGB, normalized.
// Throws std::runtime_error if the image can't be loaded, std::invalid_argument for a bad config.
std::vector<float> preprocess_image(const std::string& path, const PreprocessConfig& config = {});

