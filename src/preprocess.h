#pragma once
#include <string>
#include <vector>

// Turns an image file into MobileNetV2 input: 3 * 224 * 224 floats, CHW order, RGB, normalized.
std::vector<float> preprocess_image(const std::string& path);
