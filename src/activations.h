#pragma once

#include <vector>

float relu(float x);

std::vector<float> relu(const std::vector<float>& input);

void relu_inplace(std::vector<float>& values);

std::vector<float> softmax(const std::vector<float>& logits);
