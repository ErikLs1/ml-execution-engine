#include <algorithm>
#include <cmath>
#include "activations.h"

float relu(float x) {
    return std::max(0.0f, x);
}

std::vector<float> relu(const std::vector<float>& input) {
    std::vector<float> output(input.size());

    for (size_t i = 0; i < input.size(); i++) {
        output[i] = relu(input[i]);
    }
    return output;
}

// In place operation reduces memory usage and avoid unnecessary allocation
void relu_inplace(std::vector<float>& values) {
    for (float& v : values) {
        v = relu(v);
    }
}

std::vector<float> softmax(const std::vector<float>& logits) {
    if (logits.empty()) {
        return {};
    }

    std::vector<float> output(logits.size());

    float max_logit = *std::max_element(logits.begin(), logits.end());
    float sum = 0.0f;

    for (size_t i = 0; i < logits.size(); i++) {
        output[i] = std::exp(logits[i] - max_logit);
        sum += output[i];
    }

    for (float& v : output) {
        v /= sum;
    }

    return output;
}
