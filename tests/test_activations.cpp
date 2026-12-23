

#include <cmath>
#include <iostream>
#include <vector>
#include "activations.h"

static int failures = 0;

void check(bool condition, const char* description) {
    if (condition) {
        std::cout << "  ok    " << description << "\n";
    } else {
        std::cout << "  FAIL  " << description << "\n";
        ++failures;
    }
}

// Floats are rarely exactly equal after math, so compare with a small tolerance.
bool close(float a, float b, float tolerance = 1e-5f) {
    return std::fabs(a - b) <= tolerance;
}

// True if both vectors have the same size and every element is close.
bool all_close(const std::vector<float>& a, const std::vector<float>& b, float tolerance = 1e-5f) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!close(a[i], b[i], tolerance)) return false;
    }
    return true;
}

float sum(const std::vector<float>& v) {
    float total = 0.0f;
    for (float x : v) total += x;
    return total;
}

int main() {
    std::cout << "relu(float)\n";
    check(relu(-2.0f) == 0.0f, "negative becomes 0");
    check(relu(0.0f) == 0.0f, "zero stays 0");
    check(relu(3.5f) == 3.5f, "positive unchanged");

    std::cout << "relu(vector)\n";
    const std::vector<float> input{-1.0f, 0.0f, 2.0f, -0.5f};
    const std::vector<float> output = relu(input);
    check(all_close(output, {0.0f, 0.0f, 2.0f, 0.0f}), "every element gets relu");
    check(all_close(input, {-1.0f, 0.0f, 2.0f, -0.5f}), "input is not modified");
    check(relu(std::vector<float>{}).empty(), "empty in, empty out");

    std::cout << "relu_inplace\n";
    std::vector<float> values{-5.0f, 5.0f, -0.1f};
    relu_inplace(values);
    check(all_close(values, {0.0f, 5.0f, 0.0f}), "modifies the vector it is given");

    std::cout << "softmax\n";
    const std::vector<float> probs = softmax({1.0f, 2.0f, 3.0f});
    check(probs.size() == 3, "same size as input");
    check(all_close(probs, {0.09003057f, 0.24472847f, 0.66524096f}), "matches known values (computed in Python)");
    check(close(sum(probs), 1.0f), "probabilities add up to 1");
    check(all_close(softmax({0.0f, 0.0f, 0.0f, 0.0f}), {0.25f, 0.25f, 0.25f, 0.25f}), "equal logits give equal probabilities");
    check(softmax(std::vector<float>{}).empty(), "empty in, empty out");

    const std::vector<float> big = softmax({1000.0f, 1001.0f, 1002.0f});
    check(all_close(big, {0.09003057f, 0.24472847f, 0.66524096f}), "large logits: same answer as {1,2,3}, no inf/nan");

    std::cout << (failures == 0 ? "\nALL PASSED\n" : "\nSOME CHECKS FAILED\n");
    return failures == 0 ? 0 : 1;
}
