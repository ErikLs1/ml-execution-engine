// Unit tests for relu and softmax. Needs no files.

#include <numeric>
#include <vector>

#include "activations.h"
#include "check.h"

int main() {
    section("relu(float)");
    {
        check(relu(-2.0f) == 0.0f, "negative becomes 0");
        check(relu(0.0f) == 0.0f, "zero stays 0");
        check(relu(3.5f) == 3.5f, "positive unchanged");
    }

    section("relu(vector)");
    {
        const std::vector<float> input{-1.0f, 0.0f, 2.0f, -0.5f};
        const std::vector<float> output = relu(input);
        check(all_close(output, {0.0f, 0.0f, 2.0f, 0.0f}), "every element gets relu");
        check(all_close(input, {-1.0f, 0.0f, 2.0f, -0.5f}), "input is not modified");
        check(relu(std::vector<float>{}).empty(), "empty in, empty out");
    }

    section("relu_inplace");
    {
        std::vector<float> values{-5.0f, 5.0f, -0.1f};
        relu_inplace(values);
        check(all_close(values, {0.0f, 5.0f, 0.0f}), "modifies the vector it is given");
    }

    section("softmax");
    {
        const std::vector<float> probs = softmax({1.0f, 2.0f, 3.0f});
        const float total = std::accumulate(probs.begin(), probs.end(), 0.0f);
        check(probs.size() == 3, "same size as input");
        check(all_close(probs, {0.09003057f, 0.24472847f, 0.66524096f}), "matches known values (computed in Python)");
        check(close(total, 1.0f), "probabilities add up to 1");
        check(all_close(softmax({0.0f, 0.0f, 0.0f, 0.0f}), {0.25f, 0.25f, 0.25f, 0.25f}),
              "equal logits give equal probabilities");
        check(softmax(std::vector<float>{}).empty(), "empty in, empty out");

        const std::vector<float> big = softmax({1000.0f, 1001.0f, 1002.0f});
        check(all_close(big, {0.09003057f, 0.24472847f, 0.66524096f}), "large logits: same answer as {1,2,3}, no inf/nan");
    }

    return report();
}
