#include <iostream>
#include <vector>

#include "../src/activations.h"
#include "../src/timer.h"


float sum_by_value(std::vector<float> v) {
    float sum = 0.0f;

    for (float number : v) {
        sum += number;
    }

    return sum;
}

float sum_by_ref(const std::vector<float>& v) {
    float sum = 0.0f;

    for (float number : v) {
        sum += number;
    }

    return sum;
}

int main() {
    // Create 10 million floats.
    std::vector<float> v(10000000, 1.0f);

    // Make half of the numbers negative.
    for (size_t i = 0; i < v.size(); i += 2) {
        v[i] = -1.0f;
    }

    // Repeat the experiment five times.
    for (int run = 0; run < 5; run++) {
        std::cout << "\nRun " << run + 1 << "\n";

        float result;

        // Experiment 1: Pass by value.
        {
            Timer t("by value");
            result = sum_by_value(v);
        }

        std::cout << "Sum: " << result << "\n";

        // Experiment 2: Pass by reference.
        {
            Timer t("by reference");
            result = sum_by_ref(v);
        }

        std::cout << "Sum: " << result << "\n";

        // Experiment 3: ReLU with a new vector.
        std::vector<float> output;

        {
            Timer t("relu");
            output = relu(v);
        }

        std::cout << "ReLU sum: "
                  << sum_by_ref(output) << "\n";

        // Prepare input outside the measured scope.
        std::vector<float> inplace_input = v;

        // Experiment 4: ReLU in place.
        {
            Timer t("relu inplace");
            relu_inplace(inplace_input);
        }

        std::cout << "ReLU inplace sum: "
                  << sum_by_ref(inplace_input) << "\n";
    }

    return 0;
}