// Compares the C++ preprocessing with the Python one, number by number.
// Usage: ./build/compare_input data/dog.jpg data/reference/input.bin

#include <algorithm>
#include <cmath>
#include <exception>
#include <fstream>
#include <iostream>
#include <vector>

#include "preprocess.h"

int main(int argc, char* argv[]) {
    if (argc < 3) {
        std::cerr << "usage: " << argv[0] << " <image> <reference input.bin>\n";
        return 1;
    }

    try {
        std::vector<float> mine = preprocess_image(argv[1]);

        // input.bin is just raw floats written one after another by numpy's tofile().
        std::vector<float> ref(mine.size());
        std::ifstream file(argv[2], std::ios::binary);
        file.read(reinterpret_cast<char*>(ref.data()), ref.size() * sizeof(float)); // raw bytes -> floats
        if (!file) {
            std::cerr << "cannot read " << ref.size() << " floats from " << argv[2] << "\n";
            return 1;
        }

        double max_diff = 0.0;
        double total = 0.0;
        for (std::size_t i = 0; i < mine.size(); ++i) {
            double d = std::abs(mine[i] - ref[i]);
            max_diff = std::max(max_diff, d);
            total += d;
        }

        std::cout << "values:    " << mine.size() << "\n"
                  << "max diff:  " << max_diff << "\n"
                  << "mean diff: " << total / mine.size() << "\n";
    } catch (const std::exception& e) {   // also catches the runtime_error from preprocess_image
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
