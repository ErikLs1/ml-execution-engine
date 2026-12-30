// The ML execution engine app: classify one or more images with an ONNX model.
// Usage: ./build/ml-execution-engine <model.onnx> <labels.txt> <image> [more images...]

#include <exception>
#include <iostream>

#include "classifier.h"
#include "timer.h"

int main(int argc, char* argv[]) {
    if (argc < 4) {
        std::cerr << "usage: " << argv[0] << " <model.onnx> <labels.txt> <image> [more images...]\n";
        return 1;
    }

    try {
        // Load the model ONCE...
        Classifier classifier({argv[1], argv[2], PreprocessConfig{}});

        // ...then reuse it for every image.
        int failed = 0;
        for (int i = 3; i < argc; ++i) {
            std::cout << "\n" << argv[i] << "\n";
            try {
                Timer timer("  classify");
                for (const Prediction& p : classifier.classify(argv[i])) {
                    std::cout << "  " << p.label << "  " << p.probability << "  (class " << p.class_id << ")\n";
                }
            } catch (const std::exception& e) {
                // One bad image should not stop the others.
                std::cerr << "  error: " << e.what() << "\n";
                ++failed;
            }
        }
        return failed == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        // Model or labels broken: nothing can run.
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
