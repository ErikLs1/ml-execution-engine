// The ML execution engine app: classify one or more images with an ONNX model.
// Usage: ./build/ml-execution-engine --model=<file.onnx> --labels=<file.txt> [--top=N] <image> [more images...]

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

#include "classifier.h"
#include "cli.h"
#include "timer.h"

namespace {

// Classifies every image and prints the results.
// Returns how many images failed, so main decides what that means for the exit code.
int classify_images(Classifier& classifier, const Options& options) {
    int failed = 0;
    for (const std::string& image : options.images) {
        std::cout << "\n" << image << "\n";
        try {
            Timer timer("  classify");
            for (const Prediction& pred : classifier.classify(image, options.top)) {
                std::cout << "  " << pred.label << "  " << pred.probability << "  (class " << pred.class_id << ")\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "  error: " << e.what() << "\n";   // one bad image: report it, go on
            ++failed;
        }
    }
    return failed;
}

}  // namespace

int main(int argc, char* argv[]) {

    // Read passed user arguments
    Options options;
    try {
        options = parse_args(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::cerr << "error: " << e.what() << "\n" << usage_text(argv[0]);
        return 1;   // a catch only handles the problem; stopping is our decision
    }

    // Load model once and then classify every image
    try {
        Classifier classifier({options.model, options.labels, PreprocessConfig{}});
        int failed = classify_images(classifier, options);

        return failed == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
