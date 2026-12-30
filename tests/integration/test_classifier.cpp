// Integration tests for Classifier: the real model, end to end.
// Needs models/ and data/ (not in git). If they are missing the test is SKIPPED, not failed.

#include <algorithm>
#include <cmath>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "activations.h"
#include "check.h"
#include "classifier.h"
#include "preprocess.h"

int main() {
    const std::string model = project_path("models/mobilenetv2-12.onnx");
    const std::string labels = project_path("models/imagenet_classes.txt");
    const std::string dog = project_path("data/dog.jpg");
    const std::string input_bin = project_path("data/reference/input.bin");
    const std::string logits_bin = project_path("data/reference/logits.bin");

    for (const std::string& path : {model, labels, dog, input_bin, logits_bin}) {
        if (!std::filesystem::exists(path)) {
            std::cout << "SKIP: missing " << path << " (see README)\n";
            return SKIPPED;
        }
    }

    section("preprocessing: data/dog.jpg vs Python's input");
    {
        const std::vector<float> mine = preprocess_image(dog);
        const Difference diff = difference(mine, read_floats(input_bin, mine.size()));
        std::cout << "        max diff " << diff.max << ", mean diff " << diff.mean << "\n";

        // Pillow and OpenCV resize slightly differently, so 0 is impossible.
        // Measured: max 0.35, mean 0.015. A real bug (BGR, CHW) gives a mean diff around 0.5+.
        check(diff.mean < 0.03, "mean difference < 0.03");
        check(diff.max < 0.5, "max difference < 0.5");
    }

    Classifier classifier({model, labels, PreprocessConfig{}});

    section("model step only: Python's exact input -> same logits");
    {
        const std::vector<float> logits = classifier.run(read_floats(input_bin, classifier.input_size()));
        const Difference diff = difference(logits, read_floats(logits_bin, 1000));
        std::cout << "        max logit diff " << diff.max << "\n";

        check(logits.size() == 1000, "1000 logits");
        // Same input, same runtime -> (almost) identical. Tight tolerance.
        check(diff.max < 1e-3, "logits match Python within 0.001");
    }

    section("full pipeline: data/dog.jpg");
    {
        const std::vector<Prediction> top = classifier.classify(dog);
        const float python_probability = softmax(read_floats(logits_bin, 1000))[235];
        const auto most_likely_first = [](const Prediction& a, const Prediction& b) {
            return a.probability > b.probability;
        };

        check(top.size() == 5, "5 predictions by default");
        check(top[0].class_id == 235 && top[0].label == "German shepherd", "top 1 is German shepherd (class 235)");
        // Looser tolerance: preprocessing differs a little from Python.
        check(close(top[0].probability, python_probability, 0.01f), "probability within 0.01 of Python");
        check(std::is_sorted(top.begin(), top.end(), most_likely_first), "sorted from most to least likely");
        check(classifier.classify(dog, 3).size() == 3, "k = 3 gives 3 predictions");
        check(classifier.classify(dog)[0].class_id == 235, "same answer when called again (reuse works)");
    }

    section("bad input gives clear errors");
    {
        const std::filesystem::path three_labels = std::filesystem::temp_directory_path() / "mlee_three_labels.txt";
        {
            std::ofstream file(three_labels);
            file << "a\nb\nc\n";
        }
        PreprocessConfig wrong_size;
        wrong_size.crop_size = 200;   // the model wants 224

        check(throws<std::invalid_argument>([&] { classifier.run(std::vector<float>(10)); }),
              "run with the wrong number of floats throws invalid_argument");
        check(throws<std::runtime_error>([&] { classifier.classify(project_path("data/nope.jpg")); }),
              "classify a missing image throws runtime_error");
        check(throws<std::exception>([&] { Classifier c({project_path("models/nope.onnx"), labels, {}}); }),
              "a missing model throws");
        check(throws<std::invalid_argument>([&] { Classifier c({model, three_labels.string(), {}}); }),
              "labels file with 3 lines for a 1000-class model throws invalid_argument");
        check(throws<std::invalid_argument>([&] { Classifier c({model, labels, wrong_size}); }),
              "crop_size that doesn't match the model throws invalid_argument");

        std::filesystem::remove(three_labels);
    }

    return report();
}
