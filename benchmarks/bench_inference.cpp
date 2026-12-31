// Benchmark: how long each stage of one classification takes.
// The same measurement as python/bench.py, so the two can be compared.
// Run from the project root, in a Release build:  ./build-release/bench_inference

#include "activations.h"
#include "classifier.h"
#include "postprocess.h"
#include "preprocess.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
    using Clock = std::chrono::steady_clock;

    constexpr double P_50 = 0.50;
    constexpr double P_90 = 0.90;
    constexpr double P_95 = 0.95;
    constexpr double P_99 = 0.99;

    constexpr std::size_t TOP_K = 5;
    constexpr int WARMUP_RUNS = 20;       // once, spread over all images (same as Python)
    constexpr int BENCHMARK_RUNS = 1000;  // per image

    struct StageTimings {
        double pre_ms = 0.0;
        double model_ms = 0.0;
        double post_ms = 0.0;
        double total_ms = 0.0;
        std::size_t top_class = 0;        // to check that the result is still correct
    };

    double ms_since(Clock::time_point start) {
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    }

    double percentile(const std::vector<double>& sorted_times, double p) {
        // Validate inputs
        if (sorted_times.empty()) {
            throw std::invalid_argument("Measurements are empty");
        }

        if (!(p >= 0.0 && p <= 1.0)) {
            throw std::invalid_argument("Passed percentile is invalid");
        }

        double index = p * (sorted_times.size() - 1);

        auto lower = static_cast<std::size_t>(std::floor(index));
        auto upper = static_cast<std::size_t>(std::ceil(index));

        double fraction = index - lower;

        return sorted_times[lower] + fraction * (sorted_times[upper] - sorted_times[lower]);
    }

    void print_header() {
        std::printf("  %-12s%10s%10s%10s%10s%10s%10s   (ms)\n",
                    "stage", "p50", "p90", "p95", "p99", "max", "mean");
    }

    void print_row(const std::string& name, const std::vector<double>& times) {
        auto sorted_times = times;
        std::sort(sorted_times.begin(), sorted_times.end());

        double p50 = percentile(sorted_times, P_50);
        double p90 = percentile(sorted_times, P_90);
        double p95 = percentile(sorted_times, P_95);
        double p99 = percentile(sorted_times, P_99);
        double max = sorted_times.back();
        double mean = std::accumulate(sorted_times.begin(), sorted_times.end(), 0.0) / sorted_times.size();

        std::printf("  %-12s%10.3f%10.3f%10.3f%10.3f%10.3f%10.3f\n",
                    name.c_str(), p50, p90, p95, p99, max, mean);
    }

    // One full request: preprocess -> model -> softmax + top-k, each stage timed.
    StageTimings run_iteration(Classifier& classifier, const std::string& image_path) {
        StageTimings timings;
        auto total_start = Clock::now();

        auto start = Clock::now();
        auto input = preprocess_image(image_path);
        timings.pre_ms = ms_since(start);

        start = Clock::now();
        auto logits = classifier.run(input);
        timings.model_ms = ms_since(start);

        start = Clock::now();
        auto probs = softmax(logits);
        auto top = top_k(probs, TOP_K);
        timings.post_ms = ms_since(start);

        timings.total_ms = ms_since(total_start);
        timings.top_class = top[0];
        return timings;
    }
}

int main() {
    const std::string labels_path = "models/imagenet_classes.txt";
    const std::vector<std::string> images = {"data/dog.jpg", "data/dog1.jpg", "data/dog2.jpg"};

    try {
        // Setup
        ClassifierConfig config;
        config.model_path = "models/mobilenetv2-12.onnx";
        config.labels_path = labels_path;
        Classifier classifier(config);
        auto labels = load_labels(labels_path);

        std::printf("C++, runs %d per image, warm-up %d\n\n", BENCHMARK_RUNS, WARMUP_RUNS);

        // Warm-up ONCE
        for (int i = 0; i < WARMUP_RUNS; ++i) {
            run_iteration(classifier, images[i % images.size()]);
        }

        // Measure each image separately
        for (const auto& image : images) {
            std::vector<double> pre_ms, model_ms, post_ms, total_ms;
            pre_ms.reserve(BENCHMARK_RUNS);
            model_ms.reserve(BENCHMARK_RUNS);
            post_ms.reserve(BENCHMARK_RUNS);
            total_ms.reserve(BENCHMARK_RUNS);

            StageTimings timings;
            auto image_start = Clock::now();

            for (int i = 0; i < BENCHMARK_RUNS; ++i) {
                timings = run_iteration(classifier, image);
                pre_ms.push_back(timings.pre_ms);
                model_ms.push_back(timings.model_ms);
                post_ms.push_back(timings.post_ms);
                total_ms.push_back(timings.total_ms);
            }

            double throughput = BENCHMARK_RUNS * 1000.0 / ms_since(image_start);

            // Results
            std::printf("%s  ->  %s (class %zu)\n",
                        image.c_str(), labels[timings.top_class].c_str(), timings.top_class);
            print_header();
            print_row("preprocess", pre_ms);
            print_row("model", model_ms);
            print_row("postprocess", post_ms);
            print_row("total", total_ms);
            std::printf("  throughput: %.1f images/s\n\n", throughput);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
