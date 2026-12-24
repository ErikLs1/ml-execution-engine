#include "preprocess.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

std::vector<float> preprocess_image(const std::string& path) {
    constexpr int size = 224;
    constexpr int resize_size = 256;

    const float mean[3] = {0.485f, 0.456f, 0.406f};
    const float std_[3] = {0.229f, 0.224f, 0.225f};

    // Load image
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);

    if (bgr.empty()) {
        throw std::runtime_error("cannot load image: " + path);
    }

    // Convert BGR to RGB
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    // Resize while preserving aspect ratio
    double scale = static_cast<double>(resize_size) / std::min(rgb.cols, rgb.rows);

    int width = static_cast<int>(std::lround(rgb.cols * scale));
    int height = static_cast<int>(std::lround(rgb.rows * scale));

    cv::Mat resized;
    cv::resize(rgb, resized, cv::Size(width, height), 0, 0, cv::INTER_AREA);

    // Center crop
    int left = (resized.cols - size) / 2;
    int top = (resized.rows - size) / 2;

    cv::Mat crop = resized(cv::Rect(left, top, size, size));

    // Allocate output buffer
    std::vector<float> out(3 * size * size);

    // Convert HWC to CHW and normalise
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            cv::Vec3b pixel = crop.at<cv::Vec3b>(y, x);

            for (int c = 0; c < 3; ++c) {
                float value = pixel[c] / 255.0f;

                int index = c * size * size
                          + y * size
                          + x;

                out[index] = (value - mean[c]) / std_[c];
            }
        }
    }

    return out;
}
