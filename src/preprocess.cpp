#include "preprocess.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

std::vector<float> preprocess_image(const std::string& path, const PreprocessConfig& config) {
    const int size = config.crop_size;

    // Check the config first: a crop bigger than the resized image can't be cut out.
    if (size <= 0 || config.resize_short_side < size) {
        throw std::invalid_argument("preprocess: need 0 < crop_size <= resize_short_side");
    }

    // Load image
    cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);

    if (bgr.empty()) {
        throw std::runtime_error("cannot load image: " + path);
    }

    // Convert BGR to RGB
    cv::Mat rgb;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);

    // Resize while preserving aspect ratio
    double scale = static_cast<double>(config.resize_short_side) / std::min(rgb.cols, rgb.rows);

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

                out[index] = (value - config.mean[c]) / config.stddev[c];
            }
        }
    }

    return out;
}
