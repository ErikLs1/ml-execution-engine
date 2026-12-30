// Unit tests for preprocess_image. Needs no files: it makes its own image and checks EXACT numbers.
// (The comparison with Python on a real photo is in integration/test_classifier.cpp.)

#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "check.h"
#include "preprocess.h"

namespace {

// True if `count` floats starting at `values` all equal `expected`.
bool all_equal(const float* values, std::size_t count, float expected) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!close(values[i], expected)) return false;
    }
    return true;
}

}  // namespace

int main() {
    section("a one-color image (exact numbers)");
    {
        // 400 wide x 300 tall, every pixel the same color. OpenCV order is BGR:
        // B = 128, G = 0, R = 255. PNG, because JPEG would change the colors slightly.
        const cv::Mat image(300, 400, CV_8UC3, cv::Scalar(128, 0, 255));
        const std::filesystem::path path = std::filesystem::temp_directory_path() / "mlee_test_color.png";
        cv::imwrite(path.string(), image);

        const std::vector<float> out = preprocess_image(path.string());

        PreprocessConfig small;
        small.resize_short_side = 128;
        small.crop_size = 96;
        const std::size_t small_size = preprocess_image(path.string(), small).size();
        std::filesystem::remove(path);

        // If BGR->RGB or the CHW index were wrong, the planes would get the wrong numbers.
        const std::size_t plane = 224 * 224;   // one color channel
        check(out.size() == 3 * plane, "output has 3 * 224 * 224 values");
        check(all_equal(out.data() + 0 * plane, plane, (1.0f - 0.485f) / 0.229f), "plane 0 is RED (255), normalized");
        check(all_equal(out.data() + 1 * plane, plane, (0.0f - 0.456f) / 0.224f), "plane 1 is GREEN (0), normalized");
        check(all_equal(out.data() + 2 * plane, plane, (128.0f / 255.0f - 0.406f) / 0.225f),
              "plane 2 is BLUE (128), normalized");
        check(small_size == 3 * 96 * 96, "a custom crop_size changes the output size");
    }

    section("bad input");
    {
        PreprocessConfig crop_too_big;
        crop_too_big.crop_size = 300;   // bigger than resize_short_side (256)

        check(throws<std::runtime_error>([] { preprocess_image("does/not/exist.jpg"); }),
              "a missing image throws std::runtime_error");
        check(throws<std::invalid_argument>([&] { preprocess_image("does/not/matter.jpg", crop_too_big); }),
              "crop bigger than resize throws std::invalid_argument");
    }

    return report();
}
