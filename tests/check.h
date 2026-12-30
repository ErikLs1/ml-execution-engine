#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

// ---- Checks and the summary ----

// One shared counter, even if several files include this header.
inline int failures = 0;

inline void check(bool condition, const char* description) {
    if (condition) {
        std::cout << "  ok    " << description << "\n";
    } else {
        std::cout << "  FAIL  " << description << "\n";
        ++failures;
    }
}

// A heading, so the output reads like a list of topics.
inline void section(const char* name) {
    std::cout << name << "\n";
}

// Last line of every test's main: prints the summary, returns 0 (passed) or 1 (failed).
inline int report() {
    std::cout << (failures == 0 ? "\nALL PASSED\n" : "\nSOME CHECKS FAILED\n");
    return failures == 0 ? 0 : 1;
}

// ctest treats this exit code as "skipped" (for tests that need the model, which isn't in git).
constexpr int SKIPPED = 77;

// Comparing floats
// Floats are rarely exactly equal after math, so compare with a small tolerance.
inline bool close(float a, float b, float tolerance = 1e-5f) {
    return std::abs(a - b) <= tolerance;
}

// True if both have the same size and every element is close.
inline bool all_close(const std::vector<float>& a, const std::vector<float>& b, float tolerance = 1e-5f) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (!close(a[i], b[i], tolerance)) return false;
    }
    return true;
}

// How far apart two equally long lists of numbers are: the worst single value and the average.
struct Difference {
    double max = 0.0;
    double mean = 0.0;
};

inline Difference difference(const std::vector<float>& a, const std::vector<float>& b) {
    Difference d;
    for (std::size_t i = 0; i < a.size(); ++i) {
        double diff = std::abs(a[i] - b[i]);
        d.max = std::max(d.max, diff);
        d.mean += diff;
    }
    if (!a.empty()) d.mean /= a.size();
    return d;
}

// Exceptions
// Runs `action` and says whether it threw an exception of type E.
// Usage: check(throws<std::runtime_error>([&] { load_labels("missing.txt"); }), "...");
template <typename E, typename F>
bool throws(F action) {
    try {
        action();
    } catch (const E&) {
        return true;
    } catch (...) {
        return false;   // threw, but the wrong kind
    }
    return false;       // didn't throw at all
}

// Files
// Full path of a file in the project, e.g. project_path("data/dog.jpg").
// PROJECT_ROOT is set by CMake, so tests find files no matter which folder they run from.
inline std::string project_path(const std::string& relative) {
    return std::string(PROJECT_ROOT) + "/" + relative;
}

// Reads `count` raw floats, like the .bin files python/reference.py writes.
inline std::vector<float> read_floats(const std::string& path, std::size_t count) {
    std::vector<float> values(count);
    std::ifstream file(path, std::ios::binary);
    file.read(reinterpret_cast<char*>(values.data()), count * sizeof(float));
    if (!file) throw std::runtime_error("cannot read " + std::to_string(count) + " floats from " + path);
    return values;
}
