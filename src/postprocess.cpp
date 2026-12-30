#include "postprocess.h"
#include <algorithm>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <utility>

// read the file line by line, one class name per line.
std::vector<std::string> load_labels(const std::string& path) {
    std::ifstream file(path);

    if (!file) {
        throw std::runtime_error("cannot open labels: " + path);
    }

    std::vector<std::string> labels;
    std::string line;

    while (std::getline(file, line)) {
        labels.push_back(line);
    }

    return labels;
}

// return the indices of the k biggest values, biggest first.
std::vector<std::size_t> top_k(const std::vector<float>& values, std::size_t k) {
    std::vector<std::pair<float, std::size_t>> ranked;

    ranked.reserve(values.size());

    for (std::size_t i = 0; i < values.size(); ++i) {
        ranked.emplace_back(values[i], i);
    }

    std::sort(
        ranked.begin(),
        ranked.end(),
        std::greater<>()
    );

    std::vector<std::size_t> result;

    for (std::size_t i = 0; i < std::min(k, ranked.size()); ++i) {
        result.push_back(ranked[i].second);
    }

    return result;
}