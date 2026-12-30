#pragma once

#include <cstddef>
#include <string>
#include <vector>

struct Options {
    std::string model;                 // --model=<file.onnx> (required)
    std::string labels;                // --labels=<file.txt> (required)
    std::size_t top = 5;               // --top=N (optional, default 5)
    std::vector<std::string> images;   // every word without "--"
};

Options parse_args(int argc, char* argv[]);

std::string usage_text(const std::string& program);