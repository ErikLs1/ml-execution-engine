#include "cli.h"

#include <stdexcept>
#include <string_view>

// Everything here is private to this file
namespace {
    // Consts
    constexpr std::string_view MODEL_FLAG = "--model=";
    constexpr std::string_view LABELS_FLAG = "--labels=";
    constexpr std::string_view TOP_FLAG = "--top=";

    // Helpers
    std::size_t parse_top_argument(const std::string& text) {
        if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos) {
            throw std::invalid_argument("--top= needs a whole number, got: '" + text + "'");
        }

        std::size_t value = 0;
        try {
            value = std::stoul(text);
        } catch (const std::out_of_range&) {
            throw std::invalid_argument("--top= is too big: " + text);
        }

        if (value == 0) {
            throw std::invalid_argument("--top= must be at least 1");
        }
        return value;
    }
}

Options parse_args(int argc, char* argv[]) {
    Options options;

    // Start at 1: argv[0] is the program name itself.
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg.starts_with(MODEL_FLAG)) {
            options.model = arg.substr(MODEL_FLAG.size());
        } else if (arg.starts_with(LABELS_FLAG)) {
            options.labels = arg.substr(LABELS_FLAG.size());
        } else if (arg.starts_with(TOP_FLAG)) {
            options.top = parse_top_argument(arg.substr(TOP_FLAG.size()));
        } else if (arg.starts_with("--")) {
            throw std::invalid_argument("unknown option: " + arg);   // catches typos like --modle=
        } else {
            options.images.push_back(arg);
        }
    }

    if (options.model.empty())  throw std::invalid_argument("missing --model=<file.onnx>");
    if (options.labels.empty()) throw std::invalid_argument("missing --labels=<file.txt>");
    if (options.images.empty()) throw std::invalid_argument("give at least one image");

    return options;
}

std::string usage_text(const std::string& program) {
    // Built from the constants, so the help text can never disagree with the parser.
    return "usage: " + program + " " +
           std::string(MODEL_FLAG) + "<file.onnx> " +
           std::string(LABELS_FLAG) + "<file.txt> " +
           "[" + std::string(TOP_FLAG) + "N] <image> [more images...]\n";
}