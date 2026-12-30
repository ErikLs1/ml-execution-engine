// Unit tests for top_k and load_labels. Needs no files (it writes its own small labels file).

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "postprocess.h"

int main() {
    section("top_k");
    {
        const std::vector<float> values = {0.1f, 0.7f, 0.05f, 0.15f};
        const std::vector<std::size_t> top = top_k(values, 2);
        check(top.size() == 2, "returns k indices");
        check(top[0] == 1 && top[1] == 3, "biggest first: index 1 (0.7), then index 3 (0.15)");

        check(top_k(values, 10).size() == 4, "k bigger than the input returns everything");
        check(top_k(values, 0).empty(), "k = 0 returns nothing");
        check(top_k({}, 3).empty(), "empty input returns nothing");
        check(top_k({-3.0f, -1.0f, -2.0f}, 1)[0] == 1, "works with negative values (logits can be negative)");
    }

    section("load_labels");
    {
        const std::filesystem::path path = std::filesystem::temp_directory_path() / "mlee_test_labels.txt";
        {
            std::ofstream file(path);
            file << "cat\ndog\nhot dog";   // last line without "\n", like imagenet_classes.txt
        }   // the file is closed here (RAII), so everything is written before we read it

        const std::vector<std::string> labels = load_labels(path.string());
        std::filesystem::remove(path);

        check(labels.size() == 3, "reads every line, also the last one without a newline");
        check(labels[0] == "cat" && labels[2] == "hot dog", "keeps the order and spaces inside a name");
        check(throws<std::runtime_error>([] { load_labels("does/not/exist.txt"); }),
              "a missing file throws std::runtime_error");
    }

    return report();
}
