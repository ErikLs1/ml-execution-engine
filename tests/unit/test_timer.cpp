// Unit tests for Timer. Needs no files.

#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>

#include "check.h"
#include "timer.h"

using namespace std::chrono_literals;   // lets us write 50ms

namespace {

// While alive, everything printed to std::cout goes into a string instead of the terminal.
// RAII, like Timer: the constructor redirects, the destructor puts std::cout back.
class CaptureOutput {
public:
    CaptureOutput() : previous_(std::cout.rdbuf(buffer_.rdbuf())) {}
    ~CaptureOutput() { std::cout.rdbuf(previous_); }

    std::string text() const { return buffer_.str(); }

    CaptureOutput(const CaptureOutput&) = delete;
    CaptureOutput& operator=(const CaptureOutput&) = delete;

private:
    std::ostringstream buffer_;    // declared FIRST: previous_ is set up using buffer_
    std::streambuf* previous_;
};

bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

}  // namespace

int main() {
    section("elapsed_ms");
    {
        double right_away = 0, after_sleep = 0, later = 0, via_const = 0;
        {
            CaptureOutput hide;   // the timer prints when destroyed; keep that out of the test output
            Timer timer("fresh");
            right_away = timer.elapsed_ms();

            std::this_thread::sleep_for(50ms);
            after_sleep = timer.elapsed_ms();

            std::this_thread::sleep_for(5ms);
            later = timer.elapsed_ms();

            const Timer& read_only = timer;   // compiles only if elapsed_ms() is const
            via_const = read_only.elapsed_ms();
        }   // destroyed in reverse order: timer prints (into hide), then hide restores std::cout

        check(right_away >= 0.0 && right_away < 5.0, "starts near 0 ms");
        check(after_sleep >= 49.9 && after_sleep < 500.0, "about 50 ms after sleeping 50 ms");
        check(later > after_sleep, "keeps counting (calling elapsed_ms doesn't stop it)");
        check(via_const >= later, "works through a const reference");
    }

    section("destructor (RAII)");
    {
        bool silent_while_alive = false;
        std::string printed;
        {
            CaptureOutput capture;
            {
                Timer timer("my_block");
                std::this_thread::sleep_for(10ms);
                silent_while_alive = capture.text().empty();
            }   // <- the destructor must print HERE
            printed = capture.text();
        }

        check(silent_while_alive, "prints nothing while still alive");
        check(contains(printed, "my_block"), "prints its name when destroyed");
        check(contains(printed, "ms"), "prints the unit (ms)");
        check(!printed.empty() && printed.back() == '\n', "ends the line with a newline");
        std::cout << "  what the timer printed: " << (printed.empty() ? "(nothing)\n" : printed);
    }

    return report();
}
