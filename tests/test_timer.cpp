#include <chrono>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include "timer.h"

using namespace std::chrono_literals; // lets us write 50ms

static int failures = 0;

void check(bool condition, const char* description) {
    if (condition) {
        std::cout << "  ok    " << description << "\n";
    } else {
        std::cout << "  FAIL  " << description << "\n";
        ++failures;
    }
}

bool contains(const std::string& text, const std::string& part) {
    return text.find(part) != std::string::npos;
}

int main() {
    // Timers print when destroyed. To check WHAT they print, we temporarily point
    // std::cout at a string buffer instead of the terminal.
    std::ostringstream captured;
    std::streambuf* terminal = std::cout.rdbuf();

    std::cout << "elapsed_ms\n";
    {
        std::cout.rdbuf(captured.rdbuf()); // hide this timer's own print
        Timer t("fresh");
        const double right_away = t.elapsed_ms();

        std::this_thread::sleep_for(50ms);
        const double after_sleep = t.elapsed_ms();

        std::this_thread::sleep_for(5ms);
        const double later = t.elapsed_ms();

        const Timer& read_only = t;                  // compiles only if elapsed_ms() is const
        const double via_const = read_only.elapsed_ms();
        std::cout.rdbuf(terminal);

        check(right_away >= 0.0 && right_away < 5.0, "starts near 0 ms");
        check(after_sleep >= 49.9 && after_sleep < 500.0, "about 50 ms after sleeping 50 ms");
        check(later > after_sleep, "keeps counting (calling elapsed_ms doesn't stop it)");
        check(via_const >= later, "works through a const reference");
        std::cout.rdbuf(captured.rdbuf());
    } // "fresh" prints here, into `captured`
    std::cout.rdbuf(terminal);

    std::cout << "destructor (RAII)\n";
    captured.str(""); // empty the buffer
    bool silent_while_alive = false;
    std::cout.rdbuf(captured.rdbuf());
    {
        Timer t("my_block");
        std::this_thread::sleep_for(10ms);
        silent_while_alive = captured.str().empty();
    } // <- destructor must print HERE
    std::cout.rdbuf(terminal);
    const std::string printed = captured.str();

    check(silent_while_alive, "prints nothing while still alive");
    check(contains(printed, "my_block"), "prints its name when destroyed");
    check(contains(printed, "ms"), "prints the unit (ms)");
    check(!printed.empty() && printed.back() == '\n', "ends the line with a newline");

    std::cout << "\nWhat your timer printed: " << (printed.empty() ? "(nothing)\n" : printed);
    std::cout << (failures == 0 ? "\nALL PASSED\n" : "\nSOME CHECKS FAILED\n");
    return failures == 0 ? 0 : 1;
}
