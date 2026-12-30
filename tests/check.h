// Tiny shared test helper: every test file used to copy these lines, now they include this.
#pragma once

#include <iostream>

// `inline` on a variable: one shared counter, even if several files include this header.
inline int failures = 0;

inline void check(bool condition, const char* description) {
    if (condition) {
        std::cout << "  ok    " << description << "\n";
    } else {
        std::cout << "  FAIL  " << description << "\n";
        ++failures;
    }
}

// Last line of every test's main: prints the summary, returns 0 (passed) or 1 (failed).
inline int report() {
    std::cout << (failures == 0 ? "\nALL PASSED\n" : "\nSOME CHECKS FAILED\n");
    return failures == 0 ? 0 : 1;
}

// ctest treats this exit code as "skipped" (for tests that need the model, which isn't in git).
constexpr int SKIPPED = 77;
