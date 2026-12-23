cmake_minimum_required(VERSION 3.20)  # oldest CMake version this file works with
project(ml-execution-engine LANGUAGES CXX) # project name and CXX means C++

set(CMAKE_CXX_STANDARD 20) # use C++20, like -std=c++20
set(CMAKE_CXX_STANDARD_REQUIRED ON) # fail instead of silently using an older version

# A LIBRARY: the engine code itself. Compiled once, then used by the app AND the tests.
add_library(aether_core
    src/activations.cpp
    src/timer.cpp
    src/buffer.cpp
)
target_include_directories(aether_core PUBLIC src)            # anyone linking aether_core can #include "activations.h"
target_compile_options(aether_core PUBLIC -Wall -Wextra -Wpedantic) # turn on compiler warnings: they catch real bugs

# The APP: a small demo program that uses the library.
add_executable(ml-execution-engine src/main.cpp)
target_link_libraries(ml-execution-engine PRIVATE aether_core)

# The TESTS: a separate program that checks the library gives correct answers.
enable_testing()
add_executable(test_activations tests/test_activations.cpp)
target_link_libraries(test_activations PRIVATE aether_core)
add_test(NAME activations COMMAND test_activations) # lets `ctest` run it

add_executable(test_timer tests/test_timer.cpp)
target_link_libraries(test_timer PRIVATE aether_core)
add_test(NAME timer COMMAND test_timer)

add_executable(test_buffer tests/test_buffer.cpp)
target_link_libraries(test_buffer PRIVATE aether_core)
add_test(NAME buffer COMMAND test_buffer)

# BENCHMARKS: measure speed. Only trust numbers from a Release build (see README / learning log).
add_executable(bench_copy_cost benchmarks/copy_cost.cpp)
target_link_libraries(bench_copy_cost PRIVATE aether_core)
