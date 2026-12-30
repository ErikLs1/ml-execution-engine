cmake_minimum_required(VERSION 3.20)

project(ml-execution-engine LANGUAGES CXX)

# Project configuration
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)


# External dependencies
find_package(onnxruntime REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)


# Core library
add_library(engine_core
        src/activations.cpp
        src/timer.cpp
        src/buffer.cpp
        src/preprocess.cpp
        src/postprocess.cpp
        src/classifier.cpp
)

target_include_directories(engine_core PUBLIC src)

target_compile_options(engine_core PRIVATE
        -Wall
        -Wextra
        -Wpedantic
)

# PUBLIC: classifier.h includes the ORT header, so whoever uses engine_core needs ORT too.
target_link_libraries(engine_core PUBLIC
        ${OpenCV_LIBS}
        onnxruntime::onnxruntime
)


# Application
add_executable(ml-execution-engine src/main.cpp src/cli.cpp)
target_link_libraries(ml-execution-engine PRIVATE engine_core)


# Examples
add_executable(model_info examples/model_info.cpp)
target_link_libraries(model_info PRIVATE onnxruntime::onnxruntime)

add_executable(compare_input examples/compare_input.cpp)
target_link_libraries(compare_input PRIVATE engine_core)


# Tests
enable_testing()

add_executable(test_activations tests/test_activations.cpp)
target_link_libraries(test_activations PRIVATE engine_core)
add_test(NAME activations COMMAND test_activations)

add_executable(test_timer tests/test_timer.cpp)
target_link_libraries(test_timer PRIVATE engine_core)
add_test(NAME timer COMMAND test_timer)

add_executable(test_buffer tests/test_buffer.cpp)
target_link_libraries(test_buffer PRIVATE engine_core)
add_test(NAME buffer COMMAND test_buffer)


# Benchmarks
add_executable(bench_copy_cost benchmarks/copy_cost.cpp)
target_link_libraries(bench_copy_cost PRIVATE engine_core)
