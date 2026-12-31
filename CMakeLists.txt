cmake_minimum_required(VERSION 3.20)

project(ml-execution-engine LANGUAGES CXX)


# ==== Project settings ====
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Compiler warnings for the code:
set(WARNINGS -Wall -Wextra -Wpedantic)

# Sanitizers
option(ENABLE_SANITIZERS "Build with AddressSanitizer + UndefinedBehaviorSanitizer" OFF)
if(ENABLE_SANITIZERS)
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()


# ==== External libraries ====
find_package(onnxruntime REQUIRED)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)


# ==== Engine library ====
add_library(engine_core
        src/activations.cpp
        src/timer.cpp
        src/buffer.cpp
        src/preprocess.cpp
        src/postprocess.cpp
        src/classifier.cpp
)
target_include_directories(engine_core PUBLIC src)
target_compile_options(engine_core PRIVATE ${WARNINGS})
target_link_libraries(engine_core PUBLIC ${OpenCV_LIBS} onnxruntime::onnxruntime)


# ==== The app ====
add_executable(ml-execution-engine src/main.cpp src/cli.cpp)
target_compile_options(ml-execution-engine PRIVATE ${WARNINGS})
target_link_libraries(ml-execution-engine PRIVATE engine_core)


# ---- Examples: small standalone tools ----
add_executable(model_info examples/model_info.cpp)
target_link_libraries(model_info PRIVATE onnxruntime::onnxruntime)

add_executable(compare_input examples/compare_input.cpp)
target_link_libraries(compare_input PRIVATE engine_core)


# ==== Tests ====
#   all:              ctest --test-dir build --output-on-failure
#   only unit:        ctest --test-dir build -L unit
#   only integration: ctest --test-dir build -L integration
enable_testing()

# kind = unit or integration (the folder in tests/), name = the file test_<name>.cpp
function(add_engine_test kind name)
    add_executable(test_${name} tests/${kind}/test_${name}.cpp)
    target_include_directories(test_${name} PRIVATE tests)   # so every test finds tests/check.h
    target_compile_options(test_${name} PRIVATE ${WARNINGS})
    target_link_libraries(test_${name} PRIVATE engine_core)
    # Lets tests find models/ and data/ from any folder (see project_path in tests/check.h).
    target_compile_definitions(test_${name} PRIVATE PROJECT_ROOT="${PROJECT_SOURCE_DIR}")
    add_test(NAME ${name} COMMAND test_${name})
    # LABELS: lets ctest run one kind with -L. Exit code 77 = "skipped" (see SKIPPED in tests/check.h).
    set_tests_properties(${name} PROPERTIES LABELS ${kind} SKIP_RETURN_CODE 77)
endfunction()

# Unit tests: one piece alone, need no files
add_engine_test(unit activations)
add_engine_test(unit timer)
add_engine_test(unit buffer)
add_engine_test(unit postprocess)
add_engine_test(unit preprocess)

# Integration tests: the pieces together with the real model (skipped if models/ or data/ are missing)
add_engine_test(integration classifier)


# ---- Benchmarks: only trust numbers from a Release build ----
add_executable(bench_copy_cost benchmarks/copy_cost.cpp)
target_link_libraries(bench_copy_cost PRIVATE engine_core)

add_executable(bench_inference benchmarks/bench_inference.cpp)
target_compile_options(bench_inference PRIVATE ${WARNINGS})
target_link_libraries(bench_inference PRIVATE engine_core)
