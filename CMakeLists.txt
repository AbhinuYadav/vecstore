cmake_minimum_required(VERSION 3.18)
project(vecstore CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(pybind11 CONFIG REQUIRED)

# Python extension module
pybind11_add_module(vecstore
    src/bindings.cpp
    src/distance.cpp
    src/flat_index.cpp
    src/hnsw_index.cpp
)
target_include_directories(vecstore PRIVATE include)

# C++ unit tests (no Python needed)
add_executable(test_cpp
    tests/test_cpp.cpp
    src/distance.cpp
    src/flat_index.cpp
    src/hnsw_index.cpp
)
target_include_directories(test_cpp PRIVATE include)