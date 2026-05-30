cmake_minimum_required(VERSION 3.18)
project(bevnet_runtime LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_BUILD_TYPE Release)

find_package(CUDA REQUIRED)

# TensorRT — set TRT_ROOT if non-standard install
set(TRT_ROOT "/usr/local/TensorRT" CACHE PATH "TensorRT root")
find_path(TRT_INCLUDE_DIR NvInfer.h HINTS ${TRT_ROOT}/include /usr/include)
find_library(TRT_LIB nvinfer HINTS ${TRT_ROOT}/lib /usr/lib/x86_64-linux-gnu)

if (NOT TRT_INCLUDE_DIR OR NOT TRT_LIB)
    message(FATAL_ERROR
        "TensorRT not found. Set -DTRT_ROOT=/path/to/TensorRT "
        "or install via: sudo apt install tensorrt")
endif()

add_executable(bevnet_trt trt_runtime.cpp)

target_include_directories(bevnet_trt PRIVATE
    ${CUDA_INCLUDE_DIRS}
    ${TRT_INCLUDE_DIR}
)

target_link_libraries(bevnet_trt PRIVATE
    ${TRT_LIB}
    ${CUDA_LIBRARIES}
    cudart
)

target_compile_options(bevnet_trt PRIVATE -O3 -Wall)

message(STATUS "TensorRT include: ${TRT_INCLUDE_DIR}")
message(STATUS "TensorRT lib:     ${TRT_LIB}")
message(STATUS "")
message(STATUS "Build with:")
message(STATUS "  mkdir build && cd build")
message(STATUS "  cmake .. -DTRT_ROOT=/your/trt/path")
message(STATUS "  make -j$(nproc)")
message(STATUS "")
message(STATUS "Run:")
message(STATUS "  ./bevnet_trt --engine ../outputs/export/bevnet_fp16.trt --runs 100")
