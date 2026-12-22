cmake_minimum_required(VERSION 3.22)
project(GPUKernelLab LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;80;86;89")
endif()

find_package(CUDAToolkit REQUIRED)

add_executable(bench_runner harness/bench_runner.cu)
target_include_directories(bench_runner PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/kernels)
target_link_libraries(bench_runner PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt)
target_compile_options(bench_runner PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -lineinfo --ptxas-options=-v>
)
