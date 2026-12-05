#pragma once

#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                        \
    do {                                                                       \
        const cudaError_t error = (call);                                       \
        if (error != cudaSuccess) {                                             \
            std::cerr << #call << " at line " << __LINE__ << ": "                \
                      << cudaGetErrorString(error) << '\n';                     \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

namespace cuda_lab {

// Launch 通常是一个 lambda，一次调用可以在默认 stream 中提交一个或一组 kernel。
// 用同一条路径预热后，再让两条 Event 把连续多次执行包起来，返回平均耗时（微秒）。
template <typename Launch>
double time_kernel_us(Launch launch, int warmup = 10, int iterations = 100)
{
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) {
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 1000.0 * elapsed_ms / iterations;
}

}  // namespace cuda_lab
