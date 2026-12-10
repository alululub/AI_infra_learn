#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                         \
    do {                                                                        \
        const cudaError_t error = (call);                                        \
        if (error != cudaSuccess) {                                              \
            std::cerr << #call << " at line " << __LINE__ << ": "                 \
                      << cudaGetErrorString(error) << '\n';                      \
            std::exit(EXIT_FAILURE);                                            \
        }                                                                       \
    } while (0)

// Day 33 · 输入 logits 是 [B,H,Q,K] 的连续有限 FP32 分数，K 是最内层维度。
// 每行对应一个 query，列对应 key。只有 key 的绝对位置 <= query 的绝对位置时可见。
// split 先生成带 -inf 的全尺寸掩码结果，再做 softmax。
// fused 在同一行 kernel 内只归约可见前缀，并将不可见后缀写成 0。
constexpr int BLOCK_SIZE = 256;
constexpr int WARP_SIZE = 32;
constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;

struct SoftmaxShape {
    int batch;
    int heads;
    int queries;
    int keys;
    int query_start;
    int key_start;
};

size_t row_count(const SoftmaxShape& shape)
{
    return static_cast<size_t>(shape.batch) * shape.heads * shape.queries;
}

__device__ __forceinline__ int visible_keys(const SoftmaxShape& shape, int query)
{
    // 第 j 列可见的条件为 key_start+j <= query_start+query。
    // 因此可见列是 [0,count)，算出边界后限制到 [0,K]。先转 int64 再加减，避免位置溢出。
    const int64_t count = static_cast<int64_t>(shape.query_start) + query - shape.key_start + 1;
    if (count <= 0) return 0;
    if (count >= shape.keys) return shape.keys;
    return static_cast<int>(count);
}

template <bool MAXIMUM>
__device__ __forceinline__ float warp_reduce(float value)
{
    // Day 28 的 XOR 蝶形，经过 5 轮后每个 lane 都持有全 warp 的结果。
    // 没有元素可处理的线程也进来，最大值归约用 -inf，求和归约用 0。
#pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, value, offset);
        if constexpr (MAXIMUM) {
            value = fmaxf(value, other);
        } else {
            value += other;
        }
    }
    return value;
}

template <bool MAXIMUM>
__device__ __forceinline__ float block_reduce(float value, float* warp_parts)
{
    const int lane = threadIdx.x % WARP_SIZE;
    const int warp = threadIdx.x / WARP_SIZE;
    value = warp_reduce<MAXIMUM>(value);
    if (lane == 0) warp_parts[warp] = value;

    // 等 8 个 warp 都写好部分值。之后每个 warp 自己合并一遍，人人得到行结果。
    __syncthreads();
    const float identity = MAXIMUM ? -CUDART_INF_F : 0.0f;
    return warp_reduce<MAXIMUM>(lane < NUM_WARPS ? warp_parts[lane] : identity);
}

__global__ void apply_causal_mask(const float* __restrict__ logits, float* __restrict__ masked,
                                  SoftmaxShape shape, size_t count)
{
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const size_t row = i / shape.keys;
    const int col = static_cast<int>(i % shape.keys);
    const int query = static_cast<int>(row % shape.queries);

    // 分离版要写出完整中间张量。不可见元素直接写 -inf，只有可见元素需要读原始分数。
    masked[i] = col < visible_keys(shape, query) ? logits[i] : -CUDART_INF_F;
}

template <bool FUSED>
__global__ void softmax_rows(const float* __restrict__ input, float* __restrict__ output,
                              SoftmaxShape shape)
{
    // 每个 block 处理一行。两次归约各用 8 个 float，防止归约和的写入
    // 覆盖某个 warp 尚未读完的最大值部分结果。
    __shared__ float maxima[NUM_WARPS];
    __shared__ float sums[NUM_WARPS];
    const size_t row = blockIdx.x;
    const auto width = static_cast<size_t>(shape.keys);
    const float* row_input = input + row * width;
    float* row_output = output + row * width;

    // FUSED=false 时，输入已经写过 -inf，按整行归约。
    // FUSED=true 时，row%Q 取回当前 batch、head 内的 query 下标。
    const size_t limit = FUSED ? visible_keys(shape, static_cast<int>(row % shape.queries)) : width;
    float local_max = -CUDART_INF_F;
    for (size_t col = threadIdx.x; col < limit; col += BLOCK_SIZE) {
        local_max = fmaxf(local_max, row_input[col]);
    }
    const float maximum = block_reduce<true>(local_max, maxima);

    // 有限 logits 的约定下，整行最大值为 -inf 说明没有可见 key。
    // 每个线程拿到同一个 maximum，统一写零并返回，避免 (-inf)-(-inf) 产生 NaN。
    if (maximum == -CUDART_INF_F) {
        for (size_t col = threadIdx.x; col < width; col += BLOCK_SIZE) {
            row_output[col] = 0.0f;
        }
        return;
    }

    // 先减行最大值，使 expf 的输入 ≤ 0。至少有一个可见项的指数等于 1，分母大于 0。
    float local_sum = 0.0f;
    for (size_t col = threadIdx.x; col < limit; col += BLOCK_SIZE) {
        local_sum += expf(row_input[col] - maximum);
    }
    const float inv_sum = 1.0f / block_reduce<false>(local_sum, sums);

    // 归一化阶段重算指数，省去对指数中间张量的读写。
    // 分离版用 expf(-inf)=0 得到掩码位置的概率，融合版后缀直接写零。
    for (size_t col = threadIdx.x; col < width; col += BLOCK_SIZE) {
        row_output[col] = col < limit ? expf(row_input[col] - maximum) * inv_sum : 0.0f;
    }
}

struct CheckResult {
    double max_abs = 0.0;
    double max_row_error = 0.0;
    size_t zero_rows = 0;
    bool passed = true;
};

CheckResult check_output(const std::vector<float>& input, const std::vector<float>& output,
                         const SoftmaxShape& shape)
{
    CheckResult result;
    for (size_t row = 0; row < row_count(shape); ++row) {
        const size_t start = row * shape.keys;
        const int query = static_cast<int>(row % shape.queries);
        const int64_t query_position = static_cast<int64_t>(shape.query_start) + query;
        // CPU 逐个比较绝对位置。它复现掩码定义，同时避免与 GPU 共用前缀个数的计算。
        const auto visible = [&](int key) {
            return static_cast<int64_t>(shape.key_start) + key <= query_position;
        };

        double maximum = -std::numeric_limits<double>::infinity();
        for (int key = 0; key < shape.keys; ++key) {
            if (visible(key)) maximum = std::max(maximum, static_cast<double>(input[start + key]));
        }
        const bool nonempty = std::isfinite(maximum);
        double sum = 0.0;
        for (int key = 0; key < shape.keys; ++key) {
            if (visible(key)) sum += std::exp(static_cast<double>(input[start + key]) - maximum);
        }
        if (!nonempty) ++result.zero_rows;

        double mass = 0.0;
        for (int key = 0; key < shape.keys; ++key) {
            const float probability = output[start + key];
            const bool keep = visible(key);
            const double reference = keep ? std::exp(static_cast<double>(input[start + key]) - maximum)
                                             / sum
                                          : 0.0;
            if (!std::isfinite(probability) || probability < 0.0f) {
                result.max_abs = std::numeric_limits<double>::infinity();
                result.passed = false;
                continue;
            }
            const double error = std::fabs(probability - reference);
            result.max_abs = std::max(result.max_abs, error);
            if ((!keep && probability != 0.0f) || error > 2e-6 + 2e-6 * std::fabs(reference)) {
                result.passed = false;
            }
            mass += probability;
        }
        // 可见行的概率和应接近 1，空行应精确为 0。
        const double mass_error = std::fabs(mass - (nonempty ? 1.0 : 0.0));
        result.max_row_error = std::max(result.max_row_error, mass_error);
        if (mass_error > 2e-6) result.passed = false;
    }
    return result;
}

template <typename Launch>
double time_kernel_us(Launch launch)
{
    constexpr int warmup = 10;
    constexpr int iterations = 200;
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // 同一 stream 的事件包住整条路径。split 的两个 kernel 都计入，显存分配和结果校验在区间外。
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iterations; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float elapsed_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return 1000.0 * elapsed_ms / iterations;
}

bool run_case(const char* name, const SoftmaxShape& shape, bool profile = false)
{
    if (shape.batch < 1 || shape.heads < 1 || shape.queries < 1 || shape.keys < 1
        || shape.query_start < 0 || shape.key_start < 0) {
        std::cerr << "Invalid softmax shape or offsets\n";
        return false;
    }
    const size_t rows = row_count(shape);
    const size_t count = rows * shape.keys;
    const size_t bytes = count * sizeof(float);
    std::vector<float> input(count);
    if (!profile && std::string(name) == "hand") {
        // 前两行的未来位置故意很大。第 2 行的可见分数共同偏移 10000，
        // 稳定 softmax 先做减法后仍能得到与 [0,1,2] 一样的分布。
        input = {2, 10000, 10000, 10000, -1, -1, 10000, 10000,
                 10000, 10001, 10002, 1000000, 0, 0, 0, 0};
    } else {
        std::mt19937 rng(1234);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        for (float& value : input) value = normal(rng);
    }
    float *d_logits, *d_masked, *d_output;
    CUDA_CHECK(cudaMalloc(&d_logits, bytes));
    CUDA_CHECK(cudaMalloc(&d_masked, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_logits, input.data(), bytes, cudaMemcpyHostToDevice));

    const auto mask_blocks = static_cast<unsigned int>((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const auto row_blocks = static_cast<unsigned int>(rows);
    const auto split = [&] {
        apply_causal_mask<<<mask_blocks, BLOCK_SIZE>>>(d_logits, d_masked, shape, count);
        softmax_rows<false><<<row_blocks, BLOCK_SIZE>>>(d_masked, d_output, shape);
    };
    const auto fused = [&] {
        softmax_rows<true><<<row_blocks, BLOCK_SIZE>>>(d_logits, d_output, shape);
    };

    bool passed = true;
    if (profile) {
        // 供 Nsight Compute 分别采集 mask、普通 softmax、融合 softmax 三个 kernel。
        split();
        CUDA_CHECK(cudaGetLastError());
        fused();
        CUDA_CHECK(cudaGetLastError());
    } else {
        std::cout << name << " B=" << shape.batch << ", H=" << shape.heads
                  << ", Q=" << shape.queries << ", K=" << shape.keys
                  << ", query_start=" << shape.query_start << ", key_start=" << shape.key_start << '\n';
        std::vector<float> output(count);
        const auto check_and_time = [&](const char* label, auto launch) {
            // 事先填 NaN 查漏写。两条路径都单独回读和校验，使用同一份原始 logits。
            CUDA_CHECK(cudaMemset(d_output, 0xff, bytes));
            launch();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
            const CheckResult check = check_output(input, output, shape);
            passed = passed && check.passed;
            std::cout << "  " << label << ' ' << (check.passed ? "PASS" : "FAIL")
                      << std::scientific << std::setprecision(2) << " max_abs=" << check.max_abs
                      << " max_row_error=" << check.max_row_error << " zero_rows=" << check.zero_rows;
            const double elapsed = check.passed ? time_kernel_us(launch) : 0.0;
            if (check.passed) std::cout << std::fixed << std::setprecision(2) << "  " << elapsed << " us";
            std::cout << '\n';
            return elapsed;
        };
        const double split_us = check_and_time("split", split);
        const double fused_us = check_and_time("fused", fused);
        if (passed) {
            std::cout << "  fused speedup: " << std::fixed << std::setprecision(2)
                      << split_us / fused_us << "x\n";
        }
        std::cout << '\n';
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_masked));
    CUDA_CHECK(cudaFree(d_output));
    return passed;
}

int main(int argc, char** argv)
{
    const SoftmaxShape profile_shape{1, 8, 1024, 1024, 0, 0};
    if (argc > 1 && std::string(argv[1]) == "--ncu") {
        if (!run_case("large", profile_shape, true)) return EXIT_FAILURE;
        std::cout << "ncu run done\n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::cout << "GPU: " << device.name << "\n\n";
    struct TestCase {
        const char* name;
        SoftmaxShape shape;
    };
    const TestCase cases[] = {
        {"hand", {1, 1, 4, 4, 0, 0}},
        {"width-one", {1, 2, 2, 1, 0, 0}},
        {"empty-mix", {2, 3, 4, 7, 0, 2}},
        {"rectangular", {2, 4, 3, 11, 8, 0}},
        {"decode", {1, 2, 1, 4096, 4095, 0}},
        {"tail", {1, 4, 129, 513, 4, 0}},
        {"square", {1, 8, 512, 512, 0, 0}},
        {"large", profile_shape},
    };
    bool passed = true;
    for (const TestCase& test : cases) {
        if (!run_case(test.name, test.shape)) passed = false;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
