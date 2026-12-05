#include <cuda_runtime.h>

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

// Day 30 · Rotary Position Embedding
// Q、K 的形状都是 [batch, tokens, heads, head_dim]，在显存中连续排列。
// 一个 token 有多个 head。每个 head 的前 rotary_dim 维按相邻两列分组，
// 组 j 对应维度 (2*j, 2*j+1)，每一组在二维平面上旋转。
//
// position = position_offset + token
// inv_freq[j] = 10000^(-2*j / rotary_dim)
// angle = position * inv_freq[j]
// (a, b) -> (a*cos(angle) - b*sin(angle), a*sin(angle) + b*cos(angle))
//
// 同一 token 位置、同一组号的 Q 和 K 用相同的角度。后续维度逐元素复制。
// 朴素版让一个线程独立处理一个组，读原始缓冲区，写独立的输出缓冲区。
constexpr int BLOCK_SIZE = 256;
constexpr double ROPE_BASE = 10000.0;

struct RopeShape {
    int batch;
    int tokens;
    int heads;
    int head_dim;
    int rotary_dim;
    int position_offset;
};

size_t head_count(const RopeShape& shape)
{
    return static_cast<size_t>(shape.batch) * shape.tokens * shape.heads;
}

__device__ __forceinline__ void rotate_pair(const float* input, float* output,
                                           size_t first, float sine, float cosine)
{
    // 把第一个分量 a 和第二个分量 b 看成复数 a+i*b。
    // 乘 cos(angle)+i*sin(angle) 后，展开实部和虚部就得到这两条式子。
    // 两条输出都依赖原始的 a、b，先读取两个分量，再写两个结果。
    // fmaf 将乘法和加法合成一次运算，例如第一行把 -b*sine 加到 a*cosine。
    const float a = input[first];
    const float b = input[first + 1];
    output[first] = fmaf(-b, sine, a * cosine);
    output[first + 1] = fmaf(a, sine, b * cosine);
}

__global__ void rope_naive_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                  const float* __restrict__ inv_freq,
                                  float* __restrict__ q_out, float* __restrict__ k_out,
                                  RopeShape shape, int groups_per_head, size_t total_groups)
{
    // CUDA 线程按一维编号。最后一个 block 可能有多余线程，由上界判断跳过。
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= total_groups) return;

    // 整除定位到哪一个 head 向量，取余定位到这个 head 里的第几组。
    // flat_head = (batch_idx * tokens + token) * heads + head
    // 因除掉 heads 后还带着 batch 维，用 % tokens 取回当前 batch 内的 token 下标。
    const size_t flat_head = group / groups_per_head;
    const int pair = static_cast<int>(group % groups_per_head);
    const int token = static_cast<int>((flat_head / shape.heads) % shape.tokens);

    // pair 是组号。乘 2 得到组在 head 内的首列，再加 head 的一维起点。
    // 例如 head_dim=8 时，展平后第 1 个 head 的组 2 落在全局下标 8+4=12 和 13。
    const int col = 2 * pair;
    const size_t first = flat_head * shape.head_dim + col;
    if (col < shape.rotary_dim) {
        // rotary_dim 是偶数，所以这个分支里 col 和 col+1 都属于旋转区间。
        // 加 position_offset 之后才是序列中的位置。每个 batch 按相同偏移起步。
        const auto position = static_cast<int64_t>(shape.position_offset) + token;
        const float angle = static_cast<float>(position) * inv_freq[pair];
        float sine, cosine;
        // sincosf 同时算出这个角度的正弦、余弦。Q 和 K 两个旋转共享这两个值。
        sincosf(angle, &sine, &cosine);
        rotate_pair(q, q_out, first, sine, cosine);
        rotate_pair(k, k_out, first, sine, cosine);
    } else {
        // 旋转范围之外的列需要原样写到输出。head_dim 为奇数时最后一组只有第一列。
        q_out[first] = q[first];
        k_out[first] = k[first];
        if (col + 1 < shape.head_dim) {
            q_out[first + 1] = q[first + 1];
            k_out[first + 1] = k[first + 1];
        }
    }
}

void launch_rope(const float* q, const float* k, const float* inv_freq,
                 float* q_out, float* k_out, const RopeShape& shape)
{
    // 为输出的每两列分配一组工作。奇数行宽向上取整，保留末尾那一列。
    const int groups_per_head = shape.head_dim / 2 + shape.head_dim % 2;
    const size_t groups = head_count(shape) * groups_per_head;
    const auto blocks = static_cast<unsigned int>((groups + BLOCK_SIZE - 1) / BLOCK_SIZE);
    rope_naive_kernel<<<blocks, BLOCK_SIZE>>>(q, k, inv_freq, q_out, k_out,
                                               shape, groups_per_head, groups);
}

struct OutputCheck {
    double max_angle_f32_error = 0.0;
    double max_full_f64_error = 0.0;
    bool passed = true;
};

void compare_value(float actual, double angle_f32_ref, double full_f64_ref, OutputCheck& check)
{
    constexpr double atol = 2e-6;
    constexpr double rtol = 2e-6;
    // NaN 表示漏写或非法计算，将其计为无穷误差。绝对容差照顾接近 0 的输出，
    // 相对容差随参考值大小变化。PASS 依据匹配设备角度精度的参考值。
    const bool finite = std::isfinite(actual);
    const double infinity = std::numeric_limits<double>::infinity();
    const double error = finite ? std::fabs(actual - angle_f32_ref) : infinity;
    const double full_f64_error = finite ? std::fabs(actual - full_f64_ref) : infinity;
    check.max_angle_f32_error = std::max(check.max_angle_f32_error, error);
    check.max_full_f64_error = std::max(check.max_full_f64_error, full_f64_error);
    if (error > atol + rtol * std::fabs(angle_f32_ref)) check.passed = false;
}

// CPU 按独立的 token、batch、head、pair 下标访问张量，用 double 计算 sin、cos 和旋转。
// angle_f32_ref 复现设备角度的 FP32 舍入，用于判定实现是否正确。
// full_f64_ref 也用 double 算角度，额外量化频率和角度采用 FP32 带来的误差。
OutputCheck check_output(const std::vector<float>& input, const std::vector<float>& output,
                         const RopeShape& shape)
{
    const int rotary_pairs = shape.rotary_dim / 2;
    std::vector<double> frequencies(rotary_pairs);
    for (int pair = 0; pair < rotary_pairs; ++pair) {
        frequencies[pair] = 1.0 / std::pow(ROPE_BASE, 2.0 * pair / shape.rotary_dim);
    }

    OutputCheck check;
    for (int token = 0; token < shape.tokens; ++token) {
        const auto position = static_cast<int64_t>(shape.position_offset) + token;
        for (int pair = 0; pair < rotary_pairs; ++pair) {
            const float angle_f32 = static_cast<float>(position) * static_cast<float>(frequencies[pair]);
            const double angle_f64 = static_cast<double>(position) * frequencies[pair];
            const double sine = std::sin(static_cast<double>(angle_f32));
            const double cosine = std::cos(static_cast<double>(angle_f32));
            const double sine_f64 = std::sin(angle_f64);
            const double cosine_f64 = std::cos(angle_f64);
            for (int batch = 0; batch < shape.batch; ++batch) {
                for (int head = 0; head < shape.heads; ++head) {
                    const size_t index = ((static_cast<size_t>(batch) * shape.tokens + token)
                                          * shape.heads + head) * shape.head_dim + 2 * pair;
                    const double a = input[index];
                    const double b = input[index + 1];
                    compare_value(output[index], a * cosine - b * sine,
                                  a * cosine_f64 - b * sine_f64, check);
                    compare_value(output[index + 1], a * sine + b * cosine,
                                  a * sine_f64 + b * cosine_f64, check);
                }
            }
        }
    }

    // 从旋转区间末尾检查到整个 head 末尾，包括奇数宽度时最后孤立的一个元素。
    // 尾部只有复制，测试要求与输入逐元素相等。
    for (size_t head = 0; head < head_count(shape); ++head) {
        for (int col = shape.rotary_dim; col < shape.head_dim; ++col) {
            const size_t index = head * shape.head_dim + col;
            if (output[index] != input[index]) check.passed = false;
        }
    }
    return check;
}

template <typename Launch>
double time_kernel_us(Launch launch)
{
    constexpr int warmup = 10;
    constexpr int iterations = 200;
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Event 和 kernel 进入同一默认 stream，输入准备、显存分配和 CPU 校验都在计时区间外。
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

bool run_case(const RopeShape& shape, std::mt19937& rng, bool profile = false)
{
    if (shape.batch < 1 || shape.tokens < 1 || shape.heads < 1 || shape.rotary_dim < 2
        || shape.rotary_dim > shape.head_dim || shape.rotary_dim % 2 != 0
        || shape.position_offset < 0) {
        std::cerr << "Invalid RoPE shape\n";
        return false;
    }
    const size_t total = head_count(shape) * shape.head_dim;
    const size_t bytes = total * sizeof(float);
    // h_ 表示 CPU 内存，d_ 表示 GPU 内存。Q、K 各有 total 个元素，频率表每对维度一项。
    std::vector<float> h_q(total), h_k(total), h_inv_freq(shape.rotary_dim / 2);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto& value : h_q) value = normal(rng);
    for (auto& value : h_k) value = normal(rng);
    for (int pair = 0; pair < shape.rotary_dim / 2; ++pair) {
        // 频率只随组号变化。Host 生成小表，kernel 现场用 token 位置算 sin/cos。
        h_inv_freq[pair] = static_cast<float>(std::pow(ROPE_BASE, -2.0 * pair / shape.rotary_dim));
    }
    if (shape.batch == 1 && shape.tokens == 2 && shape.heads == 1 && shape.head_dim == 5) {
        // 两个 token 的内容相同，位置不同。p=0 时原样输出，p=1 时前两组分别转 1 和 0.01 弧度。
        // 第 5 列处于旋转范围之外，保留 Q 的 7 和 K 的 -7。
        h_q = {1, 0, 1, 0, 7, 1, 0, 1, 0, 7};
        h_k = {0, 1, 0, 1, -7, 0, 1, 0, 1, -7};
    }

    float *d_q, *d_k, *d_inv_freq, *d_q_out, *d_k_out;
    const size_t freq_bytes = h_inv_freq.size() * sizeof(float);
    // Q、K 输入输出各自分配。同一批输入可以反复启动 kernel，便于计时。
    CUDA_CHECK(cudaMalloc(&d_q, bytes));
    CUDA_CHECK(cudaMalloc(&d_k, bytes));
    CUDA_CHECK(cudaMalloc(&d_inv_freq, freq_bytes));
    CUDA_CHECK(cudaMalloc(&d_q_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_k_out, bytes));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_k, h_k.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inv_freq, h_inv_freq.data(), freq_bytes, cudaMemcpyHostToDevice));

    const auto launch = [&] { launch_rope(d_q, d_k, d_inv_freq, d_q_out, d_k_out, shape); };
    bool passed = true;
    if (profile) {
        // Profiler 模式只提交一次指定大形状的 kernel，方便采集单次启动的硬件指标。
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        std::vector<float> h_q_out(total), h_k_out(total);
        // 每个字节填 0xff，FP32 按 NaN 解释。任何漏写位置都可被 CPU 校验发现。
        CUDA_CHECK(cudaMemset(d_q_out, 0xff, bytes));
        CUDA_CHECK(cudaMemset(d_k_out, 0xff, bytes));
        launch();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(h_q_out.data(), d_q_out, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_k_out.data(), d_k_out, bytes, cudaMemcpyDeviceToHost));
        const OutputCheck q = check_output(h_q, h_q_out, shape);
        const OutputCheck k = check_output(h_k, h_k_out, shape);
        passed = q.passed && k.passed;

        std::cout << "B=" << shape.batch << ", T=" << shape.tokens << ", H=" << shape.heads
                  << ", D=" << shape.head_dim << ", R=" << shape.rotary_dim
                  << ", offset=" << shape.position_offset << '\n'
                  << "  " << (passed ? "PASS" : "FAIL") << std::scientific << std::setprecision(2)
                  << "  angle_fp32 max_abs(Q/K)=" << q.max_angle_f32_error << "/"
                  << k.max_angle_f32_error << "  full_fp64 max_abs(Q/K)="
                  << q.max_full_f64_error << "/" << k.max_full_f64_error << '\n';
        if (passed) {
            const double microseconds = time_kernel_us(launch);
            // 统一按四份完整张量的字节数算有效带宽，包含未旋转维度的复制。
            const double useful_bytes = 4.0 * bytes;
            std::cout << std::fixed << std::setprecision(2) << "  rope_naive: "
                      << microseconds << " us, " << useful_bytes / (1000.0 * microseconds)
                      << " GB/s effective\n";
        }
        std::cout << '\n';
    }

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_k));
    CUDA_CHECK(cudaFree(d_inv_freq));
    CUDA_CHECK(cudaFree(d_q_out));
    CUDA_CHECK(cudaFree(d_k_out));
    return passed;
}

int main(int argc, char** argv)
{
    std::mt19937 rng(1234);
    const RopeShape profile_shape{1, 1024, 32, 128, 128, 0};
    if (argc > 1 && std::string(argv[1]) == "--ncu") {
        if (!run_case(profile_shape, rng, true)) return EXIT_FAILURE;
        std::cout << "ncu run done\n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::cout << "GPU: " << device.name << "\n\n";
    // 手算与孤立尾列、多 batch/head、带位置偏移的单 token、非整块以及常用的 head 宽度。
    const RopeShape cases[] = {
        {1, 2, 1, 5, 4, 0},
        {2, 17, 3, 7, 4, 3},
        {2, 1, 5, 32, 32, 4096},
        {1, 257, 8, 64, 64, 0},
        {2, 512, 16, 64, 32, 7},
        profile_shape,
    };
    bool passed = true;
    for (const RopeShape& shape : cases) {
        if (!run_case(shape, rng)) passed = false;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
