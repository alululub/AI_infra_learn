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

// Day 31 · 直接复用 Day 30 的 FP32 定义、朴素基线与 CPU 参考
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

// 下列代码从易于对照的标量原地版开始，分别加上 float2 和三角函数表。
// 旋转公式、相邻两列的配对规则和位置偏移沿用 Day 30。
__device__ __forceinline__ float2 compute_sincos(int token, int pair, int position_offset,
                                                const float* inv_freq)
{
    const auto position = static_cast<int64_t>(position_offset) + token;
    const float angle = static_cast<float>(position) * inv_freq[pair];
    float sine, cosine;
    sincosf(angle, &sine, &cosine);
    return make_float2(sine, cosine);
}

__global__ void build_sincos_table(const float* __restrict__ inv_freq,
                                   float2* __restrict__ table, int pairs, int position_offset,
                                   size_t entries)
{
    // 表的形状是 [tokens, rotary_dim/2]。每一项有两个 float，依次存 sin 和 cos。
    // 同一次调用的 batch 和 head 共用位置及频率，因此这里每个 (token, pair) 只算一次。
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= entries) return;
    const int token = static_cast<int>(index / pairs);
    const int pair = static_cast<int>(index % pairs);
    table[index] = compute_sincos(token, pair, position_offset, inv_freq);
}

__device__ __forceinline__ float2 rotate_values(float2 values, float2 trig)
{
    // values.x/y 是这一对旧分量，trig.x/y 分别是正弦和余弦。
    // 两个新分量都使用同一份旧值，计算出结果后才写回。
    return make_float2(fmaf(-values.y, trig.x, values.x * trig.y),
                       fmaf(values.x, trig.x, values.y * trig.y));
}

template <bool VECTORIZE, bool USE_CACHE>
__global__ void rope_inplace_kernel(float* __restrict__ q, float* __restrict__ k,
                                    const float* __restrict__ inv_freq,
                                    const float2* __restrict__ table, RopeShape shape,
                                    int pairs, size_t groups)
{
    const size_t group = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (group >= groups) return;

    // 每个 head 只分配 R/2 组。R 之后的列已经在原张量里，可以跳过整段复制。
    // 每组有唯一线程负责，Q、K 对应的两个元素与其他线程的写回地址互不重叠。
    const size_t flat_head = group / pairs;
    const int pair = static_cast<int>(group % pairs);
    const int token = static_cast<int>((flat_head / shape.heads) % shape.tokens);

    float2 trig;
    if constexpr (USE_CACHE) {
        // 同一 token 的所有 head 都读这行表。表覆盖本次位置偏移对应的一段序列。
        trig = table[static_cast<size_t>(token) * pairs + pair];
    } else {
        trig = compute_sincos(token, pair, shape.position_offset, inv_freq);
    }

    if constexpr (VECTORIZE) {
        // 偶数 D 保证下一行也从 8 字节边界开始。用 float2 指针时，下标按一对来计。
        const size_t index = flat_head * (shape.head_dim / 2) + pair;
        auto* q_pairs = reinterpret_cast<float2*>(q);
        auto* k_pairs = reinterpret_cast<float2*>(k);
        const float2 old_q = q_pairs[index];
        const float2 old_k = k_pairs[index];
        q_pairs[index] = rotate_values(old_q, trig);
        k_pairs[index] = rotate_values(old_k, trig);
    } else {
        // 标量读写仍先保留两个旧分量，避免下一步计算读到刚覆盖的第一列。
        const size_t first = flat_head * shape.head_dim + 2 * pair;
        const float2 old_q = make_float2(q[first], q[first + 1]);
        const float2 old_k = make_float2(k[first], k[first + 1]);
        const float2 new_q = rotate_values(old_q, trig);
        const float2 new_k = rotate_values(old_k, trig);
        q[first] = new_q.x;
        q[first + 1] = new_q.y;
        k[first] = new_k.x;
        k[first + 1] = new_k.y;
    }
}

bool can_use_float2(const float* q, const float* k, int head_dim)
{
    // 地址检查还覆盖了基址对齐但切片从奇数列开始的情况。
    return head_dim % 2 == 0 && reinterpret_cast<std::uintptr_t>(q) % alignof(float2) == 0
           && reinterpret_cast<std::uintptr_t>(k) % alignof(float2) == 0;
}

template <bool USE_CACHE>
void launch_inplace(float* q, float* k, const float* inv_freq, const float2* table,
                    const RopeShape& shape, bool vectorize)
{
    const int pairs = shape.rotary_dim / 2;
    const size_t groups = head_count(shape) * pairs;
    const auto blocks = static_cast<unsigned int>((groups + BLOCK_SIZE - 1) / BLOCK_SIZE);
    if (vectorize) {
        rope_inplace_kernel<true, USE_CACHE><<<blocks, BLOCK_SIZE>>>(
            q, k, inv_freq, table, shape, pairs, groups);
    } else {
        rope_inplace_kernel<false, USE_CACHE><<<blocks, BLOCK_SIZE>>>(
            q, k, inv_freq, table, shape, pairs, groups);
    }
}

template <typename Launch, typename Reset>
double time_one_apply_us(Launch launch, Reset reset)
{
    constexpr int warmup = 10;
    constexpr int iterations = 100;
    for (int i = 0; i < warmup; ++i) {
        reset();
        launch();
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<cudaEvent_t> starts(iterations), stops(iterations);
    for (int i = 0; i < iterations; ++i) {
        CUDA_CHECK(cudaEventCreate(&starts[i]));
        CUDA_CHECK(cudaEventCreate(&stops[i]));
    }

    // 同一 stream 里先恢复原始 Q/K，再记录 start，最后运行一次旋转。
    // 每条路径都做相同的准备，拷贝在 Event 区间外，可能影响随后访问的缓存状态。
    for (int i = 0; i < iterations; ++i) {
        reset();
        CUDA_CHECK(cudaEventRecord(starts[i]));
        launch();
        CUDA_CHECK(cudaEventRecord(stops[i]));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stops.back()));

    double total_ms = 0.0;
    for (int i = 0; i < iterations; ++i) {
        float milliseconds = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, starts[i], stops[i]));
        total_ms += milliseconds;
        CUDA_CHECK(cudaEventDestroy(starts[i]));
        CUDA_CHECK(cudaEventDestroy(stops[i]));
    }
    return 1000.0 * total_ms / iterations;
}

bool run_case(const RopeShape& shape, std::mt19937& rng, int element_offset = 0, bool profile = false)
{
    if (shape.batch < 1 || shape.tokens < 1 || shape.heads < 1 || shape.rotary_dim < 2
        || shape.rotary_dim > shape.head_dim || shape.rotary_dim % 2 != 0
        || shape.position_offset < 0 || element_offset < 0) {
        std::cerr << "Invalid RoPE shape or offset\n";
        return false;
    }
    const int pairs = shape.rotary_dim / 2;
    const size_t entries = static_cast<size_t>(shape.tokens) * pairs;
    const size_t total = head_count(shape) * shape.head_dim;
    const size_t bytes = total * sizeof(float);
    std::vector<float> h_q(total), h_k(total), inv_freq(pairs);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    for (auto& value : h_q) value = normal(rng);
    for (auto& value : h_k) value = normal(rng);
    for (int pair = 0; pair < pairs; ++pair) {
        inv_freq[pair] = static_cast<float>(std::pow(ROPE_BASE, -2.0 * pair / shape.rotary_dim));
    }
    if (shape.batch == 1 && shape.tokens == 2 && shape.heads == 1 && shape.head_dim == 5
        && shape.rotary_dim == 4 && shape.position_offset == 0) {
        // 沿用 Day 30 手算用例，位置 0 恒等旋转，位置 1 两组分别旋转 1 和 0.01 弧度。
        h_q = {1, 0, 1, 0, 7, 1, 0, 1, 0, 7};
        h_k = {0, 1, 0, 1, -7, 0, 1, 0, 1, -7};
    }

    float *seed_q, *seed_k, *q_storage, *k_storage, *q_out, *k_out, *d_inv_freq;
    float2* table;
    CUDA_CHECK(cudaMalloc(&seed_q, bytes));
    CUDA_CHECK(cudaMalloc(&seed_k, bytes));
    CUDA_CHECK(cudaMalloc(&q_storage, bytes + element_offset * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&k_storage, bytes + element_offset * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&q_out, bytes));
    CUDA_CHECK(cudaMalloc(&k_out, bytes));
    CUDA_CHECK(cudaMalloc(&d_inv_freq, pairs * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&table, entries * sizeof(float2)));
    CUDA_CHECK(cudaMemcpy(seed_q, h_q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(seed_k, h_k.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inv_freq, inv_freq.data(), pairs * sizeof(float), cudaMemcpyHostToDevice));

    // element_offset=1 用来模拟偏移 4 字节的切片。释放显存时仍保留分配得到的原指针。
    float* const q = q_storage + element_offset;
    float* const k = k_storage + element_offset;
    const bool vectorize = can_use_float2(q, k, shape.head_dim);
    const auto reset = [&] {
        CUDA_CHECK(cudaMemcpyAsync(q, seed_q, bytes, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpyAsync(k, seed_k, bytes, cudaMemcpyDeviceToDevice));
    };
    const auto build = [&] {
        const auto blocks = static_cast<unsigned int>((entries + BLOCK_SIZE - 1) / BLOCK_SIZE);
        build_sincos_table<<<blocks, BLOCK_SIZE>>>(d_inv_freq, table, pairs,
                                                   shape.position_offset, entries);
    };
    const auto naive = [&] { launch_rope(q, k, d_inv_freq, q_out, k_out, shape); };
    const auto scalar = [&] { launch_inplace<false>(q, k, d_inv_freq, nullptr, shape, false); };
    const auto vector = [&] { launch_inplace<false>(q, k, d_inv_freq, nullptr, shape, true); };
    const auto cached = [&] { launch_inplace<true>(q, k, nullptr, table, shape, vectorize); };

    bool passed = true;
    build();
    CUDA_CHECK(cudaGetLastError());
    if (profile) {
        // 固定形状下采集建表及各应用 kernel。每次应用都使用恢复后的原始输入。
        reset();
        naive();
        reset();
        scalar();
        reset();
        if (vectorize) vector();
        reset();
        cached();
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
    } else {
        std::cout << "B=" << shape.batch << ", T=" << shape.tokens << ", H=" << shape.heads
                  << ", D=" << shape.head_dim << ", R=" << shape.rotary_dim
                  << ", position_offset=" << shape.position_offset
                  << ", element_offset=" << element_offset << '\n';
        const double build_us = time_kernel_us(build);
        std::cout << std::fixed << std::setprecision(2) << "  table-build: " << build_us
                  << " us, table_bytes=" << entries * sizeof(float2) << '\n';
        std::vector<float> h_q_out(total), h_k_out(total);
        double naive_us = 0.0;
        double cached_us = 0.0;
        const auto check_and_time = [&](const char* name, auto launch,
                                        const float* result_q, const float* result_k) {
            reset();
            launch();
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(h_q_out.data(), result_q, bytes, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_k_out.data(), result_k, bytes, cudaMemcpyDeviceToHost));
            // 参考结果从原始输入重算，旋转区间比对结果，尾列要求与原值完全相等。
            const OutputCheck q_check = check_output(h_q, h_q_out, shape);
            const OutputCheck k_check = check_output(h_k, h_k_out, shape);
            const bool ok = q_check.passed && k_check.passed;
            passed = passed && ok;
            std::cout << "  " << name << ' ' << (ok ? "PASS" : "FAIL")
                      << std::scientific << std::setprecision(2)
                      << "  angle_fp32 max_abs(Q/K)=" << q_check.max_angle_f32_error << '/'
                      << k_check.max_angle_f32_error << "  full_fp64 max_abs(Q/K)="
                      << q_check.max_full_f64_error << '/' << k_check.max_full_f64_error;
            if (!ok) {
                std::cout << '\n';
                return 0.0;
            }
            const double elapsed = time_one_apply_us(launch, reset);
            std::cout << std::fixed << std::setprecision(2) << "  " << elapsed << " us\n";
            return elapsed;
        };
        // 独立输出基线先填 NaN，漏写的位置会被后续检查发现。
        CUDA_CHECK(cudaMemset(q_out, 0xff, bytes));
        CUDA_CHECK(cudaMemset(k_out, 0xff, bytes));
        naive_us = check_and_time("naive-oop", naive, q_out, k_out);
        check_and_time("inplace-scalar", scalar, q, k);
        if (vectorize) {
            check_and_time("inplace-float2", vector, q, k);
        } else {
            std::cout << "  inplace-float2 skipped (row or base alignment)\n";
        }
        cached_us = check_and_time(vectorize ? "cached-float2" : "cached-scalar", cached, q, k);
        if (passed) {
            std::cout << std::fixed << std::setprecision(2)
                      << "  cached apply speedup: " << naive_us / cached_us
                      << "x, build + one apply estimate: " << build_us + cached_us << " us\n";
        }
        std::cout << '\n';
    }

    CUDA_CHECK(cudaFree(seed_q));
    CUDA_CHECK(cudaFree(seed_k));
    CUDA_CHECK(cudaFree(q_storage));
    CUDA_CHECK(cudaFree(k_storage));
    CUDA_CHECK(cudaFree(q_out));
    CUDA_CHECK(cudaFree(k_out));
    CUDA_CHECK(cudaFree(d_inv_freq));
    CUDA_CHECK(cudaFree(table));
    return passed;
}

int main(int argc, char** argv)
{
    std::mt19937 rng(1234);
    const RopeShape profile_shape{1, 1024, 32, 128, 128, 0};
    const RopeShape partial_shape{2, 512, 16, 64, 32, 7};
    if (argc > 1 && std::string(argv[1]) == "--ncu") {
        // 默认采集完整旋转。传 partial 时改用只旋转前半段的形状。
        const bool partial = argc > 2 && std::string(argv[2]) == "partial";
        if (!run_case(partial ? partial_shape : profile_shape, rng, 0, true)) return EXIT_FAILURE;
        std::cout << "ncu run done\n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::cout << "GPU: " << device.name << "\n\n";
    struct TestCase {
        RopeShape shape;
        int element_offset;
    };
    const TestCase cases[] = {
        {{1, 2, 1, 5, 4, 0}, 0},
        {{2, 17, 3, 7, 4, 3}, 0},
        {{1, 19, 2, 8, 6, 2}, 1},  // 偶数 D，但模拟 Q/K 切片地址只对齐 4 字节。
        {{2, 1, 5, 32, 32, 4096}, 0},
        {{1, 257, 8, 64, 64, 0}, 0},
        {partial_shape, 0},
        {profile_shape, 0},
    };
    bool passed = true;
    for (const TestCase& test : cases) {
        if (!run_case(test.shape, rng, test.element_offset)) passed = false;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

