#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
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

// Day 32 · 对有限 FP32 输入做逐元素激活，Q/K 的布局和归约都不参与本次计算。
// 输入和输出缓冲区相互独立。同一个线程只需要自己的 x，就能得到对应的 y。
// 五种 kernel 使用共同的线程索引和读写方式，便于比较数学函数的代价。
constexpr int BLOCK_SIZE = 256;
constexpr double INV_SQRT_TWO = 0.70710678118654752440;
constexpr double GELU_ALPHA = 0.79788456080286535588;  // sqrt(2 / pi)
constexpr double GELU_BETA = 0.044715;

enum class Activation {
    SiluExpf,
    SiluIntrinsic,
    GeluErf,
    GeluTanh,
    FastGelu,
};

template <bool USE_INTRINSIC>
__device__ __forceinline__ float gated_value(float x, float gate_input)
{
    // 计算 x * sigmoid(gate_input)。设 e = exp(-abs(gate_input))，
    // 这样指数参数在正负两侧始终 ≤ 0，e 最大为 1，可以安全计算分母 1+e。
    // gate_input<0 时，将 sigmoid 分子分母同乘 exp(gate_input)，得到 e/(1+e)。
    // 先算 x*e 再除分母也保留了负侧结果的符号。
    const float exponent = -fabsf(gate_input);
    float e;
    if constexpr (USE_INTRINSIC) {
        e = __expf(exponent);
    } else {
        e = expf(exponent);
    }
    const float denominator = 1.0f + e;
    return gate_input >= 0.0f ? x / denominator : (x * e) / denominator;
}

__device__ __forceinline__ float gelu_tanh_input(float x)
{
    // u = sqrt(2/pi) * (x + 0.044715*x³) = sqrt(2/pi) * x * (1+0.044715*x²)。
    // 两个 GELU 近似版共用相同的 FP32 多项式，fmaf 将系数乘法和加 1 融合。
    return (static_cast<float>(GELU_ALPHA) * x)
           * fmaf(static_cast<float>(GELU_BETA), x * x, 1.0f);
}

template <Activation OP>
__device__ __forceinline__ float activate(float x)
{
    // OP 是编译期常量。同一个 kernel 实例的所有线程执行同一种激活。
    if constexpr (OP == Activation::SiluExpf) {
        return gated_value<false>(x, x);
    } else if constexpr (OP == Activation::SiluIntrinsic) {
        return gated_value<true>(x, x);
    } else if constexpr (OP == Activation::GeluErf) {
        // Phi(x) 是标准正态分布的累积分布函数。GELU(x) = x * Phi(x)。
        return (0.5f * x) * (1.0f + erff(x * static_cast<float>(INV_SQRT_TWO)));
    } else if constexpr (OP == Activation::GeluTanh) {
        return (0.5f * x) * (1.0f + tanhf(gelu_tanh_input(x)));
    } else {
        // (1+tanh(u))/2 = sigmoid(2u)。FastGELU 沿用同一个 tanh 近似公式的实数表达，
        // 在计算时只需要负指数一侧的 __expf，负尾部也避免 1+tanh(u) 的相消。
        return gated_value<true>(x, 2.0f * gelu_tanh_input(x));
    }
}

template <Activation OP>
__global__ void activation_kernel(const float* __restrict__ input,
                                   float* __restrict__ output, size_t count)
{
    // blockIdx.x 给块号，乘每块的线程数得到这个块负责的首元素下标。
    // threadIdx.x 再定位到块里的这一项。最后一块多余的线程直接跳过。
    const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < count) {
        output[index] = activate<OP>(input[index]);
    }
}

double gated_reference(double x, double gate_input)
{
    const double e = std::exp(-std::fabs(gate_input));
    return gate_input >= 0.0 ? x / (1.0 + e) : (x * e) / (1.0 + e);
}

double gelu_exact_reference(double x)
{
    // erfc(-x/sqrt(2)) = 1+erf(x/sqrt(2))。在负尾部，erfc 直接给出小正数，
    // 让 FP64 参考可以比较 GPU 的 1+erff 舍入所丢失的量。
    return (0.5 * x) * std::erfc(-x * INV_SQRT_TWO);
}

double gelu_tanh_reference(double x)
{
    // 用 double 独立算多项式与门控，保留 tanh 近似自身的数学误差。
    const double u = GELU_ALPHA * x * (1.0 + GELU_BETA * x * x);
    return gated_reference(x, 2.0 * u);
}

struct ErrorCheck {
    double implementation_abs = 0.0;
    double approximation_abs = 0.0;
    double output_abs_vs_exact = 0.0;
    float approximation_at = 0.0f;
    bool passed = true;
};

template <Activation OP>
ErrorCheck check_output(const std::vector<float>& input, const std::vector<float>& output)
{
    constexpr bool is_silu = OP == Activation::SiluExpf || OP == Activation::SiluIntrinsic;
    constexpr bool is_approx = OP == Activation::GeluTanh || OP == Activation::FastGelu;
    constexpr double atol = 2e-6;
    constexpr double rtol = 2e-6;
    const double infinity = std::numeric_limits<double>::infinity();
    ErrorCheck check;
    for (size_t i = 0; i < input.size(); ++i) {
        const double x = input[i];
        const double exact = is_silu ? gated_reference(x, x) : gelu_exact_reference(x);
        const double reference = is_approx ? gelu_tanh_reference(x) : exact;
        const bool finite = std::isfinite(output[i]);
        const double error = finite ? std::fabs(output[i] - reference) : infinity;
        check.implementation_abs = std::max(check.implementation_abs, error);
        if (error > atol + rtol * std::fabs(reference)) check.passed = false;

        if constexpr (is_approx) {
            // 误差一来自 GPU 有限精度实现，误差二来自选用 tanh 这一数学近似。
            // 第三项直接量出当前 GPU 输出离精确 GELU 有多远，不把前两项简单相加。
            const double approximation = std::fabs(reference - exact);
            if (approximation > check.approximation_abs) {
                check.approximation_abs = approximation;
                check.approximation_at = input[i];
            }
            check.output_abs_vs_exact = std::max(check.output_abs_vs_exact,
                                                finite ? std::fabs(output[i] - exact) : infinity);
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

    // Event 与 kernel 按顺序进入同一个 stream。分配、复制和 CPU 校验在区间外。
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

template <Activation OP>
bool run_variant(const char* label, const std::vector<float>& input, std::vector<float>& output,
                 const float* d_input, float* d_output, bool profile)
{
    const size_t count = input.size();
    const size_t bytes = count * sizeof(float);
    const auto blocks = static_cast<unsigned int>((count + BLOCK_SIZE - 1) / BLOCK_SIZE);
    const auto launch = [&] {
        activation_kernel<OP><<<blocks, BLOCK_SIZE>>>(d_input, d_output, count);
    };

    if (profile) {
        launch();
        CUDA_CHECK(cudaGetLastError());
        return true;
    }

    // 先将输出全部填成 NaN。若某条线程未写到它负责的输出，CPU 检查就会判失败。
    CUDA_CHECK(cudaMemset(d_output, 0xff, bytes));
    launch();
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(output.data(), d_output, bytes, cudaMemcpyDeviceToHost));
    const ErrorCheck check = check_output<OP>(input, output);
    std::cout << "  " << label << ' ' << (check.passed ? "PASS" : "FAIL")
              << std::scientific << std::setprecision(2)
              << " impl_max_abs=" << check.implementation_abs;
    if constexpr (OP == Activation::GeluTanh || OP == Activation::FastGelu) {
        std::cout << " approx_max_abs=" << check.approximation_abs
                  << " approx_at_x=" << std::fixed << std::setprecision(4) << check.approximation_at
                  << std::scientific << std::setprecision(2)
                  << " gpu_vs_exact_max_abs=" << check.output_abs_vs_exact;
    }
    if (check.passed) {
        const double microseconds = time_kernel_us(launch);
        // 所有路径各读、写一次 FP32 张量。这里用逻辑字节数算有效带宽。
        const double effective_gbps = 2.0 * bytes / (1000.0 * microseconds);
        std::cout << std::fixed << std::setprecision(2)
                  << "  " << microseconds << " us, " << effective_gbps << " GB/s effective";
    }
    std::cout << '\n';
    return check.passed;
}

bool run_case(const char* label, const std::vector<float>& input, bool profile = false)
{
    const size_t bytes = input.size() * sizeof(float);
    float *d_input, *d_output;
    CUDA_CHECK(cudaMalloc(&d_input, bytes));
    CUDA_CHECK(cudaMalloc(&d_output, bytes));
    CUDA_CHECK(cudaMemcpy(d_input, input.data(), bytes, cudaMemcpyHostToDevice));
    std::vector<float> output;
    if (!profile) {
        output.resize(input.size());
        std::cout << label << "  N=" << input.size() << '\n';
    }

    // 输入只读，每条路径共享相同的输入和输出地址。各路径独立完成检查和计时。
    bool passed = run_variant<Activation::SiluExpf>("silu-expf", input, output, d_input, d_output, profile);
    passed = run_variant<Activation::SiluIntrinsic>("silu-exp-intrinsic", input, output, d_input, d_output, profile)
             && passed;
    passed = run_variant<Activation::GeluErf>("gelu-erf", input, output, d_input, d_output, profile)
             && passed;
    passed = run_variant<Activation::GeluTanh>("gelu-tanh", input, output, d_input, d_output, profile)
             && passed;
    passed = run_variant<Activation::FastGelu>("fast-gelu", input, output, d_input, d_output, profile)
             && passed;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(d_input));
    CUDA_CHECK(cudaFree(d_output));
    if (!profile) std::cout << '\n';
    return passed;
}

std::vector<float> gaussian_inputs(size_t count)
{
    // 固定种子使普通测试和 --ncu 对同一个 N 产生完全一致的输入。
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> input(count);
    for (float& x : input) x = normal(rng);
    return input;
}

int main(int argc, char** argv)
{
    constexpr size_t profile_size = 1 << 22;
    if (argc > 1 && std::string(argv[1]) == "--ncu") {
        if (!run_case("gaussian", gaussian_inputs(profile_size), true)) return EXIT_FAILURE;
        std::cout << "ncu run done\n";
        return EXIT_SUCCESS;
    }

    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    std::cout << "GPU: " << device.name << "\n\n";

    const float largest = std::numeric_limits<float>::max();
    const float smallest = std::numeric_limits<float>::denorm_min();
    const std::vector<float> edges{
        -largest, -100.0f, -88.0f, -40.0f, -20.0f, -10.0f, -8.0f, -6.0f, -4.0f,
        -2.0f, -1.0f, -0.5f, -1e-6f, -smallest, -0.0f, 0.0f, smallest,
        1e-6f, 0.5f, 1.0f, 2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 20.0f, 40.0f, 88.0f, 100.0f, largest,
    };
    // 中间密集采样得到本次输入范围内的最大近似误差，统计值由程序实际计算。
    std::vector<float> sweep(240001);
    for (int i = -120000; i <= 120000; ++i) {
        sweep[i + 120000] = static_cast<float>(i) / 10000.0f;
    }
    bool passed = run_case("finite edges", edges);
    passed = run_case("grid [-12, 12]", sweep) && passed;
    for (size_t count : {size_t{4096}, size_t{262147}, profile_size}) {
        // 262147 不能被 256 整除，用来检查最后一块的保护条件。
        passed = run_case("gaussian", gaussian_inputs(count)) && passed;
    }
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
