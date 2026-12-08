# Day 32 · SiLU、GELU 与 FastGELU

这一节在 GPU 上逐元素实现三种激活函数写法，比较标准数学函数、公式近似和 CUDA 快速指数 intrinsic 各自带来的影响。输入和输出都是连续的 FP32 数组，五条路径共用相同的线程映射。 [Day 32 CUDA 源码](ActivationFunctions.cu)

## 1. 激活函数加在什么地方

可以把前馈网络的一段写成 `x → 线性投影 → 激活函数 → 线性投影`。假如中间只有线性投影，两次投影仍然能合并成一次。激活函数提供了一个随输入变化的非线性变换，因此不同区间的值可以受到不同程度的抑制。

以一行 hidden 特征 `[-2, -1, 0, 1, 2]` 为例，激活函数对其中每个数分别计算。SiLU 和 GELU 都能写成 `x × 门控比例`。比例在 0 到 1 之间，取决于当前这个元素。一个较大的正数，其比例接近 1，所以输出接近原来的值。数轴上很靠左的输入，例如 −8，其比例接近 0，所以输出也接近 0。

| 路径 | 采用的公式 | 设备端主要函数 |
| --- | --- | --- |
| `silu-expf` | $x\sigma(x)$ | `expf` |
| `silu-exp-intrinsic` | $x\sigma(x)$ | `__expf` |
| `gelu-erf` | $x\Phi(x)$ | `erff` |
| `gelu-tanh` | $0.5x(1+\tanh z)$ | `tanhf` |
| `fast-gelu` | $x\sigma(2z)$，与 tanh 公式代数等价 | `__expf` |

其中 $z=\sqrt{2/\pi}\,(x+0.044715x^3)$。两条 SiLU 路径选用同一条数学曲线。两条近似 GELU 路径也选用同一条数学曲线。

## 2. SiLU 是怎样给每个值加权的

SiLU 全称是 **Sigmoid Linear Unit**。先用 sigmoid 算一个比例，再乘回原输入。公式是

$$
\sigma(x)=\frac{1}{1+e^{-x}},\qquad \mathrm{SiLU}(x)=x\,\sigma(x).
$$

例如 $x=1$ 时，$e^{-1}\approx0.367879$，所以 $\sigma(1)\approx0.731059$，SiLU 输出约为 $0.731059$。换成 $x=-1$，比例约为 $0.268941$，乘回负的输入，输出约为 $-0.268941$。

`expf` 计算单精度自然指数。CUDA 的设备端内建函数（intrinsic）`__expf` 也计算自然指数，使用快速近似实现。两种 SiLU 都使用第 4 节推导的分支形式来计算 `x × sigmoid(x)`。这样可以把比较集中到指数函数本身。 [SiLU 原论文](https://arxiv.org/abs/1702.03118) · [NVIDIA 单精度 intrinsic 文档](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-math-api/group__CUDA__MATH__INTRINSIC__SINGLE.html)

## 3. GELU 的精确公式和 tanh 近似

GELU 全称是 **Gaussian Error Linear Unit**。它使用标准正态分布的累积分布函数（CDF）$\Phi(x)$ 作为比例。

$$
\mathrm{GELU}(x)=x\Phi(x)=\frac{x}{2}\left(1+\mathrm{erf}\!\left(\frac{x}{\sqrt{2}}\right)\right).
$$

可以把 $\Phi(x)$ 理解为一个标准正态随机数落在 $x$ 左边的概率。这里得到的是确定的比例。把 $x=1$ 代入，$\Phi(1)\approx0.841345$，所以输出约为 $0.841345$。词语「精确 GELU」指的是这一条数学公式，FP32 计算本身仍会产生舍入误差。

GELU 论文还给了一条用 tanh 写的近似曲线。tanh 是**双曲正切函数**，输出在 −1 到 1 之间。它的输入包含一次项和三次项。

$$
z=\sqrt{\frac{2}{\pi}}\left(x+0.044715x^3\right),\qquad
\mathrm{GELU}_{\tanh}(x)=\frac{x}{2}(1+\tanh z).
$$

通过 $\tanh z$ 加 1 再除以 2，也能得到一个介于 0 和 1 之间的门控比例。以 $x=1$ 为例，$z\approx0.833562$，输出约为 $0.841192$。与精确曲线的差约为 $1.53\times10^{-4}$，这个差在高精度运算中也存在。 [GELU 原论文的定义与近似公式](https://arxiv.org/html/1606.08415#S2)

| 输入 $x$ | SiLU | GELU 精确公式 | GELU tanh 近似 |
| ---: | ---: | ---: | ---: |
| −2 | −0.238406 | −0.045500 | −0.045402 |
| −1 | −0.268941 | −0.158655 | −0.158808 |
| 0 | 0.000000 | 0.000000 | 0.000000 |
| 1 | 0.731059 | 0.841345 | 0.841192 |
| 2 | 1.761594 | 1.954500 | 1.954598 |

## 4. FastGELU 怎样把 tanh 改写成指数

把 $\tanh z=(1-e^{-2z})/(1+e^{-2z})$ 代进 tanh 近似式，门控比例化简为

$$
\frac{1+\tanh z}{2}=\frac{1}{1+e^{-2z}}=\sigma(2z).
$$

所以同一条近似曲线可以用 `tanhf` 算，也可以用指数算。本实验的 FastGELU 把指数交给 `__expf`。为了让指数的输入保持非正，设 $u=2z$，$t=e^{-|u|}$，按 $u$ 的符号选择 sigmoid 的等价写法。

| 条件 | sigmoid 计算 | 推导 |
| --- | --- | --- |
| $u\ge0$ | $1/(1+t)$ | $t=e^{-u}$，直接使用 sigmoid 定义 |
| $u<0$ | $t/(1+t)$ | 分子分母同乘 $e^u$，此时 $t=e^u$ |

例如 $x=-1$ 时，$z\approx-0.833562$，所以 $u\approx-1.667124$，$t\approx0.188789$。按负数路径算出门值约 $0.158808$，乘回 $x$ 后是 $-0.158808$。源码的乘法顺序是先计算 `x * t`，再除以 `1 + t`。指数输入始终不大于 0，可以避免在负半轴直接计算很大的 $e^{-u}$。同时，负半轴的门值可以从小数 $t$ 直接算出来，避免先得到一个接近 −1 的 tanh 值、再用 1 与它相加产生的精度损失。

两条近似路径共用 `z = alpha * x * fmaf(beta, x * x, 1.0f)`。这里 `alpha` 对应 $\sqrt{2/\pi}$，`beta` 对应 $0.044715$。括号里的 $1+\beta x^2$ 与外面的 $x$ 相乘就得到 $x+\beta x^3$。`fmaf(a,b,c)` 是单精度融合乘加，计算 $a\times b+c$ 时只在最后舍入一次。 [稳定门控与多项式实现](ActivationFunctions.cu#L39)

编译时保留标准数学设置，快速版通过代码里的 `__expf` 明确选择快速指数。编译器的全局 `--use_fast_math` 也会改变除法、平方根及次正规数等行为，因此这次实验使用相同编译命令来比较各条路径。 [NVCC 的快速数学选项](https://docs.nvidia.com/cuda/archive/11.8.0/cuda-compiler-driver-nvcc/index.html#use-fast-math-use-fast-math)

## 5. CUDA 线程怎样处理一个元素

每个线程用自己的全局编号找到 `input[i]`，在寄存器里算激活函数，最后写到 `output[i]`。下面是线程索引和边界检查的核心逻辑。

~~~cpp
const size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
if (index < count) {
    output[index] = activate<OP>(input[index]);
}
~~~

`blockIdx.x` 是当前线程块编号，`blockDim.x` 是块内线程数，`threadIdx.x` 是当前线程的块内编号。假设每块 256 个线程、输入长度为 259，就要启动两块。第二块的前三个线程处理元素 256、257、258，其余线程跳过读写。

`OP` 是模板参数，编译时就确定是哪一种激活。主机分别启动五个实例，实例内部的 `if constexpr` 只生成对应公式的代码。计时便可以独立测量每个 kernel 实例。 [设备端公式与 kernel](ActivationFunctions.cu#L65)

从线程的数据依赖看，Day 31 的 RoPE 先读取两个原始分量再旋转。今天的每个输出只依赖相同下标的一个输入，所以各线程独立完成各自的读、计算和写。相邻线程访问相邻的 FP32 元素。按每个元素一次读、一次写计算，处理 $N$ 个元素对应 $8N$ 字节的逻辑读写量。

## 6. 为什么要测两种误差

本实现的输入约定是有限的 FP32 数值。CPU 用 double 重新计算参考值。精确 GELU 的 CPU 参考用数学等价的 $0.5x\,\mathrm{erfc}(-x/\sqrt{2})$，以便分辨很负的输入所对应的小尾部。近似公式的 CPU 参考用上一节的稳定 sigmoid 改写。

| 日志字段 | 比较对象 | 能回答什么 |
| --- | --- | --- |
| `impl_max_abs` | GPU 输出与所选公式的 CPU 参考值 | GPU 对这条曲线算得准不准 |
| `approx_max_abs` | double tanh 近似与 double 精确 GELU 公式 | 选择 tanh 近似会引入多少偏差 |
| `gpu_vs_exact_max_abs` | 近似版 GPU 输出与 double 精确 GELU 公式 | 实际 GPU 输出离精确 GELU 有多远 |

例如 FastGELU 的 GPU 输出应对照 CPU 的 tanh 近似曲线来判断实现是否正确。逐元素判定阈值为 `2e-6 + 2e-6 × abs(参考值)`。对接近 0 的输出，绝对容差仍有意义。每次校验前先将整个设备输出写成 NaN，漏写的元素会在有限值检查中失败。 [误差判定](ActivationFunctions.cu#L125) · [GPU 输出检查](ActivationFunctions.cu#L200)

校验覆盖极端输入、步长为 $10^{-4}$ 的 `[-12, 12]` 稠密扫描（240001 个采样点），以及长度为 4096、262147、4194304 的正态分布输入。262147 不是 256 的整数倍，可以覆盖末尾线程的边界检查。

计时使用同一份输入和相同的读写布局，每条路径预热 10 次，再用 CUDA Event 计 200 次 kernel 的平均耗时。按 $8N$ 字节和 kernel 用时计算的有效带宽用于同口径比较。这个分子是逻辑读写量，DRAM 是否需要搬运这些字节由缓存行为决定。

## 7. 编译与实测

~~~bash
cd 100_DAYS_CUDA/32
nvcc -std=c++17 -O3 -arch=sm_86 -lineinfo -Xptxas=-v ActivationFunctions.cu -o ActivationFunctions
./ActivationFunctions
ncu --set full -o ncu_log_repro ./ActivationFunctions --ncu
compute-sanitizer --tool memcheck --error-exitcode 99 ./ActivationFunctions --ncu
~~~

`--ncu` 固定使用 4194304 个 FP32 元素，分别启动五条激活路径。普通模式的输出记录在 [运行日志](run_log.txt)。

### 正确性

RTX 3060 Laptop GPU 上的 **5 组输入、25 个路径用例全部通过**。稠密扫描中，两条 SiLU 路径的实现最大绝对误差都是 `1.15e-6`。GELU tanh 和 FastGELU 对各自近似公式的实现最大绝对误差分别是 `4.32e-7` 和 `5.15e-7`。两者共用的数学近似与精确 GELU 之间的最大绝对误差为 `4.73e-4`，出现在本次扫描的 `x = 2.6989` 附近。Compute Sanitizer 对 `--ncu` 模式的五条路径报告 0 个内存错误。

因此，若观察同样输入上的 GELU 函数值，公式近似带来的差异约为 $10^{-4}$，GPU 实现相对于该近似的舍入差异约为 $10^{-7}$。这两个尺度适合用来分别理解数学公式和设备实现。

### CUDA Event 计时

表中数值是每次 kernel 的平均耗时，单位是 µs。

| 输入 | 元素数 | `silu-expf` | `silu-exp-intrinsic` | `gelu-erf` | `gelu-tanh` | `fast-gelu` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 有限边界值 | 30 | 2.18 | 2.09 | 1.70 | 1.73 | 2.10 |
| 密集扫描 | 240001 | 4.06 | 4.07 | 4.28 | 4.49 | 4.34 |
| 正态分布 | 4096 | 1.74 | 1.74 | 1.72 | 1.76 | 1.74 |
| 正态分布 | 262147 | 4.26 | 4.19 | 4.51 | 4.52 | 4.35 |
| 正态分布 | 4194304 | 108.26 | 115.53 | 120.73 | 117.78 | 119.54 |

FastGELU 在 262147 个元素的这次测量中耗时 4.35 µs，短于 `gelu-tanh` 的 4.52 µs。最大输入中两者分别为 119.54 µs 和 117.78 µs，顺序发生变化。“Fast”描述的是这一实现使用快速指数，实际时延由整条 kernel 的访存、算术和测量条件共同决定。

用 `-Xptxas=-v` 编译时，编译器对五个实例按表中顺序报告每线程 17、16、13、11、16 个寄存器。此次编译报告的堆栈帧和寄存器溢出读写均为 0。

### Nsight Compute

采集形状为 `N = 4194304`。每条激活路径读取和写回各一个 FP32 数组，逻辑读写量为 32 MiB（约 33.55 MB）。表中的 DRAM 字节数来自硬件计数器，指令数按 warp 汇总，来自 `smsp__inst_executed.sum`。

| 路径 | 耗时（µs） | DRAM 读写合计（MB） | DRAM 吞吐率 | warp 指令数 |
| --- | ---: | ---: | ---: | ---: |
| `silu-expf` | 106.720 | 33.367 | 93.16% | 5,373,952 |
| `silu-exp-intrinsic` | 106.400 | 33.258 | 93.09% | 4,718,592 |
| `gelu-erf` | 106.848 | 33.425 | 93.22% | 6,553,600 |
| `gelu-tanh` | 107.168 | 33.358 | 92.76% | 6,291,456 |
| `fast-gelu` | 108.288 | 33.358 | 91.80% | 5,505,024 |

SiLU 用 intrinsic 后，相比标准指数少执行约 12.2% 的 warp 指令。FastGELU 相比 tanh 路径少执行 12.5%。五条路径的 DRAM 读写都接近 33.4 MB，吞吐率都在 91% 以上，耗时集中在 106.4–108.3 µs。这个形状的测量说明，**减少算术指令可以降低计算工作量，但在内存吞吐接近上限时，kernel 时延的收益可能很小**。CUDA Event 表记录日常运行中连续重复执行的平均值，NCU 表记录独立采集的指标。原始报告为 `ncu_log.ncu-rep`，按仓库规则由 Git 忽略。

## 8. 自测题

1. **SiLU 对 `x = -1` 的输出为何为负？** sigmoid 的输出是正比例，最后还要乘回原始输入 −1。
2. **`erff` 和 `tanhf` 两条 GELU 路径各用哪个公式？** 前者用 $0.5x(1+\mathrm{erf}(x/\sqrt{2}))$，后者用 $0.5x(1+\tanh z)$。
3. **为什么 FastGELU 仍要保留 $0.044715x^3$？** 三次项定义了这条 tanh 近似曲线。把门控函数写成 $\sigma(2z)$ 以后，仍然使用相同的 $z$。
4. **5 个元素、每块 4 个线程时，最后一块有多少个线程写入？** 只有第 0 个线程写入，对应全局下标 4。其他线程通过边界检查返回。
5. **快速版和标准版逻辑读写量相同，耗时为什么可以不同？** 两个实现的指数、除法及其他数学操作可能编译成不同的指令。实际收益由计算指令和访存共同决定。
