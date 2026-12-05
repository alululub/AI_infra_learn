# Day 30 · RoPE Naive

RoPE 把位置信息编码到注意力的查询向量 Q 和键向量 K。一个 head 内的相邻两个特征组成一对，token 位置决定这对特征在二维平面上转过的角度。实验采用 FP32 输入和输出，一个 CUDA 线程处理一对 Q 和 K。 [RoFormer 论文 §3.2](https://arxiv.org/html/2104.09864#S3.SS2) · [Day 30 CUDA 源码](RoPE_naive.cu)

## 1. Q、K 的每个维度表示什么

Day 28 和 Day 29 用一行表示一个 token 的 hidden 向量。到了注意力内部，Q 和 K 还按 head 分组，所以本实验用连续行主序的四维布局 [B, T, H, D]。

| 记号 | 代码字段 | 含义 |
| --- | --- | --- |
| B | batch | 独立序列的数量 |
| T | tokens | 每条序列在本次调用里的 token 数 |
| H | heads | 每个 token 的 head 数 |
| D | head_dim | 一个 head 有多少浮点特征 |
| R | rotary_dim | 一个 head 前多少列参加旋转 |
| p₀ | position_offset | 此段 token 在原序列中的起始位置 |

Q、K 输入和输出各有一份同形状的缓冲区。对每个 head，维度 0 到 R−1 两两配对。R 要是偶数，且满足 2 ≤ R ≤ D。维度 R 到 D−1 逐元素复制，D 可以是奇数。第 t 个 token 的位置是 p = p₀ + t。比如解码时本次只有一个 token，t 为 0，但它可以在原序列的位置 4096。

## 2. 一个特征对怎样旋转

用从 0 开始的 j 编号。第 j 对是 head 内的第 2j 列和第 2j+1 列。频率 w_j 和旋转角 θ 分别为

$$
w_j = 10000^{-2j/R}, \qquad \theta = p\,w_j.
$$

把原值 (a, b) 当作复数 a + ib，乘上 cos θ + i sin θ。展开后，实部和虚部分别给出两个输出。

$$
a' = a\cos\theta - b\sin\theta,\qquad
b' = a\sin\theta + b\cos\theta.
$$

例如 (1, 0) 初始指向横轴，旋转 θ 后就是 (cos θ, sin θ)。在精确算术中，二维向量的长度保持不变，因为两项平方相加后，交叉项抵消，剩下 (a² + b²)(cos²θ + sin²θ) = a² + b²。CUDA 里的 rotate_pair() 先把原始 a、b 都读到局部变量，再计算两个输出。 [旋转函数](RoPE_naive.cu#L53)

### 手算源码里的两个 token

设 D = 5、R = 4。两个 token 的输入内容相同，Q 都是 [1, 0, 1, 0, 7]，K 都是 [0, 1, 0, 1, −7]。前四列分成两对，最后一列复制到输出。

| 组号 j | 列 | 频率 w_j | p = 0 的角度 | p = 1 的角度 |
| ---: | --- | ---: | ---: | ---: |
| 0 | 0、1 | 1 | 0 | 1 |
| 1 | 2、3 | 0.01 | 0 | 0.01 |

位置 0 的两个角度都是 0，sin(0) = 0、cos(0) = 1，所以四个旋转分量也原样输出。位置 1 的 Q、K 输出分别是

    Q' = [cos(1),  sin(1),  cos(0.01),  sin(0.01),   7]
    K' = [-sin(1), cos(1), -sin(0.01), cos(0.01),  -7]

因此 Q 的前两列约为 [0.540302, 0.841471]。第二对使用同一个位置 p = 1，但频率小，转过的角度也小。 [手算用例初始化](RoPE_naive.cu#L231)

### 绝对位置怎样进入相对距离

对同一组 j，记二维旋转矩阵为 A(θ)，查询位置为 p，键位置为 s。做注意力点积时，Q 在左边转置，使它的旋转矩阵也转置。旋转矩阵转置相当于转回去，于是两个角度合成一个差值。

$$
(A(pw_j)q_j)^\top (A(sw_j)k_j)
= q_j^\top A\bigl((s-p)w_j\bigr) k_j.
$$

每个 token 按自己的绝对位置旋转，点积里的位置相关项只依赖两者的距离 s−p。本日代码生成旋转后的 Q、K，点积由后续注意力计算使用。 [RoFormer 论文 §3.2](https://arxiv.org/html/2104.09864#S3.SS2)

## 3. 一个 CUDA 线程负责哪两列

每个线程从一维编号 group 开始。一个 head 的每两列分给一组工作，所以 groups_per_head = ceil(D / 2)。当 D 为奇数，最后一组只有一列。

    group     = blockIdx.x * blockDim.x + threadIdx.x
    flat_head = group / groups_per_head
    pair      = group % groups_per_head
    col       = 2 * pair
    first     = flat_head * D + col
    token     = (flat_head / H) % T

这里 flat_head 已把 batch、token、head 三个坐标展平。除以 H 得到 batch×T+t，再对 T 取余，就能恢复当前 batch 内的 token 编号。

以 B = 2、T = 3、H = 2、D = 5 为例，看 batch 1、token 2、head 1 的第 0 对。flat_head = (1×3 + 2)×2 + 1 = 11。每个 head 有 3 组，所以该线程的 group = 11×3 + 0 = 33。它访问全局下标 11×5 = 55 和 56。从 flat_head 恢复的位置下标是 (11 / 2) % 3 = 2。

对于同一个 head 的第 2 组，col = 4。若 R = 4，它只复制最后一列。代码用 col + 1 < D 检查第二列是否存在，把复制限制在当前 head 内。整个 grid 最后多出来的线程也先经过 group 上界判断。 [线程索引与尾部处理](RoPE_naive.cu#L66)

## 4. 从主机准备数据到 kernel 写回

1. **准备小频率表。** Host 根据 R 生成 R/2 个 inv_freq。频率随组号变化，可以由不同 token、batch 和 head 共用。
2. **读两列，计算角度。** CUDA 线程根据自己的 token 和 pair 求出 θ，调用一次 sincosf，同时取正弦和余弦。
3. **分别旋转 Q 和 K。** 同一 token 的同一对 Q、K 使用同一个角度，各自读取原值并写到独立输出。两个分量组成一个完整的局部计算，因此线程可以独立完成自己的任务。
4. **复制后缀。** col ≥ R 的工作走复制分支，尾部奇数列也可以正确写回。

这一版逐对用 FP32 计算，正弦和余弦在 kernel 内按位置生成。对一个全旋转形状，每个线程读 Q、K 各两个 FP32 值，写两个对应输出，并读取一项频率。频率表很小，缓存命中会影响这部分访问实际经过多少 DRAM 流量。 [主机数据准备](RoPE_naive.cu#L212) · [kernel 启动](RoPE_naive.cu#L107)

## 5. 正确性检查与两种误差

程序先把两个输出填成 NaN，再运行 kernel 并回读。如果线程遗漏某个输出，旋转区间的有限数检查或尾部的逐元素相等检查就会失败。CPU 参考使用独立的 batch、token、head、pair 下标，并分别对 Q 和 K 计算参考旋转。 [CPU 校验实现](RoPE_naive.cu#L142)

| 日志字段 | CPU 参考的计算精度 | 用途 |
| --- | --- | --- |
| angle_fp32 | 频率和角度先按 FP32 舍入，sin、cos 和旋转用 double | 检查 GPU 的索引、角度和旋转实现。逐元素容差为 2e-6 + 2e-6 × abs(参考值) |
| full_fp64 | 频率、角度、sin、cos 和旋转都用 double | 观察频率与角度按 FP32 表示会带来多少额外误差 |

例如位置偏移 4096 的单 token 用例，对齐角度精度后，Q 和 K 的最大误差约是 2.49e−7 和 2.06e−7。用全 FP64 的频率和角度作参考时，最大误差为 7.36e−5 和 8.68e−5。位置乘频率时的舍入会改变旋转角，所以两类参考回答的是不同问题。

## 6. 编译和实测

在仓库根目录执行下面的命令。本次设备是 RTX 3060 Laptop，编译目标为 sm_86。

```bash
cd 100_DAYS_CUDA/30
nvcc -std=c++17 -O3 -arch=sm_86 -lineinfo -Xptxas=-v RoPE_naive.cu -o RoPE_naive
./RoPE_naive
```

每种形状完成数值校验后预热 10 次，用 CUDA Event 计 200 次 kernel 的平均耗时。 [计时函数](RoPE_naive.cu#L188)

| B × T × H × D | 旋转维度 R | 位置偏移 | 校验 | 平均耗时 |
| --- | ---: | ---: | --- | ---: |
| 1 × 2 × 1 × 5 | 4 | 0 | PASS | 2.22 µs |
| 2 × 17 × 3 × 7 | 4 | 3 | PASS | 2.38 µs |
| 2 × 1 × 5 × 32 | 32 | 4096 | PASS | 2.28 µs |
| 1 × 257 × 8 × 64 | 64 | 0 | PASS | 4.29 µs |
| 2 × 512 × 16 × 64 | 32 | 7 | PASS | 58.18 µs |
| 1 × 1024 × 32 × 128 | 128 | 0 | PASS | 252.59 µs |

日志的有效带宽用 Q、K 各读一次、各写一次的字节数除以耗时。它把输入输出都按整份张量计入，也包含复制后缀的元素。小形状反复使用同一批数据，缓存命中可使这个数高于实测的 DRAM 速率。6 组用例的 FP32 角度对照最大绝对误差为 5.34e−7。第一组包含两个 token 和每个 head 的奇数尾列，使用 Compute Sanitizer 检查其第一次启动，共报告 0 个内存访问错误。 [完整 CUDA Event 运行日志](run_log.txt)

### Nsight Compute

```bash
ncu --set full -o ncu_log_repro ./RoPE_naive --ncu
```

`--ncu` 固定运行 1 × 1024 × 32 × 128 的完整旋转，只提交一次 kernel。原始报告保存在本目录的 `ncu_log.ncu-rep`，按仓库规则由 Git 忽略。

| 指标 | 实测值 |
| --- | ---: |
| Kernel Duration | 215.264 µs |
| DRAM 读 | 33.588 MB |
| DRAM 写 | 33.472 MB |
| DRAM 吞吐率 | 92.81% |
| SM 吞吐率 | 25.01% |
| 每线程寄存器 | 25 |

该形状的 Q、K 各为 16 MiB，合计两份输入、两份输出是 64 MiB，约为 67.11 MB。报告的 DRAM 读写合计约 67.06 MB，接近这个字节数。此形状的 DRAM 吞吐率也接近设备峰值，给出了后续优化时比较流量与时间的基线。CUDA Event 表记录反复运行的平均耗时，NCU 表记录独立采集的 kernel Duration。

## 7. 自测题

1. **p = 0 时旋转后会怎样？** 所有组的角度都为 0，所以旋转区间与原值相同。
2. **D = 9、R = 6 时，第 2 对旋转哪两列？** 第 4、5 列。第 6、7、8 列属于复制后缀。最后一组只包含第 8 列。
3. **本次 T = 1、position_offset = 4096 时，唯一 token 用什么位置？** 内部 token 下标为 0，因此旋转位置是 4096。
4. **为什么同一对 Q 和 K 只调用一次 sincosf？** 两者的 token 位置与组号相同，旋转角相同，可以复用正弦和余弦。
5. **为什么长序列的 full_fp64 误差可能比 angle_fp32 大？** 频率和角度的 FP32 舍入会改变旋转相位。angle_fp32 参考复现这一步舍入，full_fp64 参考保留了更多角度精度。
