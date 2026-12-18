# CPU 与 GPU 计算架构及性能分析

## 1. 概述

批量仿真每一步都要完成观测生成、策略推理和环境推进。如果环境在 CPU 上运行，观测要传入 GPU，动作要传回 CPU。网络本身即使很快，下一步也要等动作返回。性能分析从这条数据依赖开始。

## 2. 基础与定义

### 2.1 处理器与内存

CPU 的核心适合复杂分支、任务调度和串行依赖。GPU 将大量线程组织为线程块，由多个流式多处理器并行执行，适合矩阵乘法、批量环境更新等规则计算。一次提交给 GPU 的并行计算称为内核。

在独立显卡上，CPU 访问主存，GPU 主要访问显存。GPU 内部还有缓存、线程块共享内存和寄存器。让重复使用的数据尽量留在近处，可以减少显存读写。张量形状相同，设备、数据类型和内存布局不同，执行代价也会不同。

### 2.2 时延与吞吐量

单次时延从请求进入到结果可用。吞吐量是总完成量除以墙钟时间。设 $N$ 个环境各完成 $K$ 次策略决策，耗时 $T$，则转移吞吐量为

$$
Q=\frac{NK}{T}.
$$

这里假设每次决策都产生有效转移。若有填充样本，按有效掩码计数。增大批量能提高设备利用率，也可能增加单个请求等待同批数据的时间。

## 3. 核心原理

### 3.1 数据依赖与异步执行

CPU 将内核提交到 CUDA 流后可以继续执行。流内操作按序完成，不同流中相互独立的计算和拷贝在硬件支持时可以重叠。CPU 读取依赖 GPU 结果的标量时，会等到该结果可用。

```text
CPU 环境   生成观测 ──→ 复制到显存             等待动作 ──→ 推进环境
GPU 策略                   └──→ 前向计算 ──→ 复制到主存 ──┘
```

若环境和策略都在同一 GPU 上，可以让观测、动作和下一状态一直留在显存中。每步调用 `.item()` 或复制大张量到 CPU 做日志，会重新引入主机等待。可按窗口在设备上累计计数，再批量读取。

### 3.2 计算量与带宽

设一个内核完成 $F$ 次浮点运算，从显存读写 $M$ 字节，所用精度下的峰值算力为 $P$，峰值显存带宽为 $W$。其算术强度为 $I=F/M$。单看运算，至少需要 $F/P$ 秒。单看访存，至少需要 $M/W$ 秒。即使二者完全重叠，内核耗时 $T_{\mathrm{kernel}}$ 也要覆盖较长的一项。用工作量除以耗时得到有效算力 $P_{\mathrm{eff}}=F/T_{\mathrm{kernel}}$，因而

$$
T_{\mathrm{kernel}}\geq\max\left(\frac{F}{P},\frac{M}{W}\right),
\qquad
P_{\mathrm{eff}}\leq\min(P,IW).
$$

当 $I<P/W$ 时，带宽给出更低的上界，优先检查内存读写与数据复用。反之，优先检查计算精度、矩阵形状和并行度。小批量下还要单独测量内核启动和调度耗时。

<details class="kt-derivation" id="affine-memory-traffic">
<summary>逐元素运算的访存量</summary>

设 $y_i=\max(0,ax_i+b)$，$a,b$ 为可复用的标量。若仿射变换先将中间结果写回显存，激活函数再读入它，每个 FP32 元素共读写 4 次，合计 16 字节。融合后只读输入、写输出，理想流量为 8 字节。

对一百万个元素，按十进制计的读写量从 16 MB 降至 8 MB。若中间结果已命中缓存，实际显存流量差距会缩小。若带宽取 $400\,\mathrm{GB/s}$，两种方案仅由访存给出的时间下界分别为 $40$ 和 $20$ 微秒。用性能分析器核实内核数量和读写字节数，再比较整步耗时，便能判断节约的访存是否缩短了控制周期。

</details>

### 3.3 并行与关键路径

端到端耗时由决定完成时刻的最长依赖路径决定。假设一批计算需 4 ms，下一批数据准备需 3 ms。完全串行时每批 7 ms，两者可独立重叠时，稳态每批约 4 ms。若下一批输入依赖上一批动作，则这段准备必须等待。

多卡训练还要加入梯度通信和慢进程等待。估计加速收益时关注仍暴露在关键路径上的通信时间。

## 4. 实现与应用

### 4.1 性能测量

先固定输入形状、精度、设备、环境数和有效工作量。分开记录初始化、首次编译和预热后的稳态运行。把时间窗口放在多次连续调用外侧，可以保留正常的异步调度。

| 测量对象 | 计时边界 | 适用问题 |
|---|---|---|
| 设备上的一段计算 | 同一 CUDA 流中的起止事件，等待结束事件完成 | 算子与网络耗时 |
| 整轮采样 | 开始前排空前序工作，结束时等待本轮结果可用 | 每秒有效转移数 |
| 单次推理 | 从输入就绪到调用方能消费输出 | 实际时延和超期比例 |
| 训练进展 | 从训练开始到固定评估首次达标 | 达标时间与样本效率 |

<details class="kt-derivation" id="gpu-timing-boundaries">
<summary>PyTorch 与 JAX 计时边界</summary>

下面测量单设备上的连续调用。输入已在目标设备，`step` 返回下一步所需的状态。PyTorch 使用 CUDA 张量，JAX 示例约定返回单个数组。

```python
from time import perf_counter

import torch


def time_torch(step, state, count=100):
    for _ in range(10):
        state = step(state)
    torch.cuda.synchronize(state.device)
    start = perf_counter()
    for _ in range(count):
        state = step(state)
    torch.cuda.synchronize(state.device)
    return (perf_counter() - start) / count


def time_jax(step, state, count=100):
    for _ in range(10):
        state = step(state)
    state.block_until_ready()
    start = perf_counter()
    for _ in range(count):
        state = step(state)
    state.block_until_ready()
    return (perf_counter() - start) / count
```

返回值为每次调用的平均秒数。测端到端请求时，将真实的数据准备和传输放回窗口内，记录每次请求的完成时刻。

</details>

### 4.2 框架与执行方式

PyTorch 即时执行便于逐步观察中间张量，稳定的计算段可以用 `torch.compile` 编译。JAX 可用 `vmap` 表达批量映射，以 `jit` 编译计算函数。批量映射描述哪些输入彼此独立，多设备切分还需指定数据分布。

比较两种实现时，先用相同状态和动作核对单步输出，再统一精度、批量与时间窗口。记录是否包含主机传输、形状变化触发的重新编译和日志读取。若主要耗时来自渲染或主机回读，先单独测量这些阶段。

### 4.3 仿真性能定位

1. 用固定动作只推进动力学，记录物理步长和每次决策的子步数。
2. 依次接入碰撞、传感器和策略，保留每个阶段的时间线与显存峰值。
3. 加入训练更新、跨卡通信和日志。对比每秒环境转移数与每轮总耗时。
4. 改变并行环境数，找出吞吐趋于平缓的区间。在相同任务配置下复测评估达标时间。

## 5. 分析与总结

时间线上出现空隙时，检查主机提交、同步和数据传输。连续执行大量短内核时，检查批量与算子融合。单个长内核占主导时，结合算术强度和实测带宽选择优化方向。每次改动都回到同一端到端指标复测。

## 6. 关联与参考

- [模型导出与推理部署](./01_model-export-and-inference.md)、[分布式强化学习训练](../02_training-infrastructure/02_distributed-rl-training-architecture.md)。
- [无人机仿真平台](../../05_simulation-evaluation/01_simulation-environment/01_simulator-overview.md)、[训练指标与诊断](../../03_learning-based-planning/03_engineering-practice/03_training-metrics-and-diagnosis.md)。
- [NVIDIA GPU 性能分析](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)、[CUDA 最佳实践](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html)。
- [PyTorch CUDA 流与计时](https://docs.pytorch.org/docs/2.9/notes/cuda.html)、[PyTorch 编译](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。
- [JAX 性能测量](https://docs.jax.dev/en/latest/benchmarking.html)、[JAX 批量映射](https://docs.jax.dev/en/latest/automatic-vectorization.html)。
