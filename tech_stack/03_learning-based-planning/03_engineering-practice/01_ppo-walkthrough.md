# PPO 全流程走读与调参

## 1. 概述

64 个并行环境各走 128 步，日志里却只有 32 次优化更新，第一次策略损失还接近零。要判断这批样本是否按计划参与训练，先查每轮遍历实际处理的样本数。要确认策略是否在学习，还要追踪损失对参数的梯度。

## 2. 基础与定义

### 2.1 环境与网络接口

| 接口 | 至少明确什么 | 直接检查什么 |
|---|---|---|
| Observation | 每个分量的含义、形状、单位、归一化，是否包含历史信息 | `reset` 与 `step` 输出的维度、有限值、范围是否一致 |
| Action | 离散选择或连续控制，分布参数、实际执行值与变换关系 | 采样动作、送入环境的动作、计算 log-prob 的动作是否对应 |
| Reward | 每项奖励的触发条件、量纲、权重与累计方式 | 总奖励能否分解，关键行为是否确实改变奖励 |
| Episode 边界 | `terminated`、`truncated`、自动 reset 后的最终观测 | bootstrap 是否使用结束前的观测，GAE 是否跨入下一回合 |
| Actor / Critic | 各自输入、输出、参数共享关系与优化器 | Actor 输出动作分布，Critic 输出标量价值，共享参数是否重复 step |

前馈 Actor-Critic 可以在计算完优势后打乱单条转移。[循环策略](../02_rl-algorithms/01_rl-foundations/04_pomdp-recurrent-policies.md#pomdp-replay-test) 按连续序列组批，保留起点记忆、回合边界与填充掩码。

### 2.2 训练计数

| 记号 | 常见配置名 | 含义 |
|---|---|---|
| $E$ | `num_envs` | 当前采样进程中的并行环境数 |
| $T$ | `rollout` / `n_steps` | 每次更新前，每个环境收集的步数 |
| $N=ET$ | rollout batch size | 本轮采集的 transition 总数 |
| $M$ | `num_minibatches` / `mini_batches` | 每个 epoch 的 minibatch 数 |
| $B$ | `minibatch_size` / `batch_size` | 每个 minibatch 的样本数 |
| $K$ | `epochs` / `learning_epochs` | 同一批数据计划复用的轮数 |
| $\gamma,\lambda$ | discount / GAE 参数 | 回报折扣与优势估计的权重参数 |

每次向量化 `env.step()` 若为 $E$ 个环境各产生一条有效转移，计数就增加 $E$。开头的配置共调用 128 次，采到 $64\times128=8192$ 条转移。若有环境槽位只执行重置，应按有效标记计数。日志中应区分环境步数、PPO iteration、epoch 和实际梯度更新次数。

## 3. 核心原理

<span id="1全文逻辑梳理"></span>

### 3.1 采样缓冲区

固定本轮行为策略，按时间步和环境编号写入采样结果。缓冲区用动作时刻 $t$ 索引整条记录，因此下式的 $r_t$ 对应 [PPO 算法](../02_rl-algorithms/02_model-free-rl/03_ppo.md#ppo-data-layout)中的 $r_{t+1}$。一条记录包括

$$
(o_t,a_t,r_t,o_{t+1}^{\mathrm{transition}},
\mathrm{terminated}_t,\mathrm{truncated}_t,
\log\pi_{\mathrm{old}}(a_t\mid o_t),V_{\mathrm{old}}(o_t)).
$$

这里 $o_{t+1}^{\mathrm{transition}}$ 是这次转移的下一观测。自动 reset 的接口可能另行返回下一回合的初始观测，需要从环境提供的最终观测字段恢复前者。保存的旧 log-prob、旧价值及动作应脱离计算图，避免把整段采样过程接入更新图。

真正终止时，后续价值取零。外部截断时，用重置前的末观测估值。两种情况都在边界切断优势递推。Gymnasium 对这两个信号的区分见[时间限制说明](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)。

### 3.2 优势估计与优化流程

采样结束后，利用奖励、旧价值、下一观测价值和边界 mask，计算未归一化的优势 $\hat A_t$ 与价值回归目标

$$
\hat R_t=\hat A_t+V_{\mathrm{old}}(o_t).
$$

随后可对 Actor 使用的优势副本做归一化。Critic 的 $\hat R_t$ 应来自归一化前的优势。本文采用同一轮 rollout 内固定 old log-prob、优势与 target 的流程。这样，逐 minibatch 重算的是当前策略的 log-prob 和当前价值预测，比较基准保持稳定。两个边界掩码分别控制[末状态自举与残差累加](../02_rl-algorithms/02_model-free-rl/03_ppo.md#ppo-boundary-masks)。

进入第一个优化 step 前，用同一份观测、动作和预处理重新计算 log-prob，检查 $\exp(\log\pi-\log\pi_{\mathrm{old}})$ 是否接近 1。若已经明显偏离，先排查模型模式、观测归一化、动作变换、hidden state 和旧数据来源。

<details class="kt-derivation" id="ppo-walkthrough-lane">
<summary>单个环境的四步记录</summary>

从 64 列中抽出一列，假设该环境最后四步满足 [GAE 算例](../02_rl-algorithms/02_model-free-rl/03_ppo.md#ppo-gae-worked-example)的条件。局部下标 0 至 3 对应缓冲区第 124 至 127 行，奖励为 $[1,0,2,1]$，旧价值为 $[2,2.5,2,1.5]$，末观测估值为 1。取 $\gamma=0.9,\lambda=0.8$。

第 127 行在采样末端，优势为 $1+0.9\times1-1.5=0.4$。第 126 行的优势为 $2+0.9\times1.5-2+0.72\times0.4=1.638$，价值标签为 $3.638$。若将第 127 行改为真正终止，优势变为 $-0.5$，第 126 行的优势随之变为 $0.99$。每列独立倒推后，才把两维展平成 8192 行。

</details>

### 3.3 批量配置与更新次数

整批数据均匀分组且没有丢弃尾批时

$$
N=E T=M B.
$$

每个 epoch 一般重新排列样本并依次处理 $M$ 个 minibatch。若每批执行一次联合 Actor-Critic 更新，且没有 KL 提前停止，一轮 PPO 的计划 optimizer step 数为

$$
U_{\mathrm{planned}}=K M.
$$

若 $N$ 不能整除 $B$，要确认实现是保留较小尾批、丢弃样本还是要求整除。此时不能直接使用 $N=MB$。若 Actor 和 Critic 分别 step，也应分别计数。一个明确带 `optimizer.step()` 的代码位置，才对应一次实际更新。

将 8192 条转移均分成 8 个小批次，每批 1024 条。同一批环境数据复用 4 轮，每个小批次联合更新一次，就得到开头的 $4\times8=32$ 次计划更新。

<details class="kt-derivation" id="ppo-batch-accounting">
<summary>批量与更新计数算例</summary>

每轮遍历处理 $8\times1024=8192$ 个样本位置。完整遍历 4 次共处理 32768 个位置，每条环境记录恰好使用 4 次。若第三轮遍历完成 3 个小批次后早停，实际更新数为 $2\times8+3=19$，共处理 $19\times1024=19456$ 个位置。

将环境数减半、rollout 长度加倍，仍可保持 $N=8192$，但采样的时间连续性和并行性改变，不能据此断言学习效果相同。提高 epoch 数也会增加同一批数据的使用次数与策略偏移，应观察实际 KL 和提前停止次数。

在 $W$ 个同步采样进程中，若每个进程各有 $E$ 个环境，则全局样本量为 $WET$。每次 DDP 同步 step 合并各进程的梯度。全局 optimizer step 次数不会仅因有 $W$ 个进程就再乘 $W$。具体采用本地还是全局 batch 配置，需要对照该实现的采样器与同步位置。

</details>

### 3.4 日志与检查点

一次 update 返回实际处理的 minibatch 数、各项损失和策略变化指标。训练器再把这些值与本轮采样统计、环境步数关联起来。日志应同时保留“计划更新次数”和“实际更新次数”，避免 KL 早停后仍按计划次数解释数据。

更新后的策略用于下一轮新采样。定期从明确的训练边界保存 checkpoint，并通过独立评估任务判断策略表现。训练中的奖励滑动平均、单次 minibatch loss 和固定场景上的评估成功率，分别回答不同问题。

## 4. 实现与应用

### 4.1 训练脚本结构

从采样器的一次写入追到优化器的一次更新，核对六个位置的输入与输出。

| 阶段 | 找到的代码位置 | 验证结果 |
|---|---|---|
| 初始化 | 环境、网络、预处理、optimizer、seed 创建 | 网络接口与环境空间一致，版本和最终解析配置有记录 |
| 采样 | 动作分布采样、`env.step`、缓冲区写入 | 写入条数为 $ET$，旧 log-prob 与实际采样策略对应 |
| 计算目标 | 最后状态估值、GAE、returns、优势归一化 | 正确区分终止/截断，target 不依赖更新后的 Critic |
| 优化 | epoch/minibatch 循环、backward、step、KL 早停 | 计数可核对，旧量固定，梯度与参数确实变化 |
| 记录 | 指标聚合、记录步数、评估入口 | 明确均值分母、损失符号、统计窗口和评估条件 |
| 保存/恢复 | state dict、optimizer、预处理器、配置读取 | 恢复同一观测的输出一致，继续训练所需状态齐全 |

最小可用验证是“小规模采样一轮 → 算 target → 更新一轮 → 保存/加载 → 再评估”。它能暴露接口错误，比直接运行长训练更容易定位问题。

### 4.2 训练监控指标

| 问题 | 配合查看的量 |
|---|---|
| 任务是否学会 | 固定评估协议下的回报、成功率、失败类型、回合长度 |
| 策略是否在合理变化 | ratio 分布、KL、clip fraction、熵或动作标准差 |
| 优化器是否真的工作 | 实际 step 数、learning rate、梯度范数、更新前后参数差异 |
| Critic 是否提供可用估值 | target / value 的分布、value loss、explained variance、边界样本 |
| 数据是否异常 | reward 分项、终止/截断比例、观测与动作范围、NaN/Inf |

这些是推荐观测量，不要求所有框架采用同一 tag。记录 value loss 时说明是否乘了系数、是否对 value/return 归一化。target 方差接近零时，explained variance 也难以提供稳定解释。全站命名参考 [训练指标与诊断](./03_training-metrics-and-diagnosis.md)。

### 4.3 训练状态保存与恢复

推理所需的 Actor 参数与完整续训所需状态应分别明确。至少保存 Actor/Critic、optimizer、预处理统计、已启用的学习率调度器、训练计数、最终配置、代码版本和随机状态。混合精度训练还要保存 scaler。PyTorch 官方[模型保存与恢复教程](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)说明了模型与 optimizer 状态的保存方式。skrl 的实际可保存模块和入口见[保存、加载与日志文档](https://skrl.readthedocs.io/en/latest/intro/data.html)。

环境或仿真器是否支持状态快照，决定能否从同一物理状态继续采样。只恢复网络和 seed 不能据此声称逐步重现中断前轨迹。恢复后先比较固定输入的输出、预处理统计和计数，再执行一轮采样与更新。该清单是一种复现组织方法，实际 checkpoint 字段要以所使用版本的保存实现为准。

## 5. 分析与总结

<span id="调参经验"></span>

### 5.1 任务可学习性

固定一组简单场景，用已知可行的动作序列检查奖励排序和结束条件。随后让 Actor 暂时读取任务所需的状态真值，检查策略能否学会这些场景。若仍难以学会，优先检查动作范围、奖励反馈和更新过程。

### 5.2 Actor 与 Critic 的信息配置

保持奖励和初始状态分布不变，逐步将 Actor 的真值输入换成部署时可获得的观测。性能下降时，分别检查缺失信息、估计误差与时延。历史观测能补充运动信息，任务指令则能区分同一状态下的不同意图。

Critic 可以额外读取训练时可用的状态真值。固定 Actor 的输入方案，比较增加特权信息前后的价值误差、优势方差和任务表现。导出时用部署观测单独运行 Actor，核对输出与训练端一致。

### 5.3 网络结构与初始化

分别训练共享编码器和独立编码器。共享结构中，策略与价值损失同时作用于同一组特征参数，可用两者的梯度内积检查方向冲突。比较两种结构时记录参数量、初始化方法与各自的计算开销。

从头训练、继承部分参数和完整续训对应三种初始条件。记录加载与冻结的层、归一化统计和优化器状态。用同一组输入比较初始动作分布、价值预测和首次更新幅度。

### 5.4 数据尺度与归一化

| 位置 | 核对内容 |
|---|---|
| 观测 | 每个字段的单位、分位数、裁剪比例和运行统计 |
| 奖励 | 各项加权前后的每步值与回合累计值 |
| 价值 | $V$ 与回归目标使用相同尺度，自举时恢复到奖励单位 |
| 优势 | 用原始 $\hat A$ 构造回报，再单独标准化策略使用的副本 |
| 损失 | 分项系数、均值的分母、梯度裁剪前后的范数 |

对照使用 $Q$ 的算法时，还需确认目标 $Q$、即时奖励和自举值的单位。多 Critic 的分组标准化会改变相对权重，见[优势合成](../02_rl-algorithms/01_rl-foundations/05_multi-critic.md#multi-critic-effective-weights)。

### 5.5 奖励与终止条件

将观测组合、奖励权重、门控阈值和终止条件分别配置，保存每次训练实际生效的值。用 [Reward-Shaper](/knowledge-tree/projects/reward-shaper/) 对同一组轨迹重算奖励，比较成功、失败和超时回合的分项贡献。筛选出候选配置后重新训练，在固定场景上比较行为变化。

### 5.6 训练稳定性

先核对奖励能传到多远，再观察每次更新改变了多少动作概率。

| 参数 | 直接改变什么 | 调整时检查什么 |
|---|---|---|
| $T$：rollout 长度 | 一次更新前每个环境采集的真实时间片段，以及采样/更新的频率 | 回合边界、bootstrap 误差、内存与采样耗时 |
| $\gamma$：折扣因子 | 任务目标对未来奖励的权重，也进入 TD 误差 | 控制周期、奖励尺度、任务所需的信用分配跨度 |
| $\lambda$：GAE 参数 | 多步 TD 误差的混合权重，改变估计的偏差与方差 | 优势波动、Critic 准确度、长程信号能否传播 |

控制周期为 $\Delta t$ 时，一段采样覆盖 $T\Delta t$。末状态的价值估计补充采样区间以后的回报，$\lambda$ 调节区间内各步 TD 残差的权重。

<details class="kt-derivation" id="ppo-effective-horizon">
<summary>有效时间跨度</summary>

忽略终止边界，且 $0\le\gamma<1,\ 0\le\lambda\le1$ 时，折扣权重和为 $\sum_{l\ge0}\gamma^l=1/(1-\gamma)$，GAE 的 TD 残差权重和为 $\sum_{l\ge0}(\gamma\lambda)^l=1/(1-\gamma\lambda)$。两者刻画权重衰减的尺度，实际参与计算的步数由采样区间与回合边界决定。

</details>

<span id="tips"></span>

同时跟踪策略损失、KL、概率比越界比例和实际更新次数。第一次更新前，概率比为 1。若在整个统计批次上将优势中心化，策略损失接近零，梯度仍可推动策略更新。

$$
\begin{aligned}
\mathcal L_\pi(\theta_{\mathrm{old}})
&=-\frac1N\sum_t\widetilde A_t\approx0,\\
\nabla_\theta\mathcal L_\pi\big|_{\theta_{\mathrm{old}}}
&=-\frac1N\sum_t\widetilde A_t
\nabla_\theta\log\pi_\theta(a_t\mid o_t)\big|_{\theta_{\mathrm{old}}}.
\end{aligned}
$$

例如两个动作的中心化优势为 $+1,-1$，对同一参数的对数概率导数分别为 $0.5,-0.5$。初始策略损失为零，损失梯度却为 $-[1\times0.5+(-1)(-0.5)]/2=-0.5$。所以应结合实际更新数、参数差异与 KL 判断训练是否推进。

<details class="kt-derivation" id="ppo-near-zero-loss-diagnosis">
<summary>低损失训练失败的诊断</summary>

1. 确认看的是 policy、value、entropy 还是 total loss，以及是否乘系数、归一化、平滑。
2. 检查实际 optimizer step、梯度范数和参数变化。若没有执行更新，再查 KL 早停、learning rate、梯度被 detach 等原因。
3. 检查 reward、优势和 target 的分布。稀疏奖励或错误的终止处理可能让监督信号退化。
4. 检查 KL、clip fraction 和熵，再与固定评估集的行为表现对照。
5. 核对日志聚合分母。[skrl 2.1.1](https://github.com/Toni-SM/skrl/blob/2.1.1/skrl/agents/torch/ppo/ppo.py) 累加已处理小批次的损失，再按配置的 `learning_epochs × mini_batches` 归一。KL 早停时，这个分母可能大于实际更新次数，缩小日志中的损失绝对值。可对照 [SB3 v2.7.0](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.0/stable_baselines3/ppo/ppo.py) 的统计方式。

</details>

### 5.7 计算性能

按采样、推理、优势估计、反向传播、同步与日志写入分别计时。对比 PyTorch 与 JAX 时，先用固定输入核对动作分布、优势、损失和单步更新，再分别报告首次编译开销与稳态吞吐。GPU 计时应覆盖实际完成的计算，见 [CPU 与 GPU 计算](../../04_engineering-tools/03_inference-and-performance/02_cpu-gpu-computation.md)。

### 5.8 模型评估与保存

按全局环境步数设置评估间隔，固定验证场景和动作模式。记录首次达到目标表现的样本量与耗时。保留最近一次完整续训状态和按验证指标选出的模型，最终在独立测试集报告结果。

若评估成本较高，可先定期保存检查点，再按相同间隔离线评估。检查点间隔决定了可分辨的达标步数精度。

## 6. 关联与参考

### 6.1 知识关联

- **算法主线**：[PPO](../02_rl-algorithms/02_model-free-rl/03_ppo.md)——目标函数、GAE、梯度路径与教学代码。
- **任务设计**：[无人机强化学习任务设计](./02_uav-rl-task-design.md)——观测、动作、奖励和终止条件。
- **监控规范**：[训练指标与诊断](./03_training-metrics-and-diagnosis.md)——指标含义和统计层级。
- **部署实践**：[多服务器多 GPU 训练](../../04_engineering-tools/02_training-infrastructure/01_multi-gpu-training-deployment-guide.md)——并行训练与运维入口。

### 6.2 参考资料

1. Schulman et al., [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347), 2017：交替采样与多轮 minibatch 优化。
2. Gymnasium, [Handling Time Limits](https://gymnasium.farama.org/tutorials/gymnasium_basics/handling_time_limits/)：终止、截断和 bootstrap。
3. skrl, [PPO 文档](https://skrl.readthedocs.io/en/latest/api/agents/ppo.html)、[2.1.1 版 PyTorch PPO 实现](https://github.com/Toni-SM/skrl/blob/2.1.1/skrl/agents/torch/ppo/ppo.py)：配置语义、更新循环与 loss 聚合。本文版本核对日：2026-11-06。
4. Stable-Baselines3, [v2.7.0 PPO 实现](https://github.com/DLR-RM/stable-baselines3/blob/v2.7.0/stable_baselines3/ppo/ppo.py)：样本均值策略损失、KL 早停与日志实例。
5. PyTorch, [Saving and Loading Models](https://docs.pytorch.org/tutorials/beginner/saving_loading_models.html)；skrl, [Saving, loading and logging](https://skrl.readthedocs.io/en/latest/intro/data.html)：模型、optimizer 和训练状态的保存入口。
6. Huang 等，[PPO 的 37 项实现细节](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)，对照采样、初始化、归一化与策略更新。
7. Pinto 等，[非对称 Actor-Critic](https://www.roboticsproceedings.org/rss14/p08.html)，分析训练状态与策略观测的分工。
