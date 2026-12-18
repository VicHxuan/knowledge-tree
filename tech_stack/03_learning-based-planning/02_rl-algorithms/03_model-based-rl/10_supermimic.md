# SuperMimic：可微世界模型与运动控制

## 1. 概述

SuperMimic 要训练一个可部署的 Actor，让人形机器人根据自身观测和一段参考运动，连续给出关节指令。例如，跟踪起跳动作时，当前的屈膝指令既会改变下一刻的姿态，也会影响后续能否平稳落地。

训练 Actor 需要知道动作怎样影响回报。仿真器先记录机器人执行指令后如何运动，世界模型据此学习预测下一状态。Actor 随后在可微的世界模型里连续决策，用预测轨迹计算跟踪回报，并沿这条轨迹反向求梯度。轨迹只向前展开一小段，末端之后的回报由 Critic 估计。不同参考运动使用同一个机器人的动力学，因此可以共用一个世界模型。

## 2. 基础与定义

<span id="21-系统结构"></span>

### 2.1 运动跟踪任务

以参考运动中的一次起跳为例。在时刻 $t$，参考动作片段给出跟踪目标 $g_t$，例如接下来几帧的关节目标。仿真器保存机器人此刻的物理状态 $x_t$，包括实际姿态与速度。Actor 使用的自身观测 $o_t$ 包括关节位置、关节速度、机体角速度、重力方向和上一条关节指令。策略结合最近的观测历史与目标，输出归一化的关节目标指令，记为 $a_t^\pi$。

仿真器执行动作后得到 $x_{t+1}$。跟踪奖励衡量身体位置、姿态和速度与参考运动的接近程度，也考虑指令变化等控制代价。记从 $t$ 到 $t+1$ 这次转移获得的奖励为 $r_{t+1}$。地面摩擦、关节标定偏移和躯干质心偏移等条件在一个回合内固定，合记为 $\xi$。

<span id="22-数据与目标"></span>

### 2.2 仿真数据与模型轨迹

采样时，仿真器执行 Actor 指令加上探索噪声后的动作。经验库保存实际执行的动作 $a_t^{\mathrm{log}}$、先后两个仿真状态 $x_t,x_{t+1}$ 及对应的回合条件 $\xi$。训练世界模型时，这些量都已知。用 $\hat x_t$ 表示世界模型给出的状态，用 $x_t$ 表示仿真器记录的状态。

| | 世界模型训练 | Actor 训练 |
|---|---|---|
| 从哪里开始 | 经验库中一段连续记录的首个状态 | 从经验库另取一个起点及其回合条件 |
| 每一步谁给动作 | 读取当时执行的 $a_t^{\mathrm{log}}$ | 当前 Actor 根据模型轨迹上的观测重新计算 $a_t^\pi$ |
| 后续状态怎么用 | 将预测 $\hat x_{t+1}$ 与同一步的记录 $x_{t+1}$ 比较 | 用预测 $\hat x_{t+1}$ 继续决策、计算跟踪回报 |
| 更新依据 | 重现已记录的运动，减小预测误差 | 改善当前策略生成的运动，提高预测回报 |

## 3. 核心原理

### 3.1 世界模型学习

从经验库取出同一回合的两步记录。窗口内从零编号，$x_0$ 是抽到的第一个状态，可以位于回合中途。开始训练时，三个仿真状态、两个实际动作和环境条件 $\xi$ 都来自同一段记录。

$$
x_0 \xrightarrow{\,a_0^{\mathrm{log}}\,} x_1
    \xrightarrow{\,a_1^{\mathrm{log}}\,} x_2 .
$$

令 $f_\phi$ 表示参数为 $\phi$ 的动力学模型。先把模型起点设为记录值 $\hat x_0=x_0$，再沿记录动作做两次预测。

| 步骤 | 输入的状态 | 已知动作 | 模型预测 | 用来比较的记录 |
|---|---|---|---|---|
| 第一步 | 仿真起点 $x_0$ | $a_0^{\mathrm{log}}$ | $\hat x_1=f_\phi(x_0,a_0^{\mathrm{log}},\xi)$ | $x_1$ |
| 第二步 | 上一步预测 $\hat x_1$ | $a_1^{\mathrm{log}}$ | $\hat x_2=f_\phi(\hat x_1,a_1^{\mathrm{log}},\xi)$ | $x_2$ |

**$x_1$ 用来检验第一步，$\hat x_1$ 用来启动第二步。** 这就是多步自回归预测。若第一步低估了屈膝速度，第二步便从这个偏慢的状态继续预测。与 $x_2$ 的差异也会参与模型更新。

用 $\ell(\hat x_t,x_t)$ 衡量预测状态与仿真记录的差异。论文取 $K=8$ 个连续转移。将[原论文式 1](https://arxiv.org/pdf/2610.28480#page=5)的状态误差和除以窗口长度，得到单个窗口的平均状态预测损失

$$
L_{\mathrm{state}}(\phi)
=\frac{1}{K}\sum_{t=1}^{K}\ell(\hat x_t,x_t).
$$

在一批窗口上最小化平均损失，更新 $\phi$。原论文式 1 还允许对模型学出的奖励、无噪声观测和终止概率施加监督。由解析规则计算的输出直接参与轨迹计算。

<details class="kt-derivation" id="supermimic-model-gradient">
<summary>分组状态误差与多步梯度</summary>

位置、姿态和速度采用各自的误差表示。记第 $j$ 组误差为 $e_j$，权重为 $w_j$，则可写成 $\ell(\hat x_t,x_t)=\sum_j w_j\lVert e_j(\hat x_t,x_t)\rVert^2$。若使用可学习的辅助输出，奖励和无噪声观测可用平方误差监督，终止概率可用仿真器的二值终止标签计算交叉熵。

固定窗口中的仿真记录，定义 $E_t=\partial\hat x_t/\partial\phi$。初始状态取自记录，所以 $E_0=0$。对一次模型转移应用链式法则，得到各步梯度。

$$
E_{t+1}=\frac{\partial f_\phi}{\partial \hat x_t}E_t
       +\frac{\partial f_\phi}{\partial\phi},\qquad
\nabla_\phi L_{\mathrm{state}}
=\frac{1}{K}\sum_{t=1}^{K}E_t^\top\nabla_{\hat x_t}\ell(\hat x_t,x_t).
$$

递推式第一项传回先前预测对本步的影响，第二项来自本步对同一组模型参数的使用。

</details>

### 3.2 Actor 优化

现在从经验库另取起点 $x_0$ 和条件 $\xi$，沿着当前参考运动生成一条新轨迹。每一步先由模型状态构造自身观测，加入采样的传感器噪声，再由当前 Actor 选动作。记 $\hat o_t$ 为此时可用的观测历史，$\theta$ 为 Actor 参数，则

$$
a_t^\pi=\pi_\theta(\hat o_t,g_t),\qquad
\hat x_{t+1}=f_\phi(\hat x_t,a_t^\pi,\xi).
$$

以第一步为例，改变 $a_0^\pi$ 会改变预测姿态 $\hat x_1$。Actor 随后看到的观测也随之改变，于是第二条指令 $a_1^\pi$ 及后续跟踪奖励都可能改变。世界模型把这些后果连成一条可以求导的轨迹。

论文将策略向前展开 $H=32$ 步。每步产生跟踪奖励 $\hat r_{t+1}$ 和终止概率 $\hat d_{t+1}$。记 $\gamma$ 为折扣因子，$S_t$ 为片段持续到时刻 $t$ 的权重，取 $S_0=1$、$S_{t+1}=S_t(1-\hat d_{t+1})$。在末端，Critic $V_\psi$ 用预测状态、任务参考和回合条件估计此后能获得的回报。Actor 最大化两部分回报之和，等价于最小化 $L_\pi=-J_\pi$。期望覆盖抽取的起点、相应的参考与环境条件以及各步观测噪声。

$$
J_\pi(\theta)=\mathbb E\!\left[
\sum_{t=0}^{H-1}\gamma^t S_t\,\hat r_{t+1}
+\gamma^H S_H V_\psi(\hat x_H,g_H,\xi)
\right].
$$

更新 Actor 时，奖励计算提供跟踪误差与动作代价的导数，世界模型提供下一状态对当前状态、动作的导数，Critic 提供末端价值对输入的导数。沿轨迹把这些导数传回 Actor，得到 $\nabla_\theta L_\pi$。**本次只更新 $\theta$。世界模型参数 $\phi$ 和 Critic 参数 $\psi$ 固定，两者对输入的导数仍参与计算。**

<details class="kt-derivation" id="supermimic-actor-gradient">
<summary>动作与末端价值的梯度路径</summary>

若动作维数为 $m$、物理状态维数为 $n$，则动力学给出的 $\partial\hat x_{t+1}/\partial a_t^\pi$ 是 $n\times m$ 的雅可比矩阵。Critic 的输出是标量，因而 $\nabla_{\hat x_H}V_\psi$ 是 $n$ 维向量。例如，沿末步动作改变末端物理状态这一条路径，价值对动作的梯度贡献为

$$
\left(\frac{\partial\hat x_H}{\partial a_{H-1}^\pi}\right)^\top
\nabla_{\hat x_H}V_\psi .
$$

对更早的动作，还要继续经过后续的动力学和策略。例如 $a_t^\pi$ 可以通过 $\hat x_{t+1}$ 改变下一次观测，也可以直接作为“上一条指令”进入下一次观测。这两条路径都影响 $a_{t+1}^\pi$。自动微分沿实际计算图累加各步奖励、存活权重和末端价值的贡献，再通过策略对 $\theta$ 的导数更新 Actor。

</details>

<details class="kt-derivation" id="supermimic-survival-return">
<summary>终止概率与回报</summary>

第一步奖励的权重为 $S_0=1$。若第一步结束时的终止概率为 $\hat d_1$，第二步奖励的权重便是 $S_1=1-\hat d_1$。继续展开得到 $S_H=\prod_{k=1}^{H}(1-\hat d_k)$，它决定了末端价值在整段回报中的权重。按照论文的可微目标，当动作改变预测的终止概率时，也会改变后续奖励的权重。

</details>

### 3.3 Critic 学习

Actor 用 $V_\psi$ 补足第 $H$ 步以后的回报。训练这个价值估计时，复用刚才由 Actor 和世界模型生成的轨迹。轨迹上的状态 $\hat x_t$、奖励 $\hat r_{t+1}$ 和终止概率 $\hat d_{t+1}$ 此时都已算出。

与 [SHAC](08_shac.md#shac-lambda-return) 的多步回报相比，每一步的后续收益还要乘以预测的继续概率。先记录 Critic 在每一步的预测 $v_t=V_\psi(\hat x_t,g_t,\xi)$。把末端预测作为起点 $G_H^\lambda=v_H$，再从 $t=H-1$ 倒推到 $0$。

$$
G_t^\lambda=\hat r_{t+1}+\gamma(1-\hat d_{t+1})
\big[(1-\lambda)v_{t+1}+\lambda G_{t+1}^\lambda\big].
$$

$G_t^\lambda$ 是时刻 $t$ 的回报目标。括号中，$v_{t+1}$ 是 Critic 在下一步的估计，$G_{t+1}^\lambda$ 已经纳入了再往后的轨迹奖励，$\lambda$ 决定二者的权重。最后一步两者都等于 $v_H$，所以从倒数第二步开始，更远的奖励才通过递推进入目标。

一条轨迹的目标只计算一次。固定轨迹和全部 $G_t^\lambda$，再调整 $\psi$，让 Critic 对各步模型状态的预测接近这些目标。

$$
L_V(\psi)=\frac12\,\mathbb E_t\!\left[
\big(V_\psi(\hat x_t,g_t,\xi)-G_t^\lambda\big)^2\right].
$$

这里的平均取自一批模型轨迹的各个训练时刻。该回报目标也可用广义优势估计 GAE 计算。

<details class="kt-derivation" id="supermimic-gae-return">
<summary>回报目标与广义优势估计</summary>

用固定的价值预测 $v_t$ 构造一步 TD 残差，再定义 $\hat A_t=G_t^\lambda-v_t$。

$$
\delta_t=\hat r_{t+1}+\gamma(1-\hat d_{t+1})v_{t+1}-v_t .
$$

在回报递推两侧减去 $v_t$，并将 $G_{t+1}^\lambda-v_{t+1}$ 替换为 $\hat A_{t+1}$，得到

$$
\hat A_H=0,\qquad
\hat A_t=\delta_t+\gamma\lambda(1-\hat d_{t+1})\hat A_{t+1},
\qquad G_t^\lambda=v_t+\hat A_t .
$$

SuperMimic 用这个量构造 Critic 的监督目标。Actor 所用的梯度来自上一节的可微轨迹回报。

</details>

<details class="kt-derivation" id="supermimic-survival-example">
<summary>起跳片段的存活权重</summary>

将起跳片段缩短为两步，沿用 [SHAC 算例](08_shac.md#shac-two-step-target)中的奖励 $0,1$、价值 $v_1=v_2=2$、$\gamma=0.9$ 和 $\lambda=0.5$。只将第一步结束时的终止概率改为 $0.2$，第二步的终止概率仍为零。以下数值用于演示权重计算。

第一步已执行，奖励权重仍为 $S_0=1$。只有 $80\%$ 的权重延续到第二步和末端，故 $S_1=S_2=0.8$。这条轨迹对 Actor 的回报为

$$
0+0.9\times0.8\times1+0.9^2\times0.8\times2=2.016 .
$$

从第二步起点看，已知片段持续到了这里，因此 $G_1^\lambda=1+0.9\times2=2.8$。再向前倒推，起点标签为 $G_0^\lambda=0.9\times0.8(0.5\times2+0.5\times2.8)=1.728$。若第一步确定终止，两者都只保留第一步奖励。

</details>

## 4. 实现与应用

### 4.1 训练闭环

1. **采集仿真数据。** 当前 Actor 跟踪参考运动。仿真器执行加过探索噪声的指令，把状态转移、实际指令和对应环境条件写入经验库。
2. **更新世界模型。** 从库中抽取连续的 8 步窗口。模型沿记录动作向前预测，用同一窗口的仿真状态监督各步输出，更新 $\phi$。
3. **生成策略轨迹。** 从库中抽取起点，使用更新后的世界模型，让当前 Actor 连续选择 32 次动作。保存各步预测状态、奖励、终止概率以及末端价值。
4. **更新 Actor。** 对这段轨迹的折扣回报反向求导，更新 $\theta$。回报对动作的导数在世界模型中计算。
5. **更新 Critic。** 取同一段轨迹的数值，从末端倒推各步回报目标，固定目标后更新 $\psi$。下一轮由更新后的 Actor 回到仿真器采样，经验库开始覆盖它新访问的状态。

<details class="kt-derivation" id="supermimic-gradient-boundaries">
<summary>官方实现的梯度边界</summary>

`wm_learner.py` 读取仿真窗口，拟合世界模型。`policy_learner.py` 在 Actor 展开期间保留奖励和末端价值对输入的计算图，同时保存一份与计算图分离的轨迹。`learner_utils.py` 在这批轨迹上倒推 GAE 回报。Critic 拟合时读取固定目标，梯度只更新价值网络。

</details>

### 4.2 无人机迁移分析

以无人机轨迹跟踪为例，参考位置与速度可作为 $g_t$，部署时可获得的惯性测量与状态估计构成 Actor 观测。仿真器记录施加的控制指令，以及姿态、速度、角速度等随后的状态变化，用来监督世界模型。拟合后，策略在模型中重新给出指令，用预测的跟踪回报更新 Actor。迁移到具体机型时，可按[世界模型训练与验证](../../03_engineering-practice/04_world-model-training.md#world-model-two-step)的方法，在独立仿真轨迹上检验模型的短时预测和策略的跟踪效果。

### 4.3 运动技能与下游指令

同一个机器人既可以按参考片段起步，也可以按速度指令起步。SuperMimic 为两种输入分别训练编码器，把目标映射为技能变量 $z_t$。一个共享解码器结合 $z_t$ 和自身观测历史 $\hat o_t$，输出关节指令。

$$
z_t^{\mathrm{ref}}=E_{\mathrm{ref}}(g_t),\qquad
z_t^{\mathrm{vel}}=E_{\mathrm{vel}}(c_t,\hat o_t),\qquad
a_t^\pi=D(\hat o_t,z_t).
$$

这里 $c_t$ 是速度指令。运动跟踪时使用 $z_t^{\mathrm{ref}}$，速度控制时使用 $z_t^{\mathrm{vel}}$。两种接口共用世界模型，各自有对应的 Critic。

论文比较了两种训练速度编码器的信号。蒸馏从参考运动提取速度指令，用跟踪奖励评价能否复现原运动。强化学习直接用速度跟踪奖励评价指令执行效果。两者的下游回报梯度都穿过解码器传给速度编码器，解码器权重由运动跟踪目标更新。

## 5. 分析与总结

**状态预测误差**回答模型能否重现已执行的运动。检验时，从留出的仿真片段取相同起点和记录动作，比较各步预测与记录，观察误差是否随展开长度增大。

**策略的仿真回报**回答模型内学到的动作调整能否改善跟踪。评估时，让更新前后的 Actor 在相同参考运动与环境条件下分别控制仿真机器人，比较跟踪回报。若模型预测回报提高而仿真跟踪没有改善，可从同一状态对动作施加一个小扰动，比较模型和仿真器的下一状态变化。即使模型对原动作的预测很准，它对动作变化的响应也可能有偏差，而 Actor 的梯度恰好依赖这个响应。

<details class="kt-derivation" id="supermimic-training-stages">
<summary>运动控制的训练阶段</summary>

[原论文表 1](https://arxiv.org/pdf/2610.28480#page=3)按运动模仿、技能表示和下游控制比较不同方法。运动数据提供参考片段，后三个环节分别回答怎样跟踪、怎样共享技能、怎样接受新指令。

| 方法 | 运动模仿 | 技能表示 | 下游控制 |
|---|---|---|---|
| NPMP | 用 SVG(0) 训练专家 | 对专家轨迹做行为克隆 | 用 SVG(0) 训练任务策略 |
| PULSE | 用 PPO 训练跟踪策略 | 通过 DAgger 聚合学生访问状态上的标签 | 用 PPO 训练任务策略 |
| SuperMimic | 在世界模型中优化跟踪回报 | 联合学习目标编码器与共享解码器 | 用参考跟踪信号或任务奖励训练新接口 |

这些阶段描述的是能力分工。SuperMimic 的运动跟踪和下游接口可以在同一轮训练中更新。世界模型、Actor 和 Critic 则是一次更新中按各自损失优化的三个模块。

</details>

## 6. 关联与参考

| 方法 | 与 SuperMimic 的联系 |
|---|---|
| [SuperTrack](https://doi.org/10.1145/3478513.3480527) | 从仿真转移学习可微动力学，再沿预测轨迹最小化动作捕捉跟踪误差。SuperMimic 将这一路线用于多段参考运动，并用 Critic 估计短轨迹之后的回报。 |
| [SHAC](08_shac.md) | 都优化短片段奖励与末端价值。SHAC 通过可微仿真器求导，SuperMimic 通过学习到的动力学模型求导。 |
| [PPO](../02_model-free-rl/03_ppo.md) | PPO 用优势估计加权策略概率比。SuperMimic 通过模型轨迹优化 Actor，并用 GAE 回报拟合 Critic。 |

可微动力学的链式求导见[可微模型与策略梯度](07_differentiable-policy-optimization.md)。模型生成轨迹的其他用法见 [MBPO](03_mbpo.md) 与 [Dreamer](09_dreamer.md)。

- 专家动作和参考运动的区别见[模仿学习](../../05_imitation-and-skill-learning/01_imitation-learning.md)。不同指令如何共用控制器见[运动技能表示与迁移](../../05_imitation-and-skill-learning/02_skill-representation.md)与[原论文附录 B](https://arxiv.org/pdf/2610.28480#page=14)。
- 世界模型监督损失、Actor 目标与 Critic 回报递推分别见式 1、式 2 和式 3。[原论文 §3.2–3.3](https://arxiv.org/pdf/2610.28480#page=5)
- 仿真采样、模型拟合和策略更新的顺序见算法 A.1。[原论文附录 D](https://arxiv.org/pdf/2610.28480#page=15)
- 参考运动、仿真轨迹与模型预测的并排演示见[官方项目](https://supermimic.github.io/)。三个训练模块的代码见[官方实现](https://github.com/HybridRobotics/supermimic/tree/7e94b073940b7a19b9a82ff01e191cfb35c4ba91)。
