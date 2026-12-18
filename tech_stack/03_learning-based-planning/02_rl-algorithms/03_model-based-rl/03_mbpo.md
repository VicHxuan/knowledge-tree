# MBPO：短模型展开与策略优化

## 1. 概述

[Dyna-Q](02_dyna.md#dyna-backup-example) 能重放已试过的动作。连续控制中，策略更新后可能在原状态给出一个从未试过的动作。MBPO 用学到的动力学模型预测它的后果，为 SAC 补充训练数据。从环境访问过的状态出发，当前策略选动作，模型预测执行结果。短轨迹中的每一步都可以用来学习动作价值，改进策略。部署时由策略直接选动作。

## 2. 基础与定义

### 2.1 模型与网络

**环境经验库**保存智能体在环境中执行动作后观测到的转移。**模型经验库**保存当前策略选动作、由动力学模型预测结果得到的转移。两种记录都写作 $(s,a,r,s',d)$，其中 $r$ 是奖励，$d$ 是任务终止标志。

| 模块 | 输入与输出 | 训练依据 |
|---|---|---|
| 概率动力学模型 $p_\phi$ | 状态和动作 → 状态增量与奖励的分布 | 环境记录中的状态增量和奖励 |
| 两个 Critic $Q_{\psi_i}$ | 状态和动作 → 软动作价值 | 由环境转移和模型转移构造的一步价值目标 |
| Actor $\pi_\theta$ | 状态 → 动作分布 | Critic 对当前动作的评分与策略熵 |

### 2.2 展开起点

训练模型时，记录中的动作 $a$ 与当时观测到的 $r,s'$ 配对。生成短轨迹时，从记录取出状态 $s$，由当前 Actor 重新采样动作，模型预测该动作的后果。

## 3. 核心原理

### 3.1 策略与价值损失

每条合成记录都要能代入 [SAC 的软价值目标](../02_model-free-rl/06_sac.md#sac-value-variants)。训练 Critic 时，按设定比例从环境经验库抽取真实转移，从模型经验库抽取预测转移，合成一个训练批次。对其中每条转移 $(s,a,r,s',d)$，$a$ 是记录中的动作。计算价值目标 $y$ 时，当前 Actor 根据这条转移的下一状态 $s'$ 重新采样动作 $a'\sim\pi_\theta(\cdot\mid s')$。

记 $\gamma$ 为折扣因子，$\alpha$ 为熵温度，$Q_{\bar\psi_i}$ 为缓慢更新的目标 Critic。用一次 $a^\prime$ 采样估计下一步的软价值，将奖励缩放系数取为 1。两个 Critic 分别拟合一步目标 $y$，更新时将它视为常量

$$
\begin{aligned}
y &= r+\gamma(1-d)\left[\min_i Q_{\bar\psi_i}(s',a')-\alpha\log\pi_\theta(a'\mid s')\right],\\
L_{Q_i} &= \tfrac12\mathbb E\!\left[(Q_{\psi_i}(s,a)-y)^2\right].
\end{aligned}
$$

更新 Actor 时，在批次中的状态 $s$ 重新生成动作 $a_\theta\sim\pi_\theta(\cdot\mid s)$。以下损失鼓励高价值动作，同时保留策略熵

$$
L_\pi=\mathbb E\!\left[\alpha\log\pi_\theta(a_\theta\mid s)-\min_i Q_{\psi_i}(s,a_\theta)\right].
$$

<details class="kt-derivation" id="mbpo-gradient-path">
<summary>动作价值对策略的梯度</summary>

连续动作可写为 $a_\theta=g_\theta(s,\epsilon)$，其中 $\epsilon$ 是采样噪声。固定状态与 Critic 参数，记 $i^*$ 为取到较小价值的分支。在该分支可微处，损失中动作价值项的梯度为

$$
\nabla_\theta[-Q_{\psi_{i^*}}(s,a_\theta)]
=-\left(\frac{\partial a_\theta}{\partial\theta}\right)^{\!\top}
  \nabla_a Q_{\psi_{i^*}}(s,a_\theta).
$$

Critic 提供对动作的导数，Actor 提供动作对参数的导数。模型预测的奖励和下一状态通过价值目标 $y$ 影响 Critic。

</details>

### 3.2 多个动力学模型的训练

MBPO 从环境经验库中有放回地抽样，为每个动力学模型构造一份训练集。输入相同的状态和动作 $(s,a)$ 时，各模型都预测状态增量 $\Delta s=s'-s$ 和奖励 $r$ 的均值与方差。比较这些模型的预测，可以观察它们对同一动作后果的分歧。第 $b$ 个模型用对角高斯分布描述这些输出，在自己的训练集 $\mathcal D_b$ 上最小化负对数似然

$$
L_M(\phi_b)=-\mathbb E_{\mathcal D_b}\!\left[\log p_{\phi_b}(\Delta s,r\mid s,a)\right].
$$

原实现按验证集上的预测误差保留表现较好的模型。生成每一步转移时，从中随机选一个模型，从它的预测分布中抽取 $\widehat{\Delta s},\hat r$，得到 $\hat s'=s+\widehat{\Delta s}$。任务的终止规则给出 $d$。

### 3.3 短展开

[原论文算法 2](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html) 从环境记录分出短轨迹，一次展开最多走 $k$ 步。第一步以环境状态为输入，后续每一步都在预测状态上选动作，误差由此逐步累积。达到 $k$ 步时停止生成数据。若任务仍在继续，保留 $d=0$，Critic 从下一状态估计后续回报。

即使 $k=1$，一次合成转移仍能训练长期价值。假设模型给出零奖励和非终止的后继状态，后继软价值样本为 2，折扣为 $0.9$，则训练目标为 $1.8$。

<details class="kt-derivation" id="mbpo-one-step-target">
<summary>合成转移的价值目标</summary>

取一维状态 $s=3$。记录中的旧动作为 $0.1$，当前 Actor 改采 $a=0.4$。假设模型给出 $\widehat{\Delta s}=0.2$ 和 $\hat r=0$，则写入模型经验库的记录是 $(3,0.4,0,3.2,0)$。

训练时另在 $3.2$ 上采动作 $a'$。若两个目标网络给出 $1.8,2.1$，$\alpha=0.2$，且 $\log\pi_\theta(a'\mid3.2)=-1$，软价值样本为 $1.8-0.2(-1)=2$。于是 $y=0+0.9\times2=1.8$。若同一步确实触发任务终止，改用 $d=1$，目标降为零。

</details>

<details class="kt-derivation" id="mbpo-horizon-schedule">
<summary>展开长度调度</summary>

原实现可在训练轮次 $e_0$ 至 $e_1$ 之间，将展开长度从 $k_{\min}$ 线性增加到 $k_{\max}$。令 $u=\operatorname{clip}((e-e_0)/(e_1-e_0),0,1)$，则

$$
k(e)=\left\lfloor k_{\min}+u(k_{\max}-k_{\min})\right\rfloor.
$$

</details>

## 4. 实现与应用

1. 在环境中执行动作，将真实转移写入环境经验库。
2. 定期用环境经验库训练多个动力学模型，并从该库抽取一批状态作为展开起点。
3. 用当前策略和模型生成至多 $k$ 步的短轨迹，把每一步的预测转移写入模型经验库。
4. 从环境经验库和模型经验库按比例取样，用这一批转移更新 Critic 和 Actor，再缓慢更新目标网络。更新后的策略继续收集环境数据。

## 5. 分析与总结

短展开将起点限制在实际访问过的状态。新策略在这些状态下选择的动作仍可能缺少数据，预测偏差会通过 $y$ 影响动作评分。比较展开长度或模型样本比例时，在相同环境交互预算下观察策略回报，可衡量模型经验带来的收益。

## 6. 关联与参考

- [Dyna](02_dyna.md) · [SAC](../02_model-free-rl/06_sac.md) · [PETS](04_pets.md) · [可微模型与策略梯度](07_differentiable-policy-optimization.md)
- Janner 等. [When to Trust Your Model: Model-Based Policy Optimization](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)
- [官方训练代码](https://github.com/jannerm/mbpo/blob/master/mbpo/algorithms/mbpo.py) · [官方模型环境](https://github.com/jannerm/mbpo/blob/master/mbpo/models/fake_env.py)
