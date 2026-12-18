# Model-Based RL 基础

## 1. 概述

同一状态下有两种选择。甲要等两步才有收益，乙立即给出奖励。环境只返回实际执行的结果，另外一种选择的后果从哪里来？基于模型的强化学习用环境模型预测候选动作的后果。预测可以作为额外的学习样本，可以帮助规划器选择当前动作，也可以用来计算策略梯度。

## 2. 基础与定义

### 2.1 环境与模型

在状态 $s_t$ 执行动作 $a_t$ 后，环境给出下一状态 $s_{t+1}$、奖励 $r_{t+1}$ 和终止标记 $d_{t+1}$。这是一条已知的交互记录。模型从同一状态出发，可以为其他候选动作预测结果。

动力学模型描述给定状态和动作时，下一状态如何变化。它可以由已知方程给出，也可以用交互记录拟合。奖励由任务函数计算，或以记录中的奖励为标签学习。

### 2.2 状态表示

状态可观测时，模型可以直接预测下一状态。只有部分观测时，可将观测与动作历史编码成潜在状态 $z_t$。训练目标决定它需要保留什么信息。Dreamer 用它预测观测和奖励，MuZero 用它预测奖励、价值与动作分布。

## 3. 核心原理

### 3.1 模型在决策中的作用

| 用途 | 预测如何影响决策 | 代表方法 |
|---|---|---|
| 生成经验 | 将模型产生的转移作为训练样本，更新动作价值或策略 | [Dyna](02_dyna.md)、[MBPO](03_mbpo.md) |
| 在线规划 | 在模型中比较候选动作或动作序列，根据预测回报选择当前动作 | [PETS](04_pets.md)、[TD-MPC](05_td-mpc.md)、[MuZero](06_muzero.md) |
| 计算策略梯度 | 在模型中执行当前策略，将回报对动作的导数传回策略参数 | [SHAC](08_shac.md)、[初代 Dreamer](09_dreamer.md)、[SuperMimic](10_supermimic.md) |

### 3.2 模型学习

比较甲和乙时，需要给出每个动作下下一状态的条件分布。若转移规律未知，就从环境经验库 $\mathcal D$ 估计这个分布，记作 $p_\phi(s^\prime\mid s,a)$。输入是记录中的状态与动作，监督信号是实际到达的下一状态 $s'$。让记录中实际出现的结果获得较高的对数似然，等价于最小化以下损失来估计模型参数 $\phi$

$$
L_M(\phi)=-\mathbb E_{(s,a,s')\sim\mathcal D}\log p_\phi(s'\mid s,a).
$$

期望按经验库中的记录取平均。若采集策略在这个状态只试过甲，模型对乙的推断就依赖从别处学到的规律。可用多个模型对同一输入的预测分歧估计这种不确定性。

<details class="kt-derivation" id="model-ensemble-uncertainty">
<summary>多个模型的预测方差分解</summary>

对同一输入，第 $b$ 个模型给出均值 $\mu_b$ 和协方差 $\Sigma_b$。等权混合各模型的预测分布，由全协方差公式得

$$
\operatorname{Cov}(s'\mid s,a)
=\mathbb E_b[\Sigma_b]+\operatorname{Cov}_b(\mu_b).
$$

令 $\bar\mu=\mathbb E_b\mu_b$，将 $s'-\bar\mu$ 拆成 $(s'-\mu_b)+(\mu_b-\bar\mu)$。给定模型 $b$ 后，前一项均值为零，展开外积取期望时交叉项消失。剩下两项分别是模型内的平均协方差与模型间的均值分歧。[PETS](04_pets.md#pets-trajectory-sampling) 用轨迹采样把两类波动传到回报。

</details>

### 3.3 模型展开与回报

一步预测给出下一状态，还要将它转为可以比较的长期收益。令 $\hat s_0=s_0$ 为当前状态，沿给定动作序列将每一步预测的下一状态作为后一步的输入。展开 $H$ 步得到奖励序列 $\hat r_1,\ldots,\hat r_H$。若以价值函数 $V$ 估计窗口之后的回报，轨迹得分为

$$
\hat G_H=\sum_{t=0}^{H-1}\gamma^t\hat r_{t+1}+\gamma^H V(\hat s_H).
$$

$\gamma$ 为折扣因子。延长窗口会将更多后果纳入直接预测，也会让早期的状态误差传得更远。若轨迹提前终止，回报累加到终止转移，末端价值取零。随机动力学下，这个式子给出一条样本轨迹的回报。比较期望回报时，可对同一动作序列重复采样并取平均。

以两步确定性预测为例。甲的两步奖励为 $0,1$，乙为 $0.4,1$。若末端仍有收益，甲可能反超。让两者的末端估值分别为 $2,1$，取 $\gamma=0.9$，总得分便是 $2.52$ 与 $2.11$。

<details class="kt-derivation" id="model-two-step-return">
<summary>两步回报与排序</summary>

将[贝尔曼递推](../01_rl-foundations/01_reinforcement-learning-foundations.md#rl-bellman-derivation)中的后续回报展开一次，在第二步后接入价值估计。对示例中的两条轨迹有

$$
\begin{aligned}
\hat G_2(\text{甲})&=0+0.9(1+0.9\times2)=2.52,\\
\hat G_2(\text{乙})&=0.4+0.9(1+0.9\times1)=2.11.
\end{aligned}
$$

若只统计两步奖励，乙领先 $0.4$。因此甲取胜需要末端估值之差大于 $0.4/0.9^2\approx0.494$。靠近这个界限时，小幅估值误差就可能改变决策。

</details>

<details class="kt-derivation" id="model-rollout-error">
<summary>多步预测误差</summary>

从同一起点执行相同动作序列。设真实转移 $f$ 对状态的 Lipschitz 常数为 $L$，在轨迹经过的区域内，模型 $\hat f$ 的单步误差至多为 $\varepsilon$。记 $e_t=\|\hat s_t-s_t\|$。在两种转移之间加减 $f(\hat s_t,a_t)$，得到

$$
\begin{aligned}
e_{t+1}
&\le\|\hat f(\hat s_t,a_t)-f(\hat s_t,a_t)\|\\
&\quad+\|f(\hat s_t,a_t)-f(s_t,a_t)\|\\
&\le\varepsilon+Le_t .
\end{aligned}
$$

由共同起点逐步代入可得

$$
e_H\le\varepsilon\sum_{j=0}^{H-1}L^j,\qquad e_0=0.
$$

</details>

## 4. 实现与应用

使用学习模型时，先在环境中采集转移，用实际执行的动作及其结果拟合模型。随后用模型做规划或训练策略，将选出的动作交给环境执行。在两步示例中，若选择甲，就先执行甲的第一个动作。用实测状态替换预测状态后重新规划，第二步可能改选别的动作。将这次实际转移存入经验库，供[模型训练与验证](../../03_engineering-practice/04_world-model-training.md)使用。

## 5. 分析与总结

单步误差衡量模型能否复现已记录的转移。评价决策质量时，可以比较候选动作的预测排序与实际回报排序。对于用模型训练的策略，可以在相同交互预算下比较更新前后的环境回报。

## 6. 关联与参考

- [可微模型与策略梯度](07_differentiable-policy-optimization.md)
- Chua 等，2018。[PETS 原论文](https://proceedings.neurips.cc/paper_files/paper/2018/hash/3de568f8597b94bda53149c7d7f5958c-Abstract.html)
- Janner 等，2019。[MBPO 原论文](https://proceedings.neurips.cc/paper_files/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)
