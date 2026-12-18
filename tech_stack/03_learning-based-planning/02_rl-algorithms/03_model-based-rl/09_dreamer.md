# Dreamer：潜在世界模型与行为学习

## 1. 概述

从一段实测观测出发，若 Actor 改选了动作，记录中下一帧就不再对应这个动作。Dreamer 用环境中记录的观测、动作和奖励学习世界模型，用它推演另一种选择。在模型内，Actor 可以从同一段历史出发，尝试新的动作。模型预测这些动作带来的奖励，Critic 估计更远的回报。Dreamer V1 沿这条预测轨迹反向传播，训练 Actor。

## 2. 基础与定义

### 2.1 循环状态空间模型

环境执行 $a_{t-1}$ 后返回观测 $o_t$ 和奖励 $r_t$。世界模型根据这段历史推断潜在状态 $x_t=(h_t,z_t)$。其中 $h_t$ 是循环网络的记忆，$z_t$ 是随机变量。

$$
h_t=F_\phi(h_{t-1},z_{t-1},a_{t-1}).
$$

只根据记忆预测 $z_t$，得到先验 $p_t=p_\phi(z_t\mid h_t)$。读入本步观测后，得到后验 $q_t=q_\phi(z_t\mid h_t,o_t)$。与环境交互时，从后验得到当前状态。向未来展开时，从先验生成下一状态。

## 3. 核心原理

### 3.1 世界模型目标

未来缺少真实观测，预测时只能使用先验。为让先验也能保留与决策有关的信息，训练时用经验库里的动作推进模型，从后验采样 $z_t$，再从 $x_t$ 预测观测和奖励。世界模型的损失为

$$
L_M(\phi)=\mathbb E\sum_t\left[
-\log p_\phi(o_t\mid x_t)-\log p_\phi(r_t\mid x_t)
+\beta D_{\mathrm{KL}}(q_t\Vert p_t)
\right].
$$

期望覆盖抽取的经验片段与后验采样。前两项用实际观测和奖励监督预测。KL 项促使先验逼近读入当前观测后的后验，$\beta$ 控制这一项的权重。

<details class="kt-derivation" id="dreamer-gaussian-kl">
<summary>先验与后验的 KL 散度</summary>

V1 使用对角高斯分布。记 $q_t,p_t$ 各维的均值和标准差分别为 $\mu_{q,i},\sigma_{q,i}$ 与 $\mu_{p,i},\sigma_{p,i}$，则

$$
D_{\mathrm{KL}}(q_t\Vert p_t)=\tfrac12\sum_i\left[
\log\frac{\sigma_{p,i}^2}{\sigma_{q,i}^2}
+\frac{\sigma_{q,i}^2+(\mu_{q,i}-\mu_{p,i})^2}{\sigma_{p,i}^2}-1
\right].
$$

上式来自 $\mathbb E_q[\log q-\log p]$。逐维代入高斯对数密度，用 $\mathbb E_q[(z_i-\mu_{p,i})^2]=\sigma_{q,i}^2+(\mu_{q,i}-\mu_{p,i})^2$ 展开平方项。官方实现给批次平均 KL 设置下限，低于阈值时停止这一项的梯度。

</details>

### 3.2 想象回报

取经验片段的后验状态作为起点 $\hat x_0$。Actor 生成新动作 $\hat a_0$，世界模型按先验生成 $\hat x_1$，奖励网络给出预测 $\hat r_1$。重复这一过程，得到 $H$ 个未来状态。

按 [V1 实现](https://github.com/danijar/dreamer/blob/master/dreamer.py)的编号，$\hat r_j$ 是到达 $\hat x_j$ 时的奖励，$V_\psi(\hat x_j)$ 估计从这一帧起的折扣回报。取 $G_H^\lambda=V_\psi(\hat x_H)$，从 $H-1$ 向 $1$ 倒推

$$
G_j^\lambda=\hat r_j+\gamma_j\big[(1-\lambda)V_\psi(\hat x_{j+1})+\lambda G_{j+1}^\lambda\big].
$$

这里把到达帧的奖励与该帧的价值放在同一下标。与 [SHAC 的回报递推](08_shac.md#shac-lambda-return)对照时，SHAC 从动作前的状态开始计值，此处则把 $\hat r_1$ 计入 $\hat x_1$ 的目标。$\gamma_j$ 为该步折扣。$\lambda$ 越大，当前回报采用的后续预测奖励越多。

### 3.3 Actor 与 Critic

Actor 最大化想象回报，Critic 拟合相同回报。令 $w_1=1$、$w_{j+1}=w_j\gamma_j$，两者的损失为

$$
L_\pi(\theta)=-\mathbb E\sum_{j=1}^{H-1}w_jG_j^\lambda,\qquad
L_V(\psi)=\tfrac12\mathbb E\sum_{j=1}^{H-1}w_j
\big(V_\psi(\hat x_j)-\operatorname{sg}(G_j^\lambda)\big)^2 .
$$

训练 Actor 时，固定世界模型与 Critic 的参数，沿奖励、价值和状态转移对动作求导。训练 Critic 时，固定想象状态和回报标签，只更新价值预测。$\operatorname{sg}$ 表示停止梯度，两个损失都将外层权重 $w_j$ 视为常量。

<details class="kt-derivation" id="dreamer-actor-critic-gradients">
<summary>预测奖励到动作的梯度</summary>

V1 对连续动作和潜在转移采用可重参数化采样。固定起点和采样噪声，第一个想象奖励通过第一步动作传回策略参数。

$$
\nabla_\theta\hat r_1
=\left(\frac{\partial\hat a_0}{\partial\theta}\right)^\top
 \left(\frac{\partial\hat x_1}{\partial\hat a_0}\right)^\top
 \nabla_{\hat x_1}\hat r_1 .
$$

三项导数分别来自 Actor、潜在动力学和奖励网络。价值项的末项导数来自 Critic。V1 实现将每一步送入 Actor 的状态特征视为常量，并保留动作经过模型影响后续状态的求导路径。

</details>

## 4. 实现与应用

1. 用当前观测更新后验状态，由 Actor 选动作。将环境返回的新观测和奖励连同动作存入经验库。
2. 抽取连续片段，沿记录动作推断后验，用观测、奖励和 KL 损失训练世界模型。
3. 以这些后验状态为起点，在模型中采样新轨迹，倒推回报并更新 Actor 和 Critic。回到环境后，用更新的 Actor 继续采样。

例如设想象长度为 3，生成 $\hat x_1,\hat x_2,\hat x_3$。前两帧分别获得 $0,1$，后两帧的价值预测均为 2。取 $\gamma_j=0.9,\lambda=0.5$，可以用下面的结果检查数组切片。

<details class="kt-derivation" id="dreamer-frame-index">
<summary>想象轨迹与训练索引</summary>

最后一帧仅提供自举值 $G_3^\lambda=2$。第二帧和第一帧的标签分别为

$$
G_2^\lambda=1+0.9\times2=2.8,\qquad
G_1^\lambda=0+0.9(0.5\times2+0.5\times2.8)=2.16.
$$

因此价值网络的两个训练输入是 $\hat x_1,\hat x_2$，权重分别为 $1,0.9$。Actor 对应的加权回报和为 $2.16+0.9\times2.8=4.68$。V1 代码用均值汇总，单条等长轨迹的这两项共给出损失 $-2.34$。

</details>

## 5. 分析与总结

| 版本 | 潜在状态 | Actor 的更新 |
|---|---|---|
| V1 | 连续高斯变量 | 在连续控制中，沿想象回报对动作求导 |
| V2 | 多组离散类别变量 | 连续控制使用路径梯度，Atari 使用 REINFORCE |
| V3 | 多组离散类别变量 | 用归一化优势加权动作的对数概率，并加入熵正则 |

## 6. 关联与参考

- 世界模型和想象回报见 [Dreamer V1 论文](https://openreview.net/forum?id=S1lOTC4tDS)与[官方实现](https://github.com/danijar/dreamer/blob/master/dreamer.py)。
- 离散潜在状态和策略更新见 [Dreamer V2 论文](https://openreview.net/forum?id=0oabwyZbOu)与 [Dreamer V3 论文](https://www.nature.com/articles/s41586-025-08744-2)。
- 利用潜在状态在线规划，见 [TD-MPC](05_td-mpc.md)。路径梯度的一般形式见[可微模型与策略梯度](07_differentiable-policy-optimization.md)。
