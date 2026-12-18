# SHAC：短时域 Actor-Critic

## 1. 概述

一个动作的收益可能在很久以后才出现。从回合结束一直反传到第一个动作，需要保留很长的计算图。SHAC 在可微仿真器中分段训练 Actor。Actor 连续执行几步，获得一段奖励。Critic 估计从片段末状态出发还能得到多少回报。两部分相加，便能计算片段内每个动作如何影响长期回报。

## 2. 基础与定义

### 2.1 网络结构

从仿真器的当前状态 $s_0$ 出发，Actor 根据观测 $o_t$ 和采样噪声 $\epsilon_t$ 生成动作。仿真器给出下一状态和这次转移的奖励。

$$
a_t=\pi_\theta(o_t,\epsilon_t),\qquad
s_{t+1}=f(s_t,a_t),\qquad
r_{t+1}=r(s_t,a_t,s_{t+1}).
$$

$V_\psi$ 是待训练的 Critic。算法另存一份缓慢更新的副本 $V_{\bar\psi}$，用于估计末端价值和构造 Critic 的训练目标。

### 2.2 轨迹边界

设 $H$ 为每次反向传播的最大步数，一段轨迹实际走了 $m\le H$ 步。任务在 $s_m$ 终止时，末端价值 $v_m=0$。任务仍在继续时，取 $v_m=V_{\bar\psi}(s_m)$。若环境因外部时间限制而重置，使用重置前的末状态估值。

## 3. 核心原理

### 3.1 Actor 目标

设 $\gamma$ 为折扣因子，Actor 最大化片段内的奖励与末端价值构成的折扣回报

$$
J_{\mathrm{seg}}(\theta)=\sum_{t=0}^{m-1}\gamma^t r_{t+1}+\gamma^m v_m .
$$

这是[可微模型的短时域回报](07_differentiable-policy-optimization.md#pathwise-two-step)。这里的奖励还显式依赖下一状态 $s_{t+1}$，求导时要保留动作通过仿真器影响这一状态的路径。训练时汇总各片段回报，取负值作为损失。奖励函数给出即时奖励对动作和状态的导数，仿真器给出状态转移的导数，目标 Critic 给出末端价值对状态的导数。沿生成轨迹的计算图反向传播，更新 Actor 参数 $\theta$。

<details class="kt-derivation" id="shac-terminal-gradient">
<summary>末端价值的梯度</summary>

对任务仍在继续的片段，固定 $s_0$、采样噪声和目标 Critic 参数，可得

$$
\nabla_\theta J_{\mathrm{seg}}=
\sum_{t=0}^{m-1}\gamma^t\nabla_\theta r_{t+1}
+\gamma^m
\left(\frac{\partial s_m}{\partial\theta}\right)^\top
\nabla_{s_m}V_{\bar\psi}(s_m).
$$

最后一项将末端价值的变化沿轨迹传回策略。真正终止时，这一项为零。

</details>

### 3.2 Critic 目标

要用 $V_{\bar\psi}$ 补足片段末端，先要学会从任意中间状态估计未来回报。一步后就接入估值可以缩短采样范围，多走几步则能用实际奖励替代一部分估值。对片段内每个状态，用后续奖励和目标 Critic 构造 $\lambda$ 回报。令 $G_m^\lambda=v_m$，并记中间状态的价值为 $v_j=V_{\bar\psi}(s_j)$。参数 $\lambda$ 调节相邻价值估计与后续回报的权重。从后向前递推

$$
G_t^\lambda=r_{t+1}+\gamma\big[(1-\lambda)v_{t+1}+\lambda G_{t+1}^\lambda\big].
$$

将 $G_t^\lambda$ 固定为标签，最小化价值预测误差

$$
L_V(\psi)=\tfrac12\mathbb E_t\big[(V_\psi(s_t)-G_t^\lambda)^2\big].
$$

<details class="kt-derivation" id="shac-lambda-return">
<summary>多步回报的权重</summary>

从 $t$ 到片段末端还剩 $N=m-t$ 步。第 $n$ 步接入价值估计，得到

$$
G_t^{(n)}=\sum_{j=0}^{n-1}\gamma^j r_{t+j+1}+\gamma^n v_{t+n}.
$$

递推展开一次后，一步回报的系数为 $1-\lambda$，余下权重 $\lambda$ 传到下一步。继续展开，每多走一步便多乘一个 $\lambda$。到达末端时 $G_m^\lambda=v_m$，剩余权重全部交给最长回报。

$$
G_t^\lambda=(1-\lambda)\sum_{n=1}^{N-1}\lambda^{n-1}G_t^{(n)}
             +\lambda^{N-1}G_t^{(N)} .
$$

</details>

## 4. 实现与应用

1. 从各环境的当前状态展开 $H$ 步。遇到回合边界时，结算对应片段，再从重置状态采样。
2. 汇总本批片段的奖励与末端价值，沿可微仿真更新一次 Actor。
3. 在同一批轨迹上倒推价值标签，拟合 Critic，再用其参数的滑动平均更新目标副本。下一批从当前环境状态重新建立计算图。

同一段轨迹给 Actor 和 Critic 的数值可能不同。取[两步示例](01_model-based-rl-foundations.md#model-two-step-return)中的甲，假定相同奖励由仿真器给出，末端仍可继续。Actor 优化的片段回报是 $2.52$。若第一步后的估值为 $2$，且 $\lambda=0.5$，起点 Critic 的标签就是 $2.16$。

<details class="kt-derivation" id="shac-two-step-target">
<summary>片段回报与价值标签</summary>

取 $r_1=0,r_2=1,v_1=v_2=2,\gamma=0.9$。向前累加片段奖励并接上末端价值，得 $J_{\rm seg}=0+0.9+0.9^2\times2=2.52$。反向递推则得到

$$
G_1^\lambda=1+0.9\times2=2.8,\qquad
G_0^\lambda=0.9(0.5\times2+0.5\times2.8)=2.16.
$$

起点标签是一步回报 $1.8$ 与两步回报 $2.52$ 的平均。只将末步改为真正终止，令 $v_2=0$，此时 $J_{\rm seg}=0.9$，而 $G_0^\lambda=1.35$。

</details>

## 5. 分析与总结

展开长度决定了策略梯度的来源。缩短片段会缩短动力学导数的连乘，也使更新更依赖末端价值梯度。延长片段后，更多动作后果由片段内的奖励直接评价。

## 6. 关联与参考

- 片段目标与训练顺序见 [SHAC 原论文](https://openreview.net/forum?id=ZSKRQMvttc)和 [DiffRL 官方实现](https://github.com/NVlabs/DiffRL/blob/main/algorithms/shac.py)。
- 策略梯度的链式求导见[可微模型与策略梯度](07_differentiable-policy-optimization.md)。在学习到的动力学模型中使用短轨迹更新策略，见 [SuperMimic](10_supermimic.md)。
