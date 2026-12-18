# 可微模型与策略梯度

## 1. 概述

在 [MBPO](03_mbpo.md#mbpo-gradient-path) 中，下一状态参与构造价值目标。若模型还给出下一状态对动作的导数，就能直接估计一个小的动作变化会让回报上升还是下降。在可微模型中，改变策略参数会依次改变动作、后续状态和回报。沿这条路径求导，就能得到策略的更新方向。

## 2. 基础与定义

### 2.1 模型与策略

先考虑确定性、沿轨迹可微的策略与动力学。以 $\theta$ 表示策略参数，$\phi$ 表示模型参数。从给定状态 $s_0$ 出发，Actor $\pi_\theta$ 选择动作，动力学 $f_\phi$ 预测下一状态

$$
\hat s_0=s_0,\qquad a_t=\pi_\theta(\hat s_t),\qquad
\hat s_{t+1}=f_\phi(\hat s_t,a_t).
$$

若动力学由数据学习，拟合它时使用环境记录的动作和下一状态。训练 Actor 时，从记录或初始分布取得起点，后续动作由当前策略生成。

### 2.2 优化目标

设 $r$ 为奖励函数，$\gamma$ 为折扣因子。模型展开 $H$ 步，Critic $V_\psi$ 估计末端状态之后的回报。Actor 最小化负期望回报

$$
G_H=\sum_{t=0}^{H-1}\gamma^t r(\hat s_t,a_t)+\gamma^H V_\psi(\hat s_H),
\qquad L_\pi(\theta)=-\mathbb E[G_H].
$$

期望对起点分布取平均。若策略或转移还含随机性，则同时对采样噪声取平均。环境真正终止时，末端价值取零。更新 $\theta$ 时固定模型和 Critic 的参数，保留两个函数对输入的导数。

## 3. 核心原理

### 3.1 策略梯度

固定起点，只展开一步。动作 $a_0$ 直接影响当前奖励，也通过 $\hat s_1$ 影响未来价值。两项相加得到动作梯度，再由 Actor 转成参数梯度

$$
\begin{aligned}
\nabla_{a_0}G_1
&=\nabla_a r(s_0,a_0)+\gamma
  \left(\frac{\partial f_\phi}{\partial a_0}\right)^\top
  \nabla_{\hat s_1} V_\psi(\hat s_1),\\
\nabla_\theta G_1
&=\left(\frac{\partial\pi_\theta(s_0)}{\partial\theta}\right)^\top
  \nabla_{a_0}G_1 .
\end{aligned}
$$

奖励函数给出当前收益对动作的导数。Critic 给出下一状态的价值梯度，动力学给出下一状态对动作的雅可比。展开多步时，前一步动作还会改变后一步 Actor 接收的状态。

例如取一维模型 $\hat s_1=s_0+a_0$，动作代价给出奖励 $-a_0^2/2$，末端价值为 $2\hat s_1$。在 $s_0=0,a_0=\theta=1,\gamma=0.9$ 处，即时奖励导数是 $-1$，未来价值贡献 $1.8$，合计 $0.8$。为提高回报，应小幅增加 $\theta$。

<details class="kt-derivation" id="pathwise-two-step">
<summary>两步轨迹的链式求导</summary>

记 $D_t=d\hat s_t/d\theta$、$U_t=da_t/d\theta$。沿轨迹分别对策略与动力学使用链式法则

$$
D_0=0,\qquad
U_t=\frac{\partial\pi_\theta}{\partial\theta}+
    \frac{\partial\pi_\theta}{\partial s}D_t,\qquad
D_{t+1}=\frac{\partial f_\phi}{\partial s}D_t+
         \frac{\partial f_\phi}{\partial a}U_t .
$$

由于起点固定，$D_1$ 只来自动作 $a_0$。第二步的 $U_1$ 又通过 $D_1$ 接收第一步传来的梯度。以 $r_t=r(\hat s_t,a_t)$ 简记每步奖励，得到

$$
\nabla_\theta G_2=U_0^\top\nabla_a r_0
+\gamma(D_1^\top\nabla_s r_1+U_1^\top\nabla_a r_1)
+\gamma^2D_2^\top\nabla_s V_\psi(\hat s_2).
$$

</details>

### 3.2 随机价值梯度

随机价值梯度方法 SVG 将策略与转移写成外部噪声的函数。当噪声分布与策略参数无关、采样路径可微且微分可与期望交换时，可以固定每次抽到的噪声沿轨迹求导，再对样本梯度取平均。原论文还利用记录的动作和状态推断相应噪声，在环境实际访问的位置计算模型导数。

| 方法 | 动作梯度的来源 |
|---|---|
| SVG(0) | 动作价值函数的梯度 $\nabla_a Q(s,a)$ |
| SVG(1) | 当前奖励和经一步动力学传回的末端价值梯度 |
| SVG($\infty$) | 沿整段轨迹传回的奖励梯度 |

括号里的数字表示策略求导时显式展开的动力学步数。SVG(0) 属于无模型方法。它从记录中抽取状态 $s$，用当前策略和噪声 $\epsilon$ 生成动作 $a=\pi_\theta(s,\epsilon)$。固定动作价值网络 $Q_\psi$ 后，单个样本对策略的更新方向为

$$
g_0=
\left(\frac{\partial\pi_\theta(s,\epsilon)}{\partial\theta}\right)^\top
\nabla_a Q_\psi(s,a).
$$

未来动作的收益已经由 $Q_\psi$ 估计。SVG(1) 则把第一步奖励和状态转移显式展开，再由 $V_\psi$ 评价下一状态。

### 3.3 PILCO

PILCO 用记录的状态、动作和状态增量训练高斯过程动力学，再通过矩匹配预测各步状态的均值与协方差。给定任务代价 $c$ 和时域 $T$，对近似期望代价 $J_c(\theta)=\sum_{t=0}^{T}\mathbb E[c(s_t)]$ 求导，即可更新策略。梯度经过每一步的分布参数。

<details class="kt-derivation" id="pilco-moment-gradient">
<summary>分布矩的梯度</summary>

将均值和协方差合记为 $m_t$。设 $m_{t+1}=F(m_t,\theta)$ 为矩匹配更新，$\bar c(m_t)$ 为该步期望代价。由链式法则

$$
\frac{dm_{t+1}}{d\theta}
=\frac{\partial F}{\partial m_t}\frac{dm_t}{d\theta}
+\frac{\partial F}{\partial\theta},\qquad
\frac{dJ_c}{d\theta}=\sum_{t=0}^T
\frac{\partial\bar c}{\partial m_t}\frac{dm_t}{d\theta}.
$$

</details>

## 4. 实现与应用

### 4.1 训练流程

使用学习模型和末端 Critic 时，先用环境转移拟合动力学。随后由当前 Actor 生成模型轨迹，累加奖励与末端价值，对 $L_\pi$ 反向传播并更新 Actor。Critic 可用同一段轨迹的奖励与末端估值构造[多步回报](08_shac.md#shac-lambda-return)，固定这些目标后做回归。更新后的策略回到环境采集下一批数据。

### 4.2 梯度验证

固定起点、噪声、模型和 Critic。沿同一参数方向 $u$ 扰动策略，分别重算两条轨迹，用中心差分核对模型内的方向导数

$$
u^\top\nabla_\theta G_H
\approx\frac{G_H(\theta+\varepsilon u)-G_H(\theta-\varepsilon u)}{2\varepsilon}.
$$

取方向 $u=1$、扰动量 $\varepsilon=0.01$。上面的一维示例有 $G_1(\theta)=-\theta^2/2+1.8\theta$，两次计算分别得到 $1.30795$ 与 $1.29195$，差商为 $0.8$。核对损失梯度时应取负号。若要检验模型在环境中给出的方向是否可靠，还要用同样的扰动对照环境回报。

## 5. 分析与总结

展开越长，早期动作的梯度经过的动力学与策略雅可比越多，它们的乘积可能放大或衰减梯度。缩短展开可以减少这段传播，同时让更新方向更依赖末端 Critic 对状态的导数。

## 6. 关联与参考

- [Model-Based RL 基础](01_model-based-rl-foundations.md) · [SHAC](08_shac.md) · [Dreamer](09_dreamer.md) · [SuperMimic](10_supermimic.md) · [DiffDreamer](11_diffdreamer.md)
- Heess 等，2015。[Learning Continuous Control Policies by Stochastic Value Gradients](https://proceedings.neurips.cc/paper_files/paper/2015/hash/148510031349642de5ca0c544f31b2ef-Abstract.html)
- Deisenroth 与 Rasmussen，2011。[PILCO: A Model-Based and Data-Efficient Approach to Policy Search](https://icml.cc/2011/papers/323_icmlpaper.pdf)
