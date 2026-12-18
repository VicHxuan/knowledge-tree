# 学习式无人机规划

## 1. 概述

前方有障碍，左边有一条通道。网络可以给出向左的速度，也可以预测一条绕行轨迹，或从规划器给出的几条轨迹中选一条。网络负责哪一层决策，决定了训练需要哪些数据，控制器还要做哪些计算。

## 2. 基础与定义

### 2.1 系统接口

在第 $t$ 次规划时，将此刻可用的深度图、障碍位置和自身运动信息组成观测，导航终点相对当前位置的方向与距离作为目标。记观测为 $o_t$、目标为 $g_t$、网络输出为 $z_t=f_\theta(o_t,g_t)$，执行指令为

$$
u_t=\mathcal D(z_t,\hat s_t),
$$

其中 $\hat s_t$ 是状态估计，$\mathcal D$ 完成坐标转换、轨迹求解、限幅和控制接口适配。轨迹输出可包含位置、速度与加速度参考，速度动作则交给速度跟踪控制器。

### 2.2 方法分类

| 网络输出 | 代表组织方式 | 主要接口问题 |
|---|---|---|
| 连续控制参考 | NavRL 导航策略 | 动作坐标、时延、低层响应 |
| 多条轨迹及评分 | YOPO 规划网络 | 边界条件、代价、候选选择 |
| 候选选择概率 | RL 轨迹选择器 | 候选可观测性、有效掩码 |
| 名义解的修正 | 残差规划 | 修正范围、约束与重新验证 |

## 3. 核心原理

### 3.1 训练信号

先固定网络的输入和输出层级。记一帧输入为 $X=(o_t,g_t)$，将轨迹或指令解码后的结果记为 $u=\mathcal D(f_\theta(X),\hat s_t)$。训练信号的来源决定了优化对象。

- 有同层级的专家标签 $z^E$ 时，[模仿学习](../05_imitation-and-skill-learning/01_imitation-learning.md)在示范样本上最小化 $L_{\rm IL}=\mathbb E[\ell(f_\theta(X),z^E)]$，$\ell$ 为预测误差。
- 有环境地图 $\mathcal M$ 和可微的代价 $J$ 时，最小化 $L_{\rm cost}=\mathbb E[J(u,\mathcal M)]$。代价对输出的梯度经过解码器传给网络。轨迹代价需要在解码阶段保留整段轨迹。
- 能与环境交互时，用执行后得到的奖励 $r_{t+1}$ 最大化折扣回报 $J_{\rm RL}=\mathbb E[\sum_{t=0}^{T-1}\gamma^t r_{t+1}]$。$T$ 为回合长度，$\gamma$ 为折扣因子，期望取遍策略与环境产生的轨迹。

前两种方式可用于预训练，再用闭环交互优化。地图真值能给代价函数或 Critic 提供训练信息，部署时策略只能使用实际可获得的观测。

### 3.2 学习与优化结合

给定名义轨迹参数 $z_0$，把当前观测和目标合记为 $o$，残差模型产生

$$
z=z_0+S\Delta z_\theta(o),
$$

其中 $S$ 规定允许修改的变量与尺度。起点状态、时间分配和约束根据所选参数化显式处理。投影到可行集合时可定义

$$
z^*\in\arg\min_{z\in\mathcal C}\frac12\|z-z_0-S\Delta z_\theta(o)\|^2.
$$

若 $\mathcal C$ 是非空闭凸集，该欧氏投影唯一。障碍两侧的可行轨迹可能分属不同区域，投影可能有多个解。在线求解失败与不可行情况需要明确的执行行为。

<details class="kt-derivation" id="residual-gradient">
<summary>残差参数的梯度</summary>

在未加入投影且代价可微时，链式法则给出

$$
\nabla_\theta J
=\left(\frac{\partial\Delta z_\theta}{\partial\theta}\right)^{\mathsf T}S^{\mathsf T}\nabla_zJ.
$$

加入优化层后，还需乘上最优解 $z^*$ 对输入的导数。活跃约束切换处可能不可微，求解器输出的梯度需与具体最优性条件对应。该机制连接[数值优化](/knowledge-tree/mathematics/calculus-optimization/numerical-optimization/)和[MINCO](/knowledge-tree/classical-planning-control/trajectory-optimization/minco-parameterization/)。

</details>

### 3.3 执行闭环

规划器按新观测反复产生有限时域计划，控制器以自身频率跟踪当前有效指令。重规划时明确使用实测状态还是参考状态作为新轨迹边界，并记录交接误差。候选评分、独立几何检查和控制可执行性分别提供证据。

## 4. 实现与应用

### 4.1 开发流程

1. 定义到达、碰撞、超时与控制输出，固定观测和动作接口。
2. 建立可重放的仿真场景，先验证简单控制器与数据链路。
3. 选择标签、可微代价或回报作为训练信号，保存版本与配置。
4. 在固定测试场景中比较成功率、间距、时间和计算延迟。
5. 对机载推理、控制接口与传感器误差逐项验证。

以向左绕行为例，假设规划器允许在左侧通道内修正终点，但已给定初始速度。应只更新终点分量，重新求解轨迹，并检查中间路径。即使终点处于通道内，中段仍可能穿过障碍。

<details class="kt-derivation" id="planning-residual-projection">
<summary>横向终点的残差修正</summary>

取向左为正，名义终点横坐标 $z_0=0.8$ m，比例 $S=0.5$ m，网络输出无量纲修正 $\Delta z=0.8$。原始终点为 $0.8+0.5\times0.8=1.2$ m。若终点约束是 $[0.5,1]$ m，投影后取 1 m。

在此处小幅改变网络输出，投影后的终点仍为 1 m，局部导数为 0。若只把修正量换为 0.2，终点为 0.9 m，导数恢复为 0.5 m。这解释了投影如何改变训练信号。

</details>

### 4.2 方法阅读

[YOPO](./02_yopo.md)解释轨迹生成与代价梯度。[NavRL](./03_navrl.md)解释障碍表示、速度动作与策略训练。[候选选择](./04_trajectory-candidate-selection.md)解释如何用 PPO 学习离散决策。具体实验和权重记录放在[项目页](/knowledge-tree/projects/)。

## 5. 分析与总结

方法比较同时固定观测条件、运动限制、控制器和评估预算。网络推理时间只是端到端延迟的一部分，还需计入传感器更新、预处理、轨迹解码、通信与跟踪。局部轨迹质量和长期导航结果分别评价。

## 6. 关联与参考

- [任务设计](/knowledge-tree/learning-based-planning/engineering-practice/rl-engineering-pitfalls/)。
- [导航评估](/knowledge-tree/simulation-evaluation/evaluation-methodology/navigation-metrics/)。
- [YOPO 原论文](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)。
- [NavRL 原论文](https://arxiv.org/abs/2409.15634)。
