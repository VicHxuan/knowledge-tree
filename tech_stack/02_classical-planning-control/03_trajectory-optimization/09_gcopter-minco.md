# GCOPTER

## 1. 概述

[MINCO 的两段算例](06_minco-parameterization.md#minco-two-piece-energy)告诉我们，把中间点从 0.8 米向 1 米移动可以降低能量。但如果交接区很窄，怎样保证优化器移动后的中间点仍在区内？GCOPTER 把走廊交集写入变量变换，再用整段曲线的代价调整交接点和飞行时长。

## 2. 基础与定义

### 2.1 变量与映射

起终点状态由任务给定，凸走廊由地图与初始路径构造。中间位置 $q$ 和各段正时长组成的向量 $T$ 通过 MINCO 决定系数 $c=\mathcal M(q,T)$。外层变量还可通过 $q=\chi(z)$、$T=\eta(\tau)>0$ 将位置与时间映射到指定域。

### 2.2 目标函数

运动平滑度由指定阶导数的平方积分 $J_{\rm energy}$ 度量。以 $\rho$ 给时间定价，再用非负权重 $\mu_j$ 分别惩罚第 $j$ 类约束的违反量，得到

$$
J=J_{\rm energy}+\rho\sum_iT_i+
\sum_j\mu_j\int\phi(g_j(p,\dot p,\ldots))dt,
$$

其中 $g_j\le0$ 表示空间或动力学约束，$\phi$ 惩罚违反量。

## 3. 核心原理

### 3.1 几何约束

先生成凸安全走廊，选择连接点的可行区域。中间位置映射可保证路径点属于相应凸集。整段曲线还通过走廊约束与最终验证处理。

设相邻走廊交集的顶点为 $v_1,\ldots,v_K$。给定非零参数向量 $z$，归一化后逐元素平方，得到一组和为 1 的非负权重。于是

$$
q=\chi(z)=\sum_{k=1}^K \frac{z_k^2}{\|z\|^2}v_k.
$$

例如[一维走廊的交集](04_safe-flight-corridor.md#corridor-overlap)为 $[0.8,1.2]$ 米，取 $z=(1,1)$，两个顶点各占一半，恰好得到 $q=1$ 米。路径点始终位于交集中，段内曲线仍需单独验证。

<details class="kt-derivation" id="gcopter-variable-map">
<summary>空间梯度与正时间映射</summary>

对上式求导，位置损失回到第 $k$ 个参数的梯度为

$$
\frac{\partial J}{\partial z_k}
=\frac{2z_k}{\|z\|^2}(v_k-q)^\top\nabla_q J.
$$

`forwardT` 使用分段光滑映射将无约束时间变量变成正时长。

$$
T_i=\eta(\tau_i)=
\begin{cases}
1+\tau_i+\tfrac12\tau_i^2, & \tau_i>0,\\
(1-\tau_i+\tfrac12\tau_i^2)^{-1}, & \tau_i\le 0.
\end{cases}
$$

两支在零点的函数值和一阶导数均为 1。时间参数梯度为 $\eta'(\tau_i)\,dJ/dT_i$。

</details>

### 3.2 平坦性与运动约束

交接点可以通过变量变换限制范围，推力却要看整段加速度。由[四旋翼平坦性](02_differential-flatness-minimum-snap.md#flatness-thrust-attitude)，在忽略阻力、世界系第三轴向上的教学模型下，质量为 $m$、重力加速度为 $g$ 的飞行器需满足

$$
g_f(t)=m\|\ddot p(t)+ge_3\|-f_{\max}\le0.
$$

将其正违反量送入惩罚函数，就能比较同一路径上两种时长的推力代价。实际映射若计入阻力，所需推力还依赖速度。对姿态、角速度等限制也可先重构对应量，再对曲线系数和时间求导。

### 3.3 梯度计算

把能量和各约束的系数梯度交给 [MINCO 伴随系统](06_minco-parameterization.md#minco-adjoint)，加上固定系数时的显式时间偏导，得到 $q,T$ 的总梯度。优化器更新的却是 $z,\tau$，还要再用一次链式法则。

$$
\nabla_zJ=\left(\frac{\partial\chi}{\partial z}\right)^\top\nabla_qJ,
\qquad
\nabla_\tau J=\left(\frac{\partial\eta}{\partial\tau}\right)^\top\nabla_TJ.
$$

固定阶数的带状求解保留线性规模的系数与伴随计算。约束求积成本还取决于采样数量。

<details class="kt-derivation" id="gcopter-transform">
<summary>变量变换与驻点</summary>

若 $q=\chi(z)$ 在邻域内可逆且雅可比非奇异，则 $\nabla_zJ=0$ 等价于 $\nabla_qJ=0$，局部极小性质也随局部可逆映射保留。

在上面的区间例中，只保留两段各 1 秒的 jerk 能量。取 $z=(1,0)$，则 $q=0.8$ 米，$dJ/dq=-256$。第一个分量满足 $v_1-q=0$，第二个分量满足 $z_2=0$，代入[空间梯度](#gcopter-variable-map)可得两个参数的导数全为零。

把 $z_2$ 改成很小的非零数 $\epsilon$，会使 $q$ 增加 $0.4\epsilon^2/(1+\epsilon^2)$，能量反而下降。这个驻点暴露出参数映射在顶点处的退化。检查收敛时还要看原位置空间内是否存在可行下降方向。

</details>

## 4. 实现与应用

1. 从初始路径建立凸走廊，求相邻区域的交集，给出连接点和各段时长的初值。
2. 将外层变量映射到 $q,T$，由 MINCO 求多项式系数。
3. 累加控制能量和约束惩罚，对各段系数与时长求偏导。
4. 解伴随系统，把系数梯度传回路径点和时长。加上时间代价的梯度，再映射到外层变量。
5. 优化器更新外层变量，重复第 2 至 4 步。结束后独立检查走廊边界和运动约束余量。

将 [`gcopter.hpp`](https://github.com/ZJU-FAST-Lab/GCOPTER/blob/main/gcopter/include/gcopter/gcopter.hpp) 的 `forwardP` 按基准顶点与顶点差展开，就得到上面的凸组合。`minco.hpp` 提供参数化与梯度，`gcopter.hpp` 连接走廊和外层优化，`flatness.hpp` 提供平坦性映射。检查能量、时间、各类惩罚及最大实际违反量，避免总目标掩盖单项约束问题。

## 5. 分析与总结

GCOPTER 的优势来自低维轨迹变量、带状线性代数和解析梯度。有限罚函数的解可能保留约束残差。验收应覆盖连续轨迹、模型映射与执行边界。

## 6. 关联与参考

- [GCOPTER 论文](https://arxiv.org/abs/2103.00190)
- [GCOPTER 外层优化实现](https://github.com/ZJU-FAST-Lab/GCOPTER/blob/main/gcopter/include/gcopter/gcopter.hpp) · [MINCO 规划管线](/knowledge-tree/projects/minco-planning-pipeline/)
- [MINCO 参数化](06_minco-parameterization.md)
- [安全飞行走廊](04_safe-flight-corridor.md)
