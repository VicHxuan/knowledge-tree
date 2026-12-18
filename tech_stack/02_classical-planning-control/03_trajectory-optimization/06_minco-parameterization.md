# MINCO 参数化

## 1. 概述

在[两段走廊](04_safe-flight-corridor.md#corridor-overlap)中，已知起点、交接位置和终点，也分配好了每段时长。飞越交接点时速度和加速度该取多少？MINCO 通过最小化指定阶导数的平方积分，同时求出这些中间导数和各段多项式。内层线性系统消去多项式系数，外层优化空间、时间与运动约束，从而保留较少的自由变量和可计算的梯度。

## 2. 基础与定义

### 2.1 内层最小能量问题

把轨迹分为 $M$ 段，第 $i$ 段用本地时间 $t\in[0,T_i]$ 表示，$T_i>0$。已知首尾位置及一至 $s-1$ 阶导数，指定 $M-1$ 个内部位置 $q_i$。在经过这些位置的曲线中，选择第 $s$ 阶导数平方积分最小的一条。

$$
\begin{aligned}
\min_p\ &\sum_{i=1}^M\int_0^{T_i}\|p_i^{(s)}(t)\|^2dt,\\
&p_i(T_i)=p_{i+1}(0)=q_i,\quad 1\le i<M.
\end{aligned}
$$

可行曲线在接点处保持一至 $s-1$ 阶导数连续，$s$ 阶导数平方可积。$s=3$ 对应最小 jerk，$s=4$ 对应最小 Snap。

### 2.2 系数映射

内层解在每段为至多 $2s-1$ 次多项式。将所有系数堆叠为 $c$，可写为

$$
M(T)c=b(q),\qquad c=\mathcal M(q,T).
$$

这里矩阵 $M(T)$ 由各段多项式及其导数在 $0,T_i$ 处的取值行组装，$b(q)$ 填入首尾条件、中间位置以及连续性方程右侧的零。固定初始各阶导数后，能量为零的低阶多项式扰动只能恒为零，因此解唯一。还缺哪些行，由中间导数的最优性决定。

## 3. 核心原理

### 3.1 连续性与稀疏结构

仅固定中间位置、允许中间高阶导数自由变化时，最优轨迹在内部连接点达到 $C^{2s-2}$ 连续。边界、路径点和连续性方程仅耦合相邻段，形成固定带宽系统。固定 $s$ 时，可用带状分解按段数线性增长的计算量求解。

<details class="kt-derivation" id="minco-variation">
<summary>变分与连接条件</summary>

记 $\delta p$ 为保持边界和中间位置的微小扰动方向。对单轴能量取变分，得到 $\delta J/2=\sum_i\int p_i^{(s)}\delta p_i^{(s)}dt$。将扰动上的导数逐次转移给 $p_i^{(s)}$，分部积分 $s$ 次得

$$
\frac{\delta J}{2}=\sum_i\left[
\sum_{k=0}^{s-1}(-1)^kp_i^{(s+k)}\delta p_i^{(s-1-k)}
\right]_0^{T_i}
+(-1)^s\sum_i\int_0^{T_i}p_i^{(2s)}\delta p_i\,dt.
$$

段内任意变分给出 $p_i^{(2s)}=0$，故次数至多 $2s-1$。连接点位置固定，$\delta p=0$。共享的一至 $s-1$ 阶导数变分任意，因此 $s$ 至 $2s-2$ 阶导数的左右值相等。结合函数空间要求的零至 $s-1$ 阶连续性，得到 $C^{2s-2}$。

最高的 $2s-1$ 阶导数可在路径点跳变，对应位置约束的乘子。

</details>

以两段最小 jerk 轨迹为例，每轴有 12 个五次多项式系数。起终点的位置、速度和加速度给出 6 个方程。两段各自经过同一中间点，再给出 2 个方程。速度、加速度、三阶和四阶导数在接点相等，补齐其余 4 个方程。中间速度和加速度由这些方程共同确定。

### 3.2 外层目标与梯度

内层确定曲线，外层还要选择在哪里交接、给哪一段增加时间。外层代价 $J(q,T)=F(c(q,T),T)$ 可以包含时间、碰撞、推力与角速度。按[轨迹优化的链式法则](05_trajectory-optimization-formulation.md#kt-section-3)，每个参数都通过系数影响代价。为避免逐个参数重解系数方程，先计算 $g_c=\nabla_cF$，再解伴随系统

$$
M^\top\lambda=g_c.
$$

这里的伴随变量 $\lambda$ 度量改变各行右端对目标的影响。改变路径点会改写右端，而改变时长会改写左侧系数矩阵。相应的梯度由

$$
\frac{dJ}{dq_j}=\lambda^\top\frac{\partial b}{\partial q_j},\qquad
\frac{dJ}{dT_i}=\frac{\partial F}{\partial T_i}
-\lambda^\top\frac{\partial M}{\partial T_i}c
$$

给出。这里固定物理时间下的边界导数，$b$ 对 $T$ 无显式依赖。采用其他变量定义时，应加入 $\lambda^\top\partial b/\partial T_i$。

<details class="kt-derivation" id="minco-adjoint">
<summary>隐式梯度推导</summary>

把 $Mc=b$ 的两侧分别微分，左侧按乘积法则展开，得到

$$
M\,dc=db-(dM)c.
$$

由 $dF=g_c^\top dc+F_T^\top dT$ 与 $M^\top\lambda=g_c$，得到

$$
dF=\lambda^\top db-\lambda^\top(dM)c+F_T^\top dT.
$$

一次伴随求解同时支持全部几何与时间参数的梯度，避免逐参数构造完整系数雅可比。

</details>

### 3.3 时间与空间参数

可用 $T_i=\exp(\tau_i)$ 保证时间为正，并通过链式法则得到 $dJ/d\tau_i=T_i\,dJ/dT_i$。中间位置可直接优化，也可由走廊内坐标映射生成。整段避障仍取决于曲线约束的具体实施。

## 4. 实现与应用

给定一组 $q,T$，先求解系数，再计算积分代价与约束。对时间求导时，既要计入积分区间和采样时刻的变化，也要计入系数随时间的变化。

沿用[项目页的验证条件](/knowledge-tree/projects/minco-planning-pipeline/)，从 0 米到 2 米，首尾速度和加速度均为零，两段各 1 秒。取最小 jerk，中间位置 $q=1$ 米时，最优中间速度为 1.875 米每秒，加速度为零。把交接点移到 0.8 米，能量从 90 升到 115.6，此时 $dJ/dq=-256$，因此把交接点向终点方向挪一点能降低能量。

<details class="kt-derivation" id="minco-two-piece-energy">
<summary>两段五次曲线的能量与位置梯度</summary>

令 $h=q-1$，每段的时间 $t$ 都从 0 计到 1。将上面的 12 个方程按常量项和 $h$ 的系数分别求解，得

$$
\begin{aligned}
p_1(t)&=\tfrac52t^3-\tfrac{15}8t^4+\tfrac38t^5\\
&\quad+h(\tfrac{20}3t^3-\tfrac{25}3t^4+\tfrac83t^5),\\
p_2(t)&=1+\tfrac{15}8t-\tfrac54t^3+\tfrac38t^5\\
&\quad+h(1-\tfrac{10}3t^2+5t^4-\tfrac83t^5).
\end{aligned}
$$

令 $h=0$，读出 $p_2(0)=1$、$\dot p_2(0)=15/8$、$\ddot p_2(0)=0$。对一般 $h$，两段 jerk 分别为

$$
\begin{aligned}
j_1&=15-45t+\tfrac{45}2t^2+h(40-200t+160t^2),\\
j_2&=-\tfrac{15}2+\tfrac{45}2t^2+h(120t-160t^2).
\end{aligned}
$$

逐项积分 $J=\int_0^1(j_1^2+j_2^2)\,dt=90+640h^2$，故 $dJ/dq=1280h$。代入 $h=-0.2$，得 $J=115.6$ 和 $dJ/dq=-256$。若改动时长，需要重新组装 $M(T)$，这组系数只适用于两段各 1 秒。

</details>

<details class="kt-derivation" id="minco-time-quadrature">
<summary>积分代价的时间偏导</summary>

取一个分段，在归一化位置 $\xi_j\in[0,1]$ 采样，权重为 $w_j$。对只依赖位置的代价密度 $\ell$，求积结果为

$$
F_i=T_i\sum_j w_j\ell(p_i(\xi_j T_i)).
$$

固定多项式系数时，显式时间偏导为

$$
\frac{\partial F_i}{\partial T_i}
=\sum_jw_j\ell(p_i(t_j))
+T_i\sum_jw_j\xi_j\nabla\ell(p_i(t_j))^\top\dot p_i(t_j),
\quad t_j=\xi_j T_i.
$$

第一项来自积分区间长度，第二项来自采样时刻移动。将这项偏导和系数偏导送入伴随系统，才得到重新求解整条轨迹后的时间总导数。

</details>

验证包括路径点残差、零至 $2s-2$ 阶拼接残差、能量积分与解析值，以及位置和时间梯度的中心差分。极短段时间会放大高阶导数与数值条件问题。

<details class="kt-derivation" id="minco-dimension">
<summary>变量维数</summary>

三维最小 jerk 的每段有 18 个多项式系数。首尾位置、速度和加速度固定后，$M$ 段 MINCO 只优化 $3(M-1)$ 个中间位置坐标与 $M$ 个时间，共 $4M-3$ 个变量。中间速度、加速度由内层最小能量条件确定。

</details>

## 5. 分析与总结

MINCO 将平滑结构编码进参数化，同时为一般外层目标提供梯度。它适用于边界和连续性明确的分段轨迹。外层避障与时间优化仍然具有非凸性。

## 6. 关联与参考

- [Wang 等 · Geometrically Constrained Trajectory Optimization](https://arxiv.org/abs/2103.00190)
- [GCOPTER 的 MINCO 实现](https://github.com/ZJU-FAST-Lab/GCOPTER/blob/main/gcopter/include/gcopter/minco.hpp)
- [GCOPTER](09_gcopter-minco.md) · [两段轨迹的数值验证](/knowledge-tree/projects/minco-planning-pipeline/)
