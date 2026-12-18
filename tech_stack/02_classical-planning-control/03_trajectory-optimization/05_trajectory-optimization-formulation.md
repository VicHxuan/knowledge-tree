# 轨迹优化问题

## 1. 概述

沿同一条 2 米直线飞行，放慢速度能降低加速度消耗，却会增加到达时间。怎样选出最合适的时长？一旦加入速度上限，原先最省代价的时间还能用吗？轨迹优化把这些取舍写成目标和约束，求出可执行的曲线参数。

## 2. 基础与定义

### 2.1 决策变量

用 $p=\Phi(q,T)$ 表示轨迹，其中 $q$ 为几何或系数参数，$T_i>0$ 为段时间。状态与控制通过动力学积分或平坦性映射得到。

### 2.2 优化目标

设 $\ell$ 是单位时间的运行代价，例如加速度平方，$\rho>0$ 是每秒的时间成本，$\ell_f$ 衡量终点任务误差。记 $T_{\rm total}=\sum_i T_i$，将各段运行代价积分，再加上时间成本和终点代价。

$$
J(q,T)=\sum_i\int_0^{T_i}\ell(p_i,\dot p_i,\ldots)\,dt
+\rho\sum_iT_i+\ell_f(p(T_{\rm total})).
$$

各项权重将不同单位的量转换到统一的代价尺度。对[两端静止的三次曲线](01_trajectory-representation-parameterization.md#trajectory-cubic-time)，固定终点、取 $\ell=\ddot p^2$，只留下总时长 $T$ 一个变量，就有 $J(T)=48/T^3+\rho T$。

## 3. 核心原理

### 3.1 约束结构

边界与连续性写为 $h(q,T)=0$。运动与空间限制写为

$$
g(p(t),\dot p(t),\ddot p(t),\ldots)\le0,\qquad t\in[0,T_{\rm total}].
$$

凸包或解析极值可把部分连续约束转成有限条件。数值采样则需要额外的间隔控制与可行性验证。

### 3.2 梯度传播

令多项式系数 $c=\mathcal M(q,T)$，外层代价为 $F(c,T)$，链式法则给出

$$
\nabla_qJ=\left(\frac{\partial c}{\partial q}\right)^\top\nabla_cF,
\qquad
\nabla_TJ=\nabla_TF+\left(\frac{\partial c}{\partial T}\right)^\top\nabla_cF.
$$

右侧的 $\nabla_TF$ 固定系数求偏导，描述积分区间和采样时间的变化。第二项来自保持边界要求时系数随时间的变化。只对积分上限求导，会漏掉放慢运动带来的能量下降。

### 3.3 约束处理

硬约束由可行性条件或约束保持参数化直接实施。软惩罚将违反量加入目标，例如 $\mu\sum_j\max(0,g_j)^2$。有限惩罚系数下，最终解应按原始约束计算残差。

<details class="kt-derivation" id="quadrature-gradient">
<summary>积分离散与时间梯度</summary>

令 $t=T_iu$，积分写为 $T_i\int_0^1\ell_i(T_iu)du$。用固定归一化节点 $u_k$ 和权重 $w_k$ 得

$$
J_i\approx T_i\sum_kw_k\ell_i(T_iu_k),\qquad
\frac{dJ_i}{dT_i}\approx\sum_kw_k\ell_i+
T_i\sum_kw_k\frac{d\ell_i}{dT_i}.
$$

第二项包含采样时刻与轨迹参数的全部依赖。以归一化时间实现可保持求积节点数量和索引固定。

</details>

## 4. 实现与应用

先用前端路径和预计速度初始化各段时间。每轮重新求曲线、计算约束与目标、回传梯度并更新参数。停止后独立核对原始边界和峰值。记录目标各分量、最大约束违反量、求解耗时和初值敏感性。

在 2 米直线例中，取 $\rho=9$，无速度约束时最优时长为 2 秒。加上每秒 1 米的速度上限后，最优时长变成 3 秒，最优点由边界决定。

<details class="kt-derivation" id="trajectory-duration-optimum">
<summary>时长极小值与速度边界</summary>

按米、秒计，$J'(T)=9-144/T^4$，$J''(T)=576/T^5>0$。驻点满足 $T^4=16$，所以最优正时长为 2 秒。

这时的峰值速度为 $3/T=1.5$ 米每秒。满足速度上限需要 $T\ge3$，而 $J$ 在此区间严格递增，故取 $T=3$。在边界处 $J'(3)>0$，沿负梯度缩短时间会违反速度约束。

</details>

## 5. 分析与总结

凸二次问题可获得全局最优解。非凸避障与联合时间优化通常依赖初值。比较算法时应统一轨迹边界、可行性容差、计算预算及失败处理。

## 6. 关联与参考

- [Boyd 与 Vandenberghe · Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)
- [MIT · Trajectory Optimization](https://underactuated.mit.edu/trajopt.html)
- [MINCO 参数化](06_minco-parameterization.md)
