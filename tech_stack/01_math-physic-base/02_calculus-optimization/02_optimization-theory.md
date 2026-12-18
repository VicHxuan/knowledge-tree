# 数学优化基础

## 1. 概述

[测距拟合](./01_gradient-jacobian-hessian.md#derivatives-range)把 1、2、3 m 三次读数合成为 2 m。如果另有标定装置保证目标距离至多 1 m，最佳可行估计就落在边界。要解释这一变化，需要分别写清数据给出的目标和装置给出的约束。

## 2. 基础与定义

### 2.1 优化问题

待求量 $x$ 是决策变量，标量 $f(x)$ 衡量代价。不等式 $g_i$ 和等式 $h_j$ 共同限定可行域，所有分量都需满足

$$
\min_x f(x)\quad\text{s.t.}\quad g_i(x)\le0,\quad h_j(x)=0.
$$

局部最优比较邻域内可行点，全局最优比较整个可行域。凸问题要求目标和不等式约束凸、等式约束仿射。

### 2.2 最优性条件

可微目标在内部点沿任意方向都能作微小扰动。若梯度非零，沿负梯度走一小步会使目标下降。因此无约束局部极小点满足 $\nabla f(x_*)=0$。二阶连续可微时还需 $\nabla^2f(x_*)\succeq0$。梯度为零且海塞正定是严格局部极小的充分条件。

## 3. 核心原理

### 3.1 约束与乘子

到达边界后，负梯度可能指向可行域外。用非负系数 $\lambda_i$ 和自由系数 $\nu_j$ 表示约束梯度对目标梯度的抵消，得到拉格朗日函数 $\mathcal L=f+\lambda^\top g+\nu^\top h$。对可微问题，若等式和激活不等式的梯度线性无关，局部最优点满足 KKT 条件

$$
\nabla_x\mathcal L=0,\quad g\le0,\quad h=0,\quad\lambda\ge0,\quad\lambda_i g_i=0.
$$

凸问题的 KKT 解是全局最优解。若凸问题最优值有限且存在严格满足所有不等式并满足等式的点，就满足常用的 Slater 条件，可保证强对偶与对偶最优乘子的存在。约束激活时乘子可为零，严格正乘子意味着该约束激活。

### 3.2 二次规划

测距代价是二次函数，边界是线性的。这类二次规划用对称矩阵 $Q$ 表示曲率，向量 $c$ 表示线性项。将等式和不等式分别写成矩阵形式，$b,h$ 为已知右端向量，得到

$$
\min_x\frac12x^\top Qx+c^\top x\quad\text{s.t.}\quad Ax=b,\ Gx\le h.
$$

$Q\succeq0$ 给出凸 QP。目标在可行方向上严格凸时，存在的最优解唯一。可行性、有界性与唯一性分别检查。

### 3.3 算法分类

| 结构 | 主要方法 | 专项入口 |
| --- | --- | --- |
| 无约束平滑目标 | 梯度、牛顿、拟牛顿 | [无约束优化](./03_unconstrained-optimization.md) |
| 约束目标 | 有效集、内点、SQP、增广拉格朗日 | [约束优化](./04_constrained-optimization-kkt.md) |
| 数值实现 | 缩放、线搜索、信赖域、停止准则 | [数值优化](./05_numerical-optimization.md) |

<details class="kt-derivation" id="optimization-regularization">
<summary>范数约束与正则化</summary>

对 $\|x\|^2\le C$，最优乘子 $\lambda_*$ 对应拉格朗日目标 $f(x)+\lambda_*\|x\|^2-\lambda_*C$。满足强对偶等条件时，可通过相应乘子联系约束问题和惩罚问题。任意指定的 $\lambda$ 对应其自身的权衡，需重新确定对应约束半径。

</details>

## 4. 实现与应用

### 4.1 建模与求解

把三项残差平方和的一半除以样本数 3，再去掉常数，可写成 $\tfrac12(x-2)^2$。加入 $x\le1$ 后，最优点从 2 移到 1。

<details class="kt-derivation" id="optimization-range-qp">
<summary>测距目标的归一化</summary>

展开得 $\tfrac16\sum_{i=1}^3(x-i)^2=\tfrac12x^2-2x+7/3=\tfrac12(x-2)^2+1/3$。故 $Q=1,c=-2,G=1,h=1$。对 $x\le1$，导数 $x-2<0$，最大可行的 $x$ 代价最低。

乘以正常数保持极小点，但梯度和对应乘子也按此倍数变化。后续[约束算例](./04_constrained-optimization-kkt.md#kkt-example)采用平均损失。

</details>

1. 明确变量单位、目标和硬约束。
2. 判定凸性、稀疏性与可微性。
3. 选择方法并检查梯度、可行性与停止残差。
4. 将解代回原始模型验证。

## 5. 分析与总结

目标下降、约束满足与最优性是三个独立的检查量。问题结构提供可证明的性质，数值结果还需报告容差与残差。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)。

关联：[轨迹优化建模](../../02_classical-planning-control/03_trajectory-optimization/05_trajectory-optimization-formulation.md)。
