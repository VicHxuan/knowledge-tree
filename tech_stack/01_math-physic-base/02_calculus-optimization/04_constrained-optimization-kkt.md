# 约束优化与 KKT 条件

## 1. 概述

沿用[测距的平均损失](./02_optimization-theory.md#optimization-range-qp)，最小化 $\tfrac12(x-2)^2$ 且 $x\le1$。在 $x=1$ 处导数为 $-1$，能让代价下降的方向却都越过了边界。KKT 条件用边界法向和乘子解释这个非零梯度。

## 2. 基础与定义

### 2.1 可行域与拉格朗日函数

令 $g$ 收集上界形式的不等式，$h$ 收集等式。在原目标中为两类约束分别引入乘子 $\lambda,\nu$，得到

$$
\min_x f(x)\quad\text{s.t.}\quad g(x)\le0,\ h(x)=0,\qquad
\mathcal L(x,\lambda,\nu)=f(x)+\lambda^\top g(x)+\nu^\top h(x).
$$

$g_i(x)=0$ 的不等式称为激活约束，$\lambda_i\ge0$。等式乘子 $\nu$ 可取任意实数。

## 3. 核心原理

### 3.1 KKT 与对偶

假定各函数连续可微，并满足约束资格条件，例如等式和激活不等式的梯度线性无关。局部极小点处，目标梯度由约束法向抵消，未激活的约束乘子为零。合并可行性条件得到

$$
\nabla_x\mathcal L=0,\quad g\le0,\quad h=0,\quad\lambda\ge0,\quad\lambda_i g_i=0.
$$

对偶函数 $q(\lambda,\nu)=\inf_x\mathcal L(x,\lambda,\nu)$ 给出原问题的下界，因为对任一可行 $x$ 都有 $q\le\mathcal L\le f(x)$。凸问题中 KKT 条件充分。当凸问题的最优值有限时，若有一个可行点严格满足所有不等式，就能用 Slater 条件保证强对偶和最优乘子的存在。

### 3.2 等式二次规划

对于对称 $Q$ 的目标 $\tfrac12x^\top Qx+c^\top x$ 和等式 $Ax=b$，驻点条件为 $Qx+c+A^\top\nu=0$。与等式上下拼接便可同时求出决策变量和乘子

$$
\begin{bmatrix}Q&A^\top\\A&0\end{bmatrix}\begin{bmatrix}x\\\nu\end{bmatrix}=\begin{bmatrix}-c\\b\end{bmatrix}.
$$

$A$ 满行秩且 $Q$ 在 $\ker A$ 上正定时，该系统非奇异。一般不等式 QP 通过有效集或内点方法确定激活约束。

<details class="kt-derivation" id="kkt-example">
<summary>边界最优解算例</summary>

若上界未激活，互补条件要求 $\lambda=0$，驻点 $x=2$ 违反上界。因此只能取边界。对 $\min_x\tfrac12(x-2)^2$、$x\le1$，有 $\mathcal L=\tfrac12(x-2)^2+\lambda(x-1)$。驻点条件 $x-2+\lambda=0$ 与边界 $x=1$ 给出 $\lambda=1$，满足全部 KKT 条件。

</details>

### 3.3 非线性约束求解

SQP 用拉格朗日函数的局部二次模型与线性化约束构造 QP。增广拉格朗日法则在等式约束的拉格朗日函数上加二次罚项。固定乘子 $\nu_k$ 与罚系数 $\rho>0$，对 $x$ 近似最小化下式得到 $x_{k+1}$，再按等式残差更新乘子

$$
\mathcal L_\rho=f+\nu^\top h+\frac\rho2\|h\|^2,\qquad
\nu_{k+1}=\nu_k+\rho h(x_{k+1}).
$$

乘子迭代与内层求解共同减少约束误差。罚参数和内层精度影响数值表现。

## 4. 实现与应用

### 4.1 残差验收

测距例在 $x=1,\lambda=1$ 时，驻点残差 $|-1+1|$、越界量 $\max(x-1,0)$、负乘子量 $\max(-\lambda,0)$ 与互补残差 $|\lambda(x-1)|$ 都为零。若只检查目标梯度，会误判这组解尚未收敛。

多维约束可分别报告各类残差的最大绝对分量。若求解前缩放过约束，验收时应同时给出原始单位下的可行性误差、停止状态和容差。

## 5. 分析与总结

KKT 将目标梯度与边界法向量联系起来。数值求解应同时满足可行性和驻点条件。凸性决定局部条件能否支持全局结论。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，第 5、10、11 章。

关联：[轨迹优化建模](../../02_classical-planning-control/03_trajectory-optimization/05_trajectory-optimization-formulation.md)。
