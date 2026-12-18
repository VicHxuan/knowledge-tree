# 数值优化与求解验证

## 1. 概述

用三次测距的[求和损失](./03_unconstrained-optimization.md#optimizer-range-step)做梯度下降。在 $x=1$ 处，方向 $d=3$ 确实指向低代价区，但直接走到 4 会让代价从 2.5 增至 7。线搜索缩短这一步，信赖域则在给定范围内重新选步。

## 2. 基础与定义

### 2.1 尺度与误差

令 $S$ 为可逆对角阵，各对角元取相应变量的典型尺度。以 $x=Sz$ 对变量缩放，得到 $\nabla_zf=S^\top\nabla_xf$。线性系统的条件数衡量输入扰动对解的放大程度。残差衡量计算解对方程的满足程度。

## 3. 核心原理

### 3.1 线搜索

沿下降方向 $d$ 走 $\alpha>0$，一阶模型预测代价减少 $-\alpha\nabla f(x)^\top d$。要求实际下降至少达到这一预测的比例 $c_1$，即 Armijo 条件

$$
f(x+\alpha d)\le f(x)+c_1\alpha\nabla f(x)^\top d,\qquad0<c_1<1.
$$

回溯从候选步长逐步减小，直至充分下降成立。Wolfe 条件进一步约束新点的方向导数。

### 3.2 信赖域

记 $g=\nabla f(x)$，$B$ 为对称曲率近似。局部模型 $m(d)=f+g^\top d+\tfrac12d^\top Bd$ 在 $\|d\|\le\Delta$ 内求解。实际下降与预测下降的比值

$$
\rho=\frac{f(x)-f(x+d)}{m(0)-m(d)}
$$

在预测下降为正时有意义。$\rho$ 接近 1 说明模型预测可靠，可接受这一步。若 $\rho<0$，实际代价上升，应拒绝并缩小半径 $\Delta$。

<details class="kt-derivation" id="numerics-scaling">
<summary>缩放后的二次目标</summary>

若 $f(x)=\tfrac12x^\top Qx+c^\top x$，则 $f(Sz)=\tfrac12z^\top S^\top QSz+(S^\top c)^\top z$。缩放改变数值曲率，而原变量中的目标和可行解通过 $x=Sz$ 对应。

</details>

## 4. 实现与应用

### 4.1 求解流程

先统一变量尺度并验证导数，再求方向并控制步长，最后换回原单位验收残差。测距例取 $c_1=0.1$，从步长 1 开始每次减半，第二次试探就能接受，但 $x=2.5$ 处的梯度仍为 1.5。

<details class="kt-derivation" id="numerics-backtrack">
<summary>回溯与停止判据</summary>

对 $f(x)=1+\tfrac32(x-2)^2$，取 $c_1=0.1$。在 $x=1$ 时，$g=-3$，$gd=-9$。步长 1 要求 $f(4)\le1.6$，实际为 7。步长 $1/2$ 要求 $f(2.5)\le2.05$，实际为 $1.375$，但此时 $f'(2.5)=1.5$，仍需继续迭代。

改用精确曲率 $B=3$ 和半径 $\Delta=1$，局部模型在 $d=1$ 取最小值。预测和实际下降同为 1.5，故 $\rho=1$，到达 $x=2$ 时梯度为零。

</details>

### 4.2 求解器接口

| 求解器 | 主要问题结构 | 应检查的量 |
| --- | --- | --- |
| OSQP | 凸二次规划 | 原始与对偶残差 |
| Ceres | 非线性最小二乘 | 残差块、雅可比、鲁棒核 |
| Ipopt | 平滑非线性约束优化 | 可行性、互补性与驻点残差 |

初值、容差、迭代上限和失败返回均属于复现配置。

## 5. 分析与总结

数值精度与模型精度分别评价。较小迭代增量可能来自收敛，也可能来自病态尺度或步长受限，应结合梯度和约束残差判断。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)。

官方资料：[OSQP](https://osqp.org/docs/)、[Ceres](https://ceres-solver.org/nnls_tutorial.html)、[Ipopt](https://coin-or.github.io/Ipopt/)。
