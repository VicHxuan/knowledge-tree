# 梯度、雅可比与海塞矩阵

## 1. 概述

[三次测距](../01_linear-algebra-geometry/01_matrix-decomposition.md#matrix-range-fit)得到 1、2、3 m。当前估计为 1 m，若把估计值往上调，三项残差各自怎么变，总代价会降多少？雅可比把改变量传给残差，梯度和海塞矩阵再将残差变化合并为代价变化。

## 2. 基础与定义

### 2.1 维度约定

$x\in\mathbb R^n$、$f(x)\in\mathbb R$、$y=g(x)\in\mathbb R^m$。梯度为列向量，雅可比 $J_g\in\mathbb R^{m\times n}$ 的第 $i,j$ 项为 $\partial g_i/\partial x_j$。

### 2.2 局部近似

令 $dx$ 表示输入的微小变化。可微函数的一阶变化由各偏导数乘以对应分量的变化后相加，记为

$$
df=\nabla f^\top dx,\qquad dy=J_gdx.
$$

## 3. 核心原理

### 3.1 链式法则

若标量损失 $L$ 依赖输出 $y$，则 $dL=\nabla_yL^\top dy=\nabla_yL^\top J_g dx$。对照 $dx$ 的系数得到

$$
\nabla_xL=J_g(x)^\top\nabla_yL.
$$

反向传播逐层计算雅可比转置与向量的乘积，以输出损失的梯度更新上游参数。

### 3.2 二阶展开

一阶项只能预测局部趋势。要估计有限步长 $d$ 的代价变化，还需知道梯度沿这一步的变化率。二阶连续可微时，$H=\nabla^2f$ 对称，且

$$
f(x+d)=f(x)+\nabla f^\top d+\frac12d^\top Hd+o(\|d\|^2).
$$

### 3.3 最小二乘导数

令 $r_i(x)$ 为第 $i$ 个预测值减去其读数，$J_r$ 的各行为残差对参数的偏导。令 $f(x)=\tfrac12\|r(x)\|^2$，则

$$
\nabla f=J_r^\top r,\qquad H=J_r^\top J_r+\sum_i r_i\nabla^2r_i.
$$

Gauss–Newton 用 $J_r^\top J_r$ 近似曲率。残差较小或近线性时，该近似更准确。

<details class="kt-derivation" id="derivatives-least-squares">
<summary>最小二乘梯度推导</summary>

从 $df=r^\top dr=r^\top J_rdx$ 读出 $\nabla f=J_r^\top r$。再次求导时，导数分别作用于 $J_r$ 与 $r$，对第 $i$ 项有 $\nabla(r_i\nabla r_i)=\nabla r_i\nabla r_i^\top+r_i\nabla^2r_i$。对所有读数求和即得海塞矩阵。

</details>

## 4. 实现与应用

### 4.1 方向导数检验

选单位方向 $v$，比较 $\nabla f(x)^\top v$ 与 $[f(x+hv)-f(x-hv)]/(2h)$。步长 $h>0$ 过小会放大浮点消减，过大则可能增加截断误差。

沿用三次测距，$x=1$ 时梯度为 $-3$，海塞为 3。向正方向走 1 m，一阶项预测代价减少 3，二阶项加回 1.5，实际代价由 2.5 降至 1。

<details class="kt-derivation" id="derivatives-range">
<summary>方向导数与曲率检验</summary>

取 $r=(x-1,x-2,x-3)^\top$，$J_r=(1,1,1)^\top$。在 $x=1$ 时，$J_r^\top r=0-1-2=-3$。各残差关于 $x$ 线性，所以 $H=J_r^\top J_r=3$。

取 $v=1$、$h=0.1$，两侧函数值为 $f(1.1)=2.215$ 和 $f(0.9)=2.815$。中心差分为 $-0.6/0.2=-3$。二阶中心差分为 $(2.215-5+2.815)/0.01=3$。

</details>

## 5. 分析与总结

推导先固定变量维度和梯度方向，再应用微分与链式法则。方向导数检验可直接验证优化所使用的梯度。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，附录中的微分公式。

关联：[无约束优化](./03_unconstrained-optimization.md)。
