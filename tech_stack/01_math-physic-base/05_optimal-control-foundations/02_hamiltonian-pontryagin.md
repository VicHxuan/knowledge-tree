# 哈密顿函数与 Pontryagin 原理

## 1. 概述

[两段制动](./01_optimal-control-formulation.md#ocp-braking)给出的最优加速度都是 $-1$。如果允许每一瞬间都改变加速度，代价还能更低吗？Pontryagin 原理借助协态把终端代价对早期控制的影响传回来，给出沿整条轨迹必须满足的条件。

## 2. 基础与定义

### 2.1 问题与约定

考虑固定终止时间、固定初值、自由终态的正常情形，取代价乘子为 1。目标为 $J=\Phi(x(T))+\int_0^T\ell(x,u,t)dt$，$\dot x=f(x,u,t)$。把动力学作为等式约束，给每个状态分量配一个随时间变化的乘子，组成协态 $\lambda$。定义极小化约定的哈密顿函数 $H=\ell+\lambda^\top f$。

## 3. 核心原理

### 3.1 状态与协态

假设无状态路径约束，$f,\ell,\Phi$ 对状态光滑，下标表示列梯度。初值已知而终态可自由变化，所以状态从起点出发，协态的终值由终端代价决定

$$
\dot x=H_\lambda=f,\qquad\dot\lambda=-H_x,\qquad\lambda(T)=\Phi_x(x(T)).
$$

在允许的控制集合 $\mathcal U$ 内，最优控制几乎处处满足 $u_*(t)\in\arg\min_{u\in\mathcal U}H(x_*,u,\lambda,t)$。内部光滑解满足 $H_u=0$。终态约束会改变横截条件。

<details class="kt-derivation" id="pmp-variation">
<summary>协态与终端条件推导</summary>

增广泛函取 $\Phi(x(T))+\int[\ell+\lambda^\top(f-\dot x)]dt$。对状态求变分并对 $-\lambda^\top\delta\dot x$ 分部积分，得到内部系数 $H_x+\dot\lambda$ 和终端系数 $\Phi_x-\lambda(T)$。具体地，

$$
-\int_0^T\lambda^\top\delta\dot x\,dt
=-\lambda(T)^\top\delta x(T)+\int_0^T\dot\lambda^\top\delta x\,dt,
$$

其中 $\delta x(0)=0$。内部扰动与自由末端扰动的系数各自为零，得到协态方程与终端条件。对内部控制作光滑变分得到驻点条件，允许边界控制时用极小值原理的逐点最小化条件。

</details>

### 3.2 有界控制

若 $H$ 对标量控制仿射，写为 $H_0+\sigma(t)u$，且 $|u|\le u_{\max}$，则 $\sigma>0$ 时取 $-u_{\max}$，$\sigma<0$ 时取 $u_{\max}$。$\sigma=0$ 的区间需进一步分析奇异控制。

### 3.3 线性二次型

对 $\ell=\tfrac12(x^\top Qx+u^\top Ru)$、$\dot x=Ax+Bu$，取 $Q\succeq0,R\succ0$ 且控制无约束。由 $H_u=Ru+B^\top\lambda=0$ 得 $u=-R^{-1}B^\top\lambda$。若 $\Phi=x^\top P_fx/2$ 且 $P_f\succeq0$，代入 $\lambda=P(t)x$ 和 $\dot\lambda=\dot P x+P\dot x$，比较状态系数得到

$$
-\dot P=Q+A^\top P+PA-PBR^{-1}B^\top P,\qquad P(T)=P_f.
$$

[连续 LQR](../../02_classical-planning-control/04_tracking-control/02_lqr.md#lqr-hjb)使用无 $1/2$ 的代价，整体缩放不改变反馈律。

## 4. 实现与应用

### 4.1 边值问题

从状态初值与协态终值构成两点边值问题。打靶法调整未知协态初值。验收时同时检查动力学、协态、控制驻点及终端残差。

对制动例，状态是速度，控制是加速度。归一化后 $x(0)=2$、$T=1$、$\dot x=u$、$\ell=u^2/2$、$\Phi(x)=x^2/2$。协态始终等于末速度，因此最优加速度恒为 $-1$，连续控制没有进一步降低代价。

<details class="kt-derivation" id="pmp-braking">
<summary>制动协态与全局最优性</summary>

$H=u^2/2+\lambda u$ 与 $x$ 无关，所以 $\dot\lambda=0$，$\lambda(t)=x(1)$。$H$ 对 $u$ 严格凸，最小值在 $u=-\lambda$ 取得。积分得 $x(1)=2-x(1)=1$。

为验证全局最优性，对任意平方可积的控制改变量 $w$ 令 $u=-1+w$。末速度变为 $1+\int_0^1 w\,dt$。展开两项代价，一阶项抵消，剩下

$$
J(-1+w)-J(-1)=\tfrac12\left(\int_0^1 w\,dt\right)^2+\tfrac12\int_0^1 w^2\,dt\ge0.
$$

</details>

## 5. 分析与总结

Pontryagin 原理给出必要条件。凸性、二阶条件与候选轨迹比较进一步支持最优性判断。

## 6. 关联与参考

[MIT：LQR](https://underactuated.mit.edu/lqr.html)、[Trajectory Optimization](https://underactuated.mit.edu/trajopt.html)。

关联：[最优控制建模](./01_optimal-control-formulation.md)。
