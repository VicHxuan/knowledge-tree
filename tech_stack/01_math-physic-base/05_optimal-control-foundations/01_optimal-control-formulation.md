# 最优控制问题建模

## 1. 概述

一台小车沿直线运动，当前速度为 2 m/s，希望 1 s 后尽量接近静止。急刹能减小末速度，代价是更大的加速度。把两种偏好写成一个目标，再用运动方程连接每一步，就能求出整段控制。

## 2. 基础与定义

### 2.1 状态与控制

状态 $x(t)$、控制 $u(t)$ 满足 $\dot x=f(x,u,t)$，给定初值 $x(0)=x_0$。终止时间 $T$ 可固定，也可作为变量。小车例只关心速度，所以取 $x$ 为速度、$u$ 为加速度，$\dot x=u$。取 1 s、1 m/s 为时间和速度单位，以下算例用归一化数值。

## 3. 核心原理

### 3.1 目标与约束

用 $\Phi$ 衡量终端偏差，用 $\ell$ 表示单位时间内的运行代价，累积两者得到

$$
\min_{x,u}\ \Phi(x(T))+\int_0^T\ell(x(t),u(t),t)dt
$$

满足动力学、路径约束 $g(x,u,t)\le0$ 与终端条件。运行代价、终端代价和约束分别表达过程偏好、末端目标与可行范围。

### 3.2 直接离散化

将时域分为 $N$ 段，步长 $h=T/N$，记 $x_k=x(kh)$，每段控制 $u_k$ 保持不变。积分动力学得到 $x_{k+1}=F_h(x_k,u_k,kh)$。用左端点近似运行代价积分，目标为 $\Phi(x_N)+h\sum_{k=0}^{N-1}\ell(x_k,u_k,kh)$。

单次打靶由控制递推全部状态，多重打靶引入节点状态与连续性约束，配点通过局部多项式约束动力学。

### 3.3 动态规划与变分

动态规划以最优剩余代价连接相邻时刻。变分法对轨迹扰动构造必要条件，形成协态与哈密顿系统。

<details class="kt-derivation" id="ocp-euler-lagrange">
<summary>欧拉—拉格朗日条件</summary>

对固定两端的 $J=\int L(x,\dot x,t)dt$，扰动 $x+\epsilon\eta$ 且 $\eta(0)=\eta(T)=0$。一阶变分经分部积分为 $\delta J=\int[L_x-\frac d{dt}L_{\dot x}]^\top\eta\,dt$。任意扰动下驻值要求 $L_x-\frac d{dt}L_{\dot x}=0$。

</details>

## 4. 实现与应用

### 4.1 建模流程

取 $T=1$、$x_0=2$，末速度自由，$\Phi(x)=x^2/2$、$\ell=u^2/2$。均分成两段后，最优加速度均为 $-1$，速度从 2 经 1.5 降到 1。若强制停车，需另加 $x_N=0$，最优控制会发生变化。

<details class="kt-derivation" id="ocp-braking">
<summary>两段制动的直接求解</summary>

每段 $h=1/2$，故 $x_2=2+(u_0+u_1)/2$，代价为 $J=x_2^2/2+(u_0^2+u_1^2)/4$。对 $u_k$ 求导得到 $(x_2+u_k)/2=0$。于是 $u_0=u_1=-x_2$，代回得到 $x_2=2-x_2=1$。目标严格凸，最小代价为 $1/2+1/2=1$。

若固定 $x_2=0$，则 $u_0+u_1=-4$，两者相等时平方和最小。此时两段都取 $-2$，总代价为 2。

</details>

对每个节点检查动力学缺陷 $x_{k+1}-F_h(x_k,u_k,kh)$，再用更细网格检查路径约束。[Pontryagin 原理](./02_hamiltonian-pontryagin.md#pmp-braking)可以直接从连续方程复核本例的解。

## 5. 分析与总结

模型、目标和数值离散化分别引入假设。优化后的离散节点满足条件时，仍需验证节点之间的连续轨迹。

## 6. 关联与参考

[MIT：Trajectory Optimization](https://underactuated.mit.edu/trajopt.html)。

关联：[Pontryagin 原理](./02_hamiltonian-pontryagin.md)、[LQR](../../02_classical-planning-control/04_tracking-control/02_lqr.md)。
