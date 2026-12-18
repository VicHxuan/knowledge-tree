# 四旋翼几何控制

## 1. 概述

水平悬停时，若目标在前方，控制器需要向前的力，但旋翼只能沿机体推力轴施力。几何控制先求出跟踪所需的推力向量，把它分成当前姿态能提供的推力和需要转向的目标姿态，再由旋转误差求力矩。

## 2. 基础与定义

### 2.1 刚体状态

沿用[四旋翼平坦性模型](../03_trajectory-optimization/02_differential-flatness-minimum-snap.md#flatness-thrust-attitude)，世界系第三轴 $e_3$ 向上。$p,v$ 为世界系位置、速度，$R$ 将机体向量转到世界系，$\omega$ 为机体系角速度。质量 $m$、机体系惯量 $J$ 和重力加速度 $g$ 已知。输入为沿机体第三轴的推力大小 $f$ 和机体系力矩 $\tau$，忽略阻力有

$$
m\dot v=fRe_3-mge_3,\qquad
J\dot\omega+\omega\times J\omega=\tau.
$$

### 2.2 跟踪目标

参考轨迹给出 $p_d,v_d,a_d$ 与偏航。位置误差为 $e_p=p-p_d$，速度误差为 $e_v=v-v_d$。

## 3. 核心原理

### 3.1 位置与推力

若推力向量可自由指定，希望闭环满足 $m(\dot v-a_d)=-K_pe_p-K_ve_v$，用正定增益 $K_p,K_v$ 把偏差拉回零。由平动方程移项，加上重力补偿即可得到期望推力向量和目标第三轴

$$
F_d=-K_pe_p-K_ve_v+m(a_d+ge_3),\qquad b_{3d}=\frac{F_d}{\|F_d\|}.
$$

在 $F_d\ne0$ 且航向参考与第三轴不共线时，按[正交基构造](../03_trajectory-optimization/02_differential-flatness-minimum-snap.md#flatness-thrust-attitude)补齐 $R_d$。机体转到目标姿态前，只能沿当前单位轴 $Re_3$ 施力。令 $\|fRe_3-F_d\|^2$ 最小，得到投影 $f=F_d^\top Re_3$，再限制到可实现推力范围。

### 3.2 姿态误差

对相对旋转 $R_d^\top R$ 取反对称部分，得到当前相对目标的轴向误差。角速度也要在同一坐标系相减，先将目标角速度从目标机体系旋至当前机体系。由此定义

$$
e_R=\frac12(R_d^\top R-R^\top R_d)^\vee,
\qquad e_\omega=\omega-R^\top R_d\omega_d.
$$

其中 $\vee$ 将反对称矩阵转换为三维向量，$\omega_d=(R_d^\top\dot R_d)^\vee$。

### 3.3 力矩控制

令 $\widehat\omega v=\omega\times v$，控制律为

$$
\tau=-K_Re_R-K_\omega e_\omega+\omega\times J\omega
-J\left(\widehat\omega R^\top R_d\omega_d-R^\top R_d\dot\omega_d\right).
$$

正定增益 $K_R,K_\omega$ 决定恢复力矩与阻尼，后两项补偿刚体耦合与目标姿态变化。这里误差取当前减目标，负号写在反馈律中，与[级联控制](04_px4-controller-attitude-rate.md#kt-section-3)的误差顺序相反。

<details class="kt-derivation" id="geometric-error">
<summary>角速度误差动力学</summary>

由 $\dot R=R\widehat\omega$ 与 $\dot R_d=R_d\widehat\omega_d$，可得

$$
\dot e_\omega=\dot\omega+\widehat\omega R^\top R_d\omega_d-R^\top R_d\dot\omega_d.
$$

代入力矩控制律后，抵消前馈项，得到 $J\dot e_\omega=-K_Re_R-K_\omega e_\omega$。姿态误差与角速度误差耦合，稳定性分析还需利用旋转误差函数及其适用域。

</details>

## 4. 实现与应用

先由状态估计和参考轨迹算出位置、速度误差，再由 $F_d$ 与航向构造 $R_d$。对这个目标姿态求导得到 $\omega_d,\dot\omega_d$，计算时要计入位置反馈项的变化。最后根据姿态与角速度误差输出推力和力矩，交给执行器分配。检查坐标方向、惯量单位、旋转正交性、推力饱和和离散延迟。

<details class="kt-derivation" id="geometric-forward-tilt">
<summary>前向位置误差与初始俯仰力矩</summary>

取 $m=1$ 千克，$g=9.81\,\mathrm{m/s^2}$，$R=I$。目标在前方 1 米，当前与目标速度均为零，参考加速度为零。若前向位置增益为 2 牛顿每米，得到 $F_d=(2,0,9.81)^\top$ 牛顿。当前轴向投影为 9.81 牛顿，转向对准后同一向量的模长约为 10.01 牛顿。

取零航向，目标绕第二轴旋转 $\theta=\arctan(2/9.81)$。此时 $e_R=(0,-\sin\theta,0)^\top$。若只看姿态环对固定目标的初始响应，令目标角速度、目标角加速度与当前角速度均为零，取该轴反馈增益为 0.5 牛顿米，则俯仰力矩为 $0.5\sin\theta\approx0.100$ 牛顿米，推动机体第三轴朝前转动。

</details>

## 5. 分析与总结

几何控制避免欧拉角坐标奇异，但旋转空间的拓扑仍限制连续全局渐近稳定化。标准误差在相对旋转为 $180^\circ$ 时存在额外临界点，稳定结论需采用对应吸引域条件。

## 6. 关联与参考

- [Lee、Leok 与 McClamroch · Control of Complex Maneuvers for a Quadrotor UAV using Geometric Methods on SE(3)](https://arxiv.org/abs/1003.2005)
- [微分平坦性与最小 Snap](../03_trajectory-optimization/02_differential-flatness-minimum-snap.md)
- [级联姿态与角速度控制](04_px4-controller-attitude-rate.md)
