# 四旋翼动力学建模

## 1. 概述

[差动推力算例](./01_rigid-body-dynamics.md#rigid-roll-couple)中总推力保持 9.81 N，1 kg 的机体却在 0.1 s 后滚转了 0.01 rad。此时推力已有水平分量，飞行器产生侧向加速度。要从电机转速算到平动加速度，必须先求推力和力矩，再更新推力方向。

## 2. 基础与定义

### 2.1 坐标与输入

采用世界系 $z$ 轴向上，$R$ 为机体到世界旋转，机体 $e_3$ 为正推力方向。$f\ge0$ 为总推力，$\tau$ 为机体系力矩，$g>0$ 为重力加速度大小。记 $e_3=(0,0,1)^\top$，世界系重力加速度向量为 $-ge_3$。质量 $m$、机体系惯量 $J$、机体系角速度 $\omega$ 和世界系速度 $v$ 沿用[刚体动力学](./01_rigid-body-dynamics.md)。

## 3. 核心原理

### 3.1 耦合动力学

世界系合外力由重力和旋转后的机体推力相加得到。代入牛顿和欧拉方程，有

$$
m\dot v=-mg e_3+fRe_3,\qquad
J\dot\omega=\tau-\omega\times J\omega,\qquad\dot R=R[\omega]_\times.
$$

该模型采用刚体、集中推力近似。阻力和执行器动态可作为额外模型项。

### 3.2 控制分配

给定第 $i$ 个转子的角速率 $\Omega_i$ 和与转速单位匹配的标定系数 $k_f$，其推力近似为 $f_i=k_f\Omega_i^2$，反扭矩符号由旋向决定。令 $r_i$ 是转子相对质心的机体系位移，$k_m$ 为反扭矩系数，$s_i\in\{-1,1\}$ 表示反扭矩方向。叠加各转子贡献得到

$$
\begin{bmatrix}f\\\tau\end{bmatrix}=B\begin{bmatrix}\Omega_1^2&\cdots&\Omega_4^2\end{bmatrix}^\top.
$$

$B$ 的第 $i$ 列顶部是 $k_f$，下方三项是 $k_f(r_i\times e_3)+s_i k_m e_3$。转速平方的非负与上限限制可实现的合力及力矩。

### 3.3 平坦输出与悬停

理想模型采用位置与偏航作为平坦输出。给定期望加速度 $a_d$，由平动方程反求所需推力向量 $F_d$。其长度给出推力大小，非零时的单位方向给出机体第三轴

$$
F_d=m(a_d+ge_3),\qquad f_d=\|F_d\|,\qquad b_{3d}=F_d/\|F_d\|.
$$

将偏航给出的水平参考方向投影到垂直于 $b_{3d}$ 的平面。若投影非零，归一化得到第一轴，第三轴叉乘第一轴得到第二轴。沿[平坦映射](../../02_classical-planning-control/03_trajectory-optimization/02_differential-flatness-minimum-snap.md)继续求导，高阶位置导数用于角速度与力矩。悬停满足 $f=mg$、$Re_3=e_3$。在该配平点附近可线性化。

<details class="kt-derivation" id="quadrotor-hover">
<summary>悬停附近的水平加速度</summary>

取小滚转 $\varphi$、小俯仰 $\vartheta$，偏航为零，$Re_3\approx(\vartheta,-\varphi,1)^\top$。令 $f=mg+\delta f$，一阶近似给出 $\ddot x\approx g\vartheta$、$\ddot y\approx-g\varphi$、$\ddot z\approx\delta f/m$。

</details>

## 4. 实现与应用

### 4.1 建模验证

沿用开头的滚转算例，令偏航与俯仰为零。0.1 s 时 $Re_3=(0,-\sin0.01,\cos0.01)^\top$，所以横向加速度约为 $-0.0981\,\mathrm{m/s^2}$，竖直加速度约为 $-0.00049\,\mathrm{m/s^2}$。小角度近似保留前者，忽略竖直加速度的二阶变化。

核对电机编号、旋向、单位及推力轴。以悬停配平和单轴小扰动验证符号，再比较推力饱和与执行器响应对轨迹的影响。

## 5. 分析与总结

动力学定义输入能产生什么运动，平坦映射定义轨迹导数如何转为前馈量。可执行性还取决于输入范围与模型误差。

## 6. 关联与参考

[Lynch 与 Park：Modern Robotics](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)。

关联：[微分平坦与最小导数轨迹](../../02_classical-planning-control/03_trajectory-optimization/02_differential-flatness-minimum-snap.md)、[执行器动力学](../../02_classical-planning-control/04_tracking-control/06_tracking-latency-and-actuator-dynamics.md)。
