# SO(3)、SE(3) 与四元数

## 1. 概述

[坐标变换](./02_coordinate-transforms.md#frames-point-roundtrip)把机体前方 2.2 m 的点转到世界系。若偏航估计还差 0.01 rad，点的位置会偏移多少？将姿态改变量写成旋转向量，就能先估算点的偏移，再用保持正交性的旋转矩阵更新姿态。

## 2. 基础与定义

### 2.1 群与局部坐标

$SO(3)=\{R\mid R^\top R=I,\det R=1\}$，$SE(3)$ 由旋转和平移组成。旋转向量 $\phi\in\mathbb R^3$ 的方向是转轴，长度是以弧度计的转角。用反对称矩阵表示叉乘，即，$[\phi]_\times v=\phi\times v$。

### 2.2 四元数约定

使用标量在前的单位 Hamilton 四元数 $q=(w,v)$，表示机体系到世界系的旋转。$q$ 与 $-q$ 表示同一旋转。

## 3. 核心原理

### 3.1 旋转指数映射

把转角均分成许多小步，每步用 $I+[\phi]_\times/n$ 近似。$n\to\infty$ 时连乘趋于矩阵指数 $\exp([\phi]_\times)$。令 $\theta=\|\phi\|$，其 Rodrigues 公式为

$$
\operatorname{Exp}(\phi)=I+\frac{\sin\theta}{\theta}[\phi]_\times+
\frac{1-\cos\theta}{\theta^2}[\phi]_\times^2.
$$

由 $[\phi]_\times^3=-\theta^2[\phi]_\times$ 可将指数级数的奇次项、偶次项分别合并为上式两项。小角度下两项系数分别趋于 1 和 $1/2$。右扰动定义为 $R'=R\operatorname{Exp}(\delta\phi)$，左扰动定义为 $R'=\operatorname{Exp}(\delta\phi)R$。

当 $R$ 将机体系映到世界系时，右扰动用机体轴表示，左扰动用世界轴表示。对固定的机体系位移 $p$，右扰动导致的一阶变化为 $-R[p]_\times\delta\phi$。

<details class="kt-derivation" id="so3-point-jacobian">
<summary>旋转点的扰动雅可比</summary>

右扰动下 $R'p\approx R(I+[\delta\phi]_\times)p=Rp-R[p]_\times\delta\phi$，所以 $\partial(R'p)/\partial\delta\phi=-R[p]_\times$。左扰动给出 $-[Rp]_\times$。两种结果对应不同的增量坐标系。

</details>

### 3.2 四元数与插值

同一旋转可存为四个标量。令 $q$ 通过 Hamilton 乘法将纯四元数 $(0,p)$ 映为 $q(0,p)q^{-1}$，取其向量部分即得 $R(q)p$。绕单位轴 $\phi/\theta$ 旋转 $\theta$ 的四元数和旋转矩阵为

$$
q=\left(\cos\frac\theta2,\frac{\phi}{\theta}\sin\frac\theta2\right),\qquad
R(q)=(w^2-v^\top v)I+2vv^\top+2w[v]_\times.
$$

零角度时取 $q=(1,0,0,0)$。SLERP 沿单位球面插值。先按内积符号选择等价四元数，使插值采用较短弧。两个姿态很接近时用归一化线性插值处理数值极限。

### 3.3 刚体位姿增量

位置与姿态同时修正时，取平移在前的增量 $\xi=(\rho,\phi)$。将 $[\phi]_\times$ 和 $\rho$ 放入 $\xi^\wedge$ 的左上角与右上列，末行全零。指数级数的右上列为 $\sum_{k=0}^\infty[\phi]_\times^k\rho/(k+1)!$，因此平移增量也受转动影响。记其系数矩阵为左雅可比 $J_l$，则

$$
\exp(\xi^\wedge)=\begin{bmatrix}\operatorname{Exp}(\phi)&J_l(\phi)\rho\\0&1\end{bmatrix},
$$

$$
J_l=I+\frac{1-\cos\theta}{\theta^2}[\phi]_\times+
\frac{\theta-\sin\theta}{\theta^3}[\phi]_\times^2.
$$

对位姿 $T=(R,t)$，由 $(\operatorname{Ad}_T\xi)^\wedge=T\xi^\wedge T^{-1}$ 得到位姿伴随 $\operatorname{Ad}_T=\begin{bmatrix}R&[t]_\times R\\0&R\end{bmatrix}$，用于在不同参考系之间转换局部增量。

## 4. 实现与应用

### 4.1 局部更新

固定机体原点，在原偏航 $+\pi/2$ 上再加 $0.01$ rad，世界系中的点沿第一轴约移动 $-0.022$ m。该量可以直接检验[点云配准](../../02_classical-planning-control/01_perception-slam/02_fast-lio.md)中旋转雅可比的符号。

<details class="kt-derivation" id="so3-point-update">
<summary>偏航修正的线性化误差</summary>

取 $p=(2.2,0,0)^\top$ m，右扰动 $\delta\phi=(0,0,\epsilon)^\top$。由 $R=R_z(\pi/2)$ 得

$$
(R'-R)p=2.2(-\sin\epsilon,\cos\epsilon-1,0)^\top.
$$

雅可比预测为 $(-2.2\epsilon,0,0)^\top$。在 $\epsilon=0.01$ 时，第二轴遗漏的位移约为 $-0.00011$ m。把角度减半，该项的绝对误差约降至四分之一。

</details>

状态估计中先在切空间求增量，再通过指数映射更新旋转。检查零增量、单位范数、旋转矩阵正交性，以及解析雅可比与有限差分的一致性。

## 5. 分析与总结

旋转存储、误差定义和增量方向共同决定公式。局部三维增量适合优化，矩阵和四元数适合表示完整姿态。

几何学习可以从旋转群的局部坐标继续。对三维输入整体施加旋转 $R$，若输出表示距离，期望 $f(Rx)=f(x)$。若输出表示同一坐标系下的方向，期望 $f(Rx)=Rf(x)$。这给出了区分旋转不变性与等变性的直接检验。

## 6. 关联与参考

[Lynch 与 Park：Modern Robotics](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)，第 3 章。

关联：[坐标变换](./02_coordinate-transforms.md)、[FAST-LIO](../../02_classical-planning-control/01_perception-slam/02_fast-lio.md)。
