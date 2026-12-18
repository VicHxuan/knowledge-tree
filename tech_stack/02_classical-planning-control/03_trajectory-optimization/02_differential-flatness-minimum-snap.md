# 微分平坦性与最小 Snap

## 1. 概述

[三次轨迹](01_trajectory-representation-parameterization.md#trajectory-cubic-time)指定了每一刻的位置、速度和加速度。换成四旋翼来飞，同样的加速度要靠多大推力、怎样的姿态实现？若要算出让机体转动的力矩，还需要哪些导数？对于微分平坦系统，只要规划一组平坦输出，就能由它们在每个时刻的取值和有限阶导数直接恢复全部状态与控制输入。

将平坦输出的高阶导数作为虚拟控制输入，各阶导数就构成线性积分链。对位置的四阶积分链，最小 Snap 通过最小化虚拟输入的平方积分来选择平滑轨迹。

## 2. 基础与定义

### 2.1 非线性动力学系统

设状态为 $x\in\mathbb R^n$，控制输入为 $u\in\mathbb R^m$。连续时间系统满足

$$
\dot x=F(x,u).
$$

当输入以仿射形式进入动力学时，$F(x,u)=f(x)+g(x)u$。给定初始状态和控制输入，沿动力学积分得到

$$
x(t)=x(0)+\int_0^t F(x(\sigma),u(\sigma))\,d\sigma.
$$

轨迹规划给定起点、终点和运动约束，要求找到一对满足动力学的函数 $x(t),u(t)$。如果能用一组自由选择的函数同时表示二者，就可以将规划变量集中到这组函数上。

### 2.2 微分平坦性

对于具有 $m$ 个独立输入的系统，选取 $m$ 个输出组成向量 $z$。沿系统轨迹，用状态、输入及输入的有限阶导数定义

$$
z=\Phi(x,u,\dot u,\ldots,u^{(q)}).
$$

如果在某个局部区域内，$z$ 的各分量可以独立指定，且足够光滑的输出轨迹与系统轨迹一一对应，就可以用 $z$ 参数化系统轨迹。**微分平坦性**进一步要求这种参数化只用到有限阶导数，即存在重构映射

$$
\begin{aligned}
x&=\Psi_x(z,\dot z,\ldots,z^{(r_x)}),\\
u&=\Psi_u(z,\dot z,\ldots,z^{(r_u)}).
\end{aligned}
$$

满足这些条件的 $z$ 称为**平坦输出**。验证候选输出时，需要检查两个方向。

1. 从系统轨迹求出 $z$，再用 $\Psi_x,\Psi_u$ 恢复原来的 $x,u$。
2. 在映射有效域内任取足够光滑的 $z(t)$。重构出的轨迹应当产生指定的 $z(t)$，并在每个时刻满足原动力学方程

$$
\frac{d}{dt}\Psi_x=F(\Psi_x,\Psi_u).
$$

这条恒等式使动力学方程在轨迹构造时就得到满足。求某一时刻的状态与输入只需该时刻的输出及其导数。

### 2.3 平坦输出的选取与验证

质量为 $M$ 的质点沿直线运动，受到外力 $u$ 和二次阻力，阻力系数为 $c_d$。动力学为

$$
M\ddot p=u-c_d\dot p\,|\dot p|.
$$

取位置 $z=p$。一阶导数给出速度，二阶导数给出加速度。由动力学方程解出外力，得到

$$
x=\begin{bmatrix}z\\\dot z\end{bmatrix},
\qquad
u=M\ddot z+c_d\dot z\,|\dot z|.
$$

给定任意二次连续可微的 $z(t)$，上述外力恰好产生加速度 $\ddot z$。位置因此是这个系统的平坦输出。

<details class="kt-derivation" id="flatness-drag-verification">
<summary>非线性阻力模型的动力学验证</summary>

记 $x_1=p$、$x_2=\dot p$。将重构的状态与外力代入原方程右侧，有

$$
\begin{aligned}
F(\Psi_x,\Psi_u)
&=\begin{bmatrix}
\dot z\\
\bigl(M\ddot z+c_d\dot z|\dot z|-c_d\dot z|\dot z|\bigr)/M
\end{bmatrix}\\
&=\begin{bmatrix}\dot z\\\ddot z\end{bmatrix}
=\frac{d}{dt}\Psi_x.
\end{aligned}
$$

从重构状态取第一分量，得到 $x_1=z$。反向代入实际轨迹 $z=p$，也恢复了原来的位置、速度和外力。

</details>

<details class="kt-derivation" id="flatness-position-velocity">
<summary>位置与速度的平坦性比较</summary>

若改取速度 $z=\dot p$，外力仍可写成 $u=M\dot z+c_d z|z|$。位置则满足

$$
p(t)=p(0)+\int_0^t z(\sigma)\,d\sigma.
$$

两条相差常数的位置轨迹 $p(t)$ 与 $p(t)+a$ 具有完全相同的速度及其各阶导数。速度无法区分这两个状态，因此单独选择速度不满足完整重构条件。

</details>

## 3. 核心原理

### 3.1 虚拟控制输入

选取统一阶数 $s\ge\max\{r_x+1,r_u\}$。这样，零至 $s-1$ 阶导数就足以恢复状态。将它们堆叠成规划状态 $\xi$，再将决定 $\xi$ 如何变化的第 $s$ 阶导数定义为虚拟控制输入 $v$。

$$
\xi=z^{[s-1]}=
\begin{bmatrix}
z\\ \dot z\\ \vdots\\ z^{(s-1)}
\end{bmatrix},
\qquad v=z^{(s)}.
$$

上标 $[s-1]$ 表示从零阶到 $s-1$ 阶的全部导数，上标 $(s)$ 单指第 $s$ 阶导数。状态和输入的重构关系简写为

$$
\begin{aligned}
x&=\Psi_x\bigl(z^{[s-1]}\bigr)=\Psi_x(\xi),\\
u&=\Psi_u\bigl(z^{[s]}\bigr)=\Psi_u(\xi,v).
\end{aligned}
$$

| 变量 | 原始动力学空间 | 平坦输出空间 |
| --- | --- | --- |
| 状态 | $x\in\mathbb R^n$ | $\xi\in\mathbb R^{ms}$ |
| 输入 | $u\in\mathbb R^m$ | $v\in\mathbb R^m$ |
| 阻力质点的输入 | 施加的外力 | 指定的加速度 |

对于阻力质点，取 $s=2$，得到 $v=\ddot z$。规划器指定加速度后，所需外力为

$$
u=Mv+c_d\dot z\,|\dot z|.
$$

### 3.2 线性积分链

逐项对 $\xi$ 求导，前 $s-1$ 项的导数分别等于下一项，末项的导数等于 $v$，即

$$
\dot\xi=
\frac{d}{dt}
\begin{bmatrix}z\\\dot z\\\vdots\\z^{(s-1)}\end{bmatrix}
=
\begin{bmatrix}\dot z\\\ddot z\\\vdots\\v\end{bmatrix}.
$$

对第 $i$ 个输出分量，令 $\xi_i=(z_i,\dot z_i,\ldots,z_i^{(s-1)})^\top$，则

$$
\dot\xi_i=A_s\xi_i+B_sv_i,\qquad v_i=z_i^{(s)},
$$

$$
A_s=
\begin{bmatrix}
0&1& &0\\
 &\ddots&\ddots& \\
 & &0&1\\
0& & &0
\end{bmatrix},
\qquad
B_s=\begin{bmatrix}0\\\vdots\\0\\1\end{bmatrix}.
$$

$A_s$ 的第一条上对角线全为 1，其余元素为 0。给定零至 $s-1$ 阶导数的初值，从 $v_i$ 开始依次积分 $s$ 次就得到 $z_i$。因此，$m$ 个输出分量对应 $m$ 条相互独立的积分链。

积分链来自各阶导数之间的关系。微分平坦性保证这些链生成的轨迹能够通过 $\Psi_x,\Psi_u$ 恢复为原系统的运动。

<details class="kt-derivation" id="flatness-triple-integrator">
<summary>三阶积分链推导</summary>

取标量输出 $z$，令 $v=z^{(3)}$。三条微分方程合写为

$$
\frac{d}{dt}
\begin{bmatrix}z\\\dot z\\\ddot z\end{bmatrix}
=
\begin{bmatrix}0&1&0\\0&0&1\\0&0&0\end{bmatrix}
\begin{bmatrix}z\\\dot z\\\ddot z\end{bmatrix}
+\begin{bmatrix}0\\0\\1\end{bmatrix}v.
$$

从最后一行向上逐次积分，得到

$$
\begin{aligned}
\ddot z(t)&=\ddot z(0)+\int_0^t v(\sigma)\,d\sigma,\\
\dot z(t)&=\dot z(0)+\int_0^t \ddot z(\sigma)\,d\sigma,\\
z(t)&=z(0)+\int_0^t \dot z(\sigma)\,d\sigma.
\end{aligned}
$$

若直接规划 $z(t)$，沿相反方向求导即可得到各阶状态和 $v(t)$。

</details>

<details class="kt-derivation" id="flatness-drag-integrator">
<summary>非线性阻力模型的积分链</summary>

将 $u=Mv+c_d\dot z|\dot z|$ 代入质点动力学，得到

$$
M\ddot z=Mv+c_d\dot z|\dot z|-c_d\dot z|\dot z|=Mv.
$$

以 $\xi=(z,\dot z)^\top$ 为状态，得到

$$
\dot\xi=\begin{bmatrix}0&1\\0&0\end{bmatrix}\xi
+\begin{bmatrix}0\\1\end{bmatrix}v.
$$

在这个模型中，$\ddot z=v$ 精确成立。阻力的非线性保留在从指定加速度计算外力的映射中。

</details>

### 3.3 四旋翼的微分平坦性

采用[四旋翼动力学](../../01_math-physic-base/04_dynamics/02_quadrotor-dynamics.md)中的理想刚体模型。世界系竖直向上为 $e_3$，$R=[b_1\ b_2\ b_3]$ 将机体系向量变换到世界系。质量为 $M$，转动惯量为 $J$，机体系角速度为 $\omega$。状态和输入为

$$
x=(p,\dot p,R,\omega),\qquad u=(f,\tau),
$$

其中 $f$ 为沿 $b_3$ 的总推力大小，$\tau$ 为机体系力矩。平动、姿态和转动方程为

$$
\begin{aligned}
M\ddot p&=fRe_3-Mge_3,\\
\dot R&=R\widehat\omega,\\
J\dot\omega+\omega\times J\omega&=\tau.
\end{aligned}
$$

这里 $\widehat\omega\,a=\omega\times a$，符号 $\vee$ 将反对称矩阵还原为向量。

位置轨迹决定了所需的合力。由平动方程，令 $a_f=\ddot p+ge_3$，当 $\|a_f\|>0$ 时，推力的大小与方向为

$$
f=M\|a_f\|,\qquad b_3=\frac{a_f}{\|a_f\|}.
$$

固定 $b_3$ 后，姿态还剩绕该轴旋转的一个自由度。用航向角 $\psi$ 确定这一自由度，取平坦输出

$$
z=(p_x,p_y,p_z,\psi)^\top.
$$

在 $b_3^\top e_3>0$ 的区域内，采用 Z-X-Y 欧拉角中的航向角。由水平参考方向 $b_{1c}=(\cos\psi,\sin\psi,0)^\top$ 构造

$$
b_2=\frac{b_3\times b_{1c}}{\|b_3\times b_{1c}\|},
\qquad b_1=b_2\times b_3.
$$

由姿态运动学求出角速度，再对角速度求导，便能通过转动方程恢复力矩。

$$
\omega=(R^\top\dot R)^\vee,\qquad
\tau=J\dot\omega+\omega\times J\omega.
$$

| 恢复变量 | 位置最高阶导数 | 航向最高阶导数 |
| --- | --- | --- |
| 位置、速度 | $p,\dot p$ | — |
| 推力 $f$ | $\ddot p$ | — |
| 姿态 $R$ | $\ddot p$ | $\psi$ |
| 角速度 $\omega$ | $p^{(3)}$ | $\dot\psi$ |
| 角加速度 $\dot\omega$、力矩 $\tau$ | $p^{(4)}$ | $\ddot\psi$ |

至此，位置到四阶、航向到二阶的导数已经确定全部状态与输入。位置和航向可以分别采用四阶与二阶积分链。若统一取 $s=4$，规划状态还包含航向的二阶和三阶导数。

<details class="kt-derivation" id="flatness-thrust-attitude">
<summary>推力与姿态重构</summary>

由 $Re_3=b_3$ 与 $\|b_3\|=1$，对 $fb_3=Ma_f$ 取模长得到 $f=M\|a_f\|$，再除以 $f$ 得到 $b_3$。

$b_2$ 同时垂直于 $b_3$ 和 $b_{1c}$。由 $b_1=b_2\times b_3$ 可知三个机体轴构成右手正交基。在所选区域内，$b_3$ 具有正竖直分量，与水平的 $b_{1c}$ 不共线。利用三重积，

$$
(b_3\times b_{1c})\times e_3=(b_3^\top e_3)b_{1c},
$$

因此，航向可以由机体第二轴的水平投影确定。

$$
b_{1c}=\frac{b_2\times e_3}{\|b_2\times e_3\|},
\qquad
\psi=\operatorname{atan2}(-b_{2x},b_{2y}).
$$

航向取局部连续分支。将 $f$ 与 $R$ 代回平动方程，得到 $fRe_3-Mge_3=M\ddot p$。

</details>

<details class="kt-derivation" id="flatness-angular-velocity">
<summary>角速度重构</summary>

对单位向量 $b=w/\|w\|$ 求导。由 $w=\|w\|b$ 及 $b^\top\dot b=0$，得到

$$
\frac{d}{dt}\|w\|=b^\top\dot w,\qquad
\dot b=\frac{(I-bb^\top)\dot w}{\|w\|}.
$$

取 $w=a_f$，便得到推力方向的变化率

$$
\dot b_3=\frac{(I-b_3b_3^\top)p^{(3)}}{\|a_f\|}.
$$

令 $h=b_3\times b_{1c}$，则

$$
\begin{aligned}
\dot b_{1c}&=\dot\psi\,e_3\times b_{1c},\\
\dot h&=\dot b_3\times b_{1c}+b_3\times\dot b_{1c},\\
\dot b_2&=\frac{(I-b_2b_2^\top)\dot h}{\|h\|},\\
\dot b_1&=\dot b_2\times b_3+b_2\times\dot b_3.
\end{aligned}
$$

将三列拼成 $\dot R$。对 $R^\top R=I$ 求导可知 $R^\top\dot R$ 为反对称矩阵。左乘 $R^\top$ 消去姿态运动学方程中的 $R$，得到 $\widehat\omega=R^\top\dot R$。

</details>

<details class="kt-derivation" id="flatness-angular-acceleration">
<summary>角加速度与力矩重构</summary>

记 $\ell=\|w\|$，对 $w=\ell b$ 求两次导数得到

$$
\ddot w=\ddot\ell b+2\dot\ell\dot b+\ell\ddot b.
$$

利用 $b^\top\ddot b=-\|\dot b\|^2$ 分解切向和法向分量，得到

$$
\ddot b=
\frac{(I-bb^\top)\ddot w-2\dot\ell\dot b}{\ell}
-\|\dot b\|^2 b.
$$

先取 $w=a_f$、$\ddot w=p^{(4)}$ 求 $\ddot b_3$。再取 $w=h$ 求 $\ddot b_2$，其中

$$
\begin{aligned}
\ddot b_{1c}&=\ddot\psi\,e_3\times b_{1c}-\dot\psi^2 b_{1c},\\
\ddot h&=\ddot b_3\times b_{1c}
+2\dot b_3\times\dot b_{1c}+b_3\times\ddot b_{1c}.
\end{aligned}
$$

由 $\ddot b_1=\ddot b_2\times b_3+2\dot b_2\times\dot b_3+b_2\times\ddot b_3$ 补齐 $\ddot R$。对 $\dot R=R\widehat\omega$ 求导，

$$
\ddot R=R\widehat\omega^2+R\widehat{\dot\omega},
\qquad
\dot\omega=(R^\top\ddot R-\widehat\omega^2)^\vee.
$$

将 $\omega,\dot\omega$ 代入 $\tau=J\dot\omega+\omega\times J\omega$，得到产生该姿态轨迹所需的力矩。

</details>

### 3.4 平坦空间的轨迹优化

设 $L(x,u)$ 为瞬时代价，$\rho(T)$ 为时间代价，$\mathcal G_D(x,u)\le 0$ 表示状态和输入限制。给定初末状态 $x_0,x_f$，原始最优控制问题为

$$
\begin{aligned}
\min_{x,u,T}\quad &\int_0^T L(x,u)\,dt+\rho(T)\\
\text{s.t.}\quad &\dot x=F(x,u),\\
&x(0)=x_0,\quad x(T)=x_f,\\
&\mathcal G_D(x,u)\le 0.
\end{aligned}
$$

代入平坦性映射，用积分链描述 $\xi$ 的演化，得到

$$
\begin{aligned}
\min_{\xi,v,T}\quad
&\int_0^T L\bigl(\Psi_x(\xi),\Psi_u(\xi,v)\bigr)\,dt+\rho(T)\\
\text{s.t.}\quad
&\dot\xi=A\xi+Bv,\\
&\Psi_x(\xi(0))=x_0,\quad \Psi_x(\xi(T))=x_f,\\
&\mathcal G_D\bigl(\Psi_x(\xi),\Psi_u(\xi,v)\bigr)\le 0.
\end{aligned}
$$

$A,B$ 由各分量的积分链按 $\xi$ 的堆叠顺序组装。若直接用多项式表示 $z(t)$，由求导得到的 $\xi$ 和 $v$ 自动满足积分链方程。此时只需在轨迹参数上施加边界条件和其余约束。

例如，四旋翼的推力上限可写成

$$
M\|\ddot p+ge_3\|\le f_{\max}.
$$

三个位置分量各有一条积分链，这个约束仍将三个方向的加速度联系在一起。

### 3.5 最小 Snap

为衡量轨迹的平滑性，选取虚拟控制输入的加权平方积分作为代价。给定正定权重 $W$，有

$$
\begin{aligned}
J_s&=\int_0^T v^\top Wv\,dt+\rho(T)\\
&=\int_0^T \bigl(z^{(s)}\bigr)^\top Wz^{(s)}\,dt+\rho(T).
\end{aligned}
$$

对位置轨迹，惩罚的导数阶数决定平滑目标。

| 阶数 | 虚拟输入 | 平滑目标 |
| --- | --- | --- |
| 2 | $\ddot p$ | 最小加速度 |
| 3 | $p^{(3)}$ | 最小 Jerk |
| 4 | $p^{(4)}$ | 最小 Snap |

四旋翼的力矩重构涉及位置四阶导数，因此可以选择惩罚这一项。给定航向轨迹和 $N$ 段的时长 $T_i$，对各轴取单位权重，位置轨迹的最小 Snap 问题为

$$
\min_p\sum_{i=1}^N\int_0^{T_i}
\|p_i^{(4)}(\sigma)\|^2\,d\sigma.
$$

其中 $\sigma$ 为段内时间。轨迹通过指定路径点，满足首尾导数条件，并在接点保持位置到三阶导数连续。仅有这些边界与连接条件时，段内最优性条件为 $p_i^{(8)}=0$，因此每段至多为七次多项式。

<details class="kt-derivation" id="snap-polynomial-degree">
<summary>最小 Snap 的多项式阶数</summary>

取单轴单段轨迹 $p$，用 $\eta$ 表示扰动，令其零至三阶导数在两端均为零。沿扰动方向的代价变化率为

$$
\delta J=
\left.\frac{d}{d\varepsilon}J[p+\varepsilon\eta]\right|_{\varepsilon=0}
=2\int_0^T p^{(4)}\eta^{(4)}\,dt.
$$

连续分部积分四次，

$$
\begin{aligned}
\frac{\delta J}{2}
={}&\left[p^{(4)}\eta^{(3)}-p^{(5)}\ddot\eta
+p^{(6)}\dot\eta-p^{(7)}\eta\right]_0^T\\
&+\int_0^T p^{(8)}\eta\,dt.
\end{aligned}
$$

边界项为零，段内扰动任意。由 $\delta J=0$ 得 $p^{(8)}=0$。逐次积分得到

$$
p(t)=\sum_{r=0}^7 c_rt^r.
$$

对分段轨迹，在每段内部单独选取这样的扰动即可确定各段的次数上界。各段的总代价共同决定接点处的自由导数。

</details>

### 3.6 二次规划

取单轴多项式 $p_i(\sigma)=\sum_{r=0}^7 c_{ir}\sigma^r$。将各段系数堆叠为 $c$，总平滑代价为 $c^\top Qc$，其中 $Q$ 由各段矩阵 $Q_i$ 按块对角排列。第 $i$ 段的矩阵元素为

$$
(Q_i)_{rk}=\begin{cases}
\dfrac{r!k!}{(r-4)!(k-4)!}\dfrac{T_i^{r+k-7}}{r+k-7},&r,k\ge4,\\
0,&\text{其余情况}.
\end{cases}
$$

将路径点、端点导数和段间连续性写为 $A_{\rm eq}c=b$。给每行等式配一个乘子，构造 $c^\top Qc+\nu^\top(A_{\rm eq}c-b)$。分别对 $c$ 与 $\nu$ 求导并令其为零，得到 KKT 方程

$$
\begin{bmatrix}2Q&A_{\rm eq}^\top\\A_{\rm eq}&0\end{bmatrix}
\begin{bmatrix}c\\\nu\end{bmatrix}
=\begin{bmatrix}0\\b\end{bmatrix},
$$

其中 $\nu$ 为拉格朗日乘子。约束独立且 $Q$ 在 $A_{\rm eq}$ 的零空间上正定时，系数解唯一。

<details class="kt-derivation" id="snap-integral">
<summary>平滑矩阵推导</summary>

对 $r\ge4$，单项式 $\sigma^r$ 的四阶导数为 $r!\sigma^{r-4}/(r-4)!$。代入单轴单段代价并逐项积分，得到

$$
\begin{aligned}
J_i&=\int_0^{T_i}\left(\sum_{r=4}^7\frac{r!c_{ir}}{(r-4)!}\sigma^{r-4}\right)^2d\sigma\\
&=\sum_{r,k=4}^7c_{ir}c_{ik}
\frac{r!k!}{(r-4)!(k-4)!}
\int_0^{T_i}\sigma^{r+k-8}\,d\sigma.
\end{aligned}
$$

积分给出 $T_i^{r+k-7}/(r+k-7)$，即得到矩阵 $Q_i$。三维位置的代价等于三个坐标轴代价之和。

</details>

### 3.7 边界导数参数化

每段七次多项式有八个系数。将两端的位置、速度、加速度和 Jerk 组成八维向量 $d_i$，则 $d_i=D_i c_i$。当 $T_i>0$ 时，端点映射 $D_i$ 可逆。将各段映射组成块对角矩阵 $D$，得到

$$
d=Dc=C\begin{bmatrix}d_F\\d_P\end{bmatrix}.
$$

$d_F$ 收集给定的端点值，$d_P$ 收集待优化的端点值。选择矩阵 $C$ 将同一个接点值分配给相邻两段，使对应阶数的导数连续。

代入 $c=D^{-1}d$，得到端点变量的代价矩阵 $H$。对自由变量 $d_P$ 求导并令其为零，有

$$
H=C^\top D^{-\top}QD^{-1}C,\qquad
H_{PP}d_P=-H_{PF}d_F.
$$

仅有上述边界与连接条件且 $H_{PP}$ 正定时，求解该线性系统即可确定自由导数。加入走廊或动力学限制时，将这些约束一同写入端点变量的优化问题。

<details class="kt-derivation" id="endpoint-jerk">
<summary>最小 Jerk 的端点映射</summary>

最小 Jerk 使用五次多项式。以 $d=[p(0),p(T),\dot p(0),\dot p(T),\ddot p(0),\ddot p(T)]^\top$ 为端点向量，对应映射为

$$
D(T)=\begin{bmatrix}
1&0&0&0&0&0\\
1&T&T^2&T^3&T^4&T^5\\
0&1&0&0&0&0\\
0&1&2T&3T^2&4T^3&5T^4\\
0&0&2&0&0&0\\
0&0&2&6T&12T^2&20T^3
\end{bmatrix}.
$$

将三阶导数平方积分，得到 $r,k\ge3$ 时的非零矩阵元素

$$
Q_{rk}=\frac{r!k!}{(r-3)!(k-3)!}\frac{T^{r+k-5}}{r+k-5}.
$$

数值实现中通过矩阵分解求解 $Dc=d$。

</details>

## 4. 实现与应用

### 4.1 轨迹生成流程

1. 根据动力学确定平坦输出，推导状态和输入的重构映射，确定所需的导数阶数。
2. 将初末状态转换为输出的边界条件，给定路径点、各段时长和平滑目标。
3. 组装代价矩阵与约束，求解多项式系数或自由端点导数。
4. 逐段求导得到 $\xi,v$，再由 $\Psi_x,\Psi_u$ 恢复状态与控制输入。
5. 检查边界残差、接点连续性和全程约束。四旋翼还需检查推力、角速度与力矩的峰值。

### 4.2 数值实现

用水平单轴的 1 米位移检验求解器，时长 $T=1$ 秒。与前篇只要求端点静止的三次曲线相比，这次还要求两端的加速度和 Jerk 均为零。八个边界条件唯一确定七次多项式

$$
p(t)=35t^4-84t^5+70t^6-20t^7.
$$

由 $\dot p(t)=140t^3(1-t)^3$ 可见，速度在两端各有三重零点，因而一至三阶导数的边界条件全部满足。代价 $c^\top Qc=100800$，可用于核对平滑矩阵。

将它作为四旋翼的 $x$ 坐标，高度、横向位置和航向角保持零。飞到中点时推力正好平衡重力，机体却需要以约 $5.35\,\mathrm{rad/s}$ 的角速度转动。只检查推力会遗漏这一项。

<details class="kt-derivation" id="snap-midpoint-reconstruction">
<summary>中点的姿态与角速度</summary>

在 $t=0.5$ 秒处，$p=0.5$ 米、$\dot p=2.1875$ 米每秒。由 $\ddot p=420t^2(1-t)^2(1-2t)$ 得 $\ddot p=0$，再求一次导数得 $p^{(3)}=-52.5\,\mathrm{m/s^3}$。

取 $g=9.81\,\mathrm{m/s^2}$。此时 $b_3=e_3$，$f=Mg$，按零航向构造的 $R=I$。由[推力方向的导数](#flatness-angular-velocity)得 $\dot b_3=(-52.5/g,0,0)^\top$。因 $\dot b_3=R(\omega\times e_3)$ 且运动只在纵向竖直平面内，$\omega_y=-52.5/g$。

将几何曲线保持不变，时长改成 2 秒。[时间归一化](01_trajectory-representation-parameterization.md#kt-section-3)给出中点 Jerk 降至原来的 $1/8$，该处加速度仍为零，故角速度幅值降至约 $0.669\,\mathrm{rad/s}$。

</details>

<details class="kt-derivation" id="snap-eigen">
<summary>最小 Snap 数值实现</summary>

使用 Eigen 求解 KKT 方程。系数按幂次递增排列，预期结果为 $[0,0,0,0,35,-84,70,-20]$。

```cpp
#include <Eigen/Dense>
#include <iostream>

int main()
{
  constexpr int n_coef = 8;
  constexpr int n_cons = 8;

  Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(n_coef, n_coef);

  Q(4, 4) = 576;
  Q(4, 5) = 1440;
  Q(4, 6) = 2880;
  Q(4, 7) = 5040;

  Q(5, 4) = 1440;
  Q(5, 5) = 4800;
  Q(5, 6) = 10800;
  Q(5, 7) = 20160;

  Q(6, 4) = 2880;
  Q(6, 5) = 10800;
  Q(6, 6) = 25920;
  Q(6, 7) = 50400;

  Q(7, 4) = 5040;
  Q(7, 5) = 20160;
  Q(7, 6) = 50400;
  Q(7, 7) = 100800;

  Eigen::MatrixXd Aeq(n_cons, n_coef);
  Aeq << 1, 0, 0, 0, 0, 0, 0, 0,
         0, 1, 0, 0, 0, 0, 0, 0,
         0, 0, 2, 0, 0, 0, 0, 0,
         0, 0, 0, 6, 0, 0, 0, 0,
         1, 1, 1, 1, 1, 1, 1, 1,
         0, 1, 2, 3, 4, 5, 6, 7,
         0, 0, 2, 6, 12, 20, 30, 42,
         0, 0, 0, 6, 24, 60, 120, 210;

  Eigen::VectorXd beq(n_cons);
  beq << 0, 0, 0, 0, 1, 0, 0, 0;

  Eigen::MatrixXd KKT = Eigen::MatrixXd::Zero(n_coef + n_cons, n_coef + n_cons);

  KKT.block(0, 0, n_coef, n_coef) = 2.0 * Q;
  KKT.block(0, n_coef, n_coef, n_cons) = Aeq.transpose();
  KKT.block(n_coef, 0, n_cons, n_coef) = Aeq;

  Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n_coef + n_cons);
  rhs.segment(n_coef, n_cons) = beq;

  Eigen::VectorXd solution = KKT.fullPivLu().solve(rhs);

  Eigen::VectorXd p = solution.segment(0, n_coef);

  std::cout << "Polynomial coefficients:" << std::endl;
  std::cout << p.transpose() << std::endl;

  return 0;
}
```

</details>

## 5. 分析与总结

### 5.1 微分平坦性的意义

平坦输出把一对受动力学约束的函数 $x(t),u(t)$ 归结为 $m$ 条可独立指定的输出曲线。选定曲线后，状态与输入由同一组导数确定。积分链给出这些导数的演化关系，平滑代价则从满足条件的曲线中选择一条。

### 5.2 动力学可行性

重构映射保证原动力学等式成立，执行能力进一步限制可选轨迹。以阻力质点为例，即使加速度为零，保持高速匀速运动仍需外力抵消阻力。虚拟输入的平方积分衡量所选导数的变化强度，实际控制需求由 $\Psi_u$ 确定。

固定段时间、采用二次平滑代价和线性约束时，问题具有二次规划结构。联合优化时间或加入姿态、避障等非线性约束时，需要在整个轨迹区间内检查映射有效性和约束余量。

## 6. 关联与参考

### 6.1 相关方法

- [轨迹表示与参数化](01_trajectory-representation-parameterization.md)给出曲线基函数与导数的计算方法。
- [轨迹优化问题](05_trajectory-optimization-formulation.md)讨论代价函数与约束的组织。
- [MINCO 参数化](06_minco-parameterization.md)利用分段最小控制能量条件，由中间位置与段时间确定轨迹系数。

### 6.2 参考文献

- [Murray · Trajectory Generation and Differential Flatness](https://www.cds.caltech.edu/~murray/books/AM08/pdf/obc-trajgen_29Dec2021.pdf#page=12) 给出微分平坦性定义与边界条件的转换。
- [Wang 等 · Geometrically Constrained Trajectory Optimization for Multicopters](https://doi.org/10.1109/TRO.2022.3160022) 在[第三节](https://zhepeiwang.github.io/pubs/tro_2022_gcopter.pdf#page=3)推导积分链与平坦空间的轨迹优化问题。
- [Mellinger 与 Kumar · Minimum Snap Trajectory Generation and Control for Quadrotors](https://doi.org/10.1109/ICRA.2011.5980409) 给出四旋翼平坦性映射和最小 Snap 方法。
- [Fast-Planner 官方实现](https://github.com/HKUST-Aerial-Robotics/Fast-Planner) · [EGO-Planner 多项式初始化](https://github.com/ZJU-FAST-Lab/ego-planner/blob/master/src/planner/traj_utils/src/polynomial_traj.cpp)
