# 四旋翼动力学与飞控响应建模

## 1. 概述

### 1.1 建模目标

一架四旋翼水平悬停。上层要求它以 $1\ \mathrm{rad/s}$ 向右滚转，随后把目标角速度降回零。要预测下一拍陀螺仪的读数，先要知道这一拍机体转了多快。

角速度的变化来自力矩。左侧两桨增推、右侧两桨减推，机体就受到向右滚转的力矩。力矩大小取决于各桨的**实际转速**。飞控能立即改变电机指令，转子却需要时间才能达到目标转速。这段时间决定了第一拍能建立多少推力差。

### 1.2 飞行控制闭环

上层给出总推力和三轴机体角速度，合称 CTBR 指令。总推力决定四台电机共同的工作点，角速度误差决定各电机在这个工作点附近增减多少。陀螺仪测到新的角速度，飞控据此修正下一拍的指令。

下图采用油门混控模型。先反求公共油门，再叠加差动，与 [Betaflight 的遥控接入](04_betaflight.md#bf-ctbr-inverse)相对应。[PX4 的控制分配](03_px4.md#px4-matrix)先得到各桨推力指令，再逐路反求驱动量。两条路径在电调输入处接入同一个推进模型。

![推力逆映射与角速度 PID 在混控器汇合，各桨推力驱动刚体运动，陀螺仪把角速度反馈给控制器。](/knowledge-tree/figures/real-flight/quadrotor-control.svg)

[放大查看总推力与角速度双通道控制图](/knowledge-tree/figures/real-flight/quadrotor-control.svg)

<details class="kt-derivation" id="quad-signal-chain">
<summary>各环节的输入与输出</summary>

| 环节 | 已知量 | 计算结果 |
| --- | --- | --- |
| 推力逆映射 | 期望推力份额、稳态推进曲线 | 基础电机指令 |
| 角速度控制 | 期望角速度、陀螺仪反馈、控制器记忆 | 三轴差动控制量 |
| 混控 | 基础指令、差动控制量、输出边界 | 各路电机指令 |
| 推进系统 | 各路指令、带载电压、已有转速 | 目标推力、实际转速与载荷 |
| 刚体动力学 | 推进载荷、气动载荷、当前运动状态 | 下一时刻的位置、速度、姿态与角速度 |
| 传感器 | 机体运动、安装位置、测量误差 | 飞控反馈与上层观测 |

</details>

## 2. 基础与定义

### 2.1 坐标系与运动状态

世界系竖直向上为正。机体系原点取质心，三个坐标轴依次向前、向左、向上，满足右手定则。$R$ 将机体系向量转到世界系，$e_3=[0,0,1]^\mathsf T$ 表示所在坐标系的第三个基向量。

位置 $p$ 与速度 $v$ 在世界系表达，角速度 $\omega$ 在机体系表达。第 $i$ 个旋翼中心相对质心的位置为 $r_i=[x_i,y_i,z_i]^\mathsf T$。先考虑四根桨轴平行、推力均沿机体 $e_3$ 的构型。

### 2.2 控制输入与系统状态

把上层输出的归一化推力换算到执行端后，用 $c$ 表示进入控制器的有效推力份额，范围为 $[0,1]$。记电机工作时电调输入端的电压为带载电压 $V$。以该电压下四桨等油门最大稳态总推力 $F_{\max}(V)$ 为基准，期望总推力为

$$
F_{\rm ref}=cF_{\max}(V).
$$

若上层直接给出以牛顿为单位的总推力，先用同一基准求 $c=F_{\rm ref}/F_{\max}(V)$，再按可用范围限幅。

角速度指令 $\omega^*$ 以 $\mathrm{rad/s}$ 表示。对归一化的三轴动作 $a_\omega$，可按各轴最大角速度逐分量换算为 $\omega^*=\omega_{\max}\odot a_\omega$。

刚体运动由 $p,v,R,\omega$ 描述。电机还需保存实际机械转速 $n_i$，单位为每秒转数。控制器保存积分量、滤波器状态和上一拍的混控余量。将这些量合并为状态 $x_k$。星号标记目标量，帽号标记由测量得到的估计量。

### 2.3 连续动力学与离散仿真

在 $t_k$ 时刻知道状态和已生效的指令。连续动力学给出变化率，仿真将变化率在步长 $\Delta t=t_{k+1}-t_k$ 内积分，得到下一时刻的状态。用 $f_{\Delta t}$ 表示这一次更新，

$$
x_{k+1}=f_{\Delta t}(x_k,c_k,\omega_k^*,V_k,w_k).
$$

$w_k$ 为世界系风速。即使两次飞行具有相同的姿态与角速度，若初始转速或积分状态不同，施加相同指令后也会产生不同的力矩。传感器缓存和指令队列决定这一拍实际读到哪组输入。

## 3. 核心原理

### 3.1 刚体动力学

要更新位置和速度，先求质心加速度。设质量为 $m$，绕质心的惯量张量为 $J$，重力加速度向量为 $g_W=-g_0e_3$。其中 $g_0$ 是当地重力加速度的大小。将推进力 $F_{\rm prop}$ 和机体气动力 $F_{\rm air}$ 写在机体系，乘 $R$ 后才能和世界系重力相加，平移运动满足

$$
\dot p=v,\qquad m\dot v=mg_W+R(F_{\rm prop}+F_{\rm air}).
$$

<details class="kt-derivation" id="quad-force-projection">
<summary>质心运动与推力方向</summary>

取世界系为惯性系。质心的线动量为 $mv$，质量恒定时，线动量定理给出

$$
\begin{aligned}
\frac{\mathrm d}{\mathrm dt}(mv)
&=mg_W+RF_{\rm prop}+RF_{\rm air},\\
\dot v&=g_W+\frac{1}{m}R(F_{\rm prop}+F_{\rm air}).
\end{aligned}
$$

重力已在世界系中表达。推进力与气动力在机体系中计算，左乘 $R$ 后，三个力就能沿同一组坐标轴相加。

设初始时两坐标系的轴向重合，四桨总推力大小为 $T$。机体绕自身前轴滚转 $\phi$ 后，推力在世界系中的分量为

$$
R_x(\phi)\,Te_3
=T\begin{bmatrix}0\\-\sin\phi\\\cos\phi\end{bmatrix}.
$$

忽略气动力时，侧向加速度为 $-T\sin\phi/m$，竖直加速度为 $T\cos\phi/m-g_0$。若仍保持悬停时的推力 $T=mg_0$，滚转后就会产生侧向加速度，竖直分量也会随之减小。

</details>

推力的方向随姿态改变。为更新姿态，先用绕质心的推进力矩 $M_{\rm prop}$ 和气动力矩 $M_{\rm air}$ 求机体角加速度，再用角速度更新姿态。

$$
\begin{aligned}
J\dot\omega
 &= M_{\rm prop}+M_{\rm air}-\omega\times(J\omega),\\
\dot R &= R[\omega]_\times .
\end{aligned}
$$

其中 $[\omega]_\times b=\omega\times b$。转动方程中的耦合项来自用随体坐标表示角动量。求解这组方程的关键是求出各个力及其绕质心的力矩。

<details class="kt-derivation" id="quad-attitude-kinematics">
<summary>姿态变化方程的推导</summary>

从质心指向机架上一个固定点，记这段位移在机体系和世界系中的坐标为 $b_B$ 和 $b_W$。机体平移时，两端一起移动。机体转动时，$b_B$ 保持不变，$b_W$ 随姿态改变。因此

$$
\begin{aligned}
b_W&=Rb_B,\\
\dot b_W&=\dot R b_B+R\dot b_B=\dot R b_B.
\end{aligned}
$$

也可以从这个点的切向速度求 $\dot b_W$。设瞬时转轴在世界系中的单位方向为 $a_W$，在时间 $\mathrm dt$ 内转过 $\mathrm d\theta$。该点绕轴运动的半径为 $\|a_W\times b_W\|$，切向沿 $a_W\times b_W$。由弧长等于半径乘转角，得到

$$
\begin{aligned}
\mathrm d b_W&=(a_W\times b_W)\,\mathrm d\theta,\\
\dot b_W&=(\dot\theta\,a_W)\times b_W\\
&=\omega_W\times b_W .
\end{aligned}
$$

角速度在世界系中为 $\omega_W=\dot\theta\,a_W$，在机体系中为 $\omega$，故 $\omega_W=R\omega$。旋转保持向量间的夹角、长度和右手方向，因此同时旋转两个向量后再叉乘，等于将叉乘结果旋转到世界系。

$$
\begin{aligned}
\dot R b_B
&=(R\omega)\times(Rb_B)\\
&=R(\omega\times b_B)\\
&=R[\omega]_\times b_B .
\end{aligned}
$$

最后一步把叉乘写成矩阵乘法，所用的反对称矩阵为

$$
[\omega]_\times=
\begin{bmatrix}
0&-\omega_z&\omega_y\\
\omega_z&0&-\omega_x\\
-\omega_y&\omega_x&0
\end{bmatrix}.
$$

分别取 $b_B$ 为机体系的三个单位基向量，等式就给出了 $\dot R$ 的三列。于是

$$
\dot R=R[\omega]_\times=[\omega_W]_\times R.
$$

右乘时先在机体系求切向速度，再转到世界系。左乘时直接对世界系中的向量求切向速度。

</details>

<details class="kt-derivation" id="quad-angular-momentum">
<summary>惯量张量与转动动力学方程</summary>

先考虑各部件随机体共同转动的情形。质量微元 $\mathrm dm$ 相对质心的位置为 $r$，相对质心的速度在机体系中表示为 $\omega\times r$。由位置与线动量的叉乘得到该微元对质心的角动量

$$
\begin{aligned}
\mathrm d H_B
&=r\times(\omega\times r)\,\mathrm dm\\
&=\bigl[(r^\mathsf T r)\omega-r(r^\mathsf T\omega)\bigr]\,\mathrm dm\\
&=\bigl(\|r\|^2 I_3-rr^\mathsf T\bigr)\omega\,\mathrm dm .
\end{aligned}
$$

所有微元具有相同的刚体角速度。对整个刚体积分，得到

$$
\begin{aligned}
H_B&=J\omega,\\
J&=\int_{\mathcal B}\bigl(\|r\|^2 I_3-rr^\mathsf T\bigr)\,\mathrm dm .
\end{aligned}
$$

例如 $J_{xx}=\int_{\mathcal B}(y^2+z^2)\,\mathrm dm$。同样的质量离滚转轴越远，对滚转惯量的贡献越大。每个微元在机体系中的位置固定，因此 $J$ 在机体系中恒定。

设绕质心的合外力矩在世界系中为 $M_W$。角动量定理给出 $M_W=\mathrm dH_W/\mathrm dt$。把 $H_W=RH_B$ 代入，对两个随时间变化的因子分别求导，

$$
\begin{aligned}
M_W&=\dot R H_B+R\dot H_B,\\
M_B=R^\mathsf T M_W
&=R^\mathsf T\dot R H_B+\dot H_B .
\end{aligned}
$$

由姿态变化方程和 $R^\mathsf T R=I_3$，有 $R^\mathsf T\dot R=[\omega]_\times$。再代入 $H_B=J\omega$ 与 $\dot H_B=J\dot\omega$，

$$
\begin{aligned}
M_B&=\omega\times H_B+\dot H_B\\
&=\omega\times(J\omega)+J\dot\omega,\\
J\dot\omega&=M_B-\omega\times(J\omega).
\end{aligned}
$$

这就是欧拉刚体转动方程。$\dot H_B$ 描述角动量在机体各轴上的分量变化，$\omega\times H_B$ 来自这些轴本身的转动。单独计入转子自旋时，将附加角动量引起的两项并入推进力矩，便得到正文中的形式。

</details>

<details class="kt-derivation" id="quad-principal-axis-coupling">
<summary>惯量主轴与三轴耦合</summary>

取机体三轴为惯量主轴，令 $J=\operatorname{diag}(J_x,J_y,J_z)$，将右端的驱动力矩记为 $M=[M_x,M_y,M_z]^\mathsf T$。展开叉乘，得到

$$
\begin{aligned}
J_x\dot\omega_x&=M_x+(J_y-J_z)\omega_y\omega_z,\\
J_y\dot\omega_y&=M_y+(J_z-J_x)\omega_z\omega_x,\\
J_z\dot\omega_z&=M_z+(J_x-J_y)\omega_x\omega_y.
\end{aligned}
$$

例如，滚转和俯仰同时发生，且 $M_z=0$ 时，

$$
\dot\omega_z=\frac{J_x-J_y}{J_z}\omega_x\omega_y .
$$

若 $J_x\ne J_y$，两个非零角速度分量就能使偏航轴的角速度分量发生变化。若 $J_x=J_y$，这一轴的耦合项消失。单独绕任一主轴转动或三个主惯量相等时，$J\omega$ 与 $\omega$ 共线，三个耦合项都为零。

对于没有相对自旋的刚体，合外力矩为零时，世界系中的角动量 $H_W$ 守恒。机体系中的分量 $H_B=R^\mathsf T H_W$ 仍可随姿态改变。

</details>

<details class="kt-derivation" id="quad-rigid-integration">
<summary>旋转矩阵的指数积分</summary>

令 $A=[\omega]_\times$，先假设一步内机体系角速度恒定。对 $\dot R=RA$ 连续求导，有 $\ddot R=RA^2$、$R^{(j)}=RA^j$。记步长为 $h=\Delta t$，在 $t_k$ 处展开，

$$
\begin{aligned}
R_{k+1}
&=R_k\left(I_3+hA+\tfrac12h^2 A^2+\cdots\right)\\
&=R_k\exp(hA).
\end{aligned}
$$

旋转矩阵满足 $R^\mathsf T R=I_3$ 且 $\det R=1$。显式欧拉积分只保留展开式的常数项和一次项，增量为 $E=I_3+hA$。利用 $A^\mathsf T=-A$ 可得

$$
E^\mathsf T E=I_3+h^2 A^\mathsf T A.
$$

当角速度非零时，多出的二次项会使垂直于转轴的向量变长。对完整指数增量 $Q=\exp(hA)$，

$$
Q^\mathsf T Q=\exp(-hA)\exp(hA)=I_3.
$$

正交矩阵的行列式只能取 $1$ 或 $-1$。$Q$ 从单位矩阵连续变化，所以行列式始终为 $1$。

实际计算时令 $\phi=h\omega$、$\theta=\|\phi\|$、$\Phi=[\phi]_\times$。由向量三重积得 $\Phi^2=\phi\phi^\mathsf T-\theta^2 I_3$，进而 $\Phi^3=-\theta^2\Phi$。将指数级数中的奇次幂和偶次幂分别求和，得到罗德里格斯公式

$$
\exp(\Phi)=I_3+\frac{\sin\theta}{\theta}\Phi
+\frac{1-\cos\theta}{\theta^2}\Phi^2.
$$

当 $\theta\to0$ 时，两个系数分别趋于 $1$ 和 $1/2$。若将这一步的旋转向量换到世界系，取 $\phi_W=R_k\phi$，由 $[\phi_W]_\times=R_k\Phi R_k^\mathsf T$ 可得

$$
R_k\exp(\Phi)=\exp([\phi_W]_\times)R_k.
$$

两种乘法顺序对应同一姿态增量，区别在于旋转向量的表达坐标系。角速度随时间变化时，可用步中点的角速度近似这一步的转动，

$$
R_{k+1}\approx R_k\exp\!\left(\Delta t[\omega_{k+1/2}]_\times\right).
$$

</details>

### 3.2 旋翼推力与机体力矩

先看推进系统。第 $i$ 个旋翼产生实际推力 $T_i$ 和气动反扭矩幅值 $Q_i$。令 $s_i$ 为沿机体 $e_3$ 按右手定则定义的旋向符号。正向旋转取 $s_i=1$，反向取 $-1$。推力相加得到合力，各力对质心取矩得到力臂力矩 $M_{\rm arm}$，

$$
F_{\rm prop}=e_3\sum_i T_i,\qquad
M_{\rm arm}=\sum_i r_i\times(T_i e_3).
$$

由于 $r_i\times e_3=[y_i,-x_i,0]^\mathsf T$，滚转力矩来自左右推力差，俯仰力矩来自前后推力差。偏航力矩还取决于旋向与转速变化。

令 $J_{r,i}$ 为转子绕桨轴的转动惯量，$\Omega_i=2\pi n_i$ 为机械角速率。忽略转子自旋与机体转动的陀螺耦合时，

$$
M_{\rm prop}=M_{\rm arm}
-e_3\sum_i s_i\left(Q_i+J_{r,i}\dot\Omega_i\right).
$$

稳态旋转时，电机持续克服螺旋桨气动阻力矩。加减速时，电机还要改变转子角动量。两项的时间特征不同，因此同一组转速在加速和减速时可以产生不同的偏航力矩。

<details class="kt-derivation" id="quad-spin-momentum">
<summary>转子角动量与陀螺耦合</summary>

取机体与四个转子为整体。$J$ 包含各部件随机架共同转动的惯量。每个转子还以带符号角速度 $s_i\Omega_i$ 相对机架自旋，因此总角动量为

$$
\begin{aligned}
H_B&=J\omega+H_r,\\
H_r&=e_3\sum_i s_iJ_{r,i}\Omega_i .
\end{aligned}
$$

绕质心的外力矩包括推力的力臂力矩、机体气动力矩和空气对各桨的阻转力矩。后者方向与各桨旋向相反。代入角动量定理，

$$
\begin{aligned}
M_B&=M_{\rm arm}+M_{\rm air}-e_3\sum_i s_iQ_i,\\
M_B&=\dot H_B+\omega\times H_B\\
&=J\dot\omega+\dot H_r+\omega\times(J\omega)+\omega\times H_r .
\end{aligned}
$$

将与相对自旋有关的两项移到右侧，得到

$$
\begin{aligned}
J\dot\omega
&=M_B-\omega\times(J\omega)\\
&\quad-\dot H_r-\omega\times H_r .
\end{aligned}
$$

桨轴在机体系中固定，所以 $-\dot H_r=-e_3\sum_i s_iJ_{r,i}\dot\Omega_i$。这一项描述加减速时的反作用。即使各桨转速恒定，机体转动仍会改变自旋轴在世界系中的方向，对应陀螺耦合 $-\omega\times H_r$。正反向转子的自旋角动量近似相消时，后一项较小。

把推力的力臂力矩、桨的阻转力矩和两项自旋贡献合并，即得到等效推进力矩 $M_{\rm prop}$。若直接使用电机传给机架的轴扭矩，桨的阻转负载与转子加速反作用已包含在该轴扭矩中。

</details>

几何尺寸和惯量可以通过[支反力与扭摆测量](06_real-to-sim-parameter-identification.md#id-inertia-matrix)获得。转子加速项中的 $J_{r,i}$ 可从[转速变化和力矩积分](06_real-to-sim-parameter-identification.md#id-rotor-reaction)估计。

### 3.3 螺旋桨载荷模型

力矩方程中仍有两个未知量，即每只桨的推力和反扭矩。两者都可由转速估计。以下暂时省略单桨下标 $i$，用 $n$ 表示每秒转数。

在转速 $n$、桨径 $D$ 和空气密度 $\rho$ 下，把推力与反扭矩分别除以同量纲的尺度，得到无量纲推力系数 $C_T$ 与反扭矩系数 $C_Q$。按此定义

$$
T=C_T\rho n^2D^4,\qquad Q=C_Q\rho n^2D^5.
$$

在桨型、空气密度和来流变化较小的工况内，将系数和介质条件合并为 $k_f=C_T\rho D^4$ 与 $k_Q=C_Q\rho D^5$，在这一范围内近似取常数。记反扭矩与推力之比为 $\kappa$，则

$$
T=k_fn^2,\qquad Q=k_Qn^2,\qquad
Q=\kappa T,\quad \kappa=\frac{k_Q}{k_f}.
$$

$k_f$ 的数值与转速单位有关。以每分钟转数记录时先除以 $60$ 得到 $n$。若用 $\Omega$ 计算推力，系数相应变为 $k_f/(2\pi)^2$。

<details class="kt-derivation" id="quad-prop-scales">
<summary>转速、桨径与载荷尺度</summary>

桨叶某处离轴距离为 $r$，切向速度为 $2\pi nr$。对几何相似的桨，同一相对半径处的速度随 $nD$ 变化，动压随 $\rho(nD)^2$ 变化。作用面积随 $D^2$ 变化，合力与绕轴力矩的尺度分别为

$$
\begin{aligned}
T_{\rm scale}&=\rho(nD)^2 D^2=\rho n^2D^4,\\
Q_{\rm scale}&=D T_{\rm scale}=\rho n^2 D^5.
\end{aligned}
$$

多出的一个 $D$ 来自力臂。几何比例、桨距、来流与常数因子都进入 $C_T,C_Q$。系数的数值需要[同步测量推力、反扭矩与转速](06_real-to-sim-parameter-identification.md#id-propeller-fit)。量纲分析给出[载荷尺度](https://web.mit.edu/16.unified/www/SPRING/thermodynamics/notes/node86.html)，工作范围由试验确定。

</details>

### 3.4 电机动态响应

同一台电机在加速途中和达到稳态后，即使油门相同，推力也会不同。把当前指令持续保持时最终产生的单桨推力记作 $T_i^*$。由平方关系反求目标转速 $n_i^*$，在这一工作点附近用一阶模型描述转速差的衰减。记响应时间常数为 $\tau_i$，有

$$
n_i^*=\sqrt{T_i^*/k_f},\qquad
\dot n_i=\frac{n_i^*-n_i}{\tau_i},\qquad
T_i=k_fn_i^2.
$$

目标转速保持不变时，经过一个时间常数，转速就完成了总变化量的 $63.2\%$。在[实测转速曲线](06_real-to-sim-parameter-identification.md#id-motor-example)上找到这一点，便可估计时间常数。

电机加速和减速时的净转矩可以不同，加速时取 $\tau_i=\tau_\uparrow$，减速时取 $\tau_i=\tau_\downarrow$。若电调存在稳定的转速变化率上限，可分别限制加速和减速斜率。

<details class="kt-derivation" id="quad-motor-equilibrium">
<summary>电机的稳态工作点与一阶近似</summary>

用平均电压描述电调驱动，令 $U_m$ 为等效电机端电压，$i_m$ 为电流，$R_m,L_m$ 为等效电阻与电感。令 $K_e$ 为反电动势系数，$K_t$ 为转矩系数，$Q_{\rm loss}$ 为机械损耗力矩，$J_r$ 为转子与桨绕轴的总惯量。用等效电路的电压平衡和转子的转矩平衡描述这一工作点，

$$
\begin{aligned}
L_m\dot i_m&=U_m-R_m i_m-K_e\Omega,\\
J_r\dot\Omega&=K_t i_m-Q-Q_{\rm loss}.
\end{aligned}
$$

稳态下消去电流，得到

$$
\frac{K_t}{R_m}(U_m-K_e\Omega)
=k_Q\left(\frac{\Omega}{2\pi}\right)^2+Q_{\rm loss}.
$$

左侧随转速升高而减小，右侧通常随转速升高而增大，二者交点决定稳态转速。$U_m$ 还取决于电调调制方式与带载端电压。若实验可以同步记录油门、电压与稳态力，就可以直接拟合这条复合映射。

若电流变化比转速快得多，先令 $L_m\dot i_m\approx0$。将消去电流后的净转矩记为 $N(\Omega,U_m)$。固定新电压，平衡转速 $\Omega^*$ 使 $N(\Omega^*,U_m)=0$。在稳定工作点取 $B=-\partial N/\partial\Omega|_{\Omega^*}>0$，对转速作一阶展开，

$$
J_r\dot\Omega=N(\Omega,U_m)\approx B(\Omega^*-\Omega).
$$

用 $\Omega=2\pi n$ 消去角速率单位，得到 $\dot n\approx(n^*-n)/\tau_m$，其中 $\tau_m=J_r/B$。这个近似说明了惯量和负载斜率如何影响响应。实际电调与桨的综合效应用[阶跃实验](06_real-to-sim-parameter-identification.md#id-motor-example)估计。

</details>

当一步内目标转速固定且斜率限制未触发时，一阶模型的精确离散解为

$$
n_{i,k+1}=n_{i,k}+\alpha_i(n_{i,k}^*-n_{i,k}),\qquad
\alpha_i=1-e^{-\Delta t/\tau_i}.
$$

由更新后的转速计算推力，由实际转速增量计算加速反作用力矩。每个电机只保留一套动态状态。若仿真器保存实际推力，可用 $n_{i,k}=\sqrt{T_{i,k}/k_f}$ 恢复转速。

$\alpha_i$ 表示这一拍完成的转速变化比例。取 $\tau_\uparrow=20\ \mathrm{ms}$、$\Delta t=5\ \mathrm{ms}$，则 $\alpha_i=1-e^{-0.25}\approx0.2212$。若转速从 $200$ 升向 $400$ 转每秒，第一步末为 $200+0.2212\times200=244.24$ 转每秒。推力随转速的平方变化。

<details class="kt-derivation" id="quad-motor-exact">
<summary>转速阶跃与精确离散化</summary>

在一段目标转速 $n^*$ 和时间常数 $\tau_m$ 固定的区间，令转速差 $z=n-n^*$。此时 $\dot z=-z/\tau_m$，两边乘以积分因子 $e^{t/\tau_m}$，得到

$$
\frac{\mathrm d}{\mathrm dt}\left(e^{t/\tau_m}z(t)\right)=0.
$$

以电调采用指令的时刻 $t_0$ 为起点，初始转速为 $n_0$，则

$$
n(t)=n^*+(n_0-n^*)e^{-(t-t_0)/\tau_m}.
$$

经过 $\tau_m$，剩余转速差为初始差的 $e^{-1}$，已完成的比例为 $1-e^{-1}\approx63.2\%$。这给出了[由转速曲线估计时间常数](06_real-to-sim-parameter-identification.md#id-motor-example)的依据。

从 $t_k$ 起积分一个物理步长 $\Delta t$，令 $n^*=n_k^*$，则 $n_{k+1}-n_k^*=(n_k-n_k^*)e^{-\Delta t/\tau_m}$。移项得到正文中的单步更新。

</details>

<details class="kt-derivation" id="quad-actuator-step">
<summary>隐式离散、斜率限制与推力更新</summary>

采用隐式欧拉时，一步内固定目标，变化率在步末计算。

$$
\frac{n_{k+1}-n_k}{\Delta t}
=\frac{n_k^*-n_{k+1}}{\tau_{\rm cfg}}.
$$

整理并在计算出的平均变化率上限幅，得到一种常用的离散执行器模型。

$$
n_{k+1}=n_k+\Delta t\,\operatorname{clip}
\left(\frac{n_k^*-n_k}{\tau_{\rm cfg}+\Delta t},
-a_\downarrow,a_\uparrow\right).
$$

这里 $a_\uparrow,a_\downarrow$ 都是正的转速变化率幅值。若用实测连续时间常数 $\tau$ 复现相同的单步衰减，应令

$$
\tau_{\rm cfg}=\frac{\Delta t}{\exp(\Delta t/\tau)-1}.
$$

若 $k_f$ 在一步内恒定且两端采用相同换算，在未限速区间代入转速更新式可得

$$
T_{k+1}=
\left[(1-\alpha)\sqrt{T_k}+\alpha\sqrt{T_k^*}\right]^2.
$$

$k_f$ 在这一步的推力表达式中抵消，但计算转速变化率与转子角动量时仍需使用。由静止开始的推力阶跃比例为 $(1-e^{-t/\tau})^2$，转速阶跃比例为 $1-e^{-t/\tau}$，两条曲线到达同一比例的时刻不同。

</details>

### 3.5 油门、电压与稳态推力

现在只差电机动态的输入 $T_i^*$。台架记录了不同油门和电压下的稳态推力。为了用这组数据预测目标推力，先将飞控输出换到相同的油门刻度。令 $d_i$ 为飞控分配给单个电机的归一化指令，$u_i=\psi_i(d_i)$ 为换算到台架标定坐标的油门。$\psi_i$ 包含输出端点、解锁怠速和限幅的影响。在有效工作区内取[单调标定曲线](06_real-to-sim-parameter-identification.md#id-command-calibration)。

<details class="kt-derivation" id="quad-throttle-calibration">
<summary>飞控指令与油门标定</summary>

以单路电机为例。飞控把可调范围的下端记为 $d_{\min}$，上端记为 $d_{\max}$。同一对电调信号在台架油门坐标中分别对应 $u_{\min}$ 和 $u_{\max}$。若两套坐标都随电调信号线性变化，同一指令在两个区间内的相对位置相等，

$$
\frac{d-d_{\min}}{d_{\max}-d_{\min}}
=\frac{u-u_{\min}}{u_{\max}-u_{\min}}.
$$

记标定斜率为 $s=(u_{\max}-u_{\min})/(d_{\max}-d_{\min})$。分别求解 $u$ 与 $d$，得到

$$
\begin{aligned}
\psi(d)&=u_{\min}+s(d-d_{\min}),\\
\psi^{-1}(u)&=d_{\min}+\frac{u-u_{\min}}{s}.
\end{aligned}
$$

例如，飞控把解锁怠速到满油门的范围归一化为 $[0,1]$，台架以停转为零点。若怠速对应 $u_{\rm idle}$，则

$$
u=u_{\rm idle}+(1-u_{\rm idle})d.
$$

此时 $d=0$ 对应解锁怠速，$d=1/2$ 对应 $u=(1+u_{\rm idle})/2$。只有端点和区间内的标度都一致时，才能直接取 $u=d$。

</details>

在四套动力相同、共用带载电压、推力方向平行的近似下，把等油门总推力 $F_4$ 分成满油门推力尺度 $F_{\max}$ 与归一化曲线 $g$。用幂律描述电压对尺度的影响，用一次项和二次项的加权和描述油门曲率。三个系数由[多个电压与油门档的稳态数据](06_real-to-sim-parameter-identification.md#id-k123-example)拟合，这里把这组经验模型记为 K123。

$$
\begin{aligned}
g(u)&=(1-K_3)u+K_3u^2,\\
F_{\max}(V)&=K_1 V^{K_2},\\
F_4(u,V)&=F_{\max}(V)g(u).
\end{aligned}
$$

$K_1$ 决定推力尺度，$K_2$ 描述固定油门下的电压敏感性，$K_3$ 决定油门曲率。以伏特和牛顿计算时，$K_1$ 的单位为 $\mathrm N/\mathrm V^{K_2}$，$K_2,K_3$ 无量纲。

混控后各路指令通常不同。每一路进入电机动态的量是单桨目标推力

$$
T_i^*=\frac{F_{\max}(V)}4\,g\bigl(\psi_i(d_i)\bigr).
$$

因 $K_1$ 按四桨等效总力定义，单桨计算带有因子 $1/4$。若直接拟合单桨力，则尺度由单桨系数承担。

<details class="kt-derivation" id="quad-thrust-scale">
<summary>电压尺度与单桨推力</summary>

用同一电压下的满油门总推力归一化等油门曲线。K123 假设归一化后的曲线形状仅由油门决定，

$$
\frac{F_4(u,V)}{F_4(1,V)}
=g(u)=u-K_3u(1-u).
$$

端点满足 $g(0)=0$、$g(1)=1$。在 $0<u<1$ 时，曲线相对直线 $g(u)=u$ 的下降量为 $K_3u(1-u)$。$K_3$ 从零增至一时，曲线从 $u$ 过渡到 $u^2$。

固定正油门，取两个带载电压 $V_a,V_b$。把两次稳态推力相除，公共的油门项和尺度系数抵消，

$$
\frac{F_4(u,V_b)}{F_4(u,V_a)}
=\left(\frac{V_b}{V_a}\right)^{K_2}.
$$

令 $V_a=V$、$V_b=V+\Delta V$。在工作电压附近作一阶展开，

$$
\frac{\Delta F_4}{F_4}
=\left(1+\frac{\Delta V}{V}\right)^{K_2}-1
\approx K_2\frac{\Delta V}{V}.
$$

由此可见，$K_2$ 描述固定油门下推力相对变化与电压相对变化的比值。

设单桨稳态推力函数为 $T_{\rm ss}(u,V)$。四桨同构且各桨载荷可独立相加时，等油门试验给出 $4T_{\rm ss}(u,V)=F_4(u,V)$。混控后把四路各自的油门代入同一个单桨函数，

$$
\begin{aligned}
T_i^*&=T_{\rm ss}(\psi_i(d_i),V)\\
&=\frac{K_1V^{K_2}}4g(\psi_i(d_i)),\\
F_{\rm total}^*&=\sum_{i=1}^4T_i^*\\
&=\frac{F_{\max}(V)}4\sum_{i=1}^4g(u_i).
\end{aligned}
$$

这里 $T_i^*$ 是给定油门与电压下的稳态目标。刚体此刻受到的推力 $T_i$ 由实际转速决定。

</details>

反过来，上层指定总推力份额 $c$ 时，先求四桨共同的标定油门 $u_0$ 和对应的基础指令 $d_0$。令 $q=1-K_3$，在 $0\le K_3<1$ 时解 $g(u_0)=c$，得到

$$
u_0=\frac{2c}{q+\sqrt{q^2+4K_3c}},\qquad
d_0=\psi^{-1}(u_0).
$$

这一步假定各路共用同一标定曲线且目标位于可达区间。等指令、无饱和、稳态时，正逆映射相消，四桨总推力为 $cF_{\max}(V)$。若各路标定不同，应分别求基础指令，混控时按各路可用余量分配。

<details class="kt-derivation" id="quad-inverse-curve">
<summary>逆映射与可达推力区间</summary>

在 $0\le K_3\le 1$ 时，$g$ 在 $[0,1]$ 上严格递增。设解锁后飞控指令的范围为 $[d_{\min},d_{\max}]$，标定函数 $\psi$ 在该区间严格递增。将两个端点依次代入标定函数与推力曲线，得到等指令时的可达范围

$$
\begin{aligned}
c_{\min}&=g(\psi(d_{\min})),\\
c_{\max}&=g(\psi(d_{\max})),\\
c_{\rm use}&=\operatorname{clip}(c,c_{\min},c_{\max}).
\end{aligned}
$$

在可达范围内，$c_{\rm use}=c$。记 $q=1-K_3$，将 $g(u_0)=c_{\rm use}$ 整理为

$$
K_3u_0^2+qu_0-c_{\rm use}=0.
$$

当 $0<K_3<1$ 时，令 $D=q^2+4K_3c_{\rm use}$。两根为 $(-q\pm\sqrt D)/(2K_3)$，其中带负号的根小于零。取非负根，分子分母同乘 $\sqrt D+q$，

$$
\begin{aligned}
u_0
&=\frac{\sqrt D-q}{2K_3}\\
&=\frac{D-q^2}{2K_3(\sqrt D+q)}\\
&=\frac{4K_3c_{\rm use}}{2K_3(\sqrt D+q)}
=\frac{2c_{\rm use}}{\sqrt D+q}.
\end{aligned}
$$

低推力时 $\sqrt D$ 接近 $q$，最后一式以加法代替两个近似数相减，减小相消误差。端点情形直接由原方程求得，$K_3=0$ 时 $u_0=c_{\rm use}$，$K_3=1$ 时 $u_0=\sqrt{c_{\rm use}}$。

最后求 $d_0=\psi^{-1}(u_0)$，得到混控器所需的基础指令。四桨共用该指令时，代回正向模型可验证

$$
\begin{aligned}
\sum_{i=1}^4 T_i^*
&=F_{\max}(V)g(\psi(d_0))\\
&=F_{\max}(V)c_{\rm use}.
\end{aligned}
$$

停转与解锁怠速分别处理。到达限幅边界时，记录实际采用的指令和目标力。

</details>

<details class="kt-derivation" id="quad-throttle-example">
<summary>半油门与半推力的换算</summary>

取无量纲示例 $K_3=1/2$，此时 $g(u)=(u+u^2)/2$。四桨等油门工作时，给定半油门，求得总推力份额

$$
g\!\left(\frac12\right)
=\frac12\left(\frac12+\frac14\right)=\frac38.
$$

若要求一半的最大总推力，则需解 $u_0^2+u_0=1$，得到

$$
u_0=\frac{\sqrt5-1}{2}\approx0.618.
$$

若标定油门只能在 $[0.1,0.9]$ 内调节，可达份额为 $[0.055,0.855]$。请求 $c=0.95$ 时取上限 $0.855$，反解得到 $u_0=0.9$，对应飞控指令 $d_{\max}$。

</details>

### 3.6 角速度控制

四桨等指令时，推力主要用于支撑重量。要向右滚转，还要给左右电机施加不同的指令。差动方向由跟踪误差决定，大小由控制增益和历史状态共同决定。

以滚转轴为例，$k$ 在本节表示控制拍次。令 $K_p,K_i,K_d$ 分别为比例、积分和微分增益，由[飞控配置与实现尺度](06_real-to-sim-parameter-identification.md#id-controller-coefficients)确定。控制器每次读取最新可用的角速度反馈 $\hat\omega_k$，与本周期采用的设定值比较。设控制周期为 $T_c$，比例项直接响应这一拍的偏差

$$
e_k=\omega_k^*-\hat\omega_k,\qquad P_k=K_pe_k.
$$

若外扰持续推着机体转动，比例项要保留一定误差才能持续抵消外扰。积分项把过去的误差累积为控制量。用 $\operatorname{clip}(x,l,h)$ 表示把 $x$ 裁剪到 $[l,h]$，以 $I_{\max}$ 限制积分幅值。令 $\lambda_{I,k}\in[0,1]$ 表示剩余控制余量对应的积分权重，

$$
I_k=\operatorname{clip}
\left(I_{k-1}+\lambda_{I,k}K_iT_ce_k,-I_{\max},I_{\max}\right).
$$

微分项使用滤波后的角速度 $\bar\omega$，对测量变化提供阻尼。这样，设定值阶跃不会直接进入微分差分。

$$
D_k=-K_d\frac{\bar\omega_k-\bar\omega_{k-1}}{T_c}.
$$

将三轴分别计算的结果组成向量 $b_k$，各轴的差动幅度上限记为 $b_{\max}$，裁剪按分量进行。若使用油门相关的微分衰减系数 $\lambda_D$ 和设定值前馈 $u_{\rm ff}$，则

$$
b_k=\operatorname{clip}
\bigl(P_k+I_k+\lambda_D(d_0)D_k+u_{\rm ff},-b_{\max},b_{\max}\bigr).
$$

增益应与角速度单位、控制周期和输出尺度匹配。[PX4](03_px4.md#px4-integrator) 和 [Betaflight](04_betaflight.md#bf-pid-gains) 的积分更新时机与增益尺度各有约定。这里采用本拍先更新积分再输出的离散模型。

<details class="kt-derivation" id="quad-rate-filter">
<summary>滤波、增益调度与积分抗饱和</summary>

一阶低通截止频率为 $f_c$ 赫兹，令 $x$ 为输入、$y$ 为输出。在 $\dot y=2\pi f_c(x-y)$ 中用 $(y_k-y_{k-1})/T_c$ 近似导数，右侧按本拍的 $x_k,y_k$ 求值，解出

$$
y_k=y_{k-1}+\alpha_f(x_k-y_{k-1}),\qquad
\alpha_f=\frac{2\pi f_cT_c}{1+2\pi f_cT_c}.
$$

两级串联时，第一级输出作为第二级输入。可以将第一级截止频率设为工作点的函数 $f_c=f_{\min}+(f_{\max}-f_{\min})\phi(d_0)$，其中 $\phi$ 是从零到一的单调函数。第二级可取固定截止频率。每一级都引入幅值衰减与相位变化。

一类高油门衰减规则为

$$
\lambda_D(d_0)=1-\eta\frac{\max(d_0-d_b,0)}{1-d_b}.
$$

$d_b$ 是起始油门，$\eta$ 为最大衰减比例。若更换推力逆映射，同一推力份额得到的 $d_0$ 可能改变，滤波与增益调度也随之改变。

以指令全量程归一化混控跨度。上一拍跨度为 $r_{k-1}$，在 $r_w$ 处开始抑制积分，可取

$$
\lambda_{I,k}=\operatorname{clip}
\left(\frac{1-r_{k-1}}{1-r_w},0,1\right).
$$

若同时记录分配前后可实现的控制量，还可以把分配误差反馈给积分器，使其在持续饱和后更快恢复。

</details>

### 3.7 电机混控与饱和

混控器将三轴控制量 $b$ 分配给各个电机。以 X 形机架为例，电机顺序为前左、前右、后左、后右，位置的横纵坐标绝对值相同。选取旋向序列 $(+1,-1,-1,+1)$。在前、左、上坐标系内，令 $b=[b_x,b_y,b_z]^\mathsf T$ 分别表示滚转、俯仰、偏航的差动需求，$\Delta d$ 表示四路相对公共指令的增量。取等幅混控矩阵 $B$，

$$
\Delta d=Bb,\qquad
B=
\begin{bmatrix}
 1&-1&-1\\
-1&-1& 1\\
 1& 1& 1\\
-1& 1&-1
\end{bmatrix}.
$$

每列依次对应正滚转、正俯仰、正偏航。几何力臂与指令尺度已吸收到各轴控制增益中。若控制器使用前、右、下坐标系，先做对应的轴向转换。

以左前桨为例，它的 $x_i,y_i$ 都为正。由[单桨力矩](#32-旋翼推力与机体力矩)，增推产生正滚转、负俯仰，正旋向还带来负偏航，第一行因而取 $(1,-1,-1)$。单独请求右滚转时，左前和左后增推，右前和右后减推。

在电机范围 $[0,1]$ 内，令 $m_-=\min_i\Delta d_i$、$m_+=\max_i\Delta d_i$，混控跨度为 $r=m_+-m_-$。若 $r>1$，用 $\lambda_m$ 将差动跨度缩到全量程。最小指令要大于等于零，最大指令要小于等于一，两条约束共同限定调整后的公共指令 $\tilde d_0$。由此得到一种优先保留姿态调节能力的分配方式

$$
\begin{aligned}
\lambda_m&=\frac{1}{\max(1,r)},\\
\tilde d_0&=\operatorname{clip}(d_0,-\lambda_m m_-,1-\lambda_m m_+),\\
d_i&=\tilde d_0+\lambda_m\Delta d_i.
\end{aligned}
$$

当差动量仍能容纳在全量程内时，平移公共工作点即可保留差动。跨度超过全量程时，按比例缩小差动。每个 $d_i$ 随后独立经过[油门标定](#quad-throttle-calibration)、[推力正映射](#quad-thrust-scale)和[电机动态](#quad-motor-exact)。

<details class="kt-derivation" id="quad-force-allocation">
<summary>物理力矩分配与指令域混控</summary>

若控制器直接给出期望总力和力矩，忽略瞬态反作用并采用 $Q_i=\kappa_iT_i$ 时，第 $i$ 个电机对分配矩阵的贡献为

$$
A_i=\begin{bmatrix}1&y_i&-x_i&-s_i\kappa_i\end{bmatrix}^{\mathsf T}.
$$

把各列拼为 $A$，以 $b_F=[F_{\rm ref},M_x^*,M_y^*,M_z^*]^\mathsf T$ 为目标，求解

$$
\min_{T_{\min}\le T^*\le T_{\max}}
\left\|W(AT^*-b_F)\right\|_2^2.
$$

权重 $W$ 同时处理量纲和各通道优先级。求出单桨目标推力后，可以按需要反解各路油门。指令域混控则先分配差动指令，再用非线性曲线求力。两种分配在局部工作点可以通过增益换算近似对齐，遇到强非线性或饱和时应分别核对实际合力和力矩。

</details>

### 3.8 气动载荷

四桨产生的载荷已经可以计算。刚体方程中的另一项来自机体与空气的相对运动。在机体上选取若干相对质心位置为 $r_j$ 的气动采样点。假设机体尺度内风速近似一致，采样点相对空气的速度为

$$
v_{a,j}=R^\mathsf T(v-w)+\omega\times r_j.
$$

记该速度的分量为 $v_x,v_y,v_z$，横向速率为 $v_\perp=\sqrt{v_x^2+v_y^2}$。采用横向与轴向分离的二次阻力近似，

$$
F_j=-\frac{\rho}{2}
\begin{bmatrix}
k_{x,j}v_\perp v_x\\
k_{y,j}v_\perp v_y\\
k_{z,j}|v_z|v_z
\end{bmatrix},\qquad k_{\ell,j}=C_{D,\ell,j}A_{\ell,j}.
$$

每个方向 $\ell\in\{x,y,z\}$ 的 $k_{\ell,j}$ 是阻力系数 $C_{D,\ell,j}$ 与参考面积 $A_{\ell,j}$ 的乘积，单位为平方米。负号令阻力与相应的速度分量反向。参考面积可由几何尺寸估计，乘积由[载荷残差](06_real-to-sim-parameter-identification.md#id-drag-fit)辨识。汇总各点的力与绕质心的力矩，

$$
F_{\rm air}=\sum_jF_j,\qquad M_{\rm air}=\sum_j r_j\times F_j.
$$

即使质心相对空气静止，转动也会使离轴部件受到阻力。各点的力臂决定这些力对滚转、俯仰与偏航的阻尼。

<details class="kt-derivation" id="quad-air-motion">
<summary>风场、密度与旋翼来流</summary>

在近地层可用粗糙度 $z_0$ 和参考高度 $h_{\rm ref}$ 的风速建立一种平滑风廓线，

$$
w(h,t)=w_{\rm ref}(t)
\frac{\ln(1+h/z_0)}{\ln(1+h_{\rm ref}/z_0)}.
$$

高度 $h$ 相对当地地面计算，超出已验证高度后应切换到合适的风场模型。令 $R_a$ 为干空气比气体常数，用气压 $p_{\rm atm}$ 和绝对温度 $\Theta$ 估计干空气密度 $\rho=p_{\rm atm}/(R_a\Theta)$。当温度按高度线性递减时，可结合静力平衡求出密度随高度的变化。

将旋翼中心的相对速度分解为沿桨轴和垂直桨轴的分量。转速充分大时，以桨尖速度 $\Omega D/2$ 归一化，得到轴向和横向来流比。把 $C_T,C_Q$ 写成这两个变量的函数，即可描述同一转速在不同来流下的推力和反扭矩。

若已有静态台架曲线，可在同转速、同密度下提取来流引起的载荷增量。将静止空气工况的增量约束为零，可避免重复计入静态推力。若采用来流相关系数直接计算力，则需同步定义转速动态与螺旋桨负载的关系。

</details>

### 3.9 传感器测量

合力和力矩给出实际运动。为了让控制器进入下一拍，还要把真实状态转换成传感器读数。位置与速度在世界系表达，陀螺仪和加速度计在传感器自身坐标系输出。加速度计测量比力，即扣除重力后的加速度。先在机体系计算质心比力 $f_C$，再求安装点比力 $f_s$。两者相差从质心到传感器的固定杆臂 $r_s$ 引起的切向和向心加速度。

$$
\begin{aligned}
f_C&=R^\mathsf T(\dot v-g_W),\\
f_s&=f_C+\dot\omega\times r_s+
\omega\times(\omega\times r_s).
\end{aligned}
$$

设 $R_{SB}$ 将机体系向量转到传感器系。测量输出可写为

$$
\begin{aligned}
y_\omega &= M_\omega R_{SB}\omega+b_\omega+\epsilon_\omega,\\
y_f &= M_f R_{SB}f_s+b_f+\epsilon_f .
\end{aligned}
$$

$M$ 描述比例与轴间误差，$b$ 为慢变偏置，$\epsilon$ 为采样噪声。将陀螺仪输出 $y_\omega$ 扣除估计偏置、校正轴向和比例后转回机体系，再按本地滤波器更新 $\hat\omega_k$，便得到了[角速度环](#36-角速度控制)需要的反馈。[惯性观测标定](06_real-to-sim-parameter-identification.md#id-imu-example)给出参数的测量依据。上层策略读到的惯性和视觉观测还经过传输、缓存与选帧。

<details class="kt-derivation" id="quad-measurement-model">
<summary>相关偏置、定位天线与相机测量</summary>

对独立的单轴偏置，设相关时间为 $\tau_b$，稳态标准差为 $\sigma_b$。以传感器自身的采样间隔 $T_s$ 更新

$$
a_b=e^{-T_s/\tau_b},\qquad
b_{k+1}=a_b b_k+\sigma_b\sqrt{1-a_b^2}\,\xi_k,\qquad
\xi_k\sim\mathcal N(0,1).
$$

$\xi_k$ 为独立标准正态噪声。更新后方差为 $a_b^2\sigma_b^2+(1-a_b^2)\sigma_b^2=\sigma_b^2$，因此改变采样间隔时稳态方差保持不变。

定位天线相对质心的杆臂为 $r_a$，其位置和速度为

$$
p_a=p+Rr_a,\qquad v_a=v+R(\omega\times r_a).
$$

相机光心偏移为 $r_c$，机体到相机的旋转为 $R_{CB}$。世界点 $P$ 在相机坐标系内的位置为

$$
P_C=R_{CB}\left[R^\mathsf T(P-p)-r_c\right].
$$

选取与标定一致的投影模型 $\pi$，像素坐标为 $\pi(P_C)$。对广角镜头可使用双球模型。通过反投影将像素恢复为单位视线，再对比方向误差。尺度变化率按原始帧的采集时间差估计。

</details>

<details class="kt-derivation" id="quad-sensor-arm">
<summary>传感器安装偏移与比力</summary>

刚性安装点的位置为 $p_s=p+Rr_s$。使用[姿态运动学](#quad-attitude-kinematics)中的 $\dot R=R[\omega]_\times$，对位置连续求导，

$$
\begin{aligned}
v_s &= v+R(\omega\times r_s),\\
\dot v_s&=\dot v+R\left(\dot\omega\times r_s+
 \omega\times(\omega\times r_s)\right).
\end{aligned}
$$

在世界系扣除 $g_W$，左乘 $R^\mathsf T$，得到机体系的 $f_s$。水平静止、无偏置时，机体系比力指向上方，大小为 $g_0$。

</details>

### 3.10 滚转闭环响应

控制器给出同样的油门差，改变工作电压或悬停油门，实际滚转响应也会改变。这里把左右差动到角速度的关系单独求出，再接回控制器。

设标定油门为 $u$，固定电压 $V$。单桨推力曲线在该点的斜率 $G_T$ 表示油门每增加一个单位，目标推力在局部增加多少。对[单桨正映射](#quad-thrust-scale)求导得

$$
G_T(u,V)=\frac{\partial T_i^*}{\partial u_i}
=\frac{F_{\max}(V)}4(1-K_3+2K_3u).
$$

它决定同一份油门差能换来多大的力矩。若控制量在 $d$ 坐标中计算，局部增益还需乘以 $\psi'(d)$。

<details class="kt-derivation" id="quad-local-thrust-gain">
<summary>单桨推力的局部线性化</summary>

固定带载电压 $V$，记单桨最大目标推力为 $T_{\max}=F_{\max}(V)/4$。先对归一化油门曲线求导，再乘以单桨推力尺度，

$$
\begin{aligned}
g(u_i)&=(1-K_3)u_i+K_3u_i^2,\\
g'(u_i)&=1-K_3+2K_3u_i,\\
G_T(u_i,V)&=T_{\max}g'(u_i).
\end{aligned}
$$

将油门从 $u_i$ 调到 $u_i+\Delta u_i$，把两次目标推力相减。为简化书写，令 $G_i=G_T(u_i,V)$，则精确增量为

$$
\Delta T_i^*
=G_i\Delta u_i+T_{\max}K_3(\Delta u_i)^2 .
$$

小扰动时保留一次项。对 $K_3>0$ 的曲线，工作油门越高，切线斜率越大，相同的小幅油门增量带来的推力增量也越大。

飞控实际分配的增量是 $\Delta d_i$。在标定函数可微的工作点，$\Delta u_i\approx\psi_i'(d_i)\Delta d_i$。由链式法则，

$$
\begin{aligned}
\frac{\partial T_i^*}{\partial d_i}
&=\frac{\partial T_i^*}{\partial u_i}
\frac{\mathrm d u_i}{\mathrm d d_i}\\
&=G_T(\psi_i(d_i),V)\psi_i'(d_i),\\
\Delta T_i^*
&\approx G_T(\psi_i(d_i),V)\psi_i'(d_i)\Delta d_i.
\end{aligned}
$$

以怠速到满油门的线性标定为例，$\psi'(d)=1-u_{\rm idle}$。若指令已在上限，继续增加请求值时，实际采用的指令增量为零。

</details>

在水平悬停点，令左右两侧各有两只桨，横向力臂为 $\ell$。记悬停油门为 $u_h$，绕滚转主轴的惯量为 $J_x$。左侧油门增加 $\delta$，右侧油门减小 $\delta$。记两侧各一只桨的目标推力为 $T_L^*,T_R^*$。两侧单桨之差为 $2G_T\delta$，再乘每侧桨数和力臂，得到滚转目标力矩

$$
M_x^*=2\ell(T_L^*-T_R^*)=4\ell G_T(u_h,V)\delta .
$$

<details class="kt-derivation" id="quad-differential-lift">
<summary>差动油门对总推力的二阶影响</summary>

设左右各两桨，标定油门分别为 $u_0+\delta$ 与 $u_0-\delta$，两侧都在可调范围内。记单桨在 $u_0$ 处的目标推力为 $T_0^*$，局部增益为 $G_0=G_T(u_0,V)$。左右各取一只桨，由二次推力曲线，

$$
\begin{aligned}
T_L^*&=T_0^*+G_0\delta+\frac{F_{\max}(V)}4 K_3\delta^2,\\
T_R^*&=T_0^*-G_0\delta+\frac{F_{\max}(V)}4 K_3\delta^2.
\end{aligned}
$$

**求和时一次项抵消。** 四桨总目标推力相对等油门状态的增量为

$$
2T_L^*+2T_R^*-4T_0^*=F_{\max}(V)K_3\delta^2.
$$

沿用半油门算例，取 $u_0=1/2$、$K_3=1/2$、$\delta=1/5$。左右油门分别为 $0.7$ 和 $0.3$，平均值仍为 $0.5$。总目标推力份额从 $0.375$ 增至 $0.375+0.5\times0.2^2=0.395$。

**求差时二次项抵消。** 两侧单桨推力差为 $2G_T(u_0,V)\delta$。若左右力臂分别为 $+\ell$ 与 $-\ell$，则一对桨和整机四桨产生的滚转目标力矩分别为

$$
\begin{aligned}
M_{x,\rm pair}^*&=\ell(T_L^*-T_R^*)=2\ell G_0\delta,\\
M_x^*&=2M_{x,\rm pair}^*=4\ell G_T(u_0,V)\delta .
\end{aligned}
$$

对这条二次曲线，两式在对称差动下精确成立。将 $\delta$ 反号，滚转力矩反向，总目标推力保持不变。若混控器同时平移基础油门，还要计入平均油门改变带来的推力变化。

</details>

这一步只给出了目标力矩。在悬停附近作小扰动近似，令四个电机具有共同时间常数 $\tau_m$，用 $M_x$ 表示已建立的滚转力矩。滚转轴是惯量主轴，$J_x=J_{xx}$。忽略跨轴耦合与气动阻尼后，

$$
\tau_m\dot M_x+M_x=M_x^*,\qquad J_x\dot\omega_x=M_x.
$$

第一式决定力矩建立得多快，第二式决定力矩在这段时间内积累了多少角速度。取零初始扰动，用 $s$ 表示拉普拉斯变量，得到差动油门到角速度的传递函数

$$
G_x(s)=\frac{\omega_x(s)}{\delta(s)}
=\frac{4\ell G_T(u_h,V)}{J_xs(1+\tau_ms)}.
$$

控制器根据实际反馈更新下一拍的差动油门，这一步才将 $G_x$ 接入闭环。提高推力斜率或减小惯量都会提高相同差动下的角加速度，两者的影响需要用[独立测量](06_real-to-sim-parameter-identification.md#id-sensitivity)区分。

<details class="kt-derivation" id="quad-roll-plant">
<summary>从转速动态到滚转传递函数</summary>

令 $\Delta n$ 和 $\Delta n^*$ 是相对悬停转速 $n_h$ 的实际与目标扰动。单桨推力 $T=k_fn^2$ 在 $n_h$ 处展开，忽略二阶项后，

$$
\Delta T\approx 2k_fn_h\Delta n,\qquad
\Delta T^*\approx 2k_fn_h\Delta n^*.
$$

将电机方程 $\tau_m\Delta\dot n+\Delta n=\Delta n^*$ 乘以 $2k_fn_h$，得到 $\tau_m\Delta\dot T+\Delta T=\Delta T^*$。对左右两侧作差，再乘 $2\ell$，悬停力矩为零，于是 $\tau_m\dot M_x+M_x=M_x^*$。

按零初始扰动对力矩与刚体方程取拉普拉斯变换，微分对应乘 $s$。依次消去中间量，

$$
\begin{aligned}
M_x(s)&=\frac{4\ell G_T}{1+\tau_ms}\delta(s),\\
\omega_x(s)&=\frac{1}{J_xs}M_x(s).
\end{aligned}
$$

加减速时间常数明显不同或出现饱和时，分别推进各桨状态，见[第一拍的离散计算](#quad-first-roll-tick)。

</details>

<details class="kt-derivation" id="quad-feedback-transfer">
<summary>测量微分与闭环传递函数</summary>

令角速度参考输入、实际输出分别为 $r=\omega_x^*,y=\omega_x$，反馈路径为 $H$，微分专用滤波器为 $H_D$。将混控比例与油门标定在悬停点处的斜率并入控制器增益，忽略前馈。以 $C_r,C_y$ 表示控制器对参考和测量的作用。在线性工作区内，若微分只作用于反馈，

$$
\begin{aligned}
C_r(s)&=K_p+K_i/s,\\
C_y(s)&=C_r(s)+K_dsH_D(s),\\
\delta(s)&=C_r(s)r(s)-C_y(s)H(s)y(s).
\end{aligned}
$$

代入 $y=G_x\delta$，得到

$$
\frac{y}{r}=\frac{G_x C_r}{1+G_x C_yH}.
$$

只有比例控制且反馈为单位增益时，记 $K_m=4\ell G_T$，有

$$
\frac{y}{r}=
\frac{K_pK_m}{J_x\tau_ms^2+J_xs+K_pK_m}.
$$

这组极点同时取决于控制增益、推力曲线、电机响应与惯量。进入饱和或明显的非对称升降区间后，使用离散闭环逐步计算。

</details>

<details class="kt-derivation" id="quad-thrust-variance">
<summary>四路油门不同时的总目标推力</summary>

令 $\bar u$ 为四路油门均值，$\operatorname{Var}_4(u)=\tfrac14\sum_i(u_i-\bar u)^2$。四桨总目标推力满足

$$
\sum_i T_i^*=F_{\max}(V)
\left[g(\bar u)+K_3\operatorname{Var}_4(u)\right].
$$

在共同的带载电压下，对四个单桨目标推力求和。将一次项与二次项分开，

$$
\frac{\sum_i T_i^*}{F_{\max}(V)}
=(1-K_3)\bar u+K_3\frac14\sum_{i=1}^4 u_i^2.
$$

一次项只依赖平均油门。二次项需要求油门平方的均值。由 $\sum_i u_i=4\bar u$，方差可以展开为

$$
\begin{aligned}
\operatorname{Var}_4(u)
&=\frac14\sum_i(u_i^2-2u_i\bar u+\bar u^2)\\
&=\frac14\sum_i u_i^2-2\bar u^2+\bar u^2\\
&=\frac14\sum_i u_i^2-\bar u^2.
\end{aligned}
$$

因此油门平方的均值为 $\bar u^2+\operatorname{Var}_4(u)$。将它代回求和式，再合并只含均值的两项，

$$
\begin{aligned}
\frac{\sum_i T_i^*}{F_{\max}(V)}
&=(1-K_3)\bar u+K_3\bar u^2\\
&\quad+K_3\operatorname{Var}_4(u)\\
&=g(\bar u)+K_3\operatorname{Var}_4(u).
\end{aligned}
$$

当 $K_3>0$ 时，等油门分配使给定均值下的总目标推力最小。这里取平均的是标定后的 $u_i$。若 $\psi_i$ 为非线性映射，或部分电机进入限幅，保持飞控指令的均值仍可能改变 $\bar u$。

</details>

## 4. 实现与应用

### 4.1 控制指令映射

把上层动作变成实际飞控指令，再按时间先后计算每一拍。策略更新周期为 $T_\pi$。记策略归一化输出为 $a_j$，实际发出的归一化指令为 $z_j$。三种常见接口分别让策略指定绝对值、相对配平点的偏移或本周期增量。

| 接口 | 发出指令，结果按各通道范围裁剪 |
| --- | --- |
| 直接映射 | $z_j=a_j$ |
| 缩放映射 | $z_j=z_h+S(a_j-z_h)$ |
| 增量映射 | $z_j=z_{j-1}+T_\pi\,\dot z_{\max}\odot a_j$ |

$z_h$ 是归一化的悬停指令，$S$ 是各通道的缩放对角矩阵。$\dot z_{\max}$ 是逐通道每秒允许的最大变化量。增量模式保存裁剪后发出的 $z_{j-1}$。执行端可能仍在使用更早的指令，应分别记录发出值与采用值。

取平滑权重 $0<\alpha_\pi\le1$，可在策略更新时令 $\bar z_j=\bar z_{j-1}+\alpha_\pi(z_j-\bar z_{j-1})$。执行端再按各模块自身的时钟处理低通、传输和队列。记本次采用的总推力通道为 $\tilde z_c$，其范围为 $[-1,1]$，则名义份额为 $c_{\rm in}=(\tilde z_c+1)/2$。直接以该份额控制时，取 $c=c_{\rm in}$。

<details class="kt-derivation" id="quad-ctbr-interfaces">
<summary>飞控接口与动作标定</summary>

设上层给出期望总推力 $T^*$ 和前、左、上机体系下的角速度 $\omega^*$，角速度单位为 $\mathrm{rad/s}$。两条接入路径对应不同的标定量。

![PX4 以归一化推力和机体角速度进入内环，Betaflight 的遥控路径先反求油门和三轴通道，再经飞控解码进入内环。](/knowledge-tree/figures/real-flight/ctbr-interfaces.svg)

[放大查看两种指令接口](/knowledge-tree/figures/real-flight/ctbr-interfaces.svg)

- [PX4 的外部角速度接口](03_px4.md#px4-acro)使用前、右、下机体系。令 $c_{\rm PX4}$ 为按该输出链标定的归一化推力大小，写入的角速度为 $\operatorname{diag}(1,-1,-1)\omega^*$，推力向量为 $[0,0,-c_{\rm PX4}]^\mathsf T$。
- [Betaflight 的 Acro 遥控接口](04_betaflight.md#bf-ctbr-inverse)先用等油门稳态曲线反求公共油门，再反求油门通道。三轴角速度乘 $180/\pi$ 换成度每秒，逐轴反解杆量曲线、死区与通道方向。

以 $+1\ \mathrm{rad/s}$ 的右滚转为例，前一条路径在角速度字段写入 $1$，后一条路径寻找解码后接近 $+57.3^\circ/\mathrm{s}$ 的滚转通道值。回放时先比较飞控实际采用的设定值，再比较四路电机输出。

</details>

<details class="kt-derivation" id="quad-hover-curve">
<summary>悬停点与推力尺度的独立变化</summary>

当供电与装载变化只能通过悬停指令观测时，可在执行端构造等效映射。设名义悬停份额为 $h_0$，希望新的输入 $h$ 对应同一悬停力。取满足 $H(0)=0$、$H(h)=h_0$、$H(1)=1$ 的二次函数

$$
H(c)=c+\beta(c^2-c),\qquad
\beta=\frac{h-h_0}{h(1-h)}.
$$

要求 $0<h<1$。由 $H'(c)=1+\beta(2c-1)$，可知 $|\beta|\le1$ 时映射单调。若所需变化超过这一范围，可使用依次连接三个约束点的单调分段插值。

若还要表示独立的推力尺度变化，令 $c=\operatorname{clip}(s_cH(c_{\rm in}),0,1)$。在 $s_c\ne1$ 时，实际配平点还需解 $s_cH(c_{\rm in})=h_0$。若电压与质量已经显式建模，应从剩余误差估计这两类变化，以免把同一供电变化计算两次。

</details>

### 4.2 悬停平衡

在水平静止、无附加竖向载荷、旋翼对称的条件下，设工作电压为 $V_h$。由总推力等于重力、合力矩为零，得到

$$
T_h=\frac{mg_0}{4},\quad
c_h=\frac{mg_0}{F_{\max}(V_h)},\quad
u_h=g^{-1}(c_h),\quad
n_h=\sqrt{\frac{T_h}{k_f}}.
$$

若 $c_h$ 落在可达推力份额区间内，由 $d_h=\psi^{-1}(u_h)$ 得到基础电机指令。检查它与怠速、上限之间的距离，可以判断左右电机还能各自增加或减少多少油门。

若质心偏离旋翼几何中心，等推力会留下静态力矩。此时用总推力约束和三轴力矩平衡求各桨配平力，再分别反解指令。

### 4.3 单周期状态更新

取水平悬停为初值，在第 0 拍把滚转目标改为 $+1\ \mathrm{rad/s}$。为单独观察推进动态，采用即时反馈、比例控制和线性油门标定。控制周期与物理步长都取 $5\ \mathrm{ms}$，$K_p=0.01$ 表示每 $1\ \mathrm{rad/s}$ 的误差产生 $0.01$ 的单侧油门增量。

用[推力曲面算例](06_real-to-sim-parameter-identification.md#id-k123-example)的合成参数 $K_1=0.15625$、$K_2=2$、$K_3=0.5$，取 $V_h=14\ \mathrm V$、$m=1.5\ \mathrm{kg}$、$g_0=9.8\ \mathrm{m/s^2}$。于是 $F_{\max}=30.625\ \mathrm N$，$c_h=14.7/30.625=0.48$。解 $g(u_h)=0.48$ 得 $u_h=0.60$。

第一拍的差动为 $\delta_0=0.01(1-0)=0.01$，左、右油门分别为 $0.61$ 与 $0.59$。两侧电机从相同的悬停转速 $271.11\ \mathrm{r/s}$ 出发，按[转速递推式](#quad-motor-exact)各更新一次，分别达到 $271.795$ 和 $270.631\ \mathrm{r/s}$。

将转速代入 $T_i=k_fn_i^2$，左、右每桨实际推力分别为 $3.69363$ 和 $3.66207\ \mathrm N$。取横向力臂 $\ell=0.12\ \mathrm m$、滚转惯量 $J_x=0.020\ \mathrm{kg\,m^2}$，用步末力矩近似这一步内的力矩，

$$
\begin{aligned}
M_{x,1}&=2\ell(T_{L,1}-T_{R,1})\approx0.00758\ \mathrm{N\,m},\\
\omega_{x,1}&=0+\frac{M_{x,1}}{J_x}\Delta t
\approx0.00189\ \mathrm{rad/s}.
\end{aligned}
$$

第二拍读到这个角速度后，差动降为 $0.01(1-0.00189)\approx0.00998$。电机从已有转速继续加减速。

<details class="kt-derivation" id="quad-roll-numeric">
<summary>左右转速与第一拍推力的计算</summary>

转速以每秒转数表示，设 $k_f=5\times10^{-5}\ \mathrm{N}/(\mathrm{r/s})^2$，加速与减速时间常数分别为 $20$ 和 $30\ \mathrm{ms}$。这组教学参数与[滚转增益算例](06_real-to-sim-parameter-identification.md#id-roll-slope)一致。四台电机从 $n_h=\sqrt{3.675/k_f}=271.11\ \mathrm{r/s}$ 开始。

| 计算量 | 左侧每桨 | 右侧每桨 |
| --- | ---: | ---: |
| $u$ | 0.61 | 0.59 |
| $n^*=\sqrt{F_{\max}g(u)/(4k_f)}$，r/s | 274.21 | 268.00 |
| $\alpha=1-e^{-\Delta t/\tau}$ | 0.2212 | 0.1535 |
| $n_1=n_h+\alpha(n^*-n_h)$，r/s | 271.795 | 270.631 |
| $T_1=k_fn_1^2$，N | 3.69363 | 3.66207 |

表中逐行显示舍入结果，计算时保留完整精度。步末角加速度约为 $0.38\ \mathrm{rad/s^2}$。若一直保持这组油门直至转速稳定，按同样的力臂和惯量计算，角加速度约为 $2.02\ \mathrm{rad/s^2}$。差别来自电机尚在建立的推力差。

</details>

<details class="kt-derivation" id="quad-first-roll-tick">
<summary>含积分项的第一拍控制计算</summary>

取 $\psi(d)=d$，每侧的两只桨共用同一指令，控制周期与物理步长均为 $\Delta t$。初始两侧转速为 $n_h$，初始积分为零，滤波器与静止反馈一致。忽略前馈、外扰和饱和。

第一拍误差 $e_0=\Delta\omega_x^*$，测量微分为零。先更新积分再输出，得到

$$
\delta_0=(K_p+K_i\Delta t)\Delta\omega_x^*,
\qquad u_{L,R}=u_h\pm\delta_0.
$$

分别求单桨目标转速及实际转速，

$$
\begin{aligned}
n_L^*&=\sqrt{\frac{F_{\max}(V_h)g(u_L)}{4k_f}},
&n_R^*&=\sqrt{\frac{F_{\max}(V_h)g(u_R)}{4k_f}},\\
n_{L,1}&=n_h+\alpha_\uparrow(n_L^*-n_h),
&n_{R,1}&=n_h+\alpha_\downarrow(n_R^*-n_h).
\end{aligned}
$$

采用先更新电机、再以步末力矩更新刚体的一阶积分，得到

$$
\begin{aligned}
M_{x,1}&=2\ell k_f(n_{L,1}^2-n_{R,1}^2),\\
\omega_{x,1}&=\omega_{x,0}+\frac{\Delta t}{J_x}M_{x,1},\\
e_1&=\Delta\omega_x^*-\omega_{x,1}.
\end{aligned}
$$

最后一式假设下一拍使用即时反馈。若陀螺仪测量存在传输与滤波，则用下一拍实际读到的 $\hat\omega_{x,1}$ 代替 $\omega_{x,1}$。保留转速、积分与滤波状态即可继续迭代。

</details>

### 4.4 滚转阶跃响应

沿用上一节的单轴模型，每隔 $5\ \mathrm{ms}$ 重算一次差动。在 $300\ \mathrm{ms}$ 时把滚转目标从 $1\ \mathrm{rad/s}$ 降至零。此时仍有约 $0.445\ \mathrm{rad/s}$ 的右滚速度，误差转负，控制器立即要求右侧电机加速。

![合成右滚转记录中，300 毫秒时目标转速差反向，实际转速差与单桨推力差随后过零，角速度先升后降。](/knowledge-tree/figures/real-flight/quad-roll-response.svg)

[放大查看转速差、推力差与滚转角速度](/knowledge-tree/figures/real-flight/quad-roll-response.svg)

观察竖线右侧。目标转速差已经反向，实际转速差仍为正，飞机会继续加速右滚。到 $320$ 至 $325\ \mathrm{ms}$ 之间，两侧的推力差才变号。离散记录里的角速度峰值出现在 $320\ \mathrm{ms}$，约为 $0.452\ \mathrm{rad/s}$。角速度目标回零表示停止转动，恢复水平姿态还需外层给出相应的角速度参考。

<details class="kt-derivation" id="quad-roll-replay">
<summary>响应曲线的逐拍复算</summary>

在 $t_k=k\Delta t$ 处，取 $r_k=1\ \mathrm{rad/s}$ 直到 $k=59$，从 $k=60$ 起取零。忽略气动、跨轴与传感器延迟，只积分滚转运动。保持 $u_h$ 和电压不变，令 $L,R$ 分别代表左、右侧的一只桨。

1. 用 $\delta_k=K_p(r_k-\omega_{x,k})$ 求两侧标定油门 $u_h\pm\delta_k$。
2. 用上一节的正映射和转速递推式求两侧的 $n^*_{i,k}$ 与 $n_{i,k+1}$。按 $n^*_{i,k}-n_{i,k}$ 的正负选加速或减速时间常数。
3. 由两侧步末推力差计算 $M_{x,k+1}$，用它更新 $\omega_{x,k+1}$。保存两台代表电机的转速和滚转角速度。

图中同一时刻画出刚计算的目标和该时刻已有的实际状态。差值统一取左减右。若仿真还要更新位置、速度与姿态，可按[刚体中点积分](#quad-midpoint-step)计算。

</details>

### 4.5 多频率仿真

现在将三种时钟分开。设策略周期为 $20$ ms、控制周期为 $5$ ms、物理步长为 $1$ ms，三者对齐且指令即时生效。策略指令在两次更新之间保持，角速度控制器按自己的周期读反馈并重算电机目标。物理步长更小时，电机与刚体仍按物理时钟推进。

![教学示例中，策略每 20 毫秒给出一次指令，内环每 5 毫秒读取新的反馈并更新电机目标。](/knowledge-tree/figures/real-flight/flight-control-timing.svg)

[放大查看策略、内环与物理仿真时钟](/knowledge-tree/figures/real-flight/flight-control-timing.svg)

1. 按采样时间生成观测。策略到达更新边界时读取可用数据，计算并发出新指令。
2. 控制周期开始时读取已生效的设定值，反解基础指令，更新角速度反馈、滤波与积分。
3. 合成各轴差动，完成混控与饱和处理。将各路指令换算到标定油门，计算目标推力。
4. 电调采用电机指令后，每个物理子步更新一次实际转速。若带载电压随子步变化，用已采用的油门和本步电压重算目标推力。用更新后的推力和转速增量计算推进载荷。
5. 根据相对来流计算气动载荷，合成质心力与力矩，积分刚体状态，为下一次采样提供运动状态。

<details class="kt-derivation" id="quad-midpoint-step">
<summary>刚体状态的中点积分</summary>

设步初状态为 $p_k,v_k,R_k,\omega_k$。将机体系中的推进力和气动力合记为 $F$，推进力矩和气动力矩合记为 $M$。记线加速度为 $a$，角加速度为 $\alpha$，则

$$
\begin{aligned}
a&=g_W+\frac{RF}{m},\\
\alpha&=J^{-1}\bigl[M-\omega\times(J\omega)\bigr].
\end{aligned}
$$

取步长 $h=\Delta t$。当角加速度在步内近似恒定时，$\omega(t_k+s)\approx\omega_k+s\alpha_k$。对这个线性近似求平均，

$$
\frac1h\int_0^h(\omega_k+s\alpha_k)\,\mathrm ds
=\omega_k+\frac h2\alpha_k.
$$

右侧恰好是步中点的角速度。相较于只取步初值，它计入了这一拍内角速度的变化。以此构造中点积分，先用步初载荷预测半步状态，

$$
\begin{aligned}
p_{k+1/2}&=p_k+\tfrac h2 v_k,\\
v_{k+1/2}&=v_k+\tfrac h2 a_k,\\
\omega_{k+1/2}&=\omega_k+\tfrac h2\alpha_k,\\
R_{k+1/2}&=R_k\exp\!\left(\tfrac h2[\omega_k]_\times\right).
\end{aligned}
$$

按半步状态和同一时刻的电机转速求载荷，重算 $a_{k+1/2}$ 与 $\alpha_{k+1/2}$。再从步初状态推进完整一步，

$$
\begin{aligned}
p_{k+1}&=p_k+h v_{k+1/2},\\
v_{k+1}&=v_k+h a_{k+1/2},\\
\omega_{k+1}&=\omega_k+h\alpha_{k+1/2},\\
R_{k+1}&=R_k\exp\!\left(h[\omega_{k+1/2}]_\times\right).
\end{aligned}
$$

半步状态只用于估计中点载荷。若电机采用精确指数更新，可从同一初始转速分别求出半步和整步转速。步内转轴变化时，有限旋转的先后次序会影响结果，中点公式给出近似值。可将步长减半，比较相同时刻的姿态与角速度。

</details>

用相同的初始状态、控制器和指令检查各层输出。比较两套推进曲线时，先固定最大推力，仅改变曲率。再固定曲率，改变带载电压。每次都重新求悬停点，使试验从相同的力平衡出发。

| 检验 | 预期关系 | 发生偏差时优先检查 |
| --- | --- | --- |
| 等油门往返 | 可达区内四桨稳态总力为 $cF_{\max}$ | 正逆映射、标定端点、单桨与整机尺度 |
| 对称悬停 | 合力抵消重力，质心合力矩为零 | 质心、旋向、推力轴与初始转速 |
| 左右差动 | 交换左右后滚转力矩反号，总目标推力保持 | 通道顺序、力臂与混控坐标系 |
| 指令保持 | 反馈变化时差动可逐拍变化 | 控制周期、反馈来源和状态保存 |
| 电机阶跃 | 目标先改变，转速与实际力随后变化 | 电调采用时刻、时间常数与积分次数 |

## 5. 分析与总结

### 5.1 模型参数与动态响应

最大推力描述推力范围，悬停点斜率描述小幅姿态修正的控制能力。两条曲线即使给出相同的悬停推力，也可能给出不同的滚转力矩。比较飞控增益时，应同时说明工作电压、基础油门和差动指令的尺度。

### 5.2 控制系统耦合

沿滚转响应逐级比较目标力、实际力和角速度，可以定位差异最早出现的环节。目标力有偏差时检查控制和混控，目标力一致而实际力建立速度不同时检查推进动态，力矩一致而角速度不同时检查惯量和其他载荷。若各层曲线主要表现为时间平移，则沿[同一条指令的时间轴](07_sim-to-real-latency-configuration.md#lat-roll)核对采样和采用时刻。

## 6. 关联与参考

### 6.1 相关章节

- [PX4 飞行控制系统](03_px4.md)给出角速度控制量到各路执行器的分配过程。
- [Betaflight 飞行控制系统](04_betaflight.md)给出油门与三轴差动量的混控过程。
- [Real-to-Sim 参数辨识](06_real-to-sim-parameter-identification.md)从测量中估计推力曲线、惯量、时间常数与闭环频响。
- [Sim-to-Real 飞行链路延迟配置](07_sim-to-real-latency-configuration.md)确定观测、设定值与电机指令在每个周期的生效时刻。

### 6.2 模型与控制实现

- [MIT 螺旋桨性能](https://web.mit.edu/16.unified/www/SPRING/thermodynamics/notes/node86.html)给出推力与扭矩系数的量纲关系。
- [PX4 多旋翼控制与推力曲线](https://docs.px4.io/main/en/config_mc/pid_tuning_guide_multicopter)介绍归一化推力曲线与控制增益的关系。
- [Betaflight 角速度控制](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c)和[电机混控](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c)提供测量微分、积分抑制和指令分配的公开实现。
- [NASA 阻力方程](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/)说明参考面积、空气密度、速度与阻力的关系。
