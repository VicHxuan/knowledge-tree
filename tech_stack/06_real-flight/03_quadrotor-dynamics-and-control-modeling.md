# 四旋翼动力学与飞控响应建模

## 1. 概述

### 1.1 建模目标

四旋翼从水平悬停开始，飞控收到一条滚转角速度指令。为了让机体向目标方向转动，飞控增大一侧电机的油门，同时减小另一侧的油门。两侧转速逐渐拉开，推力差形成滚转力矩。角速度上升后，飞控根据反馈重新分配油门。

给定初始状态和一段指令序列，模型需要回答三个问题。飞控如何把**期望角速度**换成各电机的**目标推力**？电机多久能建立所需的**实际推力**？这些推力怎样改变机体的**实际角速度**？

### 1.2 飞行控制系统

总推力与三轴机体角速度指令构成 CTBR 接口。总推力通道确定四个电机共同的工作点，角速度通道产生电机之间的差动。两条通道在混控器汇合。

![推力逆映射与角速度 PID 在混控器汇合，各桨推力驱动刚体运动，陀螺仪把角速度反馈给控制器。](/knowledge-tree/figures/real-flight/quadrotor-control.svg)

[放大查看总推力与角速度双通道控制图](/knowledge-tree/figures/real-flight/quadrotor-control.svg)

| 环节 | 已知量 | 计算结果 |
| --- | --- | --- |
| 推力逆映射 | 期望推力份额、稳态推进曲线 | 基础电机指令 |
| 角速度控制 | 期望角速度、陀螺仪反馈、控制器记忆 | 三轴差动控制量 |
| 混控 | 基础指令、差动控制量、输出边界 | 各路电机指令 |
| 推进系统 | 各路指令、带载电压、已有转速 | 目标推力、实际转速与载荷 |
| 刚体动力学 | 推进载荷、气动载荷、当前运动状态 | 下一时刻的位置、速度、姿态与角速度 |
| 传感器 | 机体运动、安装位置、测量误差 | 飞控反馈与上层观测 |

## 2. 基础与定义

### 2.1 坐标系与运动状态

世界系竖直向上为正。机体系原点取质心，三个坐标轴依次向前、向左、向上，满足右手定则。$R$ 将机体系向量转到世界系，$e_3=[0,0,1]^\mathsf T$ 表示所在坐标系的第三个基向量。

位置 $p$ 与速度 $v$ 在世界系表达，角速度 $\omega$ 在机体系表达。第 $i$ 个旋翼中心相对质心的位置为 $r_i=[x_i,y_i,z_i]^\mathsf T$。先考虑四根桨轴平行、推力均沿机体 $e_3$ 的构型。

### 2.2 控制输入

把上层输出的归一化推力换算到执行端后，用 $c$ 表示进入控制器的有效推力份额，范围为 $[0,1]$。记电机工作时电调输入端的电压为带载电压 $V$。以该电压下四桨等油门最大稳态总推力 $F_{\max}(V)$ 为基准，期望总推力为

$$
F_{\rm ref}=cF_{\max}(V).
$$

若上层直接给出以牛顿为单位的总推力，先用同一基准求 $c=F_{\rm ref}/F_{\max}(V)$，再按可用范围限幅。两种接口在电压变化时有不同含义。保持 $c$ 会改变目标力，保持 $F_{\rm ref}$ 则需要调整 $c$。

角速度指令 $\omega^*$ 以 $\mathrm{rad/s}$ 表示。对归一化的三轴动作 $a_\omega$，可按各轴最大角速度逐分量换算为 $\omega^*=\omega_{\max}\odot a_\omega$。

### 2.3 系统内部状态

刚体运动由 $p,v,R,\omega$ 描述。电机还需保存实际机械转速 $n_i$，单位为每秒转数。控制器保存积分量、滤波器状态和上一拍的混控余量。将这些量合并为状态 $x_k$，一次更新可写为

$$
x_{k+1}=f_{\Delta t}(x_k,c_k,\omega_k^*,V_k,w_k).
$$

$w_k$ 为世界系风速。即使两次飞行具有相同的姿态与角速度，若初始转速或积分状态不同，施加相同指令后也会产生不同的力矩。传感器缓存和指令队列决定这一拍实际读到哪组输入。

## 3. 核心原理

### 3.1 刚体动力学

设质量为 $m$，绕质心的惯量张量为 $J$，重力加速度向量为 $g_W=-g_0e_3$。将推进力和机体气动力都写在机体系，平移运动满足

$$
\dot p=v,\qquad m\dot v=mg_W+R(F_{\rm prop}+F_{\rm air}).
$$

机体力矩改变角速度，角速度再改变推力方向。

$$
\begin{aligned}
J\dot\omega
 &= M_{\rm prop}+M_{\rm air}-\omega\times(J\omega),\\
\dot R &= R[\omega]_\times .
\end{aligned}
$$

其中 $[\omega]_\times b=\omega\times b$。转动方程中的耦合项来自用随体坐标表示角动量。求解这组方程的关键是求出各个力及其绕质心的力矩。

<details class="kt-derivation" id="quad-rigid-integration">
<summary>角动量与离散姿态更新</summary>

刚体角动量在机体系中为 $H_B=J\omega$，在世界系中为 $RH_B$。对世界系角动量求导并左乘 $R^\mathsf T$，得到

$$
R^\mathsf T\frac{\mathrm d}{\mathrm dt}(RH_B)
=\dot H_B+\omega\times H_B.
$$

若转子的相对自旋单独建模，$J$ 表示把各部件视为与机体共同转动时的惯量。转子的附加角动量在推进力矩中处理。

用一步内的代表角速度 $\omega_{k+1/2}$ 更新姿态，

$$
R_{k+1}=R_k\exp\!\left(\Delta t[\omega_{k+1/2}]_\times\right).
$$

右乘对应角速度用机体系表达。平移与转动积分应采用相互一致的载荷时刻。若载荷在步内变化明显，可减小步长，比较角速度、姿态与位移是否收敛。

</details>

### 3.2 推进力与机体力矩

第 $i$ 个旋翼产生实际推力 $T_i$ 和气动反扭矩幅值 $Q_i$。令 $s_i$ 为沿机体 $e_3$ 按右手定则定义的旋向符号。四个旋翼共同产生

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

附加角动量为 $H_r=e_3\sum_i s_iJ_{r,i}\Omega_i$。将总角动量 $J\omega+H_r$ 代入随体系角动量方程，得到

$$
\begin{aligned}
J\dot\omega+\omega\times(J\omega)
={}&M_{\rm arm}+M_{\rm air}-e_3\sum_i s_iQ_i\\
&-\dot H_r-\omega\times H_r .
\end{aligned}
$$

$-\dot H_r$ 是转子加速反作用，$-\omega\times H_r$ 是陀螺耦合。正反向转子的自旋角动量近似相消时，后一项较小。若直接使用电机轴扭矩建模，轴扭矩已承担负载和加速两部分，需按同一角动量平衡式核对计量范围。

</details>

### 3.3 电机与螺旋桨静态模型

电调把油门与供电电压转换为电机驱动。电机转速上升时，反电动势和桨负载随之增加。轴上驱动力矩和负载力矩相等时，转速趋于稳态。

在转速 $n$、桨径 $D$ 和空气密度 $\rho$ 下，推力系数与反扭矩系数定义为

$$
T=C_T\rho n^2D^4,\qquad Q=C_Q\rho n^2D^5.
$$

在桨型、空气密度和来流变化较小的工况内，把系数近似为常数，得到

$$
T=k_fn^2,\qquad Q=k_Qn^2,\qquad
Q=\kappa T,\quad \kappa=\frac{k_Q}{k_f}.
$$

$k_f$ 的数值与转速单位有关。以每分钟转数记录时先除以 $60$ 得到 $n$。若用 $\Omega$ 计算推力，系数相应变为 $k_f/(2\pi)^2$。

<details class="kt-derivation" id="quad-motor-equilibrium">
<summary>电机的稳态工作点</summary>

用平均电压描述电调驱动，令 $U_m$ 为等效电机端电压，$i_m$ 为电流，$R_m,L_m$ 为等效电阻与电感。简化电机模型为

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

</details>

### 3.4 电压与推力映射

令 $d_i$ 为飞控分配给单个电机的归一化指令，$u_i=\psi_i(d_i)$ 为换算到台架标定坐标的油门。$\psi_i$ 包含输出端点、解锁怠速和限幅的影响。在有效工作区内取单调标定曲线。

在四套动力相同、共用带载电压、推力方向平行的近似下，用三个系数表示等油门总推力。将这组经验模型记为 K123。

$$
\begin{aligned}
g(u)&=(1-K_3)u+K_3u^2,\\
F_{\max}(V)&=K_1 V^{K_2},\\
F_4(u,V)&=F_{\max}(V)g(u).
\end{aligned}
$$

$K_1$ 决定推力尺度，$K_2$ 描述固定油门下的电压敏感性，$K_3$ 决定油门曲率。拟合和求值时，电压以伏特计，推力以牛顿计。

混控后各路指令通常不同。每一路进入电机动态的量是单桨目标推力

$$
T_i^*=\frac{F_{\max}(V)}4\,g\bigl(\psi_i(d_i)\bigr).
$$

因 $K_1$ 按四桨等效总力定义，单桨计算带有因子 $1/4$。若直接拟合单桨力，则尺度由单桨系数承担。

控制器先根据推力份额 $c$ 确定共同工作点。令 $q=1-K_3$，在 $0\le K_3<1$ 时解 $g(u_0)=c$，得到

$$
u_0=\frac{2c}{q+\sqrt{q^2+4K_3c}},\qquad
d_0=\psi^{-1}(u_0).
$$

这一步假定各路共用同一标定曲线且目标位于可达区间。等指令、无饱和、稳态时，正逆映射相消，四桨总推力为 $cF_{\max}(V)$。若各路标定不同，应分别求基础指令，混控时按各路可用余量分配。

<details class="kt-derivation" id="quad-inverse-curve">
<summary>逆映射与可达推力区间</summary>

整理得到 $K_3u_0^2+qu_0-c=0$。当 $0<K_3<1$ 时，非负根为

$$
u_0=\frac{\sqrt{q^2+4K_3c}-q}{2K_3}.
$$

分子分母同乘 $\sqrt{q^2+4K_3c}+q$，即可得到正文形式，减少低推力下的相消误差。$K_3=0$ 时 $u_0=c$，$K_3=1$ 时直接取 $u_0=\sqrt c$。

解锁后的最低与最高指令若为 $d_{\min},d_{\max}$，则可达份额为 $[g(\psi(d_{\min})),g(\psi(d_{\max}))]$。先投影到这个区间，再反解。停转、解锁怠速和正常调节分别处理。达到边界时保留实际采用的指令与目标力，供反馈和辨识使用。

</details>

令 $\bar u$ 为四路油门均值，$\operatorname{Var}_4(u)=\tfrac14\sum_i(u_i-\bar u)^2$。四桨总目标推力满足

$$
\sum_i T_i^*=F_{\max}(V)
\left[g(\bar u)+K_3\operatorname{Var}_4(u)\right].
$$

当 $K_3>0$ 时，保持平均油门并增加左右差动会提高总目标推力。单桨在工作点的局部推力增益为

$$
G_T(u,V)=\frac{\partial T_i^*}{\partial u_i}
=\frac{F_{\max}(V)}4(1-K_3+2K_3u).
$$

它决定同一份油门差能换来多大的力矩。若控制量在 $d$ 坐标中计算，局部增益还需乘以 $\psi'(d)$。

<details class="kt-derivation" id="quad-differential-lift">
<summary>差动油门对总推力的二阶影响</summary>

写成 $u_i=\bar u+\delta_i$，其中 $\sum_i\delta_i=0$。由于油门曲线是二次函数，

$$
g(\bar u+\delta_i)
=g(\bar u)+g'(\bar u)\delta_i+K_3\delta_i^2.
$$

四路求和后一次项抵消。若左右各两桨的油门分别为 $u_0+\delta$ 与 $u_0-\delta$，则

$$
\begin{aligned}
F_{\rm total}^*-F_4(u_0,V)&=F_{\max}(V)K_3\delta^2,\\
T_L^*-T_R^*&=2G_T(u_0,V)\delta .
\end{aligned}
$$

这里 $T_L^*,T_R^*$ 各代表一只桨。小差动时滚转控制主要由一阶项决定，总推力偏移由二阶项决定。混控器若同时平移基础油门，还会改变均值项。

</details>

### 3.5 电机动态响应

指令变化后，目标推力 $T_i^*$ 立即改变，实际推力由电机转速逐步建立。采用前述平方关系，将目标推力换算成目标机械转速，再更新实际转速。

$$
n_i^*=\sqrt{T_i^*/k_f},\qquad
\dot n_i=\frac{n_i^*-n_i}{\tau_i},\qquad
T_i=k_fn_i^2.
$$

加速时取 $\tau_i=\tau_\uparrow$，减速时取 $\tau_i=\tau_\downarrow$。若电调存在稳定的转速变化率上限，可分别限制加速和减速斜率。

当一步内目标转速固定且斜率限制未触发时，一阶模型的精确离散解为

$$
n_{i,k+1}=n_{i,k}+\alpha_i(n_{i,k}^*-n_{i,k}),\qquad
\alpha_i=1-e^{-\Delta t/\tau_i}.
$$

由更新后的转速计算推力，由实际转速增量计算加速反作用力矩。每个电机只保留一套动态状态。若仿真器保存实际推力，可用 $n_{i,k}=\sqrt{T_{i,k}/k_f}$ 恢复转速。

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

### 3.6 角速度控制

控制器每次读取最新可用的角速度反馈 $\hat\omega_k$，与本周期采用的设定值比较。设控制周期为 $T_c$，按各轴独立计算

$$
e_k=\omega_k^*-\hat\omega_k,\qquad P_k=K_pe_k.
$$

积分项补偿持续误差。令 $\lambda_{I,k}\in[0,1]$ 表示剩余控制余量对应的积分权重，

$$
I_k=\operatorname{clip}
\left(I_{k-1}+\lambda_{I,k}K_iT_ce_k,-I_{\max},I_{\max}\right).
$$

微分项使用滤波后的角速度 $\bar\omega$，对测量变化提供阻尼。这样，设定值阶跃不会直接进入微分差分。

$$
D_k=-K_d\frac{\bar\omega_k-\bar\omega_{k-1}}{T_c}.
$$

采用指令域混控时，控制器输出归一化差动量。若使用油门相关的微分衰减系数 $\lambda_D$ 和设定值前馈 $u_{\rm ff}$，则

$$
b_k=\operatorname{clip}
\bigl(P_k+I_k+\lambda_D(d_0)D_k+u_{\rm ff},-b_{\max},b_{\max}\bigr).
$$

增益应与角速度单位、控制周期和输出尺度匹配。前馈依据目标变化提前建立控制量，反馈根据实际运动修正偏差。

<details class="kt-derivation" id="quad-rate-filter">
<summary>滤波、增益调度与积分抗饱和</summary>

对每一级一阶低通，输入 $x$、输出 $y$ 满足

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

混控器将三轴控制量 $b$ 分配给各个电机。以 X 形机架为例，电机顺序为前左、前右、后左、后右，位置的横纵坐标绝对值相同。选取旋向序列 $(+1,-1,-1,+1)$。在前、左、上坐标系内，由力矩符号可得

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

在电机范围 $[0,1]$ 内，令 $m_-=\min_i\Delta d_i$、$m_+=\max_i\Delta d_i$，混控跨度为 $r=m_+-m_-$。优先保留姿态控制余量的一类 Airmode 分配方式为

$$
\begin{aligned}
\lambda_m&=\frac{1}{\max(1,r)},\\
\tilde d_0&=\operatorname{clip}(d_0,-\lambda_m m_-,1-\lambda_m m_+),\\
d_i&=\tilde d_0+\lambda_m\Delta d_i.
\end{aligned}
$$

当差动量仍能容纳在全量程内时，平移公共工作点即可保留差动。跨度超过全量程时，按比例缩小差动。每个 $d_i$ 随后独立经过油门标定、推力正映射和电机动态。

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

在机体上选取若干相对质心位置为 $r_j$ 的气动采样点。假设机体尺度内风速近似一致，采样点相对空气的速度为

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

汇总各点载荷，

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

高度 $h$ 相对当地地面计算，超出已验证高度后应切换到合适的风场模型。用气压 $p_{\rm atm}$ 和绝对温度 $\Theta$ 估计干空气密度 $\rho=p_{\rm atm}/(R_a\Theta)$。当温度按高度线性递减时，可结合静力平衡求出密度随高度的变化。

将旋翼中心的相对速度分解为沿桨轴和垂直桨轴的分量。转速充分大时，以桨尖速度 $\Omega D/2$ 归一化，得到轴向和横向来流比。把 $C_T,C_Q$ 写成这两个变量的函数，即可描述同一转速在不同来流下的推力和反扭矩。

若已有静态台架曲线，可在同转速、同密度下提取来流引起的载荷增量。将静止空气工况的增量约束为零，可避免重复计入静态推力。若采用来流相关系数直接计算力，则需同步定义转速动态与螺旋桨负载的关系。

</details>

### 3.9 传感器测量

位置与速度在世界系表达，陀螺仪和加速度计在传感器自身坐标系输出。先在机体系计算质心比力，再加入安装点偏移 $r_s$ 引起的切向和向心加速度。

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

$M$ 描述比例与轴间误差，$b$ 为慢变偏置，$\epsilon$ 为采样噪声。飞控角速度反馈取自本地测量链路。上层策略读到的惯性和视觉观测还经过传输、缓存与选帧。

<details class="kt-derivation" id="quad-measurement-model">
<summary>相关偏置、定位天线与相机测量</summary>

对独立的单轴偏置，设相关时间为 $\tau_b$，稳态标准差为 $\sigma_b$。以传感器自身的采样间隔 $T_s$ 更新

$$
a_b=e^{-T_s/\tau_b},\qquad
b_{k+1}=a_b b_k+\sigma_b\sqrt{1-a_b^2}\,\xi_k,\qquad
\xi_k\sim\mathcal N(0,1).
$$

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

### 3.10 闭环响应

在水平悬停点，令左右两侧各有两只桨，横向力臂为 $\ell$。记悬停油门为 $u_h$，绕滚转主轴的惯量为 $J_x$。左侧油门增加 $\delta$，右侧油门减小 $\delta$。由推力曲线得到滚转目标力矩

$$
M_x^*=2\ell(T_L^*-T_R^*)=4\ell G_T(u_h,V)\delta .
$$

以共同的时间常数 $\tau_m$ 近似两侧电机的局部响应，忽略跨轴耦合和气动阻尼，在该工作点将差动油门到滚转角速度的传递函数写为

$$
G_x(s)=\frac{4\ell G_T(u_h,V)}{J_xs(1+\tau_ms)}.
$$

电机决定力矩建立速度，惯量决定给定力矩下的角加速度。即便控制器增益保持不变，电压或悬停油门改变也会通过 $G_T$ 改变闭环响应。

<details class="kt-derivation" id="quad-feedback-transfer">
<summary>测量微分与闭环传递函数</summary>

令参考输入、实际输出分别为 $r,y$，反馈路径为 $H$，微分专用滤波器为 $H_D$。将混控比例与油门标定在悬停点处的斜率并入控制器增益，忽略前馈。在线性工作区内，若微分只作用于反馈，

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

## 4. 实现与应用

### 4.1 控制指令映射

策略更新周期为 $T_\pi$。记策略归一化输出为 $a_j$，实际发出的归一化指令为 $z_j$。三种常见接口分别让策略指定绝对值、相对配平点的偏移或本周期增量。

| 接口 | 发出指令，结果按各通道范围裁剪 |
| --- | --- |
| 直接映射 | $z_j=a_j$ |
| 缩放映射 | $z_j=z_h+S(a_j-z_h)$ |
| 增量映射 | $z_j=z_{j-1}+T_\pi\,\dot z_{\max}\odot a_j$ |

$z_h$ 是归一化的悬停指令，$S$ 是各通道的缩放对角矩阵。增量模式保存裁剪后发出的 $z_{j-1}$。执行端可能仍在使用更早的指令，应分别记录发出值与采用值。

若要平滑策略输出，可在策略更新时令 $\bar z_j=\bar z_{j-1}+\alpha_\pi(z_j-\bar z_{j-1})$。执行端再按各模块自身的时钟处理低通、传输和队列。记本次采用的总推力通道为 $\tilde z_c$，其范围为 $[-1,1]$，则名义份额为 $c_{\rm in}=(\tilde z_c+1)/2$。直接以该份额控制时，取 $c=c_{\rm in}$。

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

### 4.2 多频率仿真

设一个策略周期包含若干控制周期。策略指令在两次更新之间保持，角速度控制器按自己的周期读反馈并重算电机目标。物理步长更小时，电机与刚体仍按物理时钟推进。

1. 按采样时间生成观测。策略到达更新边界时读取可用数据，计算并发出新指令。
2. 控制周期开始时读取已生效的设定值，反解基础指令，更新角速度反馈、滤波与积分。
3. 合成各轴差动，完成混控与饱和处理。将各路指令换算到标定油门，计算目标推力。
4. 电调采用电机指令后，每个物理子步更新一次实际转速。若带载电压随子步变化，用已采用的油门和本步电压重算目标推力。用更新后的推力和转速增量计算推进载荷。
5. 根据相对来流计算气动载荷，合成质心力与力矩，积分刚体状态，为下一次采样提供运动状态。

### 4.3 悬停平衡

在水平静止、无附加竖向载荷、旋翼对称的条件下，设工作电压为 $V_h$。由总推力等于重力、合力矩为零，得到

$$
T_h=\frac{mg_0}{4},\quad
c_h=\frac{mg_0}{F_{\max}(V_h)},\quad
u_h=g^{-1}(c_h),\quad
n_h=\sqrt{\frac{T_h}{k_f}}.
$$

若 $c_h$ 落在可达推力份额区间内，由 $d_h=\psi^{-1}(u_h)$ 得到基础电机指令。检查它与怠速、上限之间的距离，可以判断左右电机还能各自增加或减少多少油门。

若质心偏离旋翼几何中心，等推力会留下静态力矩。此时用总推力约束和三轴力矩平衡求各桨配平力，再分别反解指令。

### 4.4 角速度阶跃响应

从对称悬停开始，给出正滚转角速度阶跃 $\Delta\omega_x^*$。设第一拍反馈为零，只有比例和积分产生输出。控制器使左侧目标转速升高、右侧降低。经过一段时间，实际转速差建立，滚转角速度开始上升。

临近设定值时，微分与比例作用可能已使差动指令反向。此时只要左侧转速仍高于右侧，推进系统就仍可产生正滚转力矩。**控制器开始制动、力矩过零、角速度达到峰值，是三个可以分别定位的事件。**

<details class="kt-derivation" id="quad-first-roll-tick">
<summary>滚转指令生效后的第一拍</summary>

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

### 4.5 仿真系统实现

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

沿滚转响应逐级比较目标力、实际力和角速度，可以定位差异最早出现的环节。目标力有偏差时检查控制和混控，目标力一致而实际力建立速度不同时检查推进动态，力矩一致而角速度不同时检查惯量和其他载荷。若各层曲线主要表现为时间平移，则回到采样与采用事件核对时序。

## 6. 关联与参考

### 6.1 相关章节

- [Real-to-Sim 参数辨识](04_real-to-sim-parameter-identification.md)从测量中估计推力曲线、惯量、时间常数与闭环频响。
- [Sim-to-Real 飞行链路延迟配置](05_sim-to-real-latency-configuration.md)确定观测、设定值与电机指令在每个周期的生效时刻。

### 6.2 模型与控制实现

- [MIT 螺旋桨性能](https://web.mit.edu/16.unified/www/SPRING/thermodynamics/notes/node86.html)给出推力与扭矩系数的量纲关系。
- [PX4 多旋翼控制与推力曲线](https://docs.px4.io/main/en/config_mc/pid_tuning_guide_multicopter)介绍归一化推力曲线与控制增益的关系。
- [Betaflight 角速度控制](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c)和[电机混控](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c)提供测量微分、积分抑制和指令分配的公开实现。
- [NASA 阻力方程](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/)说明参考面积、空气密度、速度与阻力的关系。
