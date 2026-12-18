# Betaflight 飞行控制系统

## 1. 概述

四旋翼水平悬停时，飞手保持油门，向右推滚转杆。Betaflight 在 Acro 模式下把杆量换成期望滚转角速度，增大左侧两台电机的指令，减小右侧两台的指令。机体开始右滚，陀螺仪测得角速度上升，飞控随之调整两侧的差动。

飞手保持杆量，飞控就持续跟踪这个角速度。滚转杆回中后，飞控会制止滚转，机体可以停在倾斜姿态。

## 2. 基础与定义

### 2.1 控制架构

以 [Betaflight 4.5.2](https://github.com/betaflight/betaflight/tree/4.5.2) 的标准 QUADX 四旋翼为例。飞行器已解锁，链路有效，采用单向推力和默认桨向。接收机送来的四个主通道分成两条并行路径。

- **公共油门**决定四台电机共同的工作点。飞控按油门曲线换算杆量，得到公共油门 $t$。
- **角速度控制**决定各台电机在工作点附近增减多少。飞控比较三轴目标与陀螺仪反馈，再根据指令变化加入前馈，混控器将三轴控制量分配为各电机的差动 $\delta_i$。

启用 Airmode 且输出有余量时，电机 $i$ 的归一化指令为 $m_i=t+\delta_i$。以右滚转为例，若左侧指令 $m_L$ 增加 $c_p$、右侧指令 $m_R$ 减少 $c_p$，则

$$
m_L=t+c_p,\qquad m_R=t-c_p.
$$

两侧平均指令为 $t$，指令差为 $2c_p$。电调驱动电机改变转速，左右桨的推力差产生滚转力矩。陀螺仪把机体的响应送回角速度控制器，形成闭环。控制器每运行一次称为一拍，每拍都可根据新反馈调整差动。

![接收机送入油门和三轴杆量，角速度控制器利用陀螺仪反馈产生差动，混控器合成电调指令，电机带动机体转动。](/knowledge-tree/figures/real-flight/betaflight-flow.svg)

[放大查看 Betaflight 飞行控制流程图](/knowledge-tree/figures/real-flight/betaflight-flow.svg)

### 2.2 机体轴向与控制通道

机体坐标轴依次向前、向左、向上。绕各轴按右手定则定义角速度，滚转 $p$ 为正时右侧下沉，俯仰 $q$ 为正时机头下俯，偏航 $r$ 为正时从上方看机头向左转。三者通常与[欧拉角的时间导数](05_quadrotor-dynamics-and-control-modeling.md#quad-attitude-kinematics)不同。这里取三轴摇杆直接对应机体轴，关闭相机角度混合。

| 信号 | 取值与含义 |
| --- | --- |
| 遥控通道 $u$ | 接收机解码、校准后的数值，常用行程为 1000 至 2000 |
| 三轴杆量 $x$ | 每轴独立归一化到 $[-1,1]$，回中为零 |
| 角速度设定值 $s$ 与反馈 $y$ | 内环逐轴使用 $\mathrm{deg/s}$，外部 $\mathrm{rad/s}$ 乘 $180/\pi$ 换算 |
| 公共油门 $t$ 与单电机指令 $m_i$ | 混控中的无量纲量，范围为 $[0,1]$，下端对应当前工作下限 |

### 2.3 飞行模式

Acro、Angle 和 Horizon 共用角速度内环，滚转和俯仰的设定值来源随模式变化。

| 模式 | 内环设定值的来源 | 水平附近回中的响应 |
| --- | --- | --- |
| Acro | 杆量经过角速度曲线和指令平滑 | 目标角速度回零 |
| Angle | 目标倾角与估计倾角之差经过姿态控制器 | 产生恢复水平所需的角速度 |
| Horizon | 混合 Acro 和姿态控制器的输出 | 按当前自稳权重恢复水平 |

Acro 直接用陀螺仪测量值闭环控制角速度。Angle 和 Horizon 还需要姿态估计，飞控利用陀螺仪积分跟踪姿态，在加速度计读数适合估计重力方向时修正倾角。偏航主要由角速度指令控制。

## 3. 核心原理

### 3.1 通道解码与归一化

接收机经 CRSF、SBUS 等协议传入遥控帧。飞控按[通道映射与校准](01_remote-control-setup.md)读出滚转、俯仰、偏航和油门，检查帧与通道有效性。辅助通道决定解锁、模式选择和接管状态。失联保护可以替换原有输入。

滚转、俯仰和偏航通道以中点 $u_0$ 为零。为避免摇杆回中时的微小抖动引起转动，飞控在中点两侧各留出宽度 $d$ 的死区。先把偏移量的绝对值限制到单侧最大行程 500，再扣除死区，最后除以剩余行程。

$$
\begin{aligned}
b &= \min(|u-u_0|,500),\\
v &= \sigma\,\operatorname{sgn}(u-u_0)\max(b-d,0),\\
x &= \frac{v}{500-d}.
\end{aligned}
$$

$v$ 是扣除死区后的带符号指令，$\sigma$ 决定通道方向。滚转和俯仰取 $\sigma=1$，偏航默认取 $\sigma=-1$ 并使用独立死区。偏航通道增大时，飞控给出向右转的负偏航角速度目标。死区内 $x=0$，满杆时 $|x|=1$。

### 3.2 油门控制

单向推力的油门从下端起算。设油门通道值为 $u_T$，下端阈值为 $u_{\min}$，有效行程为 $2000-u_{\min}$。用 $\operatorname{clip}(a,l,h)$ 将 $a$ 限制在 $[l,h]$ 内，得到油门曲线的归一化输入

$$
z=\operatorname{clip}\left(\frac{u_T-u_{\min}}{2000-u_{\min}},0,1\right).
$$

油门曲线 $G(z)$ 调节各段杆量的灵敏度。飞控先将结果换成 $1000+1000G(z)$ 的通道指令，平滑后再减去 1000、除以 1000，按配置缩放或截断，得到公共油门 $t$。采用线性曲线且没有触发限幅时，恒定输入对应 $t\approx z$。

同一油门对应的稳态推力会随电压、电机和桨叶变化。若上层控制器指定的是总推力，可用[标定曲线的逆映射](05_quadrotor-dynamics-and-control-modeling.md#quad-inverse-curve)先求所需的公共油门。

<details class="kt-derivation" id="bf-throttle-lookup">
<summary>油门曲线与查表插值</summary>

下端阈值取自 `min_check`。设归一化中点为 $h$，油门 Expo 为 $E_T$。在中点两侧分别用到下端和上端的距离归一化，曲线采样点可写为

$$
\begin{aligned}
b_T&=\begin{cases}h,&z<h,\\1-h,&z>h,\end{cases}\\
G(z)&=h+(z-h)\left[1-E_T+E_T\left(\frac{z-h}{b_T}\right)^2\right],\\
G(h)&=h.
\end{aligned}
$$

$E_T=0$ 时 $G(z)=z$。增大 $E_T$ 会降低中点附近的斜率，使同样大小的推杆产生更小的油门变化。

4.5.2 用整数[生成表项](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L775-L789)，间隔为归一化行程的 $0.1$。接收新帧时先将阈值以上的行程换成 0 至 1000 的整数，再在相邻表项间插值。逐位复现还需保留整数除法及低电压限油门的处理顺序。

</details>

### 3.3 角速度控制目标

三轴杆量 $x$ 先经过角速度曲线 $R(x)$。中心附近的斜率决定微调时的响应，满杆值决定大动作的转速。飞控按各轴的角速度上限 $s_{\lim}$ 限制曲线输出，得到第 $j$ 帧的原始设定值

$$
s_j^0=\operatorname{clip}\bigl(R(x_j),-s_{\lim},s_{\lim}\bigr).
$$

**Actual Rates** 将目标分成两部分。线性项 $Cx$ 给出中心灵敏度 $C$。设满杆参数为 $M$，需要在满杆时补足的转速为 $\max(0,M-C)$。曲率参数 $E\in[0,1]$ 决定这部分转速随杆量增加的快慢。

$$
R_{\rm A}(x)=Cx+\max(0,M-C)|x|\bigl[(1-E)x+Ex^5\bigr].
$$

当 $0<x<1$ 时，补充项中的 $x^6$ 小于 $x^2$。增大 $E$ 会减小中段响应，同时保留中心斜率和满杆值。**Betaflight Rates** 采用另一条曲线，由 RC Rate 调整整体增益，Expo 改变中心响应，Super Rate 增强外侧杆量。

<details class="kt-derivation" id="bf-rates">
<summary>角速度曲线的边界与参数换算</summary>

[4.5.2 的角速度曲线](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L167-L219)中，Actual Rates 用 $x|x|$ 和 $x^5|x|$ 混合。两项在中心的导数都为零，在正负满杆处都等于杆量的符号。因此

$
R_{\rm A}(0)=0,\quad R'_{\rm A}(0)=C,\quad R_{\rm A}(\pm1)=\pm\max(C,M).
$

当 $M\ge C$ 时，满杆值的大小为 $M$。若 $M<C$，补充项为零，曲线退化为 $Cx$。若 $E=0$ 且 $M>C$，正向杆量满足 $R_{\rm A}(x)=Cx+(M-C)x^2$，仍含二次项。

记配置中每轴的 `rcRates`、`rates`、`rcExpo` 分别为 $a,b,c$。两种曲线共用存储字段，各自的数值尺度不同。

- Actual Rates 取 $C=10a$、$M=10b$、$E=c/100$。
- Betaflight Rates 取 $A=a/100$、$B=b/100$、$E=c/100$。先修正大于 2 的 RC Rate，再用原始杆量的绝对值计算 Super Rate 分母。

$$
\begin{aligned}
A'&=A+14.54\max(A-2,0),\\
x_E&=x\bigl(1-E+E|x|^3\bigr),\\
R_{\rm B}(x)&=\frac{200A'x_E}{\operatorname{clip}(1-B|x|,0.01,1)}.
\end{aligned}
$$

例如 $A=1$、$B=0.7$、$E=0$ 时，半杆、满杆分别给出 $153.85$ 和 $666.67\ \mathrm{deg/s}$。Actual Rates 取 $C=70$、$M=670$、$E=0$ 时，半杆、满杆分别给出 $185$ 和 $670\ \mathrm{deg/s}$。以上数值均在逐轴限幅前计算。

</details>

**指令平滑**将按帧更新的原始目标变成按控制周期更新的设定值。新帧到达时更新 $s_j^0$，两帧之间保持该值。启用 RC Smoothing 后，设定值、前馈和油门分别通过三级低通滤波器，每个控制周期都更新一次。截止频率可手动指定或按接收帧率估算。

以一个低通级为例，设当前输入为 $a_k$，上一拍输出为 $b_{k-1}$。本拍输出只向输入靠近一部分，比例为 $\beta$。

$$
b_k=b_{k-1}+\beta(a_k-b_{k-1}).
$$

PT1、PT2、PT3 分别串联一、二、三级。各级初值为零时，输入突然变为 $s^0$，PT3 首拍的三级输出依次为 $\beta s^0$、$\beta^2s^0$、$\beta^3s^0$。即使下一拍没有新遥控帧，滤波器仍向 $s^0$ 靠近。

<details class="kt-derivation" id="bf-pt-filter">
<summary>PT1、PT2、PT3 的截止频率与离散递推</summary>

设单级连续低通的截止频率为 $f_1$，时间常数为 $\tau=1/(2\pi f_1)$。由 $\tau\dot b+b=a$，在目标频率 $f_c$ 处，单级的幅值平方为 $1/[1+(f_c/f_1)^2]$。串联 $n$ 个相同低通级后，若希望整体在 $f_c$ 处功率降为一半，约为 $-3\ \mathrm{dB}$，则

$$
\begin{aligned}
\left[1+(f_c/f_1)^2\right]^{-n}&=\frac12,\\
f_1&=\gamma_n f_c,\qquad
\gamma_n=\frac{1}{\sqrt{2^{1/n}-1}}.
\end{aligned}
$$

级数增加时，每一级的截止频率都要相应提高。[滤波器实现](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/common/filter.c#L42-L129)对 PT1、PT2、PT3 分别取 $\gamma_1=1$、$\gamma_2\approx1.553773974$、$\gamma_3\approx1.961459177$。

将单级微分方程中的 $\dot b$ 用后向差分代替，更新间隔为 $\Delta t$。移项可得

$$
\begin{aligned}
\tau\frac{b_k-b_{k-1}}{\Delta t}+b_k&=a_k,\\
b_k&=(1-\beta)b_{k-1}+\beta a_k,\\
\beta&=\frac{\Delta t}{\tau+\Delta t}
=\frac{2\pi\gamma_nf_c\Delta t}{1+2\pi\gamma_nf_c\Delta t}.
\end{aligned}
$$

把 $a_k$ 记作第零级输出 $z_{0,k}$，第 $i$ 级保留自己的上一拍状态，同时使用前一级本拍的新输出。最终读取 $z_{n,k}$。

$$
z_{i,k}=z_{i,k-1}+\beta(z_{i-1,k}-z_{i,k-1}),\qquad 1\le i\le n.
$$

$\gamma_n$ 来自连续模型。离散实现的实际截止频率还取决于更新周期。设 $\Omega=2\pi f\Delta t$，由上式得到单级频率响应 $\beta/[1-(1-\beta)e^{-\mathrm i\Omega}]$，于是

$$
|H_n(f)|^2=
\left[1+\frac{2(1-\beta)(1-\cos\Omega)}{\beta^2}\right]^{-n}.
$$

例如 $f_c=100\ \mathrm{Hz}$、$\Delta t=1\ \mathrm{ms}$ 时，PT3 的 $\beta\approx0.552056$。令上式等于 $1/2$，求得离散半功率频率约为 $67.43\ \mathrm{Hz}$。回放固件时按设定的 $100\ \mathrm{Hz}$ 计算 $\beta$，分析频响时再用离散公式求实际衰减。

</details>

Acro 采用平滑后的角速度目标，还可限制两拍之间的目标变化量。Angle 和 Horizon 在此处引入姿态反馈，角速度内环最终跟踪的设定值记为 $s_k$。

<details class="kt-derivation" id="bf-level">
<summary>自稳模式的目标角速度</summary>

以单轴为例，记处理后的 Acro 目标为 $s_{\rm A}$，曲线满杆值为 $R(1)>0$，倾角上限为 $\theta_{\max}$。[姿态控制器](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c#L372-L433)用角速度曲线输出的相对大小生成目标倾角。忽略偏航耦合，记扣除微调后的估计倾角为 $\hat\theta$、姿态增益为 $K_\theta$、角度前馈为 $f_\theta$，则

$$
\begin{aligned}
\theta^*&=\theta_{\max}\frac{s_{\rm A}}{R(1)},\\
s_{\rm L}&=\operatorname{LPF}\bigl(K_\theta(\theta^*-\hat\theta)+f_\theta\bigr),\\
s_{\rm H}&=(1-\lambda)s_{\rm A}+\lambda s_{\rm L}.
\end{aligned}
$$

Angle 采用 $s_{\rm L}$，自稳轴的杆量前馈已作用在姿态控制中，这些轴的内环前馈项置零。Horizon 采用 $s_{\rm H}$，权重 $\lambda$ 随倾角增大而减小，还可随杆量、恢复延时等配置变化。开启地球坐标参考补偿时，姿态控制器还会根据偏航指令和另一轴的目标倾角修正设定值。

</details>

### 3.4 陀螺仪测量与滤波

飞控从陀螺仪读数中减去零偏，按传感器和飞控板的安装方向变换到机体轴，再乘比例系数得到角速度。若采样率高于控制频率，先用第二级陀螺仪低通滤波器或一组样本的平均值完成降采样。

按[滤波顺序](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/sensors/gyro_filter_impl.c)，降采样结果依次经过已启用的 RPM 陷波、静态陷波、陀螺仪低通和动态陷波，得到内环反馈 $y_k$。RPM 陷波按各电机转速跟踪振动基频及谐波，动态陷波根据陀螺仪信号中的谱峰调整中心频率。

飞控还需要通过角速度的变化判断机体正在加速还是减速。直接对角速度求差分会放大高频噪声。控制器的微分支路从 $y_k$ 分出，经过专用陷波和低通得到 $y_k^D$，再做差分。降低该支路截止频率可减弱电机振动引起的指令波动，也会延迟对真实角加速度的响应。

### 3.5 PID 控制

设控制周期为 $\Delta t$。第 $k$ 拍，滚转轴的跟踪误差为 $e_k=s_k-y_k$。当目标是向右滚转而实际转速偏低时，$e_k>0$，需要增大左侧相对右侧的推力。飞控通过三种反馈决定差动大小。

- **比例项 P** 随当前误差增大，误差减小时也随之减小。
- **积分项 I** 累加误差。持续偏载若使转速长期偏低，积分项逐步增加，直到提供足够的补偿。
- **微分项 D** 根据测量角速度的变化抑制加速。右滚转速上升时，D 产生负的控制量，提前减弱差动。

记三项增益为 $K_P,K_I,K_D$，积分上限为 $I_{\max}$。固定增益、积分未受抑制时，离散控制律为

$$
\begin{aligned}
P_k &= K_P e_k,\\
I_k &= \operatorname{clip}(I_{k-1}+K_I e_k\Delta t,-I_{\max},I_{\max}),\\
D_k &= -K_D\frac{y_k^D-y_{k-1}^D}{\Delta t}.
\end{aligned}
$$

I 每拍增加的是误差乘以持续时间再乘增益，D 使用的是相邻两拍滤后反馈之差除以时间。若目标突然上升而机体还静止，P 和 I 已经变化，D 仍为零。飞控还可根据油门、振动与混控余量动态调整三项的作用。

### 3.6 设定值前馈

飞手快速推杆时，飞控可以从目标变化估计所需的角加速度，在陀螺仪测到转动前给出差动。若相邻两帧杆量连续变化，原始目标分别为 $s_{j-1}^0,s_j^0$，接收时间之差为 $\Delta t_j^{\rm rx}$，基础前馈输入为

$$
f_j^0=\frac{s_j^0-s_{j-1}^0}{\Delta t_j^{\rm rx}}.
$$

这里用遥控帧间隔计算变化率。若用更短的 PID 周期对阶梯目标差分，前馈会集中在收到新帧的一拍，峰值还会随 PID 频率改变。

飞控在帧间保持前馈输入，每拍独立平滑，得到 $f_k$。将其乘以前馈增益 $K_F$，与三项反馈相加，得到送入混控器的滚转控制量 $S_k$。

$$
F_k=K_F f_k,\qquad S_k=P_k+I_k+D_k+F_k.
$$

P 和 I 跟踪误差，D 响应机体加速，F 响应目标变化。保持同一杆量足够久后，前馈衰减到零，剩余差动由反馈决定。

<details class="kt-derivation" id="bf-feedforward">
<summary>前馈估计与重复帧</summary>

[前馈计算](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L496-L626)区分收到相同杆量的新帧和控制周期内没有新帧两种情况。变化后的首个重复帧沿用上一速度估计，在远离满杆时还可加入上一加速度估计。连续重复时将基础速度置零。重复帧之后重新出现变化时，用当前与上一帧间隔之和计算速度。没有收到新帧时，沿用前一次计算的输入。

例如帧间隔为 $4\ \mathrm{ms}$，飞手连续几帧保持中位后开始推杆。若原始目标从零跃升至 $57.26\ \mathrm{deg/s}$，上一帧已标记为重复帧，首次变化按 $4+4=8\ \mathrm{ms}$ 计算。若下一帧继续变化，则恢复按 $4\ \mathrm{ms}$ 计算。

实现中还可平滑速度、按速度变化增强快速推杆响应、抑制小幅抖动、对多帧求平均，并在接近满杆时限制同向前馈。最终进入 $F_k$ 的是经过前馈支路平滑的结果。

</details>

<details class="kt-derivation" id="bf-pid-gains">
<summary>增益尺度与动态调节</summary>

为使调参界面保留合适的整数范围，4.5.2 在[控制器头文件](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.h#L32-L50)定义各项的固定尺度，在[初始化时](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid_init.c#L271-L306)将配置整数 $P_c,I_c,D_c,F_c$ 换成运行时基础系数。滚转和俯仰轴取

$$
\begin{aligned}
K_P&=0.032029P_c,&K_I&=0.244381I_c,\\
K_D&=0.000529D_c,&K_F&=0.013754F_c/100.
\end{aligned}
$$

前三个比例常数沿用固件的历史增益尺度。前馈尺度取旧微分基准 $26\times0.000529=0.013754$，前馈配置再按百分比换算。把这组配置逐项换算，就能将界面上的整数与后面控制回放里的乘数对应起来。

| 支路 | 配置读数 | 运行系数 |
| --- | ---: | ---: |
| 比例 | $P_c=40$ | $K_P=1.28116$ |
| 积分 | $I_c=60$ | $K_I=14.66286$ |
| 微分 | $D_c=20$ | $K_D=0.01058$ |
| 前馈 | $F_c=80$ | $K_F=0.0110032$ |

普通偏航控制还将 $K_I$ 乘以 $2.5$，P 项可单独低通。复算时使用控制器的目标周期和以度为单位的角速度。若改用弧度，保持相同的输出尺度需将相应增益乘以 $180/\pi$。

| 机制 | 依据 | 作用位置 |
| --- | --- | --- |
| TPA | 油门与分段阈值 | 高油门区按配置衰减 D 或同时衰减 P、D，低油门区可另设调节 |
| D Min | 测量差分和设定值变化 | 在平稳和快速动作之间调整 D 增益 |
| I-term Relax | 设定值相对其低通结果的偏差 | 快速推杆时减弱积分，增量模式保留使原积分回落的更新 |
| Anti Gravity | 滤后的油门变化强度 | 短时增强滚转和俯仰的积分作用，还可在小角速度指令下增强 P |

TPA 高油门段若起点为 $t_b$，满油门衰减比例为 $a$，则受调节项乘以 $1-a\max(t-t_b,0)/(1-t_b)$。在主循环中，混控器用经过油门限制的数值更新 TPA 和 Anti Gravity 状态，供后续 PID 计算使用。

</details>

### 3.7 电机混控与饱和

混控器合并三轴控制量和公共油门。以 $a$ 表示滚转 $p$、俯仰 $q$ 或偏航 $r$。各轴控制量 $S_a$ 先按上限 $L_a$ 截断，再除以固件的混控尺度 1000，换成与油门相同尺度的差动系数

$$
c_a=\frac{\operatorname{clip}(S_a,-L_a,L_a)}{1000}.
$$

从上方看，标准 QUADX 的电机 1 在右后，2 在右前，3 在左后，4 在左前。哪个电机增加指令，取决于它的位置和旋向。

![QUADX 俯视图，机头朝上，电机 1 与 4 顺时针，2 与 3 逆时针，正滚转增加左侧电机指令。](/knowledge-tree/figures/real-flight/betaflight-quad-x.svg)

[放大查看 QUADX 电机位置、旋向和差动方向](/knowledge-tree/figures/real-flight/betaflight-quad-x.svg)

- 正滚转要求左侧升高，增大 3、4 的指令。
- 正俯仰要求机头下俯，增大后侧 1、3 的指令。
- 正偏航要求机体逆时针转动，增大顺时针旋转的 1、4 的指令，利用反扭矩使机头左转。

将各轴需要增推的位置记为 $+1$，减推的位置记为 $-1$。每一行对应一台电机，每一列对应一个机体轴，三轴差动相加得到

$$
\begin{bmatrix}\delta_1\\\delta_2\\\delta_3\\\delta_4\end{bmatrix}
=
\begin{bmatrix}
-1& 1& 1\\
-1&-1&-1\\
 1& 1&-1\\
 1&-1& 1
\end{bmatrix}
\begin{bmatrix}c_p\\c_q\\c_r\end{bmatrix}.
$$

例如电机 1 的指令为 $t-c_p+c_q+c_r$。只做右滚转时，右侧两台为 $t-c_p$，左侧两台为 $t+c_p$。四台电机的平均指令仍为 $t$，但[非线性推力曲线](05_quadrotor-dynamics-and-control-modeling.md#quad-differential-lift)会使总推力随差动变化。

**饱和**发生在某一路超出 $[0,1]$ 时。默认 Legacy 混控启用 Airmode 后，低油门下可抬高公共油门，让减速侧留在下限以上。高油门下可降低公共油门，为加速侧腾出余量。若最高和最低差动之差已超过 1，单靠移动公共油门无法容纳所有输出，飞控先等比例缩小差动，再调整公共油门。

<details class="kt-derivation" id="bf-quad-signs">
<summary>力臂、反扭矩与偏航符号</summary>

设电机相对质心的位置为 $(X_i,Y_i,0)$，推力为 $(0,0,T_i)$。叉乘给出滚转、俯仰力矩 $(Y_iT_i,-X_iT_i)$。左侧 $Y_i>0$，后侧 $X_i<0$，分别说明左桨增推产生正滚转力矩、后桨增推产生正俯仰力矩。对称 X 构型各桨力臂的绝对值相同，混控矩阵只保留方向。

[机架系数表](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer_init.c#L52-L77)的列依次为油门、滚转、俯仰、偏航。偏航列为 $[-1,1,1,-1]^\mathsf T$。默认 `yaw_motors_reversed` 为假，[混控前的方向处理](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c#L622-L641)先将偏航系数取反。因此以 PID 输出为输入时，矩阵的有效偏航列为 $[1,-1,-1,1]^\mathsf T$。遥控通道中的偏航反向则作用于设定值，两次方向变换处在不同环节。

</details>

<details class="kt-derivation" id="bf-desaturation">
<summary>公共油门可行区间与积分抑制</summary>

设差动跨度为 $W=\max_i\delta_i-\min_i\delta_i$。取 [Legacy 混控](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c#L571-L599)，关闭额外的瞬态油门偏移。启用 Airmode 时令 $\alpha=1/\max(1,W)$。要让所有电机满足 $0\le t'+\alpha\delta_i\le1$，必须同时满足

$$
-\alpha\min_i\delta_i\le t'\le 1-\alpha\max_i\delta_i.
$$

可行区间的宽度为 $1-\alpha W$。将原油门投影到该区间，得到

$$
\begin{aligned}
t'&=\operatorname{clip}(t,-\alpha\min_i\delta_i,1-\alpha\max_i\delta_i),\\
m_i&=t'+\alpha\delta_i.
\end{aligned}
$$

例如 $t=0.04$、$c_p=0.10$，其余两轴为零。可行区间为 $[0.10,0.90]$，故 $t'=0.10$，右侧两路为 0，左侧两路为 0.20。若直接将负值截为零，两侧之差将只剩 0.14。关闭 Airmode 且 $t<0.5$ 时，Legacy 混控会把上述 $\alpha$ 再乘以 $0.5+t$，降低低油门下的差动幅度。

低油门时还要区分混控中的 Airmode 开关和[积分器使用的激活状态](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/core.c#L781-L796)。启用 Airmode 并解锁后，油门达到激活阈值，飞控才会在随后收油时继续保留积分。关闭该模式或锁定飞行器会清除激活状态。

PID 用上一拍缩放前的跨度 $W_{k-1}$ 判断还剩多少调节余量。设积分抑制起点为 $0<w<1$，积分增量乘以

$$
g_k=\operatorname{clip}\left(\frac{1-W_{k-1}}{1-w},0,1\right).
$$

若 $w=0.85$、$W_{k-1}=0.94$，当前拍只累积正常增量的 $40\%$。跨度达到 1 后，本项停止累积，已有积分仍保留。单纯移动公共油门也能解决部分越界，因此某一路触及下限时，积分仍可能继续更新。

</details>

### 3.8 电调输出与转速反馈

混控输出 $m_i=0$ 对应当前工作下限 $l$，$m_i=1$ 对应上限 $h$。在两端点之间线性插值，电调指令为

$$
d_i=l+(h-l)m_i.
$$

固定怠速决定正常转动时的下限，电机输出限制决定上限。若启用推力线性化，飞控先修正公共油门，混控后再对各路指令施加非线性映射，最后换算到端点范围。锁定状态、停转逻辑和失联保护另行决定最终输出。

以 DShot 为例，电机驱动将指令取整，编码为 11 位数值、1 位遥测请求和 4 位校验。0 表示停转，1 至 47 保留给特殊命令，48 至 2047 用于油门。电调接收指令后驱动电机，转速逐渐改变，桨叶推力差和反扭矩改变机体角速度。下一次陀螺仪采样将这一响应送回角速度控制器。

双向 DShot 还可返回电气转速。飞控按极对数换算机械转速，用于 RPM 陷波和动态怠速。动态怠速跟踪四台电机中最低的机械转速，低于目标时抬高公共输出下限。这条反馈作用在振动滤波和电机工作范围上，机体角速度环仍以陀螺仪为反馈。

<details class="kt-derivation" id="bf-motor-units">
<summary>DShot 端点与机械转速</summary>

在单向推力、固定怠速、无电压补偿时，[DShot 油门范围](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/dshot.h#L30-L33)的两端相差 $2047-48=1999$。记数字怠速比例为 $a$、电机输出上限比例为 $b$。[端点初始化](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/dshot.c#L58-L71)从下端保留怠速余量，从上端扣去受限的输出范围，得到

$$
l=48+1999a,\qquad h=2047-1999(1-b).
$$

若 $a=0.05$、$b=1$，则 $l=147.95$、$h=2047$。正常运行时混控值为零对应约 148 的 DShot 数值。动态怠速启用后，飞控改以 48 为基础，根据最低转速误差动态增加下限。

[驱动取整](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/dshot_dpwm.c#L128-L136)后，[帧编码器](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/dshot.c#L113-L139)把 11 位数值左移一位并加入遥测请求位。以油门数值 859、请求位为 0 为例，前 12 位为十六进制 `6B6`。三个四位组异或得到 `B`，普通 DShot 帧为 `6B6B`。双向 DShot 将校验位取反，得到 `6B64`。两帧给出的油门数值相同。

设电机磁极数为 $N$，电气转速为 $n_e$，单位为每分钟电气转数。机械频率为

$$
f_{\rm mech}=\frac{n_e}{60(N/2)}.
$$

4.5.2 的 Blackbox 原始 `eRPM` 字段以每分钟 100 个电气转数为一单位。14 极电机原始值为 840 时，机械转速为 $840\times100/7=12000\ \mathrm{rpm}$，机械频率为 $200\ \mathrm{Hz}$。读取已换算的导出结果时按导出单位处理。

</details>

## 4. 实现与应用

### 4.1 控制周期与任务调度

接收机按帧更新，陀螺仪按采样时钟更新，PID 按分频后的控制时钟更新。设陀螺仪采样率为 $f_g$，PID 分频数为 $N$，目标周期为 $\Delta t=N/f_g$。一个控制周期使用最近一次完成滤波的角速度和最近一次已处理的接收帧。

| 更新事件 | 读取 | 更新结果 |
| --- | --- | --- |
| 接收任务处理新帧 | 通道、链路状态、辅助开关 | 有效通道、死区后指令、模式和保护状态 |
| 陀螺仪采样 | 传感器读数 | 对齐后的角速度与降采样缓存 |
| 滤波任务 | 缓存、可用的电调遥测 | 内环角速度反馈、转速信息 |
| PID 主循环 | 新帧标志、反馈、控制器历史状态 | 处理遥控指令，计算 PID 和前馈，混控并写电机，按记录频率写入 Blackbox |

例如陀螺仪以 $8\ \mathrm{kHz}$ 采样，分频数为 2，滤波和 PID 都以 $4\ \mathrm{kHz}$ 运行。4.5.2 将两者错开一个采样周期，PID 读取约 $125\ \mathrm{\mu s}$ 前完成的那组滤波结果。若遥控帧率为 $250\ \mathrm{Hz}$，一个帧间隔内通常计算 16 次 PID。即使只有一条新指令，也可能得到 16 组不同的电机输出。

<details class="kt-derivation" id="bf-scheduler">
<summary>采样与控制的相位关系</summary>

按[主循环的分频判断](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/core.c#L1244-L1298)，以陀螺仪采样计数 $n$ 为基准，调度器先运行采样任务。$n\bmod N=0$ 时运行滤波，$n\bmod N=\lfloor N/2\rfloor$ 时运行 PID。$N=1$ 时两任务在同一采样周期内先后执行。$N=2$ 时，稳态时序为

| 采样计数 | 滤波任务 | PID 使用的反馈 |
| --- | --- | --- |
| $2j$ | 生成 $y_j$ | — |
| $2j+1$ | — | $y_j$ |
| $2j+2$ | 生成 $y_{j+1}$ | — |
| $2j+3$ | — | $y_{j+1}$ |

相位差只反映任务调度。传感器内部滤波、采样组的时间跨度、软件滤波、电调传输和机械响应还会带来额外延迟。复现积分和微分时使用固件的目标周期，测量端到端延迟时使用[实际时间戳](07_sim-to-real-latency-configuration.md#lat-roll)。

</details>

### 4.2 右滚转响应

四旋翼以公共油门 $t=0.40$ 水平悬停，初始角速度为零。飞手在 Acro 模式下向右推滚转杆，目标为 $p^*=+1\ \mathrm{rad/s}$，即 $57.2958\ \mathrm{deg/s}$。以下合成算例取接收周期 $4\ \mathrm{ms}$、控制周期 $1\ \mathrm{ms}$。从飞控采用新帧开始，到下一帧到达前，PID 共计算四拍。

**油门与杆量。** 油门曲线取线性，下端阈值为 1050，通道保持在 1430，因此 $t=(1430-1050)/(2000-1050)=0.40$。滚转通道从中点 1500 变为 1631，扣除死区 4，剩余指令为 127。俯仰和偏航保持中位。

**角速度目标。** 取 Actual Rates 的 $C=70$、$M=670$、$E=0$。将剩余指令除以可用单侧行程，代入正向杆量的二次曲线，得到

$$
\begin{aligned}
x &= \frac{1631-1500-4}{500-4}=\frac{127}{496}\approx0.25605,\\
s^0 &= 70x+600x^2\approx57.26\ \mathrm{deg/s}.
\end{aligned}
$$

$57.26\ \mathrm{deg/s}$ 是这帧给出的原始目标。设定值和前馈各自使用 $100\ \mathrm{Hz}$ 的 PT3，[逐级递推](#bf-pt-filter)给出 $\beta\approx0.552056$。滚转各级初值为零，第一拍到达控制器的目标只有

$$
s_0=\beta^3s^0\approx0.16825\times57.26\approx9.63\ \mathrm{deg/s}.
$$

**首拍控制量。** 角速度反馈为零，误差 $e_0=s_0$。推杆前已经连续收到多帧中位值，按[重复帧处理](#bf-feedforward)取两个帧间隔估计前馈。经三级平滑后，$f_0=\beta^3s^0/0.008\approx1204.23\ \mathrm{deg/s^2}$。初始积分为零，测量还没有变化。代入[换算后的增益](#bf-pid-gains)得到

$$
\begin{aligned}
P_0&=1.28116\,e_0\approx12.342,\\
I_0&=14.66286\,e_0\times0.001\approx0.141,\\
D_0&=0,\\
F_0&=0.0110032\,f_0\approx13.250,\\
S_0&=P_0+I_0+D_0+F_0\approx25.734.
\end{aligned}
$$

**左右电机指令。** 启用 Airmode，混控未饱和。首拍滚转差动为 $c_p=S_0/1000\approx0.025734$。取数字怠速 $5\%$、输出上限 $100\%$，由 [DShot 端点](#bf-motor-units)得到 $l=147.95$、$h=2047$。每侧两台电机共用同一指令。

| 电机 | 混控输出 | 取整后的 DShot 数值 |
| --- | --- | --- |
| 右侧 1、2 | $0.40-0.025734=0.374266$ | $147.95+1899.05\times0.374266\approx859$ |
| 左侧 3、4 | $0.40+0.025734=0.425734$ | $147.95+1899.05\times0.425734\approx956$ |

**后续三拍。** 给定四拍滤后的陀螺仪读数 $[0,0.3,1.3,3.3]\ \mathrm{deg/s}$。随着反馈上升，D 开始抵消加速。此时平滑后的目标上升得更快，P 和 F 继续增大，左右电机的指令差由 97 扩大到 379。

![单次右推后的四拍合成回放，角速度设定值从每秒 9.63 度升至 42.84 度，反馈升至每秒 3.3 度，滚转控制总量从 25.73 增至 99.97，左右电机指令逐步拉开。](/knowledge-tree/figures/real-flight/betaflight-response.svg)

[放大查看四拍角速度、控制分项和电调指令](/knowledge-tree/figures/real-flight/betaflight-response.svg)

<details class="kt-derivation" id="bf-roll-replay">
<summary>单帧输入的四拍控制回放</summary>

取滚转配置 $P_c=40$、$I_c=60$、$D_c=20$、$F_c=80$。关闭额外增益调节、积分松弛和推力线性化，所有限幅均未触发。前馈速度更新系数取 1，关闭增强、抖动抑制、帧平均、过渡和前馈限幅。

四拍保持相同的原始输入 $s^0=57.259853\ \mathrm{deg/s}$ 和 $f^0=s^0/0.008=7157.48\ \mathrm{deg/s^2}$。设定值和前馈的滤波器系数相同，零初值下各拍均有 $f_k=s_k/0.008$。D 支路只用一个 $100\ \mathrm{Hz}$ 的 PT1，得到 $\beta_D\approx0.385870$。

第二拍的反馈为 $0.3\ \mathrm{deg/s}$，因此

$$
\begin{aligned}
y_1^D &= y_0^D+\beta_D(y_1-y_0^D)\approx0.115761,\\
D_1 &= -0.01058\frac{0.115761-0}{0.001}\approx-1.225,\\
I_1 &= I_0+14.66286(22.5801-0.3)\times0.001\approx0.468.
\end{aligned}
$$

| 拍次 $k$ | $s_k$ | $y_k$ | $P_k$ | $I_k$ | $D_k$ | $F_k$ | $S_k$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 9.63 | 0 | 12.34 | 0.14 | 0 | 13.25 | 25.73 |
| 1 | 22.58 | 0.3 | 28.54 | 0.47 | −1.22 | 31.06 | 58.84 |
| 2 | 34.18 | 1.3 | 42.12 | 0.95 | −4.83 | 47.01 | 85.25 |
| 3 | 42.84 | 3.3 | 50.65 | 1.53 | −11.13 | 58.92 | 99.97 |

取 $l=147.95$、$h=2047$。每拍用未舍入的 $S_k$ 算出 $m_{1,2}=0.40-S_k/1000$、$m_{3,4}=0.40+S_k/1000$，再换算为 DShot 油门数值。

| 拍次 $k$ | 右侧 $m_{1,2}$ | 左侧 $m_{3,4}$ | 电机 1、2 | 电机 3、4 |
| --- | --- | --- | --- | --- |
| 0 | 0.37427 | 0.42573 | 859 | 956 |
| 1 | 0.34116 | 0.45884 | 796 | 1019 |
| 2 | 0.31475 | 0.48525 | 746 | 1069 |
| 3 | 0.30003 | 0.49997 | 718 | 1097 |

图中差动前的基准为 $147.95+1899.05\times0.4=907.57$。各通道分别取整后，左右平均值与该基准最多相差半个计数。

</details>

**保持与回中。** 飞手保持杆量时，平滑目标逐渐接近 $57.26\ \mathrm{deg/s}$，前馈衰减。随着反馈接近目标，P 也减小。滚转杆回中后，原始目标立即回零，平滑目标逐拍下降。目标下降产生反向前馈，当目标低于仍为正的反馈时，P 也变负。飞控通过反向差动制止滚转，Acro 模式下回中只要求角速度归零。

若要由首拍的 859 和 956 **预测**下一拍反馈，先把电调指令换算为各桨目标转速，再计算实际转速、推力差、力矩和机体角速度，最后施加传感器滤波。具体更新式见[滚转指令生效后的第一拍](05_quadrotor-dynamics-and-control-modeling.md#quad-first-roll-tick)。

### 4.3 CTBR 指令映射

外部策略输出的 [CTBR 指令](05_quadrotor-dynamics-and-control-modeling.md#quad-ctbr-interfaces)由总推力 $T^*$ 和机体角速度 $\boldsymbol\omega^*$ 组成。若动作已经归一化，先按训练时的推力基准和各轴角速度范围恢复物理量。若策略使用前、右、下机体系和 $\mathrm{rad/s}$，换到本文内环约定为

$$
\boldsymbol s^*=\frac{180}{\pi}\operatorname{diag}(1,-1,-1)\boldsymbol\omega^*.
$$

若策略已经使用前、左、上机体系，只转换单位。接下来根据飞控实际接收的信号选择映射位置。

| 接入位置 | 角速度路径 | 推力路径 |
| --- | --- | --- |
| 遥控通道 | 反求 Rates 曲线、死区与通道标定，发送通道值 | 由稳态推力标定反求公共油门，再反求油门曲线和通道值 |
| 定制角速度接口 | 在约定位置写入角速度目标，明确平滑、前馈与限幅的处理 | 按接口定义写入基础油门或由固件执行推力逆映射 |

同一个右滚转目标，遥控通道接收整数 1631，单位为 $\mathrm{deg/s}$ 的定制接口接收约 57.30。若直接写入平滑之后的设定值，首拍目标就可能达到 $57.30\ \mathrm{deg/s}$，而遥控路径的首拍目标为 $9.63\ \mathrm{deg/s}$。

<details class="kt-derivation" id="bf-ctbr-inverse">
<summary>右滚转动作的逆映射</summary>

在支持并启用 MSP 接收的配置下，4.5.2 的 [`MSP_SET_RAW_RC`](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/msp/msp.c#L2676-L2691) 接收一组整数通道值，仍走遥控处理路径。若定制接口直接接入角速度环，需要让前馈和目标指向同一指令源，明确超时后的控制权、接管和失联处理。

沿用上例，$x\ge0$ 时求解 $600x^2+70x=s^*$。取正根并补回死区，

$$
\begin{aligned}
x&=\frac{\sqrt{70^2+2400s^*}-70}{1200}\approx0.256144,\\
u&=1500+4+496x\approx1631.047.
\end{aligned}
$$

整数通道取 1631，对应约 $0.99937\ \mathrm{rad/s}$。零指令直接取中点。一般曲线可在实际可达的单调区间二分求逆，先按满杆与逐轴上限截断目标。通道顺序和偏航方向在发送前按接收端配置反解。

设同一电压 $V$、四桨等指令下测得[稳态总推力曲线](06_real-to-sim-parameter-identification.md#id-k123-example) $\mathcal T(t,V)$，$t$ 取混控前的公共油门。先求 $t^*=\mathcal T^{-1}(T^*;V)$。若标定给出 $t^*=0.4$，在上例线性油门配置下，$u_T=1050+950\times0.4=1430$。非线性油门曲线还要先求 $G^{-1}(t^*)$。若标定自变量已经是遥控通道值，则直接反查通道。

这一步只匹配静态工作点。差动、去饱和和电压变化都会改变实际总推力。动态回放还要保留遥控帧间隔、指令平滑与电机滞后。

</details>

### 4.4 Blackbox 信号核对

选择一次模式和油门稳定的滚转动作，保留固件版本、机架混控、Rates、PID、滤波、输出端点和日志帧率。按 `time` 与 `loopIteration` 对齐，先看指令和反馈，再核对控制分项与电机响应。

| 记录字段 | 读取位置 | 右滚转时的核对量 |
| --- | --- | --- |
| `rcCommand[0]`、`rcCommand[3]` | 死区后的滚转指令、处理后的油门指令 | 上例分别为 127 和 1400 |
| `setpoint[0]`、`gyroADC[0]` | 进入 PID 的滚转目标、滤后反馈 | 同单位相减得到跟踪误差 |
| `gyroUnfilt[0]` | 对齐和缩放后的滤前角速度 | 对比滤波前后振动和相位 |
| `axisP[0]`、`axisI[0]`、`axisD[0]`、`axisF[0]` | 各控制分项 | 比较目标变化、反馈加速与分项符号 |
| `setpoint[3]` | 油门缩放和 Boost 之后，动态怠速修正、推力线性化与 Airmode 调整之前 | 原始字段除以 1000，上例为 0.40 |
| `motor[0]` 至 `motor[3]`、`eRPM[0]` 至 `eRPM[3]` | 电机指令与可用的转速遥测 | 先看左、右指令差，再看转速差的建立 |

<details class="kt-derivation" id="bf-log-inverse">
<summary>电机日志的差动重建</summary>

按文件头和 [Blackbox 记录位置](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/blackbox/blackbox.c#L1126-L1173)确认实际记录的字段。高分辨率模式下，原始 `rcCommand`、三轴 `setpoint` 及两组陀螺仪量放大 10 倍。`setpoint[3]` 和 PID 分项不随之放大。解码器若已经还原单位，直接使用还原值。

用本拍端点将四路电机记录还原为 $m_i=(d_i-l)/(h-l)$。在上例的线性输出条件下，令

$$
\bar m=\frac{m_1+m_2+m_3+m_4}{4},\qquad
\hat c_p=\frac{m_3+m_4-m_1-m_2}{4}.
$$

QUADX 三个差动列两两正交且各列和为零，故 $\bar m$ 给出调整后的公共油门，$\hat c_p$ 消去俯仰、偏航和公共油门。未压缩差动时，$\hat c_p$ 应接近限幅后的 $S_p/1000$。若只移动公共油门，则 $\bar m$ 改变而 $\hat c_p$ 不变。

例如首拍记录为 $[859,859,956,956]$，可重建 $\hat c_p=97/[2(2047-147.95)]\approx0.02554$，与控制器的 $0.02573$ 相差约 $0.00019$。指令和 PID 分项分别取整，直接对整数求和也会产生残差。若日志抽样跳过若干控制拍，重新计算 D 和 I 还需补齐中间状态。

</details>

## 5. 分析与总结

### 5.1 响应误差定位

以跟踪链路上最早出现偏差的信号为依据。若同一杆量得到不同目标，先查通道标定、Rates、模式与平滑。若目标一致而 PID 分项不同，检查反馈滤波、积分初值、前馈历史和油门相关增益。若分项一致而电机差动不同，检查轴限幅、混控方向、去饱和与输出端点。

电机指令一致后，比较[转速响应](06_real-to-sim-parameter-identification.md#id-motor-example)和[角速度响应](06_real-to-sim-parameter-identification.md#id-roll-slope)。转速响应不同指向电压、电调或推进动态。转速差已匹配而滚转加速度偏离，再查桨叶推力、力臂、惯量及反馈采样时刻。

### 5.2 仿真边界

| 仿真输入 | 需要保留的模型 |
| --- | --- |
| 遥控帧 | 通道处理、Rates、前馈、指令平滑、内环、混控与物理响应 |
| 已采用的角速度设定值 | 从 PID 开始时另给前馈和油门历史，或辨识设定值到角速度的等效闭环 |
| 四路电机指令 | 从对应输出端点接入电调、电机、桨叶、刚体和传感器模型 |

每项延迟和动态只计入一次。用 `setpoint` 到 `gyroADC` 拟合的[等效闭环](06_real-to-sim-parameter-identification.md#id-rate-fit)已经包含该区间内的控制、执行和反馈动态。要研究更换桨叶、调整 PID 或低油门饱和，需将这些环节分开建模。

## 6. 关联与参考

### 6.1 相关章节

- [遥控器与接收机配置](01_remote-control-setup.md)介绍通道标定、模式映射与失联处理。
- [PX4 飞行控制系统](03_px4.md)介绍另一套飞控中的设定值、控制环与执行器分配。
- [四旋翼动力学与飞控响应建模](05_quadrotor-dynamics-and-control-modeling.md)从电机指令推算转速、推力、力矩和机体运动。
- [Real-to-Sim 参数辨识](06_real-to-sim-parameter-identification.md)与 [Sim-to-Real 飞行链路延迟配置](07_sim-to-real-latency-configuration.md)分别确定响应参数和信号生效时刻。

### 6.2 Betaflight 4.5.2 源码

[接收机与遥控处理](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c)、[角速度控制器](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c)和[电机混控器](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c)分别给出设定值、控制分项与电机指令的计算过程。

<details class="kt-derivation" id="bf-source">
<summary>信号与源码入口</summary>

| 环节 | 入口 |
| --- | --- |
| 接收与校准 | [CRSF 通道解码](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/rx/crsf.c#L579-L599)、[通道映射与有效性检查](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/rx/rx.c#L646-L800)、[MSP 通道输入](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/msp/msp.c#L2676-L2691) |
| 指令处理 | [Rates 参数初值](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/controlrate_profile.c#L42-L71)、[角速度曲线](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L167-L219)、[平滑与前馈](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L294-L626)、[死区与油门](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/rc.c#L628-L817) |
| 传感器与姿态 | [陀螺仪采样](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/sensors/gyro.c#L384-L455)、[滤波顺序](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/sensors/gyro_filter_impl.c)、[滤波系数](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/common/filter.c#L42-L129)、[姿态估计](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/imu.c)、[自稳设定值](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c#L344-L433) |
| PID | [比例常数](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.h#L32-L50)、[增益初始化](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid_init.c#L271-L306)、[分项与求和](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/pid.c#L844-L1150) |
| 混控 | [QUADX 系数](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer_init.c#L52-L77)、[动态怠速](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c#L219-L266)、[去饱和与偏航方向](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/mixer.c#L571-L763) |
| 输出与反馈 | [电机写入](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/motor.c#L75-L124)、[DShot 编码及遥测](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/drivers/dshot.c)、[RPM 陷波](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/flight/rpm_filter.c) |
| 周期与记录 | [实时任务调度](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/scheduler/scheduler.c#L527-L540)、[主循环](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/fc/core.c#L1184-L1301)、[Blackbox 取值](https://github.com/betaflight/betaflight/blob/4.5.2/src/main/blackbox/blackbox.c#L1126-L1173) |

</details>
