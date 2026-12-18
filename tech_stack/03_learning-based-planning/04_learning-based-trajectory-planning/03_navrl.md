# NavRL 导航策略

## 1. 概述

两次看到的障碍物都在前方 4 m，一次静止，一次正以 1 m/s 迎面接近。若无人机以 1 m/s 前进，两次中心重合的预测时刻分别是 4 s 和 2 s 后。NavRL 把障碍速度交给策略选择飞行速度，部署时再检查相对运动，必要时修正速度参考。[原论文图 2](https://arxiv.org/abs/2409.15634)

## 2. 基础与定义

### 2.1 障碍表示

[论文式 2 至 5](https://arxiv.org/html/2409.15634v2#S3.SS2)以起点为原点、起点到目标的方向为第一轴建立目标系 $G$。从占据地图投射多方向射线，按方位和俯仰角排列静态距离，超量程用最大量程加小偏移表示。动态部分按距离排序，每行给出一个障碍的相对方向、距离、目标系速度和尺寸，不足预设行数时补零。网络将两类障碍特征与无人机运动状态、目标信息结合。感知输出需要有效性与时效约定，便于策略区分缺测和真实空旷区域。

### 2.2 策略动作

论文式 6 和图 4 中，Actor 给出三个方向上 Beta 分布的正参数 $\alpha,\beta$。训练时采样归一化动作 $a_t$，部署时取各分量均值 $\alpha/(\alpha+\beta)$。若 $v_{\rm lim}$ 是单轴速度上限，解码得到

$$
v_t^{G}=v_{\rm lim}(2a_t-\mathbf1),\qquad
v_t^{\rm raw}=\mathcal D(a_t)=R_{WG}v_t^{G}.
$$

$R_{WG}$ 将目标系速度转到世界系。单轴的 0、0.5、1 对应负上限、零和正上限。三轴独立限幅时还要核对控制器对速度模长的限制。[官方实现](https://github.com/Zhefan-Xu/NavRL)

## 3. 核心原理

### 3.1 观测与策略网络

将静态距离矩阵和动态目标矩阵分别记为 $o_t^{\rm static},o_t^{\rm dynamic}$。两个卷积编码器 $f_s,f_d$ 分别提取特征，与自身状态 $x_t$ 拼接后输入策略

$$
z_t^{\mathrm{static}}=f_s(o_t^{\mathrm{static}}),\quad
z_t^{\mathrm{dynamic}}=f_d(o_t^{\mathrm{dynamic}}),\quad
\pi_\theta(a_t\mid z_t^{\mathrm{static}},z_t^{\mathrm{dynamic}},x_t).
$$

$x_t$ 为无人机自身状态及目标信息。结构化障碍表示提供从仿真到真实传感器的共同接口。迁移质量取决于检测、跟踪和数据预处理的一致性。

### 3.2 PPO 训练

训练中根据动作推进无人机环境，累计任务回报，计算价值目标与优势，再更新 Actor 和 Critic。论文式 7 至 12 将朝目标的速度分量、静态与动态间距、速度变化及高度越界组合成奖励。计算目标进度用实际速度，因此跟踪延迟也会影响回报。其优化机制见 [PPO](/knowledge-tree/learning-based-planning/rl-algorithms/model-free-rl/ppo/)，环境侧重点是速度动作对真实转移的影响。

### 3.3 速度障碍与动作修正

为复算一次匀速预测，取无人机和障碍物在同一坐标系同一时刻的中心位置 $p,q$，相对位置为 $r=q-p$，无人机速度为 $v$，障碍物速度为 $v_o$，组合半径 $R$ 为双方半径加预留间距。若双方匀速，经过 $t$ 后中心位移变为 $(q+v_ot)-(p+vt)$。在预测时域 $\tau$ 内会使间距小于 $R$ 的速度构成集合

$$
\mathrm{VO}_{\tau}=\{v:\exists t\in(0,\tau],\ \|r+(v_o-v)t\|<R\}.
$$

若原始速度未进入任何速度障碍，保留该速度。否则论文式 13 用离开各速度障碍所需的改变量构造半空间约束，结合速度上下限，寻找尽可能接近原始速度的可行速度。多个半空间叠加可能过于保守。[安全层说明](https://arxiv.org/html/2409.15634v2#S3.SS4)

<details class="kt-derivation" id="closest-approach">
<summary>匀速模型的最近接近距离</summary>

令 $w=v_o-v$，则距离平方为

$$
f(t)=\|r+wt\|^2,\qquad f'(t)=2w^{\mathsf T}(r+wt).
$$

当 $\|w\|>0$ 时，有限时域的最小距离时刻为

$$
t^*=\operatorname{clip}\!\left(-\frac{r^{\mathsf T}w}{\|w\|^2},0,\tau\right),
\qquad d_{\min}=\|r+wt^*\|.
$$

相对速度为零时，距离保持 $\|r\|$。这一推导用于理解和测试匀速风险判断。完整安全层还要处理几何近似、多个障碍和速度限制。

</details>

## 4. 实现与应用

### 4.1 复现流程

固定论文对应的代码版本，核对静态距离表示、动态目标数量与掩码、坐标变换、动作范围和奖励配置。先用理想状态验证策略执行，再接入检测与跟踪误差。同步保存原始策略速度、修正速度和实测速度。

沿用开头的 4 m 间距，取预测时域 2 s，组合半径 1 m。相同的 1 m/s 前进速度对静止障碍给出 2 m 最近间距，对迎面障碍则给出零间距。

<details class="kt-derivation" id="navrl-speed-check">
<summary>动作解码与最近间距</summary>

假设两坐标系对齐，$v_{\rm lim}=2$ m/s。第一轴取 $\alpha=3,\beta=1$，其余两轴各取 $\alpha=\beta=1$。部署均值为 $(0.75,0.5,0.5)$，得到 $v=(1,0,0)^\top$ m/s。

只看第一轴，静止障碍有 $w=-1$ m/s，无限时域的相遇时刻是 4 s，截到 2 s 后距离为 $4-2=2$ m。迎面障碍有 $w=-2$ m/s，2 s 后距离为 $4-4=0$。若只把前进速度降至 0.4 m/s，预测最小距离为 $4-1.4\times2=1.2$ m。这是指定候选速度的几何测试，实际投影还可改变方向。

</details>

### 4.2 系统评估

分别评价策略本身和带安全修正的完整系统，对照成功率、碰撞率、修正频率、速度改变量、到达时间与感知延迟。固定相同障碍运动轨迹，对照静态场景、迎面相遇、交叉运动和遮挡恢复。

## 5. 分析与总结

NavRL 的关键是把动态障碍信息连接到策略与执行层。速度安全判断依赖有限时域预测，实际安全还受跟踪误差、目标漏检和执行延迟影响。安全层改善后的系统表现应与策略原始表现分别报告，便于定位改进来源。

## 6. 关联与参考

- [无人机任务设计](/knowledge-tree/learning-based-planning/engineering-practice/rl-engineering-pitfalls/)。
- [动态障碍跟踪](/knowledge-tree/classical-planning-control/perception-slam/dynamic-obstacle-tracking/)。
- [Xu 等：NavRL](https://arxiv.org/abs/2409.15634)。
- [Zhefan-Xu/NavRL](https://github.com/Zhefan-Xu/NavRL)。
