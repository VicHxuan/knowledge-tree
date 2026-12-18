# PID 控制

## 1. 概述

刚发出滚转角速度指令时，陀螺仪读数还接近零。等角速度接近目标，同样大的驱动力矩却可能让飞机转过头。PID 用当前误差决定即时修正，用累计误差补偿持续偏差，再用变化率调节瞬态响应。

## 2. 基础与定义

### 2.1 跟踪误差

设姿态环给出的角速度参考为 $r(t)$，陀螺仪测量值为 $y(t)$，误差为 $e=r-y$。以 $u$ 表示该轴的控制请求，$K_p,K_i,K_d$ 分别给当前误差、误差积分和误差导数加权。连续控制律为

$$
u=K_pe+K_i\int_0^te(\tau)d\tau+K_d\dot e.
$$

例如 $u$ 为归一化指令，$e$ 的单位为弧度每秒，则 $K_p$ 的单位为秒每弧度。积分状态即使在当前误差为零时也能维持输出，以抵消恒定扰动。

### 2.2 闭环结构

在线性、零初值且未饱和时，设 $G(s)$ 为控制输入到测量值的传递函数，$C(s)$ 为误差到控制请求的传递函数。单位负反馈给出 $Y=GC(R-Y)$，其中 $R,Y$ 为参考与测量的拉普拉斯变换。移项得 $Y/R=GC/(1+GC)$，所以调节增益还会改变闭环极点。

## 3. 核心原理

### 3.1 离散更新

采样周期为 $\Delta t$。令 $I_k$ 是进入第 $k$ 拍时已有的积分输出。用当前误差乘周期近似这一拍的积分面积，故可按 $I_{k+1}=I_k+K_ie_k\Delta t$ 更新，微分项由差分和低通滤波获得。

若参考突变，差分 $(e_k-e_{k-1})/\Delta t$ 包含参考跳变产生的尖峰。把微分只作用于测量，用滤波后的测量变化率 $\widehat{\dot y}_k$ 计算

$$
u_k=K_pe_k+I_k-K_d\widehat{\dot y}_k.
$$

### 3.2 饱和与积分

执行器输出 $u_{\rm sat}=\operatorname{clip}(u,u_{\min},u_{\max})$。请求超过上限后，继续累积同向误差只会延长解除饱和的时间。反算抗饱和以增益 $K_{\rm aw}>0$ 将实际可用输出与请求的差反馈到积分项。

$$
\dot I=K_ie+K_{\rm aw}(u_{\rm sat}-u).
$$

也可在误差继续推动饱和的方向上暂停积分，并允许反向误差释放积分。

<details class="kt-derivation" id="pid-windup">
<summary>积分饱和机制</summary>

当 $u>u_{\max}$ 且 $e>0$ 时，执行器输出保持在上限，普通积分仍以 $K_ie$ 增长。误差反向后需要先抵消这部分累计量，导致恢复迟缓。反算项在此时为负，将内部输出拉回可实现范围。

</details>

### 3.3 滤波与带宽

微分放大高频噪声，滤波引入相位滞后。采样周期、滤波截止频率、执行器响应和闭环带宽需要共同设计。

## 4. 实现与应用

先确认输入输出方向、采样周期与执行器范围，再选择反馈增益，最后加入积分与微分并检查饱和恢复。评价阶跃响应、扰动抑制、噪声放大和积分复位。

<details class="kt-derivation" id="pid-rate-saturation">
<summary>角速度阶跃与饱和恢复</summary>

取教学参数 $\Delta t=0.01$ 秒，$K_p=0.2,K_i=0.5,K_d=0.001,K_{\rm aw}=10$，归一化上限为 0.15。参考从 0 跳到 1 弧度每秒，测量暂时保持 0，积分初值为 0。按先输出再积分、微分只作用于测量的顺序，

$$
u_0=0.2,\quad u_{{\rm sat},0}=0.15,\quad
I_1=0.01[0.5+10(0.15-0.2)]=0.
$$

若下一拍读到 0.4 弧度每秒，为便于复算，直接用未滤波的差分 $0.4/0.01=40$。此时 $u_1=0.2(1-0.4)-0.001\times40=0.08$，已退出饱和。若首拍未做反算，累积的 0.005 还会叠加到这次请求上。

</details>

<details class="kt-derivation" id="pid-basic-code">
<summary>离散 PID 实现</summary>

以下为固定正采样周期、对误差微分的基础实现，适用于无饱和的数值示例。代码先把当拍误差累入 `integral` 再计算输出，因此用到的是 $I_{k+1}$。要复现上面的限幅例，应改成先按旧积分输出求请求，再根据实际限幅值更新积分，并将微分改到测量侧。实际级联中的时序见[角速度反馈](04_px4-controller-attitude-rate.md#kt-section-3)。

```cpp
class PIDController {
private:
    double kp, ki, kd;
    double dt;
    double integral;
    double prev_error;

public:
    PIDController(double p, double i, double d, double dt)
        : kp(p), ki(i), kd(d), dt(dt), integral(0.0), prev_error(0.0) {}

    double calculate(double setpoint, double current_value) {
        double error = setpoint - current_value;

        integral += error * dt;
        double derivative = (error - prev_error) / dt;

        double output = kp * error + ki * integral + kd * derivative;

        prev_error = error;
        return output;
    }

    void reset() {
        integral = 0.0;
        prev_error = 0.0;
    }
};
```

</details>

## 5. 分析与总结

PID 以较少状态实现反馈，适合结构清楚的单回路与级联系统。模型不确定性、强耦合和硬约束较强时，可结合前馈、解耦、状态反馈或预测控制。

## 6. 关联与参考

- [PX4 v1.15 控制器结构](https://docs.px4.io/v1.15/en/flight_stack/controller_diagrams)
- [级联姿态与角速度控制](04_px4-controller-attitude-rate.md)
- [跟踪延迟与执行器动力学](06_tracking-latency-and-actuator-dynamics.md)
