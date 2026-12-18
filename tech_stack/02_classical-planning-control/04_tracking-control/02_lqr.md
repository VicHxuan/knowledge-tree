# 线性二次调节器

## 1. 概述

给定物体的位置和速度，控制器要选取加速度，使物体回到目标位置并停下。线性二次调节器 LQR 用二次代价衡量状态偏差和控制消耗，从动力学与权重算出反馈增益 $K$。若当前状态相对目标的偏差为 $x$，对应的修正输入就是 $-Kx$。

## 2. 基础与定义

<span id="21-系统与目标"></span>
<span id="sampled-dynamics"></span>

### 2.1 连续模型与采样模型

在线性时不变系统 $\dot x=A_c x+B_c u$ 中，$x$ 是状态，$u$ 是控制输入。控制器每隔 $T_s$ 秒采样一次，并在两次采样之间保持输入 $u_k$ 恒定，这称为零阶保持。将连续方程从 $kT_s$ 积分到 $(k+1)T_s$，得到一个控制周期的精确状态转移

$$
x_{k+1}=A_d x_k+B_d u_k,\qquad
A_d=e^{A_c T_s},\qquad B_d=\int_0^{T_s} e^{A_c \tau}B_c\,d\tau .
$$

以一维运动为例，位置 $p$、速度 $v$ 和加速度 $u$ 满足 $\dot p=v$、$\dot v=u$。在一个周期内，速度增加 $T_su_k$，位置变化等于这段时间内速度的积分。因此

$$
\begin{bmatrix}p_{k+1}\\v_{k+1}\end{bmatrix}
=\underbrace{\begin{bmatrix}1&T_s\\0&1\end{bmatrix}}_{A_d}
\begin{bmatrix}p_k\\v_k\end{bmatrix}
+\underbrace{\begin{bmatrix}T_s^2/2\\T_s\end{bmatrix}}_{B_d}u_k .
$$

<span id="22-价值函数"></span>

### 2.2 二次代价与价值函数

将平衡状态和维持它的输入取作原点。连续 LQR 选择输入，使无限时域代价最小

$$
J_c=\int_0^\infty(x^\top Q_c x+u^\top R_c u)\,dt .
$$

在采样模型上，从 $x_0$ 出发选取 $N$ 个输入，有限时域代价为

$$
J_N=\sum_{k=0}^{N-1}(x_k^\top Qx_k+u_k^\top Ru_k)+x_N^\top P_f x_N.
$$

状态权重 $Q_c,Q,P_f$ 半正定，输入权重 $R_c,R$ 正定。$P_f$ 衡量最后一个采样时刻的状态偏差。从第 $k$ 步开始能达到的最小剩余代价称为价值函数，LQR 中它具有二次形式 $V_k(x)=x^\top P_k x$。在终点，$P_N=P_f$。

## 3. 核心原理

### 3.1 连续时间控制律

连续无限时域的价值函数为 $V(x)=x^\top Px$。最优反馈为 $u=-Kx$，其中 $P$ 由代数 Riccati 方程确定

$$
K=R_c^{-1}B_c^\top P,\qquad
A_c^\top P+PA_c-PB_cR_c^{-1}B_c^\top P+Q_c=0.
$$

若 $(A_c,B_c)$ 可稳定、$(Q_c^{1/2},A_c)$ 可检测，则稳定化解使 $A_c-B_cK$ 的特征值实部均为负。

<details class="kt-derivation" id="lqr-hjb">
<summary>Riccati 方程推导</summary>

价值函数的梯度为 $\nabla_x V=2Px$。代入 HJB 方程，

$$
0=\min_u\{x^\top Q_c x+u^\top R_c u+2x^\top P(A_c x+B_c u)\}.
$$

对 $u$ 求导得 $2R_c u+2B_c^\top Px=0$。代回并对所有 $x$ 比较二次型系数，即得到 Riccati 方程。沿最优闭环有 $\dot V=-x^\top(Q_c+K^\top R_c K)x$。

</details>

### 3.2 离散时间控制律

已知下一步的价值矩阵 $P_{k+1}$，在当前状态 $x_k$ 只需选取一个输入，使**本步代价与下一步最优剩余代价之和**最小。将 $x_{k+1}=A_dx_k+B_du_k$ 代入并对 $u_k$ 求极小，得到

$$
u_k^*=-K_kx_k,\qquad
K_k=(R+B_d^\top P_{k+1}B_d)^{-1}B_d^\top P_{k+1}A_d .
$$

最优输入确定后，将其代回代价，就得到当前步的价值矩阵

$$
P_k=Q+K_k^\top R K_k+
(A_d-B_dK_k)^\top P_{k+1}(A_d-B_dK_k).
$$

从 $P_N=P_f$ 开始，依次计算 $K_{N-1},P_{N-1}$，直到 $K_0,P_0$。执行时按时间正序读取状态，首步输入为 $-K_0x_0$。当模型和权重固定且满足可稳定、可检测条件时，延长时域可得到稳定化不动点 $P$，对应无限时域的常增益 $K$。

<details class="kt-derivation" id="lqr-discrete-bellman">
<summary>离散 Riccati 递推的推导</summary>

从当前状态 $x$ 出发，Bellman 方程为

$$
V_k(x)=\min_u
\left[x^\top Qx+u^\top Ru+(A_dx+B_du)^\top P_{k+1}(A_dx+B_du)\right].
$$

记 $S_k=R+B_d^\top P_{k+1}B_d$。与 $u$ 有关的两项是 $u^\top S_k u+2u^\top B_d^\top P_{k+1}A_d x$。由于 $S_k$ 正定，令梯度为零可得唯一极小值 $u=-K_kx$。将该输入代回，按 $x$ 的二次型系数整理可得

$$
P_k=Q+A_d^\top P_{k+1}A_d
-A_d^\top P_{k+1}B_d S_k^{-1}B_d^\top P_{k+1}A_d .
$$

在不动点取 $P_k=P_{k+1}=P$，即得离散代数 Riccati 方程。

</details>

### 3.3 轨迹跟踪

给定离散动力学 $x_{k+1}=f_d(x_k,u_k)$ 与可行参考轨迹，参考输入应能把相邻的参考状态连接起来，即 $x_{k+1}^{\rm ref}=f_d(x_k^{\rm ref},u_k^{\rm ref})$。定义状态偏差 $e_k=x_k-x_k^{\rm ref}$ 和输入偏差 $w_k=u_k-u_k^{\rm ref}$，沿参考轨迹线性化得到 $e_{k+1}\approx A_k e_k+B_k w_k$。其中 $A_k,B_k$ 是 $f_d$ 在该步参考状态与输入处的雅可比矩阵。

将二次代价作用于偏差，用每一步的 $A_k,B_k$ 计算反馈增益。执行输入由参考输入和反馈修正组成

$$
u_k=u_k^{\rm ref}-K_k(\hat x_k-x_k^{\rm ref}),
$$

其中 $\hat x_k$ 是控制器当前获得的状态估计。

## 4. 实现与应用

选定采样周期后，用相应的 $A_d,B_d$ 和离散权重计算增益。对无限时域解，代回离散代数 Riccati 方程检查残差，并验证 $A_d-B_dK$ 的特征值均在单位圆内。控制运行时，每拍读取状态估计并应用反馈输入。

把一维物体从 $(0,0)$ 移向 $(1,0)$，用两步有限时域检验反馈增益。设采样周期 1 秒，只计终点误差和沿途加速度消耗，取 $P_f=I,Q=0,R=0.1$。从末端倒推得到的首拍加速度约为 $0.788\,\mathrm{m/s^2}$。如果执行器最多只能给 $0.5\,\mathrm{m/s^2}$，这一拍已超限。

<details class="kt-derivation" id="lqr-two-step-regulation">
<summary>两步位置调节的反馈增益</summary>

以目标为原点，误差向量为 $x=[p-1,v]^\top$。按米、秒计，$A_d=\begin{bmatrix}1&1\\0&1\end{bmatrix}$，$B_d=[1/2,1]^\top$。先令 $P_2=I$，由[离散递推](#lqr-discrete-bellman)得

$$
S_1=0.1+1/4+1=1.35,\qquad
K_1=[1/2,3/2]/1.35=[10/27,10/9].
$$

将 $K_1$ 代回，继续求首拍增益，

$$
P_1=\begin{bmatrix}22/27&4/9\\4/9&1/3\end{bmatrix},
\qquad K_0=[115/146,95/73].
$$

初始偏差 $x_0=[-1,0]^\top$，故 $u_0=115/146$。按模型推进得 $x_1=[-177/292,115/146]^\top$，再算 $u_1=-K_1x_1=-95/146$。这与[模型预测控制的无约束解](03_mpc.md#mpc-two-step-solution)一致。

</details>

<details class="kt-derivation" id="lqr-eigen">
<summary>离散 Riccati 迭代</summary>

下面转向无限时域的定点迭代。两步示例中的 $Q=0$ 不满足该双积分器的可检测条件。求稳定化无限时域解时可改用 $Q=I$，并验证闭环特征值。函数接收的系统矩阵和输入矩阵对应采样模型的 $A_d,B_d$。

```cpp
#include <Eigen/Dense>
#include <stdexcept>

class LQRController {
private:
    Eigen::MatrixXd K;

    bool solveDARE(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                   const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R,
                   Eigen::MatrixXd& P) {
        P = Q;
        Eigen::MatrixXd P_next;
        double tolerance = 1e-4;
        int max_iter = 1000;

        for (int i = 0; i < max_iter; ++i) {
            Eigen::MatrixXd temp = R + B.transpose() * P * B;
            P_next = Q + A.transpose() * P * A -
                     A.transpose() * P * B * temp.ldlt().solve(B.transpose() * P * A);

            if ((P_next - P).cwiseAbs().maxCoeff() < tolerance) {
                P = P_next;
                return true;
            }
            P = P_next;
        }
        return false;
    }

public:
    LQRController(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B,
                  const Eigen::MatrixXd& Q, const Eigen::MatrixXd& R) {
        Eigen::MatrixXd P;
        if (solveDARE(A, B, Q, R, P)) {
            Eigen::MatrixXd temp = R + B.transpose() * P * B;
            K = temp.ldlt().solve(B.transpose() * P * A);
        } else {
            throw std::runtime_error("DARE solution did not converge");
        }
    }

    Eigen::VectorXd calculate(const Eigen::VectorXd& current_state) {
        return -K * current_state;
    }
};
```

</details>

## 5. 分析与总结

对同一个无约束的有限时域线性二次问题，Riccati 递推与直接优化整段输入给出相同的首步控制。加入输入或状态边界后，最优输入还取决于哪些边界生效，MPC 可直接在这些边界内求解。接近目标时，LQR 的反馈与价值矩阵还可作为 MPC 的局部终端控制律与终端权重。

## 6. 关联与参考

- [MIT · Linear Quadratic Regulators](https://underactuated.mit.edu/lqr.html)
- [模型预测控制](03_mpc.md)
- [Hamilton 函数与 Pontryagin 原理](../../01_math-physic-base/05_optimal-control-foundations/02_hamiltonian-pontryagin.md)
