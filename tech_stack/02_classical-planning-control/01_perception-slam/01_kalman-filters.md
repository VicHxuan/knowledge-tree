# 贝叶斯滤波与卡尔曼滤波

## 1. 概述

沿直线向一堵墙前进，里程计推算当前位置为 0.10 米，激光测距却指向 0.30 米。两个读数都有误差，融合时该向激光测量靠近多少？递归滤波保存上一次的位置估计和不确定性，先用运动模型预测，再用这一拍的新观测更新。

## 2. 基础与定义

### 2.1 状态与观测

第 $k$ 拍的待估量是状态 $x_k$。已知输入 $u_k$ 作用于上一拍到这一拍之间，传感器在这一拍给出观测 $z_k$。假设给定上一拍状态和输入就能预测下一拍，给定当前状态就能描述本拍的独立测量。用转移分布 $p(x_k\mid x_{k-1},u_k)$ 与观测分布 $p(z_k\mid x_k)$ 分别描述这两层关系。估计目标是 $p(x_k\mid z_{1:k},u_{1:k})$。

### 2.2 预测与更新

上标 $-$ 与 $+$ 分别表示纳入当前观测之前和之后。上一拍的真实状态未知，对它的所有可能取值按上次后验加权，就得到本拍预测。再按贝叶斯公式用观测似然为预测重新分配权重。

$$
p^-(x_k)=\int p(x_k\mid x_{k-1},u_k)p^+(x_{k-1})dx_{k-1},
$$

$$
p^+(x_k)\propto p(z_k\mid x_k)p^-(x_k).
$$

第二式的比例常数使后验积分为 1。状态连续时反复计算积分通常很贵。若后验始终是高斯分布，只需递推均值与协方差。

## 3. 核心原理

### 3.1 线性高斯滤波

令 $F$ 描述一步状态转移，$B$ 把输入换算成状态变化，$H$ 将状态映射到传感器观测。取高斯初值与线性模型

$$
x_k=Fx_{k-1}+Bu_k+w_k,\qquad z_k=Hx_k+v_k.
$$

过程噪声 $w_k$ 和观测噪声 $v_k$ 是与初值独立、相互独立且各拍独立的零均值高斯量。用运动模型误差确定协方差 $Q$，用测量误差确定 $R$。将上一拍的均值 $\hat x_{k-1}^+$ 与误差协方差 $P_{k-1}^+$ 代入线性变换，独立误差的协方差相加，得到

$$
\hat x_k^-=F\hat x_{k-1}^++Bu_k,\qquad P_k^-=FP_{k-1}^+F^\top+Q.
$$

以下省略本拍下标。观测与预测读数之差称为创新 $e=z-H\hat x^-$。预测误差经 $H$ 投影后再叠加测量噪声，所以创新协方差为 $S=HP^-H^\top+R$。当 $S$ 可逆时，[高斯条件分布](../../01_math-physic-base/03_probability-statistics/02_gaussian-estimation.md)给出卡尔曼滤波的更新

$$
K=P^-H^\top S^{-1},\qquad \hat x^+=\hat x^-+Ke.
$$

$K$ 将观测空间的偏差转换成状态修正。直接测位置时 $H=1$，增益为 $P^-/(P^-+R)$。若预测方差是测量方差的四倍，就采纳创新的八成，位置从 0.10 米修正到 0.26 米。

下一拍还要知道修正后的误差有多大。将预测误差和测量噪声分别传播到更新结果，得到 Joseph 形式

$$
P^+=(I-KH)P^-(I-KH)^\top+KRK^\top.
$$

<details class="kt-derivation" id="kf-gain">
<summary>卡尔曼增益推导</summary>

令 $\tilde x=x-\hat x$。将 $e=H\tilde x^-+v$ 代入更新，得 $\tilde x^+=(I-KH)\tilde x^- -Kv$。两项独立，取协方差即得 Joseph 形式。展开后取迹，

$$
\operatorname{tr}P^+
=\operatorname{tr}P^- -2\operatorname{tr}(KHP^-)+\operatorname{tr}(KSK^\top).
$$

左边是各维均方误差之和。对 $K$ 求导得 $2KS-2P^-H^\top$，令其为零可得 $KS=P^-H^\top$。当 $S$ 正定时，这个驻点给出唯一最小值。实现中直接求解线性系统。

</details>

<details class="kt-derivation" id="kf-wall-update">
<summary>直线运动与测距更新</summary>

教学例中已知墙位于 $x=4$ 米，向墙运动为正。上一拍 $\hat x^+=0$，位移输入 $u=0.10$ 米，$F=B=1$。取上一拍方差 $0.03$、过程方差 $0.01$、测量方差 $0.01$，单位均为平方米。预测位置为 $0.10$ 米，$P^-=0.04$。

沿墙面法向的测距为 $3.70$ 米，换成绝对位置 $z=4-3.70=0.30$ 米，故 $H=1$。于是

$$
\begin{aligned}
e&=0.30-0.10=0.20,\quad S=0.04+0.01=0.05,\\
K&=0.04/0.05=0.8,\quad\hat x^+=0.10+0.8\times0.20=0.26,\\
P^+&=0.2^2\times0.04+0.8^2\times0.01=0.008.
\end{aligned}
$$

若下一拍再前进 0.10 米，过程方差不变，测量到来前预测为 0.36 米、方差 0.018 平方米。

</details>

### 3.2 非线性线性化

斜着看墙时，测距还随姿态非线性变化。扩展卡尔曼滤波 EKF 对 $x_k=f(x_{k-1},u_k)+w_k$、$z_k=h(x_k)+v_k$ 分别在上拍后验均值和本拍预测均值处计算状态雅可比 $F,H$。此时创新改为 $z_k-h(\hat x_k^-)$。均值使用非线性函数传播，协方差使用局部线性模型。迭代 EKF 在固定预测先验下重新线性化观测。

### 3.3 粒子近似

若两堵相似的墙使位置后验有两个相距很远的峰，单个高斯难以同时保留它们。粒子滤波用 $\{x_k^{(i)},w_k^{(i)}\}$ 表示后验，其中 $x_k^{(i)}$ 是候选状态，$w_k^{(i)}$ 是归一化权重。以转移先验为提议分布时，先采样状态，再更新

$$
\widetilde w_k^{(i)}=w_{k-1}^{(i)}p(z_k\mid x_k^{(i)}),\qquad
w_k^{(i)}=\frac{\widetilde w_k^{(i)}}{\sum_j\widetilde w_k^{(j)}}.
$$

有效样本数 $N_{\rm eff}=1/\sum_i(w_k^{(i)})^2$ 可用于触发重采样。对数权重与归一化可减少数值下溢。

<details class="kt-derivation" id="bayes-discrete">
<summary>离散状态递推</summary>

有限状态下，转移矩阵 $T_{ij}=p(x_k=i\mid x_{k-1}=j,u_k)$ 每列和为一。令先验概率向量为 $b$，观测似然向量为 $\ell$，则 $b^-=Tb$，$b^+=(\ell\odot b^-)/(\mathbf1^\top(\ell\odot b^-))$。归一化分母为零表示观测与当前模型没有共同支持。

</details>

## 4. 实现与应用

### 4.1 估计流程

将输入积分到观测时间，调用 `predict` 得到先验。有新观测时，按传感器模型计算创新，再调用 `update` 更新均值与协方差。漏测时将预测直接带入下一拍。回放时保留 $e$ 和 $S$，检验创新是否持续偏向一侧、幅度是否与预测方差相符。

[FAST-LIO](02_fast-lio.md#lio-wall-update)把测距例中的已知墙面换成局部地图拟合出的平面，同时估计姿态与位置。

<details class="kt-derivation" id="kf-eigen">
<summary>线性 KF 的 Eigen 实现</summary>

输入矩阵维度匹配，$P,Q$ 半正定、$R$ 正定，观测噪声与先验独立。

```cpp
#include <Eigen/Dense>

class KalmanFilter {
private:
    Eigen::VectorXd x;
    Eigen::MatrixXd P;
    Eigen::MatrixXd F, B, H, Q, R, I;

public:
    const Eigen::VectorXd& state() const { return x; }
    const Eigen::MatrixXd& covariance() const { return P; }

    KalmanFilter(const Eigen::VectorXd& x0, const Eigen::MatrixXd& P0) : x(x0), P(P0) {}

    void setMatrices(const Eigen::MatrixXd& F_, const Eigen::MatrixXd& B_,
                     const Eigen::MatrixXd& H_, const Eigen::MatrixXd& Q_, const Eigen::MatrixXd& R_) {
        F = F_; B = B_; H = H_; Q = Q_; R = R_;
        I = Eigen::MatrixXd::Identity(P.rows(), P.cols());
    }

    void predict(const Eigen::VectorXd& u) {
        x = F * x + B * u;
        P = F * P * F.transpose() + Q;
    }

    void update(const Eigen::VectorXd& z) {
        Eigen::MatrixXd S = H * P * H.transpose() + R;
        Eigen::MatrixXd K = S.ldlt().solve(H * P).transpose();

        Eigen::VectorXd y = z - H * x;
        x = x + K * y;
        Eigen::MatrixXd A = I - K * H;
        P = A * P * A.transpose() + K * R * K.transpose();
    }
};
```

</details>

<details class="kt-derivation" id="ekf-eigen">
<summary>EKF 的 Eigen 实现</summary>

该示例采用欧氏状态和加性噪声，调用方提供函数及其雅可比。

```cpp
#include <Eigen/Dense>
#include <functional>

class ExtendedKalmanFilter {
private:
    Eigen::VectorXd x;
    Eigen::MatrixXd P;
    Eigen::MatrixXd Q, R, I;

public:
    const Eigen::VectorXd& state() const { return x; }
    const Eigen::MatrixXd& covariance() const { return P; }

    ExtendedKalmanFilter(const Eigen::VectorXd& x0, const Eigen::MatrixXd& P0,
                         const Eigen::MatrixXd& Q_, const Eigen::MatrixXd& R_)
        : x(x0), P(P0), Q(Q_), R(R_) {
        I = Eigen::MatrixXd::Identity(P.rows(), P.cols());
    }

    void predict(const Eigen::VectorXd& u,
                 std::function<Eigen::VectorXd(Eigen::VectorXd, Eigen::VectorXd)> f,
                 std::function<Eigen::MatrixXd(Eigen::VectorXd, Eigen::VectorXd)> jacobian_f) {
        Eigen::MatrixXd F = jacobian_f(x, u);
        x = f(x, u);
        P = F * P * F.transpose() + Q;
    }

    void update(const Eigen::VectorXd& z,
                std::function<Eigen::VectorXd(Eigen::VectorXd)> h,
                std::function<Eigen::MatrixXd(Eigen::VectorXd)> jacobian_h) {
        Eigen::MatrixXd H = jacobian_h(x);
        Eigen::MatrixXd S = H * P * H.transpose() + R;
        Eigen::MatrixXd K = S.ldlt().solve(H * P).transpose();

        Eigen::VectorXd y = z - h(x);
        x = x + K * y;
        Eigen::MatrixXd A = I - K * H;
        P = A * P * A.transpose() + K * R * K.transpose();
    }
};
```

</details>

## 5. 分析与总结

| 方法 | 后验表示 | 主要近似 |
| --- | --- | --- |
| 离散 Bayes | 有限状态概率 | 状态离散化 |
| KF | 高斯 | 线性高斯下闭式精确 |
| EKF | 高斯 | 非线性一阶线性化 |
| 粒子滤波 | 加权样本 | 有限采样与重采样 |

噪声模型、时间同步和可观测性共同决定估计质量。

## 6. 关联与参考

[Särkkä 与 Svensson · Bayesian Filtering and Smoothing](https://users.aalto.fi/~ssarkka/pub/bfs_book_2023_online.pdf)。

延伸阅读见[高斯估计](../../01_math-physic-base/03_probability-statistics/02_gaussian-estimation.md)、[FAST-LIO](./02_fast-lio.md)。
