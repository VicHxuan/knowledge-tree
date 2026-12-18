# 无约束优化方法

## 1. 概述

从 1 m 开始拟合 1、2、3 m 三次测距读数。[方向导数检验](./01_gradient-jacobian-hessian.md#derivatives-range)给出梯度 $-3$，所以要增大估计值。步长可以由学习率指定，也可以从曲率算出。这两种做法对损失尺度的敏感度不同。

## 2. 基础与定义

### 2.1 目标与方向

设 $f:\mathbb R^n\to\mathbb R$，$g_k=\nabla f(x_k)$。迭代写为 $x_{k+1}=x_k+\alpha_kd_k$，其中 $\alpha_k>0$ 是步长，$d_k$ 是方向。由一阶展开，$g_k^\top d_k<0$ 表示局部下降方向。

## 3. 核心原理

### 3.1 梯度与动量

梯度下降取 $d_k=-g_k$。小批量训练用样本平均梯度估计 $g_k$。为减弱相邻步的方向振荡，动量法从 $v_0=0$ 开始，用系数 $0\le\beta<1$ 累积历史更新量，$\eta>0$ 为学习率

$$
v_k=\beta v_{k-1}+\eta g_k,\qquad x_{k+1}=x_k-v_k.
$$

若梯度的 Lipschitz 常数为 $L>0$，则对无动量的梯度下降，$0<\eta<2/L$ 可使精确梯度步在非驻点处严格下降，详见[梯度下降界](#unconstrained-descent)。随机梯度还涉及估计噪声。

### 3.2 自适应梯度

各坐标的梯度尺度可能相差很大。Adam 用梯度平方的移动平均估计每个坐标的尺度。这里 $v_k$ 改记二阶原点矩，平方按元素计算。$m_k$ 平滑梯度本身。令 $m_0=v_0=0$、$0\le\beta_1,\beta_2<1$，从 $k=1$ 起更新

$$
m_k=\beta_1m_{k-1}+(1-\beta_1)g_k,\quad v_k=\beta_2v_{k-1}+(1-\beta_2)g_k^2.
$$

从零开始时，前 $k$ 步指数权重之和为 $(1-\beta)\sum_{j=0}^{k-1}\beta^j=1-\beta^k$。此处 $\beta$ 分别取 $\beta_1$ 或 $\beta_2$。除以各自的权重和作偏差修正，得到 $\hat m_k=m_k/(1-\beta_1^k)$、$\hat v_k=v_k/(1-\beta_2^k)$，逐元素更新

$$
x_{k+1}=x_k-\eta\frac{\hat m_k}{\sqrt{\hat v_k}+\epsilon}.
$$

$\epsilon>0$ 用于稳定分母。AdamW 以系数 $\lambda$ 额外施加独立衰减 $-\eta\lambda x_k$，使衰减项与自适应梯度缩放分开。

### 3.3 牛顿与拟牛顿

在 $x_k$ 处用海塞矩阵 $H_k$ 构造二阶模型 $f(x_k)+g_k^\top d+\tfrac12d^\top H_kd$，对 $d$ 求导并令其为零，得到牛顿方向方程 $H_kd_k=-g_k$。海塞正定且 $g_k\ne0$ 时，$g_k^\top d_k=-d_k^\top H_kd_k<0$。BFGS 用 $s_k=x_{k+1}-x_k$ 与 $y_k=g_{k+1}-g_k$ 更新曲率近似。L-BFGS 保存有限历史，通过双循环计算近似逆海塞与梯度的乘积。

<details class="kt-derivation" id="unconstrained-descent">
<summary>梯度下降界</summary>

$L$ 光滑性给出 $f(x+d)\le f(x)+g^\top d+\tfrac L2\|d\|^2$。代入 $d=-\eta g$ 得 $f(x-\eta g)\le f(x)-\eta(1-L\eta/2)\|g\|^2$。强凸性进一步把梯度范数与最优误差联系起来，得到线性收敛界。

</details>

## 4. 实现与应用

### 4.1 更新实现

一次更新先在当前点计算梯度，更新动量或曲率历史，再确定步长和新点。测距算例用三项损失之和，梯度步取 $\eta=1/3$ 时和完整牛顿步一样，都从 1 到达 2。

<details class="kt-derivation" id="optimizer-range-step">
<summary>求和与平均损失的更新</summary>

求和损失在 1 处给出 $g=-3,H=3$。梯度步为 $-g/3=1$，牛顿步为 $-g/H=1$。若改用平均损失，$g=-1,H=1$，相同学习率的梯度步缩为 $1/3$，牛顿步仍为 1。这里一步到达最优点依赖于目标恰为正定二次函数。

</details>

<details class="kt-derivation" id="optimization-update-kernels">
<summary>一阶更新核</summary>

输入向量尺寸一致，矩估计初始化为零，AdamW 的步数从一开始。以下核函数由调用方提供梯度与学习率。

```cpp
#include <vector>
void update_SGD(std::vector<double>& theta, const std::vector<double>& grad, double lr) {
    for (std::size_t i = 0; i < theta.size(); ++i) theta[i] -= lr * grad[i];
}
```

```cpp
#include <vector>
#include <cmath>
void update_Momentum(std::vector<double>& theta, const std::vector<double>& grad,
                     std::vector<double>& velocity, double lr, double gamma = 0.9) {
    for (std::size_t i = 0; i < theta.size(); ++i) {
        velocity[i] = gamma * velocity[i] + lr * grad[i];
        theta[i] -= velocity[i];
    }
}
```

```cpp
#include <vector>
#include <cmath>
void update_RMSProp(std::vector<double>& theta, const std::vector<double>& grad,
                    std::vector<double>& v, double lr, double beta = 0.9, double epsilon = 1e-8) {
    for (std::size_t i = 0; i < theta.size(); ++i) {
        v[i] = beta * v[i] + (1.0 - beta) * grad[i] * grad[i];
        theta[i] -= (lr / (std::sqrt(v[i]) + epsilon)) * grad[i];
    }
}
```

```cpp
#include <vector>
#include <cmath>
void update_AdamW(std::vector<double>& theta, const std::vector<double>& grad,
                  std::vector<double>& m, std::vector<double>& v,
                  int t, double lr, double weight_decay,
                  double beta1 = 0.9, double beta2 = 0.999, double epsilon = 1e-8) {
    for (std::size_t i = 0; i < theta.size(); ++i) {
        m[i] = beta1 * m[i] + (1.0 - beta1) * grad[i];
        v[i] = beta2 * v[i] + (1.0 - beta2) * grad[i] * grad[i];
        double m_hat = m[i] / (1.0 - std::pow(beta1, t));
        double v_hat = v[i] / (1.0 - std::pow(beta2, t));
        theta[i] -= lr * weight_decay * theta[i];
        theta[i] -= lr * m_hat / (std::sqrt(v_hat) + epsilon);
    }
}
```

</details>

<details class="kt-derivation" id="optimization-lbfgs">
<summary>L-BFGS 双循环</summary>

历史按时间顺序存储，保留正曲率样本。返回近似逆海塞与梯度的乘积，搜索方向取其负值。步长由线搜索确定。

```cpp
#include <vector>
#include <cmath>
#include <stdexcept>
double dot_product(const std::vector<double>& a, const std::vector<double>& b) {
    if (a.size() != b.size()) throw std::invalid_argument("dimension mismatch");
    double result = 0;
    for (std::size_t i = 0; i < a.size(); ++i) result += a[i] * b[i];
    return result;
}

std::vector<double> two_loop_recursion(
    std::vector<double> q,
    const std::vector<std::vector<double>>& s_hist,
    const std::vector<std::vector<double>>& y_hist
) {
    if (s_hist.size() != y_hist.size()) throw std::invalid_argument("history mismatch");
    int m = s_hist.size();
    if (m == 0) return q;
    for (int i = 0; i < m; ++i) {
        if (s_hist[i].size() != q.size() || y_hist[i].size() != q.size())
            throw std::invalid_argument("dimension mismatch");
        double curvature = dot_product(y_hist[i], s_hist[i]);
        if (!std::isfinite(curvature) || curvature <= 0)
            throw std::invalid_argument("nonpositive curvature");
    }
    std::vector<double> alpha(m, 0.0), rho(m, 0.0);

    for (int i = m - 1; i >= 0; --i) {
        rho[i] = 1.0 / dot_product(y_hist[i], s_hist[i]);
        alpha[i] = rho[i] * dot_product(s_hist[i], q);
        for (std::size_t j = 0; j < q.size(); ++j) q[j] -= alpha[i] * y_hist[i][j];
    }

    double gamma = dot_product(s_hist.back(), y_hist.back()) / dot_product(y_hist.back(), y_hist.back());
    std::vector<double> r = q;
    for (std::size_t j = 0; j < r.size(); ++j) r[j] *= gamma;

    for (int i = 0; i < m; ++i) {
        double beta = rho[i] * dot_product(y_hist[i], r);
        for (std::size_t j = 0; j < r.size(); ++j) r[j] += s_hist[i][j] * (alpha[i] - beta);
    }
    return r;
}
```

</details>

## 5. 分析与总结

条件数影响不同方向的收敛速度。曲率近似改善尺度，但需要可靠的梯度差。随机梯度、裁剪和正则化都会改变实际更新。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，第 9 章。

[Adam](https://arxiv.org/abs/1412.6980)、[AdamW](https://arxiv.org/abs/1711.05101)。

关联：[数值优化](./05_numerical-optimization.md)。
