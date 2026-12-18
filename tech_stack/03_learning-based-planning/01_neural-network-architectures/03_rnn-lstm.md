# 循环神经网络与 LSTM

## 1. 概述

机器人在回合开始时收到一次跳跃指令，下一帧只有姿态读数。若把每帧独立送给网络，指令就丢失了。循环网络让后一帧继承前一帧的状态，LSTM 还能学习何时保留或覆盖其中的内容。

## 2. 基础与定义

### 2.1 循环状态

第 $t$ 步读取当前输入 $x_t$ 和上一时刻的隐状态 $h_{t-1}$。在每个新回合令 $h_0=0$，各时刻共用权重 $W_x,W_h$、偏置 $b$ 和输出头 $g$，标准 RNN 更新为

$$
h_t=\tanh(W_xx_t+W_hh_{t-1}+b),\qquad \hat y_t=g(h_t).
$$

$h_t$ 是历史输入的学习表示，其容量由状态维数与训练目标决定。

### 2.2 时序目标

逐步监督使用 $L=\sum_{t=1}^Tm_t\ell(\hat y_t,y_t)$，其中 $T$ 是序列长度，$y_t$ 是目标，$m_t$ 标记有效时间步。序列分类可仅监督最后有效状态。

## 3. 核心原理

### 3.1 时间反向传播

末帧损失要改变第一帧对指令的编码，梯度必须穿过中间每一步。由 $\tanh'(z)=1-\tanh^2(z)$ 得到相邻隐状态的局部雅可比

$$
J_t=\frac{\partial h_t}{\partial h_{t-1}}
=\operatorname{diag}(1-h_t^2)W_h.
$$

从 $t$ 回到 $t-2$ 时，列梯度先左乘 $J_t^\top$，再左乘 $J_{t-1}^\top$。跨越更多步时，激活饱和与矩阵方向共同影响梯度衰减或增长。

<details class="kt-derivation" id="rnn-bptt">
<summary>时序梯度递推</summary>

令 $b_t^{\rm grad}=\nabla_{h_t}L$ 表示包含未来时刻影响的总梯度，$r_t$ 为当前输出损失对 $h_t$ 的局部梯度，则

$$
b_T^{\rm grad}=r_T,\qquad b_t^{\rm grad}=r_t+J_{t+1}^\top b_{t+1}^{\rm grad}.
$$

参数在各时间步共享，故参数梯度为所有展开节点贡献之和。截断反向传播在片段边界停止这一梯度递推，但可继续传递隐状态的数值。

</details>

### 3.2 LSTM 门控

用当前输入与上一步隐状态计算输入门 $i_t$、遗忘门 $f_t$、输出门 $o_t$ 与候选状态 $g_t$。合并后的仿射输出切成四段，三个门用 Sigmoid 函数 $\sigma$ 映射到 0 与 1 之间

$$
\begin{bmatrix}i_t\\f_t\\g_t\\o_t\end{bmatrix}
=\begin{bmatrix}\sigma\\\sigma\\\tanh\\\sigma\end{bmatrix}
\left(W\begin{bmatrix}x_t\\h_{t-1}\end{bmatrix}+b\right).
$$

在初始细胞状态 $c_0=0$ 下，遗忘门决定保留多少旧内容，输入门控制写入量，输出门选择提供给下游的部分。$\odot$ 表示逐元素乘法

$$
c_t=f_t\odot c_{t-1}+i_t\odot g_t,\qquad
h_t=o_t\odot\tanh(c_t).
$$

### 3.3 记忆梯度

固定当前门值时，细胞状态直接路径的导数为 $\operatorname{diag}(f_t)$。遗忘门接近 1 时有利于保持梯度。完整导数还包含门值通过 $h_{t-1}$ 的依赖。

<details class="kt-derivation" id="lstm-memory">
<summary>细胞状态直接路径</summary>

沿直接细胞通路展开，$c_t$ 中历史 $c_{t-k}$ 的系数为

$$
\prod_{j=t-k+1}^t f_j
$$

的逐元素乘积。因此加法结构提供独立的信息通路，而长期保持仍依赖门值。梯度裁剪控制爆炸，训练窗口长度影响可学习的时序依赖。

</details>

## 4. 实现与应用

训练按序列组织批次，保留有效时间步掩码。在线推理逐步传递状态，回合边界复位状态。填充序列应取最后有效状态或使用打包序列。

用一个细胞分量跟踪开头的指令。首步写入 0.4，后两步没有新内容写入，遗忘门保持 0.9，则第三步还能保留 0.324。若把三帧分三次调用并每次清空状态，第三步就读不到这条指令。

<details class="kt-derivation" id="lstm-instruction">
<summary>指令记忆与反向梯度</summary>

取 $i_1=0.5,g_1=0.8$，故 $c_1=0.4$。令 $g_2=g_3=0$、$f_2=f_3=0.9$，得到 $c_2=0.36,c_3=0.324$。若 $o_3=0.5$，则 $h_3=0.5\tanh(0.324)\approx0.157$。

固定各门和候选状态，直接路径的导数为 $\partial c_3/\partial c_1=0.9^2=0.81$。若在第二步之后截断反向传播，第三步仍使用数值 0.36，但该段损失沿此路径到第一步的梯度被切断。

</details>

以下示例使用等长序列并返回末步隐状态。每次调用从零状态开始。流式部署需将初始与最终状态显式加入接口。C++ 示例展示前向计算。

<details class="kt-derivation" id="implementation-0">
<summary>PyTorch RNN</summary>

```python
import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super(SimpleRNN, self).__init__()
        self.hidden_dim = hidden_dim
        self.rnn = nn.RNN(input_dim, hidden_dim, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (batch_size, seq_len, input_dim)
        out, h_n = self.rnn(x)
        # 返回最后一个时间步的隐状态
        return h_n.squeeze(0)
```

</details>

<details class="kt-derivation" id="implementation-1">
<summary>C++ RNN</summary>

```cpp
#include <vector>
#include <cmath>
#include <cstdlib>

class RNN {
private:
    int hidden_dim;
    std::vector<std::vector<double>> W_ih, W_hh;
    std::vector<double> b_h;

    std::vector<double> linear_add(const std::vector<double>& x, const std::vector<std::vector<double>>& W_i,
                                   const std::vector<double>& h, const std::vector<std::vector<double>>& W_h,
                                   const std::vector<double>& b) const {
        std::vector<double> out(hidden_dim, 0.0);
        for (int i = 0; i < hidden_dim; ++i) {
            out[i] = b[i];
            for (size_t j = 0; j < x.size(); ++j) out[i] += W_i[i][j] * x[j];
            for (size_t j = 0; j < h.size(); ++j) out[i] += W_h[i][j] * h[j];
            out[i] = std::tanh(out[i]);
        }
        return out;
    }

public:
    RNN(int in_dim, int h_dim) : hidden_dim(h_dim) {
        W_ih.assign(h_dim, std::vector<double>(in_dim, 0.1));
        W_hh.assign(h_dim, std::vector<double>(h_dim, 0.1));
        b_h.assign(h_dim, 0.0);
    }

    // x shape: [seq_len][input_dim]
    std::vector<double> forward(const std::vector<std::vector<double>>& x) const {
        std::vector<double> h(hidden_dim, 0.0);
        for (const auto& x_t : x) {
            h = linear_add(x_t, W_ih, h, W_hh, b_h);
        }
        return h;
    }
};
```

</details>

<details class="kt-derivation" id="implementation-2">
<summary>Eigen RNN</summary>

```cpp
#include <vector>
#include <Eigen/Dense>

class RNNEigen {
private:
    int hidden_dim;
    Eigen::MatrixXf W_ih, W_hh;
    Eigen::VectorXf b_h;

public:
    RNNEigen(int in_dim, int h_dim) : hidden_dim(h_dim) {
        W_ih = Eigen::MatrixXf::Random(h_dim, in_dim);
        W_hh = Eigen::MatrixXf::Random(h_dim, h_dim);
        b_h = Eigen::VectorXf::Zero(h_dim);
    }

    Eigen::VectorXf forward(const std::vector<Eigen::VectorXf>& x) const {
        Eigen::VectorXf h = Eigen::VectorXf::Zero(hidden_dim);
        for (const auto& x_t : x) {
            h = (W_ih * x_t + W_hh * h + b_h).array().tanh().matrix();
        }
        return h;
    }
};
```

</details>

<details class="kt-derivation" id="implementation-3">
<summary>PyTorch LSTM</summary>

```python
import torch
import torch.nn as nn

class SimpleLSTM(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super(SimpleLSTM, self).__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=1, batch_first=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 返回输出特征序列与最终状态 (h_n, c_n)
        out, (h_n, c_n) = self.lstm(x)
        return h_n.squeeze(0)
```

</details>

<details class="kt-derivation" id="implementation-4">
<summary>C++ LSTM</summary>

```cpp
#include <vector>
#include <cmath>
#include <cstdlib>

class LSTM {
private:
    int hidden_dim;
    // 将四个门的权重合并，提升计算效率 (i, f, g, o)
    std::vector<std::vector<double>> W_ih, W_hh;
    std::vector<double> b_h;

    double sigmoid(double x) const { return 1.0 / (1.0 + std::exp(-x)); }

public:
    LSTM(int in_dim, int h_dim) : hidden_dim(h_dim) {
        W_ih.assign(4 * h_dim, std::vector<double>(in_dim, 0.1));
        W_hh.assign(4 * h_dim, std::vector<double>(h_dim, 0.1));
        b_h.assign(4 * h_dim, 0.0);
    }

    std::vector<double> forward(const std::vector<std::vector<double>>& x) const {
        std::vector<double> h(hidden_dim, 0.0);
        std::vector<double> c(hidden_dim, 0.0);

        for (const auto& x_t : x) {
            std::vector<double> gates(4 * hidden_dim, 0.0);
            for (int i = 0; i < 4 * hidden_dim; ++i) {
                gates[i] = b_h[i];
                for (size_t j = 0; j < x_t.size(); ++j) gates[i] += W_ih[i][j] * x_t[j];
                for (size_t j = 0; j < h.size(); ++j) gates[i] += W_hh[i][j] * h[j];
            }

            for (int j = 0; j < hidden_dim; ++j) {
                double i_t = sigmoid(gates[j]);
                double f_t = sigmoid(gates[hidden_dim + j]);
                double g_t = std::tanh(gates[2 * hidden_dim + j]);
                double o_t = sigmoid(gates[3 * hidden_dim + j]);

                c[j] = f_t * c[j] + i_t * g_t;
                h[j] = o_t * std::tanh(c[j]);
            }
        }
        return h;
    }
};
```

</details>

<details class="kt-derivation" id="implementation-5">
<summary>Eigen LSTM</summary>

```cpp
#include <vector>
#include <Eigen/Dense>

class LSTMEigen {
private:
    int hidden_dim;
    Eigen::MatrixXf W_ih, W_hh;
    Eigen::VectorXf b_h;

    inline Eigen::VectorXf sigmoid(const Eigen::VectorXf& x) const {
        return 1.0f / (1.0f + (-x.array()).exp());
    }

public:
    LSTMEigen(int in_dim, int h_dim) : hidden_dim(h_dim) {
        W_ih = Eigen::MatrixXf::Random(4 * h_dim, in_dim);
        W_hh = Eigen::MatrixXf::Random(4 * h_dim, h_dim);
        b_h = Eigen::VectorXf::Zero(4 * h_dim);
    }

    Eigen::VectorXf forward(const std::vector<Eigen::VectorXf>& x) const {
        Eigen::VectorXf h = Eigen::VectorXf::Zero(hidden_dim);
        Eigen::VectorXf c = Eigen::VectorXf::Zero(hidden_dim);

        for (const auto& x_t : x) {
            Eigen::VectorXf gates = W_ih * x_t + W_hh * h + b_h;

            Eigen::VectorXf i_t = sigmoid(gates.segment(0, hidden_dim));
            Eigen::VectorXf f_t = sigmoid(gates.segment(hidden_dim, hidden_dim));
            Eigen::VectorXf g_t = gates.segment(2 * hidden_dim, hidden_dim).array().tanh().matrix();
            Eigen::VectorXf o_t = sigmoid(gates.segment(3 * hidden_dim, hidden_dim));

            c = f_t.cwiseProduct(c) + i_t.cwiseProduct(g_t);
            h = o_t.cwiseProduct(c.array().tanh().matrix());
        }
        return h;
    }
};
```

</details>

## 5. 分析与总结

RNN 与 LSTM 用固定大小状态处理增长的历史，适合在线估计与部分可观测控制。状态复位、截断边界和训练部署一致性与网络结构同样影响效果。

## 6. 关联与参考

- [Hochreiter 与 Schmidhuber：Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf)
- [PyTorch：LSTM](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html)
- [时序与多模态融合](07_temporal-multimodal-fusion.md)
