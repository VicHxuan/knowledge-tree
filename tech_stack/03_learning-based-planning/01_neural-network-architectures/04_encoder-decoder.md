# 编码器与解码器

## 1. 概述

连续两帧读数从 3 m 降到 2 m。若时间间隔为 0.5 s，平均接近速度就是 2 m/s。控制器既要从历史判断速度，又要决定是否减速。可以让两个任务共用一个编码器，训练时用速度真值检验它保留了哪些信息。

## 2. 基础与定义

### 2.1 网络结构

给定观测 $x$，编码器 $f_\theta$ 产生潜在表示 $z$，解码器 $g_\phi$ 从中预测监督目标 $y$。$\theta,\phi$ 分别为两者的参数

$$
z=f_\theta(x),\qquad \hat y=g_\phi(z).
$$

自编码器取目标 $y=x$。状态重建可取训练期间可获得的真实状态 $s$。潜在变量 $z$ 的维数和目标共同决定需要保留的信息。

### 2.2 历史观测

部分可观测控制中，输入可由历史窗口 $H_t$ 或循环状态提供。令 $o_t$ 为当前观测，$H_t$ 为截至本步的连续观测。参数为 $\psi$ 的策略使用当前观测和潜在表示生成动作 $a_t$

$$
z_t=f_\theta(H_t),\qquad a_t\sim\pi_\psi(\cdot\mid o_t,z_t).
$$

部署时的编码输入必须能从实际传感器与历史记录获得。

## 3. 核心原理

### 3.1 重建损失

历史 $H$ 与同一时刻的状态真值 $s$ 构成训练样本。对样本分布取期望，得到连续状态的重建目标

$$
L_{\rm aux}=\frac12\mathbb E\|g_\phi(f_\theta(H))-s\|^2.
$$

目标可按尺度归一化或使用加权误差。概率预测可使用负对数似然，匹配相应噪声模型。

### 3.2 共享梯度

主任务损失记为 $L_{\rm main}$，联合目标为 $L=L_{\rm main}+\beta L_{\rm aux}$。共享编码器获得

$$
\nabla_\theta L=\nabla_\theta L_{\rm main}+\beta\nabla_\theta L_{\rm aux}.
$$

非负系数 $\beta$ 控制辅助任务的权重。解码器由辅助目标训练。主任务头由主任务目标训练。若某条分支对 $z$ 停止梯度，该分支对编码器的贡献为零。

<details class="kt-derivation" id="encoder-gradient">
<summary>重建梯度传播</summary>

单样本平方损失令 $e=\hat y-s$，有

$$
\nabla_\phi\ell=\left(\frac{\partial g_\phi}{\partial\phi}\right)^\top e,
\qquad
\nabla_\theta\ell=
\left(\frac{\partial f_\theta}{\partial\theta}\right)^\top
\left(\frac{\partial g_\phi}{\partial z}\right)^\top e.
$$

冻结编码器后训练解码器，只改变表示的读取方式。联合训练则同时改变表示本身。

</details>

### 3.3 梯度相互作用

令共享参数上的主任务梯度为 $g_m=\nabla_\theta L_{\rm main}$，辅助梯度为 $g_a=\nabla_\theta L_{\rm aux}$。用学习率 $\eta$ 仅更新共享参数，令 $\Delta\theta=-\eta(g_m+\beta g_a)$。将它代入 $\Delta L_{\rm main}\approx g_m^\top\Delta\theta$ 得

$$
\Delta L_{\rm main}\approx-\eta\left(\|g_m\|^2+\beta g_m^\top g_a\right).
$$

梯度夹角、范数与权重共同决定辅助任务对当前主任务更新的影响。辅助目标应围绕控制相关信息选择，并通过消融实验检验。

<details class="kt-derivation" id="encoder-velocity">
<summary>速度重建与动作梯度</summary>

沿用 3 m 和 2 m 两次读数。取标量表示 $z=\theta(3-2)$，速度头和动作头都直接读出 $z$。用归一化单位，速度目标为 2，动作标签为 0，两项损失均为误差平方的一半。当前 $\theta=1$，两个梯度分别为 $g_a=-1$、$g_m=1$。

若 $\beta=1$，更新量为零。若 $\beta=0.5,\eta=0.1$，则 $\theta$ 更新到 0.95，主损失由 0.5 降至 0.45125，辅助损失升至 0.55125。这里固定两个头以隔离共享梯度，实际网络可以学习不同的读出方式。

</details>

### 3.4 训练与部署

仿真真值可以作为辅助监督目标，实际观测作为编码输入。若动作生成只依赖编码器与策略头，部署可移除解码器。显式状态估计、潜在特征和教师表示蒸馏对应不同的目标与梯度路径。

## 4. 实现与应用

先构造时间对齐的观测历史和目标，前向计算共享表示及各分支损失，再按总损失更新。以下示例以监督动作回归演示共享梯度，策略梯度训练时用对应策略损失替换主任务损失。

代码把每项平方误差在批次和输出分量上一起取平均。对 $d$ 维目标，这等于上述半平方范数的批均值乘 $2/d$。比较主辅梯度时，应把两个头的输出维数也计入尺度。

<details class="kt-derivation" id="encoder-training">
<summary>共享编码器训练实现</summary>

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class EncoderDecoderPolicy(nn.Module):
    def __init__(self, obs_dim, history_len, latent_dim, state_dim, action_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim * history_len, 128),
            nn.ELU(),
            nn.Linear(128, latent_dim),
        )

        self.actor = nn.Sequential(
            nn.Linear(obs_dim + latent_dim, 128),
            nn.ELU(),
            nn.Linear(128, action_dim),
        )

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ELU(),
            nn.Linear(128, state_dim),
        )

    def forward(self, history, obs):
        # history: [B, T, D]
        # obs:     [B, D]

        h = history.flatten(start_dim=1)
        z = self.encoder(h)

        actor_input = torch.cat([obs, z], dim=-1)
        action = self.actor(actor_input)

        state_hat = self.decoder(z)

        return action, state_hat


# 构造示例数据
B, T, D = 32, 10, 9

model = EncoderDecoderPolicy(
    obs_dim=D,
    history_len=T,
    latent_dim=64,
    state_dim=6,
    action_dim=4,
)

history = torch.randn(B, T, D)
obs = torch.randn(B, D)

state_gt = torch.randn(B, 6)
action_target = torch.randn(B, 4)

action, state_hat = model(history, obs)

# 主任务损失：此处使用监督回归演示梯度
loss_policy = F.mse_loss(action, action_target)

# 辅助状态重建损失
loss_aux = F.mse_loss(state_hat, state_gt)

# 联合损失
loss = loss_policy + 1.0 * loss_aux

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

optimizer.zero_grad()
encoder_params = list(model.encoder.parameters())
g_main = torch.autograd.grad(loss_policy, encoder_params, retain_graph=True)
g_aux = torch.autograd.grad(loss_aux, encoder_params, retain_graph=True)
loss.backward()
optimizer.step()
```

</details>

检查各分支梯度、重建误差与主任务指标，并比较联合训练、冻结表示后重建及无辅助目标三种设置。

## 5. 分析与总结

辅助监督的作用由目标信息、共享位置与梯度路径决定。重建精度和控制收益需分别评价，历史窗口长度与噪声模型需保持训练部署一致。

固定环境交互预算，比较无辅助损失、联合训练与重建分支停止向编码器回传梯度三组实验。分别记录首次达到验证阈值的样本量、预算结束时的任务表现和墙钟耗时。若辅助任务使策略更早达标，但最终表现接近，收益就体现在样本效率上。

## 6. 关联与参考

### 6.1 相关方法

| 方法 | 表示学习机制 |
| --- | --- |
| [UNREAL](https://arxiv.org/abs/1611.05397) | 辅助任务训练共享特征 |
| [RMA](https://arxiv.org/abs/2107.04034) | 历史适应模块拟合特权环境表示 |
| [Concurrent Training](https://arxiv.org/abs/2202.05481) | 联合训练状态估计与控制策略 |
| [DWL](https://roboticsproceedings.org/rss20/p058.html) | 去噪世界模型支持人形机器人运动 |
| [Vision-Driven Soccer](https://arxiv.org/abs/2511.03996) | 编码解码结构处理视觉噪声与检测失败 |

这些方法可按输入信息、监督目标、共享参数和部署模块比较。

- [循环神经网络与 LSTM](03_rnn-lstm.md)
- [时序与多模态融合](07_temporal-multimodal-fusion.md)
- [多 Critic](../02_rl-algorithms/01_rl-foundations/05_multi-critic.md)
- [世界模型训练与验证](../03_engineering-practice/04_world-model-training.md)
