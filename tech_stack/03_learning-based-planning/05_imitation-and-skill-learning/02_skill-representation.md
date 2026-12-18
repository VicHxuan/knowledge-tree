# 运动技能表示与迁移

## 1. 概述

[运动跟踪策略](01_imitation-learning.md#kt-section-3)可以根据未来几帧的参考姿态生成关节指令。换成“向前走，再向左转”这样的任务时，输入只剩期望速度和方向。**技能表示把这两种输入接到同一个运动控制器上。** 参考片段告诉控制器怎样走，下游任务决定此刻调用哪种运动。

## 2. 基础与定义

### 2.1 运动数据与技能

| 环节 | 输入 | 输出 |
|---|---|---|
| 运动数据 | 动作捕捉或运动记录 | 与机器人对应的参考片段 |
| 运动模仿 | 自身观测、参考片段 | 能在环境中完成跟踪的策略 |
| 技能表示 | 参考片段或专家轨迹 | 技能变量与共享控制器 |
| 下游控制 | 任务指令、当前观测 | 满足任务目标的技能选择 |

参考片段包含未来的姿态和步态相位，速度指令通常只约束平均运动效果。若部署时只能拿到指令，就需要另一个入口来产生控制器能使用的技能变量。分阶段训练可以先学会跟踪，再冻结控制器训练任务接口。联合训练则让多个接口在同一轮中共享控制器。

### 2.2 技能变量与控制器

记 $o_t$ 为机器人自身观测，$g_t$ 为参考运动片段，$c_t$ 为下游指令。参考编码器 $E_\phi$ 和任务编码器 $U_\omega$ 分别产生技能变量，解码器 $D_\theta$ 结合技能与当前观测生成动作。

$$
z_t^{\mathrm{ref}}=E_\phi(g_t),\qquad
z_t^{\mathrm{task}}=U_\omega(o_t,c_t),\qquad
a_t=D_\theta(o_t,z_t).
$$

跟踪参考时使用 $z_t^{\mathrm{ref}}$，执行指令时使用 $z_t^{\mathrm{task}}$。同一个行走技能在身体前倾和后仰时需要不同的关节指令，当前观测为解码器提供这种反馈。

## 3. 核心原理

### 3.1 策略蒸馏

让多个专家分别执行起步、直行和转弯，记录每一步的自身观测 $o_t$、对应参考片段 $g_t$ 和专家动作 $a_t^E$。把各专家的样本合在一起，最小化共享策略的动作误差。

$$
L_{\mathrm{act}}(\phi,\theta)=
\mathbb E\big[\|D_\theta(o_t,E_\phi(g_t))-a_t^E\|^2\big].
$$

期望按采集到的专家样本分布计算，专家动作作为固定标签。动作误差同时更新解码器和参考编码器。蒸馏描述多个专家的能力如何转到一个学生策略中。使用固定的专家轨迹训练属于行为克隆，若让学生执行并反复向专家查询新标签，则采用 DAgger。

### 3.2 变分技能表示

在相同速度指令下，机器人可以迈大步，也可以加快步频。变分自编码器 VAE 用一个分布描述参考片段对应的技能。将确定性的 $E_\phi$ 扩展为输出分布参数的网络，允许它同时读取当前姿态。编码器给出近似后验 $q_\phi(z\mid g_t,o_t)$，解码器给出动作分布 $p_\theta(a\mid o_t,z)$。

以一个带标签的时刻为例，设 $p_0(z)$ 为技能先验。带 KL 正则的训练目标为

$$
L_{\mathrm{skill}}=
-\mathbb E_{z\sim q_\phi}\log p_\theta(a_t^E\mid o_t,z)
+\beta D_{\mathrm{KL}}(q_\phi\Vert p_0).
$$

第一项保留复现动作所需的信息。第二项是后验相对于先验的 KL 散度，限制各个后验偏离先验的程度，$\beta$ 控制这一约束的强度。训练结束后，下游策略可以直接生成技能变量。

<details class="kt-derivation" id="skill-variational-bound">
<summary>动作似然与变分下界</summary>

对给定的 $o_t,g_t,a_t^E$，将近似后验简记为 $q$，假设它覆盖积分所需的技能取值。对先验下的动作似然引入重要性权重，用对数的凹性得

$$
\begin{aligned}
\log p_\theta(a_t^E\mid o_t)
&=\log\mathbb E_{z\sim q}\left[
\frac{p_\theta(a_t^E\mid o_t,z)p_0(z)}{q(z)}\right]\\
&\ge \mathbb E_q\log p_\theta(a_t^E\mid o_t,z)-D_{\rm KL}(q\Vert p_0).
\end{aligned}
$$

其中 $D_{\rm KL}(q\Vert p_0)=\mathbb E_q[\log q(z)-\log p_0(z)]$。右侧取负号对应 $\beta=1$ 时的损失，改变 $\beta$ 就改变了两项的相对权重。

</details>

<details class="kt-derivation" id="skill-reparameterization">
<summary>技能采样与编码器梯度</summary>

设后验为对角高斯分布。编码器输出均值 $\mu_\phi$ 和正的标准差 $\sigma_\phi$，从标准正态分布抽取 $\epsilon$，令

$$
z=\mu_\phi+\sigma_\phi\odot\epsilon .
$$

记单次采样的动作损失为 $\ell(z)=-\log p_\theta(a_t^E\mid o_t,z)$。固定噪声后，动作误差通过解码器对技能变量的导数传回编码器。

$$
\nabla_\phi\ell=
\left(\frac{\partial\mu_\phi}{\partial\phi}\right)^\top\nabla_z\ell
+\left(\frac{\partial\sigma_\phi}{\partial\phi}\right)^\top
  (\epsilon\odot\nabla_z\ell).
$$

再加上 KL 项对编码器参数的梯度，就得到该样本的编码器更新信号。

</details>

### 3.3 下游迁移

从参考运动可以提取期望速度，也可以直接向机器人下达新的速度指令。两种数据对应不同的优化目标。

| 训练信号 | 给定信息 | 优化方向 |
|---|---|---|
| 参考蒸馏 | 从参考运动提取的指令，以及完整参考运动 | 让简化指令产生接近参考的行为 |
| 任务奖励 | 任务指令和环境返回的运动结果 | 提高速度跟踪等任务的累计回报 |

固定解码器训练任务编码器时，任务编码器仍可通过解码器接收梯度。固定的是 $\theta$，对技能输入的导数 $\partial D_\theta/\partial z_t$ 仍参与计算。设可微损失 $L$ 经当前动作传回，则该路径对 $\omega$ 的梯度贡献为

$$
\left(\frac{\partial U_\omega}{\partial\omega}\right)^\top
\left(\frac{\partial D_\theta}{\partial z_t}\right)^\top
\nabla_{a_t}L.
$$

例如同一观测下，参考分支给出动作 0.8，任务分支只给出 0.4。让任务编码器缩小这一差距时，解码器本身可以保持原样。

<details class="kt-derivation" id="skill-interface-transfer">
<summary>指令接口的单步迁移</summary>

用标量模型检验梯度。固定观测，令 $D(o,z)=2z$，参考技能为 0.4，任务技能为 $U_\omega(o,c)=\omega c$。取归一化指令 $c=1$、初值 $\omega=0.2$。对应动作分别为 0.8 和 0.4。

固定参考动作，令 $L=(2\omega c-0.8)^2/2$。梯度为 $(0.4-0.8)\times2\times1=-0.8$。用学习率 0.1 更新，$\omega$ 变为 0.28，任务动作变为 0.56，损失由 0.08 降到 0.0288。若把解码器输出从计算图中断开，这条更新路径就消失了。

</details>

[SuperMimic 附录 B](https://arxiv.org/pdf/2610.28480#page=14)将这种梯度分工用于联合训练。运动跟踪目标更新共享解码器，下游回报通过解码器更新对应的任务编码器。速度接口还可以利用参考运动上的技能对齐损失。

### 3.4 技能组合

从直行切换到转弯，需要选择何时换步以及怎样调整支撑姿态。另一种表示方法是直接学习一段状态与动作的联合分布。BeyondMimic 用扩散模型生成这样的片段，再通过分类器引导扩散 CGD 把任务目标加入采样过程。

记候选片段为 $\tau$，指令对应的代价为 $C(\tau,c)$。由贝叶斯公式，$\nabla_\tau\log p(\tau\mid c)=\nabla_\tau\log p(\tau)+\nabla_\tau\log p(c\mid\tau)$。若条件似然关于 $\tau$ 与 $\exp[-C(\tau,c)]$ 成正比，引导项就是 $-\nabla_\tau C(\tau,c)$。例如，转弯指令可以通过片段末端的朝向误差引导采样。这里调整的是生成中的运动片段，模型参数保持固定。[BeyondMimic 式 7](https://arxiv.org/html/2508.08241v1#S4)采用的是各时刻平面速度与摇杆指令之间的平方误差。

## 4. 实现与应用

以速度指令控制为例，依次验证三项能力。

1. **参考复现。** 输入留出的直行与转弯片段，记录关节误差和跟踪完成率，检验共享控制器保留了多少专家能力。
2. **指令迁移。** 在相同初态下，用原参考片段和从中提取的速度指令分别驱动控制器。比较两者的速度误差，测量更换输入接口带来的影响。
3. **技能切换。** 在不同步态相位下切换速度和方向，分别记录恢复到指定速度所需时间、动作突变和跌倒率。

## 5. 分析与总结

若参考复现已经失准，先检查示范覆盖和技能表示的容量。若参考复现稳定而指令跟踪误差大，检查任务编码器能否产生解码器熟悉的技能。若两种稳态技能都能完成，误差集中在切换时刻，则应单独检查过渡片段和切换时的姿态分布。

## 6. 关联与参考

- 数据采集见[模仿学习](01_imitation-learning.md)，网络结构见[编码器与解码器](../01_neural-network-architectures/04_encoder-decoder.md)，共享世界模型见 [SuperMimic](../02_rl-algorithms/03_model-based-rl/10_supermimic.md)。
- Merel 等的 [NPMP](https://arxiv.org/abs/1811.11711) 将多专家行为压缩到共享运动技能空间。变分目标与重参数化见 [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)。
- [BeyondMimic 第四节](https://arxiv.org/html/2508.08241v1#S4)给出状态与动作联合生成及任务引导。[SuperMimic 附录 B](https://arxiv.org/pdf/2610.28480#page=14)给出多种指令接口与解码器的更新规则。
