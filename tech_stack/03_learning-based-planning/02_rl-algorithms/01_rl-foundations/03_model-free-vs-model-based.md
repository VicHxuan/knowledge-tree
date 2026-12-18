# 有模型与无模型强化学习

## 1. 概述

在仿真器里训练 PPO 和在同一仿真器里比较多条候选动作序列，都用到了动力学计算。区分它们要看算法拿到一次转移以后做了什么。无模型方法直接用经验更新价值或策略。有模型方法利用环境预测模型进行规划、生成训练数据或优化策略。两者的组合取决于模型在决策与学习中的作用，以及环境交互和模型计算的成本。

## 2. 基础与定义

### 2.1 环境模型

环境模型预测给定状态与动作后的状态和奖励，可写为

$$
\hat p_\omega(s',r\mid s,a).
$$

输入 $s,a$ 是当前状态与待评价动作，输出是下一状态 $s^\prime$ 与奖励 $r$ 的联合分布，$\omega$ 表示模型参数。模型可以由已知规律给出，也可以从数据学习。确定性模型可写成 $\hat s'=f_\omega(s,a)$ 与 $\hat r=g_\omega(s,a)$。模型是否由学习得到，是模型来源的区别。算法是否利用它进行预测计算，是有模型与无模型方法的分类依据。

### 2.2 学习对象

| 对象 | 典型输出 | 用途 |
| --- | --- | --- |
| 策略 | 动作或动作分布 | 执行决策 |
| 价值函数 | 期望回报 | 评价状态与动作 |
| 环境模型 | 后继状态、奖励或潜在转移 | 预测动作后果 |

在仿真器中采样训练 PPO 时，仿真器承担交互环境的角色。若算法主动查询预测模型比较候选未来，则形成规划计算。Actor-Critic 结构可用于直接经验学习，也可用于模型生成的轨迹。

## 3. 核心原理

### 3.1 直接经验学习

无模型学习将真实环境或训练仿真器返回的样本直接用于目标构造。例如 [DQN](../02_model-free-rl/01_dqn.md) 用目标网络 $Q_{\bar\phi}$ 对下一状态的动作打分，结合折扣因子 $\gamma$ 构造自举目标

$$
y=r+\gamma b\max_{a'}Q_{\bar\phi}(s',a').
$$

$b$ 是非终止掩码，真正终止时取零，其余取一。沿用[基础篇](01_reinforcement-learning-foundations.md#rl-td-example)中奖励为 2 的记录，假设下一状态的最大动作评分为 4。取 $\gamma=0.9,b=1$，得到 $y=5.6$。这个数用于拟合已执行动作的价值。

### 3.2 模型学习

这条记录还可以提供另一种监督。将状态和动作作为输入，把实际到达的下一状态和 2 分奖励作为标签，就可以学习动作后果。对转移数据集 $\mathcal D$ 中各条记录的对数似然取负平均，得到模型损失

$$
L_M(\omega)=-\mathbb E_{(s,a,r,s')\sim\mathcal D}
[\log\hat p_\omega(s',r\mid s,a)].
$$

确定性预测常使用状态与奖励的回归损失。模型误差由数据覆盖、表示能力和优化共同决定，连续预测还会把误差传播到后续状态。

<details class="kt-derivation" id="model-based-error-propagation">
<summary>多步预测误差传播</summary>

设真实确定性动力学 $f$ 对状态满足 Lipschitz 条件，常数为 $L$。在考虑的状态动作区域内，模型单步误差至多为 $\varepsilon$。记第 $h$ 步误差为 $e_h=\|\hat s_h-s_h\|$。固定动作序列并令两条轨迹从同一起点出发，按[三角不等式与逐步代入](../03_model-based-rl/01_model-based-rl-foundations.md#model-rollout-error)可得

$$
e_{h+1}\leq L e_h+\varepsilon,\qquad e_0=0,
$$

$$
e_H\leq\varepsilon\sum_{j=0}^{H-1}L^j.
$$

当策略随预测状态改变动作时，还需分析闭环转移的敏感度。短时域模型展开、模型集成和真实数据校正分别控制预测范围、估计分歧和数据偏移。

</details>

### 3.3 模型使用方式

| 方式 | 模型参与的计算 | 代表方法 |
| --- | --- | --- |
| 在线规划 | 比较候选动作序列的预测回报 | PETS |
| 合成经验 | 生成转移并训练值函数或策略 | Dyna、MBPO |
| 想象轨迹优化 | 在潜在轨迹上学习 Actor-Critic | Dreamer |
| 搜索与策略学习 | 用预测价值、奖励和潜在转移支持搜索 | MuZero |

例如要比较原动作和另一个候选动作，从同一状态各自向前预测 $H$ 步。第 $t$ 次预测给出本次奖励 $\hat r_{t+1}$ 和下一状态 $\hat s_{t+1}$，窗口后的回报用 $V$ 估计。规划器在候选序列中最大化

$$
\max_{a_{0:H-1}}\mathbb E_{\hat p}\left[
\sum_{t=0}^{H-1}\gamma^t\hat r_{t+1}+\gamma^H V(\hat s_H)\right].
$$

这里的期望覆盖模型预测的随机结果。若只想增加学习样本，[Dyna](../03_model-based-rl/02_dyna.md) 可以把预测的一步结果代回同一个 Q 学习目标。若要训练 Actor，[可微模型](../03_model-based-rl/07_differentiable-policy-optimization.md)还能把回报对动作的导数传回策略。

### 3.4 数据分布与策略更新

同策略与离策略描述行为策略和学习目标的关系。对每个模块，需要同时区分谁采集数据、是否使用了环境模型。

| 方法 | 更新数据 | 数据使用方式 |
| --- | --- | --- |
| PPO | 本轮策略采样 | 直接构造优势与损失 |
| DQN、TD3、SAC | 经验回放 | 直接构造价值目标 |
| MBPO | 真实与模型经验 | 合成短轨迹，再交给离策略学习器 |
| Dreamer | 回放数据训练世界模型，想象轨迹训练行为 | 潜在空间中的预测与策略学习 |

复杂方法需要分别说明模型、价值和策略的训练数据，按各模块判定数据分布。

## 4. 实现与应用

### 4.1 方法选择

选择方法时比较环境交互成本、可用模型精度、决策时延与状态可观测性。交互廉价时可先建立 PPO 或 SAC 基线。模型有可靠短期预测能力时，可验证规划或合成经验带来的收益。

### 4.2 验证流程

1. 在固定交互预算下建立直接经验学习基线。
2. 用独立轨迹检查模型单步与多步误差。
3. 明确模型用于规划、造数据还是梯度传播。
4. 比较真实环境中的回报、交互量和总计算时间。

<details class="kt-derivation" id="model-based-validation">
<summary>模型与策略的分层评估</summary>

模型预测误差与控制表现分别记录。检查训练分布和当前策略访问分布上的误差，并比较不同展开长度。策略可能偏向模型高估的区域，因此验证应覆盖策略实际选择的状态与动作。部署时还需计入在线规划或模型推理的延迟。

</details>

## 5. 分析与总结

有模型方法通过额外预测计算提高真实数据的利用程度，同时引入模型误差与计算开销。无模型方法把优化集中在价值和策略上，性能依赖交互数据与目标估计。二者可在同一训练系统中组合。

## 6. 关联与参考

### 6.1 相关知识

- [强化学习基础](./01_reinforcement-learning-foundations.md)：模型、价值和策略。
- [算法演进](./02_rl-algorithm-evolution.md)：不同模型用途的发展。
- [PPO](../02_model-free-rl/03_ppo.md)、[SAC](../02_model-free-rl/06_sac.md)：直接经验学习的具体目标。
- [Model-Based RL 基础](../03_model-based-rl/01_model-based-rl-foundations.md) 用同一组预测比较短期奖励和长期回报排序。

### 6.2 参考文献

1. OpenAI, [Kinds of RL Algorithms](https://spinningup.openai.com/en/latest/spinningup/rl_intro2.html)：模型、策略与价值的分类。
2. Chua et al., [Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models](https://arxiv.org/abs/1805.12114), 2018。
3. Janner et al., [When to Trust Your Model](https://arxiv.org/abs/1906.08253), 2019。
4. Hafner et al., [Dream to Control](https://arxiv.org/abs/1912.01603), 2019。
