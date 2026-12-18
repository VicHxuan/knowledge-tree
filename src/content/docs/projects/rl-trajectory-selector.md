---
title: "RL 轨迹选择器"
description: "在固定候选集上学习轨迹选择，分析评分融合、策略熵与执行误差"
sidebar:
  order: 3
---

## 项目定位

[YOPO](/knowledge-tree/projects/yopo/)给出一组候选和初始评分。选择器结合环境、历史与候选特征，对当前有效轨迹重新排序。研究目标是确定学习评分在哪些场景改善了选择，以及改善能否延续到实际跟踪。

## 系统与知识关系

### 技术栈

Isaac Sim 提供并行环境，skrl 2.1.0 组织 [PPO 采样与更新](/knowledge-tree/learning-based-planning/engineering-practice/ppo-walkthrough/)。每步保存观测、候选集合、有效掩码、选择编号和旧策略对数概率。训练阶段通过[多卡训练](/knowledge-tree/engineering-tools/ppo-in-multi-gpu/multi-gpu-training-deployment-guide/)扩展采样，使用 TensorBoard 对照策略与任务指标。

一套仿真配置将 15 条当前候选与 15 条历史候选放入同一集合。历史轨迹保留中间点、终点和分段时长，按当前边界重建。存在掩码决定哪些槽位参与特征交互，可执行掩码决定哪些候选进入动作分布。

### 工程要点

设原生成器的非负评分为 $s_i$，转换后 $S_i=s_i/(1+s_i)$。Actor 为每条候选输出分数 $Q_i$，同时为本次决策输出一个共享权重 $\alpha\in[0,1]$。两个分支都取高分优先。融合分数与选择概率为

$$
l_i=(1-\alpha)S_i+\alpha Q_i,\qquad
p_i=\frac{\exp(l_i/T)}{\sum_{j\in\mathcal V}\exp(l_j/T)}.
$$

上式适用于非空有效集合 $\mathcal V$ 内的候选，集合外概率为零。$T>0$ 是温度。$\alpha$ 越接近 1，融合越偏向学习分数。两个分支的分数跨度也会改变排序，比较融合权重时一并记录各分支的分数标准差和首选一致率。

<details class="kt-derivation" id="selector-two-scores">
<summary>两条候选的选择概率</summary>

取两条有效轨迹，原始评分为 3 和 1，压缩后分别为 $0.75$ 和 $0.50$。学习分支给出的分数为 $0.2$ 和 $0.8$。两条轨迹各有一个分支偏好它。

在 $\alpha=0.5$ 时，两条融合分数为 $0.475$ 和 $0.65$。取 $T=0.25$，第二条的选择概率为

$$
p_2=\frac{1}{1+\exp((0.475-0.65)/0.25)}\approx0.668.
$$

取最大分数时选第二条，按概率采样时第一条仍有约三分之一的机会。要核验选择结果，需同时保存融合分数和本次采用的选取方式。

</details>

## 实践入口

### 候选与选择的误差分解

冻结生成器，在同一批观测上分别使用原始评分、学习评分、融合评分和参考代价排序。先看集合里是否存在平滑可行的候选，再算[选择遗憾](/knowledge-tree/learning-based-planning/learning-based-trajectory-planning/trajectory-candidate-selection/)。用同一条选中轨迹重放交接，单独统计边界速度与加速度跳变。

### 策略熵与融合权重

有效候选数 $K>1$ 时，可用归一化熵 $-\sum_i p_i\log p_i/\log K$ 比较概率的分散程度。只有一条候选时记录为强制选择，空集触发制动，并区分无候选和全部被筛除。

按候选数、场景和温度分组，将熵与选择遗憾放到同一张表中。低熵组若仍经常选错，概率集中就不足以支持增加学习分支权重。若高熵组有多条代价接近的候选，先检查它们的几何重复率。

## 进展与证据

训练记录中出现过熵先降后升、融合权重接近 1 的现象。用熵调整 $\alpha$ 仍是待验证的策略。可比较固定权重、学习权重和按熵调节三组，固定场景与评估预算，报告成功率、选择遗憾和交接残差。训练时采样与评估时取最高分的结果分开统计。

将选择编号、奖励分项和状态接入 [Reward-Shaper](/knowledge-tree/projects/reward-shaper/) 后，可逐步回查选轨对应的奖励。要区分规划与执行造成的卡顿，按 [ROS 录包重放](/knowledge-tree/engineering-tools/px4-ros/ros1/) 核对参考时刻与控制曲线。
