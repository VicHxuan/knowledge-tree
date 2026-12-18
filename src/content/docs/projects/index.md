---
title: "研究项目"
description: "从轨迹生成、候选选择到奖励分析的四项实践"
sidebar:
  order: 1
---

[MINCO 规划管线](/knowledge-tree/projects/minco-planning-pipeline/)与 [YOPO](/knowledge-tree/projects/yopo/)分别从数值优化和网络预测出发生成轨迹。两条路线都需要检验轨迹边界、连续性和计算时间。

[RL 轨迹选择器](/knowledge-tree/projects/rl-trajectory-selector/)在已有候选中学习决策。[Reward-Shaper](/knowledge-tree/projects/reward-shaper/)将训练使用的奖励拆回每一步，帮助判断评分与任务目标是否一致。

| 研究问题 | 实践入口 |
|---|---|
| 空间点与时间怎样决定一条曲线 | [MINCO 的两段轨迹算例](/knowledge-tree/projects/minco-planning-pipeline/) |
| 视场变化如何影响候选覆盖 | [YOPO 的多视角实验](/knowledge-tree/projects/yopo/) |
| 平滑性损失产生在哪个环节 | [选择器的对照实验](/knowledge-tree/projects/rl-trajectory-selector/) |
| 奖励差异集中在哪个时刻 | [单摆轨迹重算](/knowledge-tree/projects/reward-shaper/) |
