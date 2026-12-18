---
title: "MINCO 规划管线"
description: "以 MINCO 轨迹参数化为核心的经典轨迹优化方法族梳理与实现"
sidebar:
  order: 4
---

## 项目定位

给定起终点状态、中间点和分段时间，MINCO 求出满足这些边界的最小控制能量轨迹。GCOPTER 在外层调整中间点与时间，平衡能量、时长和约束代价。这里用两段轨迹核对从论文方程到代码的系数和梯度。

## 系统与知识关系

### 方法族谱

规划从轨迹表示出发，在约束下联合优化路径点和时长。

<div class="pipeline">
	<span class="node">表示</span><span class="arrow">→</span>
	<span class="node">时间分配</span><span class="arrow">→</span>
	<span class="node">空间优化</span><span class="arrow">→</span>
	<span class="node">跟踪控制</span>
</div>

常用方法的主要差异在于轨迹变量和约束处理。

| 方法 | 轨迹表示 | 特点 |
| --- | --- | --- |
| Minimum Snap | 分段多项式 | 以高阶导数代价构造平滑轨迹 |
| Fast-Planner | B 样条 | 动力学搜索与梯度轨迹优化 |
| EGO-Planner | B 样条 | 免 ESDF 的局部优化 |
| GCOPTER | MINCO | 联合优化空间与时间，结合几何及动力学约束 |

相关推导见[轨迹表示与参数化](/knowledge-tree/classical-planning-control/trajectory-optimization/trajectory-representation-parameterization/)、[微分平坦与 Minimum Snap](/knowledge-tree/classical-planning-control/trajectory-optimization/differential-flatness-minimum-snap/)、[GCOPTER-MINCO 框架](/knowledge-tree/classical-planning-control/trajectory-optimization/gcopter-minco/)。[MINCO 参数化专题](/knowledge-tree/classical-planning-control/trajectory-optimization/minco-parameterization/)集中说明方程与梯度。

### 与学习式路线的关系

MINCO 既可以直接生成用于比较的基准轨迹，也可以为学习选择器提供候选。

比较规划器时固定场景、动力学约束和计算预算，记录可行率、轨迹代价与求解时间。
若由网络给出中间点和时长，则保持轨迹解码器一致，单独评价 [RL 轨迹选择器](/knowledge-tree/projects/rl-trajectory-selector/) 的排序质量。

两条路线的完整对比在[学习式轨迹规划总览](/knowledge-tree/learning-based-planning/learning-based-trajectory-planning/)中展开。

## 实践入口

从[轨迹表示](/knowledge-tree/classical-planning-control/trajectory-optimization/trajectory-representation-parameterization/)进入，再读[GCOPTER-MINCO](/knowledge-tree/classical-planning-control/trajectory-optimization/gcopter-minco/)。实现和示例依据 [GCOPTER 官方仓库](https://github.com/ZJU-FAST-Lab/GCOPTER)与 [Fast-Planner 官方仓库](https://github.com/HKUST-Aerial-Robotics/Fast-Planner)。

### 论文变量与实现接口

以 [MINCO 源码](https://github.com/ZJU-FAST-Lab/GCOPTER/blob/main/gcopter/include/gcopter/minco.hpp) 的 `MINCO_S3NU` 为例，三维最小 jerk 轨迹的每段有六行系数，三列分别对应三个坐标轴。

| 计算量 | 对应接口 | 核对内容 |
|---|---|---|
| 首尾状态与段数 | `setConditions` | 两个三列矩阵依次存位置、速度和加速度 |
| 中间点与时间 | `setParameters` | $M-1$ 个内部位置，$M$ 个正时长 |
| 能量与偏导 | `getEnergy`、`getEnergyPartialGradByCoeffs`、`getEnergyPartialGradByTimes` | 固定另一组变量计算偏导 |
| 总导数 | `propogateGrad` | 沿系数方程把梯度传回中间点与段时间 |
| 外层迭代 | [`costFunctional`](https://github.com/ZJU-FAST-Lab/GCOPTER/blob/main/gcopter/include/gcopter/gcopter.hpp) | 加入约束、时间成本和变量变换 |

## 进展与证据

### 两段轨迹的数值验证

设一维轨迹从 0 米到 2 米，首尾速度和加速度均为零。取分段数 $M=2$，两段时长 $T_1,T_2$ 初值均为 1 秒，中间位置为 $q$。按[连接条件](/knowledge-tree/classical-planning-control/trajectory-optimization/minco-parameterization/)求解 12 个系数，积分两段 jerk 的平方得到能量 $J$。

| $q$ | $J$ | $dJ/dq$ | $dJ/dT_1$ | $dJ/dT_2$ |
|---:|---:|---:|---:|---:|
| 1.0 | 90.0 | 0 | −225 | −225 |
| 0.8 | 115.6 | −256 | −49 | −529 |

表中梯度来自步长 $10^{-5}$ 的中心差分，每次扰动后重新求解全部系数，结果按表中精度取整。中间点偏向起点后，第二段需要在相同时长内覆盖更远距离。此时增加第二段时间，能量下降得更快。

<details class="kt-derivation" id="minco-time-check">
<summary>对称轨迹的时间梯度</summary>

取 $q=1$。两段同时拉长到原来的 $\lambda$ 倍，空间路径保持不变。位置对时间求三次导数，jerk 变为原来的 $\lambda^{-3}$ 倍。平方后积分，时间区间又多出 $\lambda$ 倍，因此缩放后的能量是 $J(\lambda)=90\lambda^{-5}$。

在 $\lambda=1$ 处求导得 $-450$。由于两个原始时长都是 1 秒，沿同时伸长方向的导数等于两个时间偏导数之和。由对称性，各为 $-225$，与首行差分一致。

</details>

这组数据验证内层方程和能量变化。加入走廊与时间成本后，可按相同方式逐项检查外层目标的梯度。
