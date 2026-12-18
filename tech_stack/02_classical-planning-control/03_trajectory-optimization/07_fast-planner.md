# Fast-Planner

## 1. 概述

[动力学搜索](../02_path-search/04_kinodynamic-search.md)找到了一串可绕过墙角的加速度基元，但相邻基元切换时加速度可能突变。Fast-Planner 先把这些运动拟合成 B 样条，再调整控制点和节点时间，使转弯更平滑，同时检查曲线是否切进墙角。

## 2. 基础与定义

### 2.1 规划输入与输出

输入为状态估计、局部地图和目标状态，输出为带时间参数的轨迹。典型前端使用位置与速度状态，控制量为加速度。后端使用 B 样条控制点。

### 2.2 轨迹目标

把各控制点堆成 $Q$，暂时固定节点时间。曲线的弯折、离障碍太近和运动过快三类问题分别给出一项损失，用非负权重 $\lambda_s,\lambda_c,\lambda_d$ 调节相对代价。

$$
J(Q)=\lambda_sJ_s(Q)+\lambda_cJ_c(Q)+\lambda_dJ_d(Q),
$$

其中 $J_s$ 可用相邻控制点的高阶差分度量平滑度，$J_c$ 惩罚净距不足，$J_d$ 惩罚速度和加速度超限。

## 3. 核心原理

### 3.1 动力学搜索

前端扩展满足积分模型的运动基元，并对整段基元检查碰撞。状态代价与可达目标的启发式共同决定搜索顺序，沿搜索结果等时采样，连同起终点导数构建 [B 样条拟合方程](03_bezier-bspline.md#uniform-spline-fit)。解出的控制点是优化初值。拟合会改变路径，原基元的碰撞检查无法直接覆盖新曲线。

### 3.2 距离场优化

从[局部 ESDF](../01_perception-slam/04_occupancy-grid-esdf.md#kt-section-3)查询位置 $p$ 的距离 $d(p)$ 与梯度。设安全裕量为 $d_s$，用 $p_j(Q)$ 表示第 $j$ 个查询位置。原方法对控制点查询，下面把它写成也适用于曲线采样点的形式。

$$
J_c=\sum_j\max(0,d_s-d(p_j))^2.
$$

当 $d(p_j)<d_s$ 时，先对距离缺口的平方求导，再乘位置对控制点的雅可比，得到

$$
\nabla_QJ_{c,j}=-2(d_s-d(p_j))
\left(\frac{\partial p_j}{\partial Q}\right)^\top\nabla_pd(p_j).
$$

控制点或采样点上的惩罚用于驱动优化，输出轨迹再进行连续区间覆盖的碰撞检查。

<details class="kt-derivation" id="fast-wall-gradient">
<summary>控制点与曲线采样的梯度</summary>

沿用墙面 $x=4$ 米、查询点 $x=3.7$ 米、要求净距 $d_s=0.5$ 米。距离随 $x$ 的导数为 $-1$，损失为 $0.2^2=0.04$，对查询坐标的导数为 $0.4$。

若直接查询控制点 $Q_j$，本项沿 $x$ 的梯度全部给它。若改在均匀三次 B 样条节点查询，位置由相邻三个控制点以 $(1,4,1)/6$ 加权得到，三者分到的梯度就是 $0.4(1,4,1)/6$。两种目标的下降方向都使查询点远离墙面，但受影响的曲线范围不同。

</details>

### 3.3 时间分配

B 样条速度和加速度由相邻控制点差分与节点间隔决定。统一放慢时间会降低导数幅值。局部节点伸缩还可能改变几何曲线，需要重新求导并检查边界和碰撞。

<details class="kt-derivation" id="fast-time-scaling">
<summary>时间缩放比例</summary>

固定几何路径，令 $p_{\rm new}(t)=p_{\rm old}(t/\beta)$，则速度与加速度分别除以 $\beta$ 和 $\beta^2$。若原轨迹最大值为 $v_*,a_*$，限制为 $v_{\max},a_{\max}$，取

$$
\beta\ge\max\left(1,\frac{v_*}{v_{\max}},\sqrt{\frac{a_*}{a_{\max}}}\right)
$$

可满足这两项范数限制。该结论使用全局统一缩放，且会同时改变首尾导数。

</details>

## 4. 实现与应用

更新地图与状态后，先搜索并拟合初始 B 样条，再优化控制点。若导数控制点超限，调整对应节点间隔，重新计算边界导数和碰撞裕量。发布前还需检查[轨迹交接](10_replanning-and-trajectory-continuity.md#kt-section-3)，确保参考起点对准实际执行时刻。

实现入口包括 `path_searching`、`bspline_opt` 与 `plan_manage`。记录前端成功率、后端耗时、最终碰撞检查和导数超限比例。

## 5. 分析与总结

该结构把离散拓扑选择与连续轨迹调整分开。距离场维护成本、初值拓扑和局部时间调整共同影响性能。对比 ESDF-free 方法时需计入地图维护与最终验证的总成本。

## 6. 关联与参考

- [Fast-Planner 官方实现](https://github.com/HKUST-Aerial-Robotics/Fast-Planner)
- [动力学约束搜索](../02_path-search/04_kinodynamic-search.md)
- [EGO-Planner](08_ego-planner.md)
