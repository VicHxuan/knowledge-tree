# YOPO 轨迹规划

## 1. 概述

同一张深度图里，障碍物左右两侧都能通过。若只回归一个终点，折中的方向可能正对障碍。YOPO 在多个预设方向上同时预测终端状态和评分，选出一组边界条件，再解出单段五次轨迹。训练时用真实环境地图评价轨迹，在线决策只读深度和运动、目标信息。[原论文图 3](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)

## 2. 基础与定义

### 2.1 网络输入与输出

输入包含深度图、速度、加速度和目标方向。每个运动基元对应视场中的一个方向，输出终点偏移、终端速度、终端加速度及评分。[原论文式 6 至 9](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)把每个方向作为局部坐标轴。令 $R_{ij}$ 将第 $(i,j)$ 个基元系的向量变回机体系。速度、加速度和目标方向先左乘 $R_{ij}^\top$ 进入基元系。每个基元输出 10 个数，前三个修正两个角度和径向长度，中间六个给出终端速度与加速度，最后一个是评分。终端导数经双曲正切和尺度变换后左乘 $R_{ij}$ 返回机体系。

### 2.2 轨迹参数

固定时长 $T>0$，一维五次多项式为 $p(t)=\sum_{k=0}^5c_kt^k$。给定起终点位置、速度和加速度组成的边界向量 $b$，有

$$
M(T)c=b,\qquad c=M(T)^{-1}b.
$$

矩阵 $M(T)$ 的六行分别将多项式及其一、二阶导数代入 $0,T$ 两个时刻。向量 $c$ 按幂次从低到高排列，$b$ 按起点和终点分别排列位置、速度、加速度。三轴分别求解。起始边界来自状态估计，自由终端边界由网络产生。固定时长下，轨迹系数与边界状态呈线性关系。

## 3. 核心原理

### 3.1 运动基元与候选评分

空间分散的基元给多条候选提供不同的终点方向先验。网络在各基元附近预测连续修正，同时估计对应轨迹的质量。原论文将评分目标定义为代价的相反数，并用 Smooth L1 训练评分分支。部署选择较高评分的候选。[评分定义见式 21](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)

后续实现可能使用预测代价并取最小值，接入时应核对评分方向、单位和归一化。多候选描述的是不同局部解，不自动构成覆盖全部可行路径的集合。

### 3.2 轨迹代价与网络梯度

评分标签来自候选本身的代价。沿用[原论文式 10 至 20](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)，将起点边界 $b_F$ 固定，终点边界 $b_P$ 由参数为 $\theta$ 的网络解码得到。用权重 $\lambda_s,\lambda_o,\lambda_g$ 平衡导数平方积分 $J_s$、障碍势能时间积分 $J_o$ 与临时目标误差 $J_g$，由链式法则得到

$$
J=\lambda_sJ_s+\lambda_oJ_o+\lambda_gJ_g,\qquad
\nabla_\theta J=\left(\frac{\partial b_P}{\partial\theta}\right)^{\mathsf T}\nabla_{b_P}J.
$$

训练时查询环境的欧氏有符号距离场，得到沿途距离 $d$ 和空间梯度。临时目标 $g$ 是最终目标沿目标方向在固定半径球面上的投影，$J_g=\|p(T)-g\|^2$。因此终点位置收到的目标梯度为 $2(p(T)-g)$，它与避障梯度可能指向不同方向。

<details class="kt-derivation" id="trajectory-cost-gradient">
<summary>边界状态的代价梯度</summary>

将 $M(T)^{-1}$ 按起终点分为两个列块 $L_F,L_P$，系数写为 $c=L_Fb_F+L_Pb_P$。若平滑代价为 $J_s=c^{\mathsf T}Qc$，其中 $Q$ 对称，则

$$
\nabla_{b_P}J_s=2L_P^{\mathsf T}Qc.
$$

原论文取 $\phi(d)=\exp(-(d-d_0)/k)$，$d_0$ 为参考距离，$k>0$ 控制衰减尺度。故 $\phi'(d)=-\phi(d)/k$。令 $d_j=d(p(t_j))$，对近似时间积分得到的离散避障代价 $J_o=\sum_j w_j\phi(d(p(t_j)))$，有

$$
\nabla_{b_P}J_o=\sum_jw_j
\left(\frac{\partial p(t_j)}{\partial b_P}\right)^{\mathsf T}
\phi'(d_j)\nabla_pd_j.
$$

这里 $d$ 是环境距离查询，$w_j$ 是数值积分权重。可用中心差分核对梯度方向。距离场插值和采样精度决定数值误差。固定时长是上述线性映射的条件，学习时长时还需对 $M(T)$ 和积分边界求导。

</details>

### 3.3 训练数据与推理流程

训练数据关联深度观测、运动状态、目标和用于代价评价的环境信息。轨迹分支学习降低代价，评分分支学习候选比较。式 21 后的训练说明中，所有基元都参与评分监督，终端状态只对分数超过阈值的候选更新。复现时须核对筛选分数及其尺度。

在线流程为深度预处理、状态变换、候选预测、评分选择、轨迹求解和世界系参考输出。原论文式 9 后给出的规划时域为 2 s，重规划频率为 15 Hz，参考状态以 50 Hz 输出。理想情况下只执行当前轨迹开头的 $1/15$ s，即总时长的 $1/30$，然后切换到下一段计划。

## 4. 实现与应用

### 4.1 模型接入

| 接口 | 核查内容 |
|---|---|
| 深度输入 | 分辨率、量纲、近远裁剪、无效值填充 |
| 状态输入 | 坐标系、速度与加速度尺度、目标方向 |
| 基元解码 | 基元排列、终点偏移范围、导数坐标系 |
| 轨迹求解 | 时间、边界顺序、系数排列 |
| 评分选择 | 分数方向、无效候选与独立碰撞检查 |

原论文、官方不同分支以及本地多视角、MINCO 或选择器变体分别记录版本。每个权重文件应配套保存输入和解码配置。[官方实现](https://github.com/TJU-Aerial-Robotics/YOPO)

多视角扩展中，深度视图、特征图和候选锚点各有自己的索引。把同一个三维点投影到相邻视图，检查两侧解码的方向能否还原到同一个机体坐标。再固定输入，将相机外参旋转一个已知角度，观察候选方向随视图还是随机体变化。二者对应不同的锚点定义。

### 4.2 验证方法

固定时长为 2 s，只看一个轴。教学例取起点位置 0 m、终点位置 1 m，两端速度与加速度都为零。解码后在 1 s 处应到达 0.5 m，此处对终点位置的导数也是 0.5。

<details class="kt-derivation" id="yopo-one-axis">
<summary>单轴轨迹与代价梯度</summary>

令归一化时间 $s=t/2$，终点位置为 $b$。起点三项约束使常数、一次和二次系数均为零。剩余三项系数 $A,B,C$ 满足

$$
A+B+C=b,\quad 3A+4B+5C=0,\quad 6A+12B+20C=0.
$$

因此 $p=b(10s^3-15s^4+6s^5)$。取 $s=1/2$ 得 $p=b/2$。只检查该处的势能，令障碍位于 $p=1.5$ m，$d=1.5-p$，$d_0=1$ m，$k=0.5$ m。在 $b=1$ m 时，$d=1$ m，$\phi=1$，故 $\partial\phi/\partial b=(-2)(-1)(1/2)=1$，增大终点位置会增加此处避障代价。

</details>

用固定输入比较训练框架与部署引擎输出，在记录场景中对照预测评分与实际代价。最后运行闭环导航，统计重规划失败、交接误差和控制跟踪误差。

## 5. 分析与总结

YOPO 将部分在线优化工作转移到离线网络训练。其表现取决于训练场景、代价设计、感知覆盖和动作执行条件。动态障碍适配需要明确运动表示与未来碰撞评价。静态距离场代价本身只描述空间几何。

## 6. 关联与参考

- [激光雷达与深度图表示](../../02_classical-planning-control/01_perception-slam/00_lidar-and-depth-projection.md) · [模型导出与推理部署](../../04_engineering-tools/03_inference-and-performance/01_model-export-and-inference.md)

- [轨迹表示](/knowledge-tree/classical-planning-control/trajectory-optimization/trajectory-representation-parameterization/)。
- [轨迹候选生成与选择](./04_trajectory-candidate-selection.md)。
- [YOPO 项目](/knowledge-tree/projects/yopo/)。
- [Lu 等：You Only Plan Once](https://tju-air-lab.github.io/projects/YOPO/YOPO.pdf)。
- [TJU-Aerial-Robotics/YOPO](https://github.com/TJU-Aerial-Robotics/YOPO)。
