# 高斯分布与状态估计

## 1. 概述

位置预测在原点附近，传感器却报告向前 3 m。该把估计移到哪里？[贝叶斯更新](./01_probability-bayesian-inference.md#kt-section-3)把预测和观测的可信程度都计入后验。在线性高斯模型中，可以直接算出如何分配这 3 m 的差值。

## 2. 基础与定义

### 2.1 多元高斯

设待估状态 $x\in\mathbb R^n$ 的先验均值为 $\mu$，协方差 $P$ 正定。高斯密度用 $P^{-1}$ 对各方向的偏差加权，$|P|$ 表示行列式

$$
p(x)=\frac{\exp[-\tfrac12(x-\mu)^\top P^{-1}(x-\mu)]}{(2\pi)^{n/2}|P|^{1/2}}.
$$

已知矩阵 $H$ 将状态映射到观测空间。设噪声 $v\sim\mathcal N(0,R)$ 与状态独立，$R$ 正定，则观测 $z=Hx+v$ 的均值为 $H\mu$、协方差为 $HPH^\top+R$。

## 3. 核心原理

### 3.1 高斯条件分布

实际观测与预测之差 $e=z-H\mu$ 称为创新，协方差为 $S=HPH^\top+R$。状态与创新的互协方差是 $PH^\top$。用增益 $K$ 将创新映回状态空间，上标 $+$ 表示已纳入观测

$$
K=PH^\top(HPH^\top+R)^{-1},\quad
\mu^+=\mu+K(z-H\mu),\quad P^+=P-KHP.
$$

<details class="kt-derivation" id="gaussian-innovation">
<summary>创新与条件均值</summary>

将 $x-\mu$ 分解成 $Ke$ 和剩余误差 $w=x-\mu-Ke$。要求剩余误差与创新不相关，即

$$
\mathbb E[we^\top]=PH^\top-KS=0.
$$

解得 $K=PH^\top S^{-1}$。$w,e$ 联合高斯，不相关即独立。所以观测给定后 $w$ 仍是零均值，协方差为 $P-KSK^\top=P-KHP$。

</details>

该静态更新在时序预测之后使用，即得到线性卡尔曼滤波的观测步骤。

### 3.2 信息形式

给定状态后相互独立的多次观测可以直接累加负对数似然的二次项和一次项。令 $\Lambda=P^{-1}$、$\eta=\Lambda\mu$，后验信息为

$$
\Lambda^+=\Lambda+H^\top R^{-1}H,\qquad \eta^+=\eta+H^\top R^{-1}z.
$$

<details class="kt-derivation" id="gaussian-completion">
<summary>平方配方与信息更新</summary>

负对数后验去掉常数后为

$$
\tfrac12(x-\mu)^\top P^{-1}(x-\mu)+\tfrac12(z-Hx)^\top R^{-1}(z-Hx).
$$

合并二次项得到 $\Lambda^+$，合并一次项得到 $\eta^+$。驻点满足 $\Lambda^+\mu^+=\eta^+$。协方差是后验二次曲率的逆。

</details>

## 4. 实现与应用

### 4.1 融合算例

位置先验均值为 0 m、方差为 $4\,\mathrm{m}^2$，直接观测为 3 m、噪声方差为 $1\,\mathrm{m}^2$。增益为 0.8，后验均值为 2.4 m、方差为 $0.8\,\mathrm{m}^2$。

<details class="kt-derivation" id="gaussian-range-update">
<summary>两种更新形式的核对</summary>

以米为单位，$H=1$，因此 $S=4+1=5$，$K=4/5$。均值修正量为 $(4/5)\times3=2.4$，方差变为 $4-(4/5)\times4=0.8$。

改用信息形式，$\Lambda^+=1/4+1=5/4$，$\eta^+=0/4+3=3$。解 $(5/4)\mu^+=3$ 得 $\mu^+=12/5$，方差为 $4/5$。

</details>

实现通过分解求解信息方程，并检查协方差对称性与正定性。

## 5. 分析与总结

线性高斯模型给出精确闭式后验。非线性模型的局部近似、非高斯噪声和相关观测会改变该结论的适用条件。

## 6. 关联与参考

[Goodfellow 等：Deep Learning](https://www.deeplearningbook.org/)，概率与线性代数章节。

关联：[矩阵分解](../01_linear-algebra-geometry/01_matrix-decomposition.md)、[卡尔曼滤波](../../02_classical-planning-control/01_perception-slam/01_kalman-filters.md)。
