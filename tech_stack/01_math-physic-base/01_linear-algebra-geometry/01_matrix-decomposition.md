# 矩阵分解与最小二乘

## 1. 概述

同一台测距仪对静止目标读出 1、2、3 m。用一个距离拟合三次读数，任何预测都至少与两次读数不符。最小二乘用残差平方和选择折中值，矩阵分解还能判断加入未知零偏后，数据是否足以区分它与距离。

## 2. 基础与定义

### 2.1 线性映射

设 $A\in\mathbb R^{m\times n}$，列向量 $x\in\mathbb R^n$，$Ax$ 为输出。秩描述独立输出方向的数量。正交矩阵满足 $Q^\top Q=I$，保持欧氏长度。

### 2.2 最小二乘目标

把 $m$ 个读数排成列向量 $b$，模型矩阵 $A$ 已知，待估参数为 $x$。假定各读数等权，用残差 $r=Ax-b$ 定义代价 $f$。由[平方损失的微分](../02_calculus-optimization/01_gradient-jacobian-hessian.md#derivatives-least-squares)得到

$$
\min_x f(x),\qquad f(x)=\frac12\|Ax-b\|_2^2,\qquad \nabla f=A^\top(Ax-b).
$$

最优点的残差与 $A$ 的每一列正交，即 $A^\top r=0$。测距模型的唯一一列全为 1，因此三项残差之和为零，估计距离为 2 m。

## 3. 核心原理

### 3.1 特征分解与奇异值分解

实对称矩阵满足 $A=Q\Lambda Q^\top$，$\Lambda$ 的对角元素为特征值。测距模型的 $A$ 是长方形矩阵。对任意实矩阵，取 $A^\top A$ 的正交单位特征向量为 $V$ 的列，特征值的非负平方根为奇异值 $\sigma_i$。将它们按降序排入矩形对角阵 $\Sigma$，对 $\sigma_i>0$ 令 $u_i=Av_i/\sigma_i$，再补齐正交基 $U$，得到奇异值分解

$$
A=U\Sigma V^\top.
$$

$V$ 的列给出输入方向，奇异值给出伸缩比例，$U$ 的列给出输出方向。若只保留最大的 $k$ 个奇异值，所得矩阵在所有秩不超过 $k$ 的矩阵中使 Frobenius 范数误差最小。

### 3.2 QR 与 Cholesky 分解

已知 $A$ 满列秩时，可直接把它分解为满足 $Q^\top Q=I$ 的薄矩阵 $Q$ 与可逆上三角阵 $R$ 的乘积。将 $A=QR$ 代入正交条件得 $R^\top(Rx-Q^\top b)=0$，因此只需求解 $Rx=Q^\top b$。对称正定矩阵可分解为 $A=LL^\top$，先后求解两个三角系统 $Ly=b$、$L^\top x=y$ 得到 $Ax=b$ 的解。

### 3.3 伪逆与秩亏

若存在非零的 $v$ 使 $Av=0$，沿 $v$ 改变参数不会影响残差。在奇异向量基下把这些分量置零即可取到最小范数。将 $\Sigma$ 转置并对非零奇异值取倒数得到 $\Sigma^+$，伪逆为 $A^+=V\Sigma^+U^\top$。$x=A^+b$ 是最小范数最小二乘解。数值秩由奇异值相对于尺度和精度的阈值判定。

<details class="kt-derivation" id="matrix-normal-equations">
<summary>正规方程与条件数</summary>

令梯度为零，得到 $A^\top Ax=A^\top b$。满列秩时解唯一。若采用二范数，条件数为最大与最小奇异值之比。$A^\top A$ 的特征值是 $A$ 的奇异值平方，因此 $\kappa_2(A^\top A)=\kappa_2(A)^2$。QR 直接在 $A$ 上计算，可避免形成正规方程造成的条件数平方。SVD 还可显式处理秩亏。

</details>

## 4. 实现与应用

### 4.1 求解流程

1. 根据矩阵结构与秩选择 QR、SVD 或 Cholesky。
2. 通过分解求解方程，复用同一矩阵的分解处理多个右端项。
3. 检查相对残差、最小奇异值以及输入单位。

### 4.2 数值验证

保留三次测距数据，加入一个恒定零偏后，距离和零偏的和仍为 2 m。伪逆给两者各分配 1 m。若要辨识实际零偏，还须增加已知距离的标定观测。

<details class="kt-derivation" id="matrix-range-fit">
<summary>测距拟合与秩亏</summary>

令 $a=(1,1,1)^\top$，$b=(1,2,3)^\top$。单参数模型有 $Q=a/\sqrt3$、$R=\sqrt3$，所以 $x=(6/\sqrt3)/\sqrt3=2$。残差 $(1,0,-1)^\top$ 的范数为 $\sqrt2$。

加入零偏后 $A=[a\ a]$，$A^\top A$ 的四个元素都为 3，奇异值为 $\sqrt6,0$。固定 $x_1+x_2=2$ 时，$\|x\|^2=2+2(x_1-1)^2$。最小范数解仍给出相同残差。

</details>

构造已知解 $x_*$，计算 $b=Ax_*$，分别比较方程残差与解误差。对病态矩阵，小残差可能对应明显的解误差。

## 5. 分析与总结

分解方法的选择由矩阵结构、秩和误差敏感度决定。最小二乘提供统计拟合目标，数值分解决定该目标如何稳定求解。

## 6. 关联与参考

[Boyd 与 Vandenberghe：Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，附录中的线性代数与数值求解。

关联：[高斯估计](../03_probability-statistics/02_gaussian-estimation.md)、[数值优化](../02_calculus-optimization/05_numerical-optimization.md)。
