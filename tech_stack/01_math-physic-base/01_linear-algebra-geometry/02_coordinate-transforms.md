# 坐标变换与旋转矩阵

## 1. 概述

机体转过直角后，传感器报告一个障碍点在自身前方 2 m。规划器需要它在世界系的位置。若传感器装在机体原点前方 0.2 m，就要同时处理朝向和安装位置。

## 2. 基础与定义

### 2.1 坐标约定

$\,{}^Ap$ 表示点在坐标系 $A$ 中的坐标。$\,{}^AR_B$ 将 $B$ 系向量转换到 $A$ 系，$\,{}^At_B$ 是 $B$ 原点在 $A$ 系的位置。采用列向量与右手坐标系。

### 2.2 点与自由向量

从 $A$ 原点到目标点，先走到 $B$ 原点，再沿 $B$ 系给出的位移前进。自由向量 $v$ 只描述方向和大小，两个端点相减时平移相消。由此得到

$$
{}^Ap={}^AR_B\,{}^Bp+{}^At_B,\qquad {}^Av={}^AR_B\,{}^Bv.
$$

## 3. 核心原理

### 3.1 旋转与刚体变换

简记 $R_{AB}={}^AR_B$、$t_{AB}={}^At_B$。$R_{AB}$ 的三列是 $B$ 的三个单位轴在 $A$ 系的坐标。因为这些轴正交且构成右手系，旋转矩阵满足 $R^\top R=I$、$\det R=1$。齐次表示为

$$
T_{AB}=\begin{bmatrix}R_{AB}&t_{AB}\\0&1\end{bmatrix},\qquad
\begin{bmatrix}{}^Ap\\1\end{bmatrix}=T_{AB}\begin{bmatrix}{}^Bp\\1\end{bmatrix}.
$$

### 3.2 组合与逆变换

齐次坐标的末项取 1 表示点，取 0 表示自由向量。设世界、机体、传感器分别为 $A,B,C$。先应用标定外参，再应用观测时刻的机体位姿，得到 $T_{AC}=T_{AB}T_{BC}$。反向计算时先减去 $t_{AB}$，再左乘 $R_{AB}^{-1}=R_{AB}^\top$，故逆变换为

$$
T_{BA}=\begin{bmatrix}R_{AB}^\top&-R_{AB}^\top t_{AB}\\0&1\end{bmatrix}.
$$

<details class="kt-derivation" id="frames-composition">
<summary>坐标链推导</summary>

将 ${}^Bp=R_{BC}{}^Cp+t_{BC}$ 代入 ${}^Ap=R_{AB}{}^Bp+t_{AB}$，得到 $R_{AC}=R_{AB}R_{BC}$、$t_{AC}=R_{AB}t_{BC}+t_{AB}$。平移需先旋转到同一坐标系后相加。

</details>

### 3.3 欧拉角与坐标约定

采用 $R=R_z(\psi)R_y(\vartheta)R_x(\varphi)$ 时，$\psi,\vartheta,\varphi$ 依次为偏航、俯仰、滚转角。对列向量计算时最右侧矩阵先作用。该参数化在 $\vartheta=\pm\pi/2$ 处奇异。

ENU 与 NED 分别采用东—北—上和北—东—下轴序，向量转换为

$$
R_{\rm NED\leftarrow ENU}=\begin{bmatrix}0&1&0\\1&0&0\\0&0&-1\end{bmatrix}.
$$

机体系轴序需单独约定。传感器外参包含安装旋转与平移。

## 4. 实现与应用

### 4.1 变换验证

取世界系机体位置 $(1,2,0)^\top$ m，偏航 $+\pi/2$，其余角为零。传感器与机体轴向一致，都以第一轴为前方。障碍点先变到机体系前方 2.2 m，再变到世界系 $(1,4.2,0)^\top$ m。

<details class="kt-derivation" id="frames-point-roundtrip">
<summary>传感器外参与往返变换</summary>

本例长度均以米计。$R_{BC}=I$，$t_{BC}=(0.2,0,0)^\top$。故 $\,{}^Bp=(2.2,0,0)^\top$。绕第三轴转过正直角把 $(x,y,z)$ 映为 $(-y,x,z)$，即 $R_{AB}{}^Bp=(0,2.2,0)^\top$。

从世界坐标中减去 $(1,2,0)^\top$，再绕第三轴转负直角，得到 $(2.2,0,0)^\top$。最后减去安装位移，恢复原始读数 $(2,0,0)^\top$。

</details>

用三个单位轴检查旋转方向，用原点检查平移，将点写成齐次坐标 $\bar p$，用 $T^{-1}T\bar p=\bar p$ 检查往返一致性。传感器融合还需将变换与观测的时间戳对齐。

## 5. 分析与总结

变换下标表达输入与输出坐标系，乘法次序表达坐标链。旋转的参数化与几何变换本身可分别处理。

## 6. 关联与参考

[Lynch 与 Park：Modern Robotics](https://hades.mech.northwestern.edu/index.php/Modern_Robotics)，第 3 章。

关联：[SO(3)、SE(3) 与四元数](./03_so3-se3-quaternion.md)。
