# 模型导出与推理部署

## 1. 概述

训练得到的策略要在目标设备上复现同一条计算链。以连续控制为例，输入观测经过归一化、网络前向和动作解码，得到带单位的指令。部署时先用 PyTorch 确定参考输出，再导出 ONNX，最后在目标设备上核对数值和时延。

## 2. 基础与定义

### 2.1 模型文件与执行环境

| 产物 | 保存内容 | 使用方式 |
|---|---|---|
| PyTorch `state_dict` | 参数和持久缓冲区 | 恢复到匹配的网络结构 |
| ONNX 模型 | 计算图、算子版本、输入输出和权重 | 用参考实现或 ONNX Runtime 执行，也可交给后端编译 |
| TensorRT 引擎 | 针对 NVIDIA GPU 优化的执行方案 | 由兼容的 TensorRT 运行时加载 |
| RKNN 模型 | 针对指定 Rockchip 平台转换的模型 | 在目标设备上通过 RKNN Runtime 或 Toolkit-Lite2 执行 |

训练检查点还可包含价值网络、优化器和步数。部署确定性动作时提取 Actor 及其依赖的预处理、共享编码器和状态。ONNX 若将权重存为外部文件，发布时连同计算图一起保存。

### 2.2 输入输出约定

设原始观测为 $o_t$，循环网络的历史状态为 $h_t$，策略输出为 $u_t$。检查点提供网络 $f_\theta$ 的参数 $\theta$。要定位部署误差，还需要区分预处理特征 $z_t$ 和最终指令 $a_t$。一次推理写成

$$
z_t=P(o_t),\qquad
(u_t,h_{t+1})=f_\theta(z_t,h_t),\qquad
a_t=D(u_t).
$$

$P$ 定义特征顺序、单位、裁剪和归一化，$D$ 定义动作变换与量程。两者各执行一次，明确哪些步骤进入计算图，哪些留给调用方。前馈网络省略 $h_t$。

## 3. 核心原理

### 3.1 计算图导出

将模型切到评估模式，固定归一化统计量。随机策略要先选定部署规则，例如使用高斯分布的均值，再按训练时约定执行动作变换。比较两个后端时，沿用同一规则。

导出器根据示例输入和形状约束生成计算图。若每次请求的样本数固定，保留静态批量。若样本数随请求变化，导出时声明动态批量，并用不同批量验证。算子集版本由导出器和目标后端共同支持的范围决定。

### 3.2 后端编译

TensorRT 解析 ONNX 图，选择算子实现并安排显存。对动态输入，构建时给出最小、优化和最大形状。优化形状用于选择实现，运行时按请求选择覆盖它的配置并设置实际维度。

例如观测维度固定为 48，批量范围为 1 到 32，最常见的批量为 8，可设为 `[1,48]`、`[8,48]`、`[32,48]`。分别验证两端和常见形状，记录每组的峰值显存与时延。引擎复用要核对 TensorRT 版本、硬件兼容设置与插件。

目标是 Rockchip NPU 时，从同一份受支持的 ONNX 图出发，用 RKNN-Toolkit2 指定平台、转换并导出 RKNN。两条编译路径共享测试样本，分别核对算子支持、输入布局和量化参数。

### 3.3 数值一致性

对参考值 $y_i$ 和后端输出 $\tilde y_i$，逐元素检查

$$
|\tilde y_i-y_i|\leq \varepsilon_{\mathrm{abs}}
+\varepsilon_{\mathrm{rel}}|y_i|.
$$

给定的绝对容差 $\varepsilon_{\mathrm{abs}}$ 约束接近零的输出，相对容差 $\varepsilon_{\mathrm{rel}}$ 随参考值的大小提供额外余量。先检查形状、数据类型和有限性，再比较数值。最终容差由解码后允许的指令误差决定。

<details class="kt-derivation" id="action-error-budget">
<summary>指令误差与网络容差</summary>

设一维动作按 $a=4u$ 解码为角速度，指令单位为弧度每秒。PyTorch 输出 $u=0.25$，另一后端输出 $0.252$，对应指令分别为 $1$ 和 $1.008$。网络误差 $0.002$ 放大为指令误差 $0.008$。

若教学算例允许的指令误差是 $0.01$，那么该线性段内网络的绝对误差应控制在 $0.01/4=0.0025$ 以内。对非线性解码，同样记录解码前后两份结果，按实际指令判断。

</details>

FP16 的表示范围小于 FP32，要检查大数值与归约结果。采用静态 INT8 量化时，用有代表性的输入确定量化尺度，再用独立样本核对低频场景和饱和区间。把各精度的时延收益与动作误差列在同一张表中。

## 4. 实现与应用

### 4.1 导出与对照

取观测 $o=(4,0.5)$，均值 $\mu=(2,1)$，标准差 $\sigma=(2,0.5)$。归一化得到 $z=(1,-1)$，线性层输出 $0.5z_1-0.25z_2=0.75$，解码后 $a=2\tanh(0.75)\approx1.27030$。可用这个结果核对输入顺序、归一化和输出缩放。

<details class="kt-derivation" id="onnx-reference-example">
<summary>PyTorch 与 ONNX 数值对照</summary>

示例使用 PyTorch 2.7、ONNX 1.18 和 ONNX Script 0.7.2，计算图的算子集版本为 18。结构检查通过后，用 ONNX 参考实现计算同一输入的输出。

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator


class Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([2., 1.]))
        self.register_buffer("std", torch.tensor([2., 0.5]))
        self.linear = torch.nn.Linear(2, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[0.5, -0.25]]))

    def forward(self, obs):
        z = (obs - self.mean) / self.std
        return 2 * torch.tanh(self.linear(z))


model = Policy().eval()
x = torch.tensor([[4., 0.5]])
with torch.inference_mode():
    ref = model(x).numpy()

with TemporaryDirectory() as folder:
    path = Path(folder) / "policy.onnx"
    torch.onnx.export(
        model, (x,), str(path), dynamo=True, opset_version=18,
        input_names=["obs"], output_names=["action"], external_data=False,
    )
    onnx.checker.check_model(str(path))
    evaluator = ReferenceEvaluator(onnx.load(str(path)))
    out, = evaluator.run(None, {"obs": x.numpy()})
    np.testing.assert_allclose(out, ref, atol=1e-6, rtol=1e-5)
    print(float(out[0, 0]))
```

示例在临时目录生成模型。要继续构建引擎，可在退出临时目录前把已验证的模型复制到空的发布目录，保留原文件名和测试向量。在已配置 TensorRT 的目标环境内，进入发布目录执行

```bash
trtexec --onnx=policy.onnx --saveEngine=policy.engine
```

该命令构建固定输入形状的引擎并进行性能测试。数值验收使用与 PyTorch 相同的测试向量。

</details>

### 4.2 目标设备验证

1. 固定一组原始观测，覆盖常见值、零值、裁剪边界和缺失标志。保存预处理结果、网络输出和解码指令。
2. 用 ONNX Runtime 执行测试集，定位导出差异。再加载目标引擎，以同一输入比较编译前后的结果。
3. 对循环网络顺序回放整段序列，核对每步的隐藏状态及回合重置。单步一致而多步偏离时，检查状态回写顺序。
4. 预热后记录单次请求从接收观测到指令可用的中位时延、P95 和超期比例。将模型加载、首次执行和稳态推理分开报告。

### 4.3 发布记录

同一版本保存权重摘要、图文件、引擎构建配置、运行时版本、输入输出说明和对照样本。设备或依赖变化后，先用这些样本验证，再运行闭环评估。

## 5. 分析与总结

首个偏差出现的位置决定排查顺序。预处理已偏离时检查单位与特征排列。ONNX 输出开始偏离时检查评估模式、导出分支和算子。只有目标后端偏离时检查精度与内存布局。数值对齐后，再分解数据搬运、排队与计算耗时。

## 6. 关联与参考

- [CPU 与 GPU 计算架构及性能分析](./02_cpu-gpu-computation.md)介绍异步计时与数据搬运。
- [迁移评估](../../05_simulation-evaluation/02_evaluation-methodology/01_navigation-evaluation.md#43-迁移评估)与[导航系统集成](../../06_real-flight/02_navigation-system-integration.md)覆盖闭环验证。
- [PyTorch ONNX 导出](https://docs.pytorch.org/docs/stable/onnx.html)、[ONNX 模型检查](https://onnx.ai/onnx/api/checker.html)、[ONNX 参考实现](https://onnx.ai/onnx/api/reference.html)、[ONNX Runtime Python 接口](https://onnxruntime.ai/docs/api/python/api_summary.html)。
- TensorRT 的[引擎构建](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/build-your-first-engine.html)、[动态形状](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dynamic-shapes-basics.html)、[精度分析](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/accuracy-considerations.html)与[引擎兼容性](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/engine-compatibility.html)。
- [Rockchip RKNN-Toolkit2](https://github.com/airockchip/rknn-toolkit2)。
