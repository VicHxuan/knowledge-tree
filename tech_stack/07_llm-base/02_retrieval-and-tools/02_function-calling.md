# 函数调用

## 1. 概述

用户要求“查找 LoRA 原论文并给出冻结权重的依据”时，语言模型可以提出一个结构化的检索请求。宿主程序根据请求访问论文库，再把实际结果交给模型。函数调用把自然语言任务转换为应用能够执行的操作。

## 2. 基础与定义

工具声明包含名称、用途和输入模式。以 `search_papers(query, limit)` 为例，名称确定操作，描述说明它查询哪个资料库，输入模式规定查询串和返回数量的类型。与声明对应的函数实现保存在宿主或其接入的服务中。

一次调用包含函数名、实参和用于关联结果的调用标识。若一次返回多个调用，宿主依照标识将每份结果送回对应请求。下一轮模型输入应保留原调用及其结果，使模型能识别哪些资料来自哪次检索。

## 3. 核心原理

沿用论文核验任务。检索器需要查询词和返回条数，模型需要可引用的段落。宿主用一次调用把这两端接起来。

| 阶段 | 执行者 | 输入与输出 |
| --- | --- | --- |
| 声明 | 宿主 | 将任务和本轮可用的工具定义送入模型 |
| 选择 | 模型 | 根据需求选择工具并生成结构化实参 |
| 执行 | 宿主 | 根据工具名查找实现，校验实参、访问范围和调用权限，执行检索 |
| 回传 | 宿主 | 将结果或错误与本次调用关联，加入下一轮输入 |
| 作答 | 模型 | 依据所得证据回答，或生成下一次调用请求 |

宿主负责限制结果数、选择可读取的论文集合和处理超时。模型据此获得一段具有明确来源的外部观测。换用不同模型供应商时，调用记录的包装方式可能改变，可用工具、实参含义和结果契约仍由应用定义。[Gemini 函数调用文档](https://ai.google.dev/gemini-api/docs/function-calling)

## 4. 实现与应用

论文核验工具适合返回原文片段、论文标识、片段位置和公开链接。只有题名的返回值可用于确认找到了哪篇论文，核验具体结论还需要读取原文。本例的检索函数同时返回短摘录，因此一轮查询即可核验摘要中明确写出的机制。

<details class="kt-derivation" id="paper-function-exchange">
<summary>论文检索的调用记录</summary>

以下 JSON 使用教学用的统一字段表示宿主记录。工具声明约定 `limit` 为 1 到 5 的整数。

```json
{
  "name": "search_papers",
  "description": "检索已收录论文，返回原文摘录及其位置",
  "parameters": {
    "type": "object",
    "properties": {
      "query": {"type": "string", "minLength": 1},
      "limit": {"type": "integer", "minimum": 1, "maximum": 5}
    },
    "required": ["query", "limit"],
    "additionalProperties": false
  }
}
```

模型提出的调用请求为

```json
{"call_id":"c1","name":"search_papers","arguments":{"query":"LoRA pre-trained model weights rank decomposition","limit":1}}
```

宿主执行检索后，将摘录与调用标识一同返回。

```json
{
  "call_id":"c1",
  "hits":[{
    "paper":"LoRA: Low-Rank Adaptation of Large Language Models",
    "location":"Abstract",
    "excerpt":"freezes the pre-trained model weights and injects trainable rank decomposition matrices",
    "source":"https://openreview.net/forum?id=nZeVKeeFYf9"
  }]
}
```

模型可以据此写出“LoRA 在适配时冻结预训练权重，训练新增的低秩分解矩阵”，并引用返回的原文位置。[LoRA 作者论文页](https://www.microsoft.com/en-us/research/publication/lora-low-rank-adaptation-of-large-language-models/)

</details>

现在把同一请求的 `limit` 改成 6。宿主在执行前就可以发现超出声明范围，返回允许的区间。若参数合法、检索结果为空，下一步才需要调整查询词。这两种反馈分别改变实参和检索策略。

## 5. 分析与总结

检索结果为空表示请求已执行，当前查询没有命中。宿主可以返回空列表，模型据此改写查询。参数越界表示请求尚未满足接口约束，返回具体字段和允许范围即可修正。服务超时则需要宿主记录执行状态，再按操作性质决定是否重试。区分三类结果，有助于在核验记录中还原实际检索过程。

## 6. 关联与参考

- [检索增强生成](01_retrieval-augmented-generation.md)说明工具内部如何选择可引用的证据。
- [模型上下文协议](03_model-context-protocol.md)说明宿主如何接入独立的工具服务。
- [Gemini 函数调用指南](https://ai.google.dev/gemini-api/docs/function-calling)提供声明、请求和结果回传的 SDK 示例。
