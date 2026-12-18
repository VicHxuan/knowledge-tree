# 模型上下文协议

## 1. 概述

论文问答网页与编辑器助手都可能需要同一个论文库。模型上下文协议简称 MCP。论文库以 MCP 服务端公开检索能力，两个应用各自通过客户端发现并调用该工具。服务端维护检索实现，应用保留各自的对话、模型和结果展示方式。

## 2. 基础与定义

| 参与者 | 论文核验任务中的职责 |
| --- | --- |
| 宿主 Host | 保存用户任务，向模型提供可用工具，决定允许访问的服务与资料范围 |
| 客户端 Client | 在宿主内与相应服务端通信，将工具请求和结果转换为协议消息 |
| 服务端 Server | 发布工具及其参数约束，接受请求，访问论文索引并返回结果 |

MCP 通过 JSON-RPC 消息描述操作。传输层将消息送达对端，本地进程可以通过标准输入输出通信，远程部署可以使用 Streamable HTTP。应用接入服务时，需要同时确定双方支持的协议版本和传输方式。[MCP 架构文档](https://modelcontextprotocol.io/docs/learn/architecture)

## 3. 核心原理

### 3.1 能力发现

客户端通过 `tools/list` 获取服务端公开的工具名称、描述和输入模式。宿主从中选择本轮任务需要的工具，并把声明转换为模型接口接受的格式。工具名属于服务端的命名空间。接入多个论文库时，宿主应保存每个工具对应的服务端。

服务端还可以公开资源和提示模板。工具执行带参数的操作，例如搜索论文。资源以 URI 标识供读取的资料，例如某个版本的摘要。提示模板提供可复用的消息，例如要求按“结论、证据位置、适用条件”生成核验记录。一个论文检索服务只要公开任务所需的能力即可。

### 3.2 请求路由与结果回传

模型根据任务提出函数调用。宿主确认工具与权限后，把调用路由到绑定的客户端。客户端通过 `tools/call` 提交工具名称和实参，服务端执行检索。宿主收到结果后，选择要交给模型的摘录与出处，由模型完成核验。模型接口的调用标识用来关联对话中的请求和工具结果，JSON-RPC 的请求标识用来匹配客户端与服务端之间的消息。

## 4. 实现与应用

若目标是核验 LoRA 冻结哪些权重，宿主可以向模型公开论文服务的 `search_papers`。模型选择查询词，客户端发送检索请求，服务端从索引返回带有论文版本和段落位置的结果。编辑器可以用返回的链接生成引用，问答网页可以用同一结果展示论文卡片。

<details class="kt-derivation" id="paper-mcp-tool-call">
<summary>论文服务的协议请求</summary>

以下消息使用 2026-07-28 版协议。应用已选定论文服务，并从工具列表取得 `search_papers` 的参数模式。查询参数来自模型，协议版本、客户端信息和请求标识由客户端填写。

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "method": "tools/call",
  "params": {
    "name": "search_papers",
    "arguments": {"query": "LoRA pre-trained model weights", "limit": 1},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {"name":"paper-editor","version":"1.0.0"},
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

服务端以同一请求标识返回工具结果。下例将来源和原文摘录放在文本内容项中。

```json
{
  "jsonrpc": "2.0",
  "id": 7,
  "result": {
    "resultType": "complete",
    "content": [{
      "type": "text",
      "text": "LoRA, ICLR 2022, Abstract — freezes the pre-trained model weights and injects trainable rank decomposition matrices. https://openreview.net/forum?id=nZeVKeeFYf9"
    }],
    "_meta": {
      "io.modelcontextprotocol/serverInfo": {"name":"paper-library","version":"1.0.0"}
    }
  }
}
```

客户端将检索结果交还宿主。[MCP 工具交互示例](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)

</details>

沿用[函数调用记录](02_function-calling.md#paper-function-exchange)中的同一条查询，模型侧使用 `c1`，协议消息使用 `7`。宿主保存两者的对应关系，收到 `7` 的结果后，将带有出处的摘要放回 `c1` 所在的对话。即使两个检索请求以相反的顺序返回，每个命题也能拿到自己的证据。

## 5. 分析与总结

故障可以沿同一条请求链定位。若应用没有展示检索工具，检查服务是否可达、工具列表是否包含目标名称以及宿主的筛选规则。若服务收到了请求但返回空列表，检查查询实参和索引覆盖。若服务已经返回原文但回答缺少引用，检查宿主是否保留来源字段，再核对模型读到的上下文。

宿主保留服务标识和证据位置后，读者可以沿着引用返回论文，核对方法、实验条件和论述范围。

## 6. 关联与参考

- [函数调用](02_function-calling.md)说明模型与宿主怎样交换调用请求和工具结果。
- [智能体执行循环](../03_agent-systems/01_agent-loop.md)说明首次检索后如何根据证据选择后续操作。
- [MCP 架构与工具交互](https://modelcontextprotocol.io/docs/2026-07-28/learn/architecture)给出对应版本的参与者、能力发现过程和协议消息。
