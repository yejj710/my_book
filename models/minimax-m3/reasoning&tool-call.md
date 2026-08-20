# MiniMax-M3 思考模式与解析器

示例和实现说明参考本地 `vllm-ascend` 工程及其依赖的 vLLM 源码；重点说明服务侧如何把 MiniMax-M3 的原始输出变成标准 API 响应。

## 全貌概览

MiniMax-M3 的“思考模式”决定模型在生成时是否、以及何时进入思考；`reasoning parser` 和 `tool-call parser` 则负责在模型生成后识别约定格式，并组织成客户端可消费的结构化字段。三者处于不同层次：

```text
请求中的 thinking_mode
        │
        ▼
Chat template 决定生成上下文 / 是否预填 <mm:think>
        │
        ▼
MiniMax-M3 生成原始文本（思考、正文或工具调用标记）
        │
        ├── reasoning parser  ──► reasoning + content
        └── tool-call parser  ──► tool_calls（函数名 + JSON 参数）
```

需要特别区分：开启思考模式不等于自动返回 `reasoning` 字段；要让服务正确拆出该字段，还需要配置 reasoning parser。同样，向模型传入 `tools` 不等于服务一定能生成标准化工具调用，还需要启用自动工具选择和对应的 tool-call parser。

# MiniMax-M3 的思考模式设计

思考模式通过请求体的 `chat_template_kwargs.thinking_mode` 控制，支持三种取值：

| 模式 | 行为 | 适用场景 |
| --- | --- | --- |
| `enabled` | 每轮回复都先思考；工具执行结果返回后也会继续思考 | 数学推理、复杂分析、Agent 多步规划 |
| `disabled` | 不进入显式思考，直接回答或发起工具调用 | 闲聊、分类、抽取等低时延场景 |
| `adaptive` | 由模型按任务难度决定是否思考；不配置时的默认行为 | 通用业务场景 |

`enabled` 模式下，Chat Template 会在提示词末尾预填 `<mm:think>`。因此模型的首个生成 token 已处于思考块内，通常只需输出推理文本，随后以 `</mm:think>` 结束思考并给出最终答案。`disabled` 模式下模型直接生成内容；`adaptive` 则在效果、时延和 token 消耗之间折中。

一个请求示例：

```json
{
  "model": "minimax-m3",
  "messages": [{"role": "user", "content": "证明素数有无穷多个"}],
  "chat_template_kwargs": {"thinking_mode": "enabled"}
}
```

实践建议：需要稳定的复杂推理时显式设置 `enabled`；有严格时延或成本目标时设置 `disabled`；没有明确偏好时使用 `adaptive`。旧参数 `enable_thinking` 仍兼容，语义等同于 `thinking_mode: "enabled"`，新接口建议统一使用 `thinking_mode`。

# reasoning-parser 的作用和原理

## 作用：把推理过程与最终答案分开

MiniMax-M3 使用显式标签承载推理过程：

```text
<mm:think>先列出已知条件，再逐步推导……</mm:think>因此答案是 42。
```

启用 `--reasoning-parser minimax_m3` 后，服务会移除这两个标记，并将中间部分放到响应的 `reasoning` 字段，标签之外的部分放到 `content` 字段：

```json
{
  "reasoning": "先列出已知条件，再逐步推导……",
  "content": "因此答案是 42。"
}
```

这样客户端可以按产品策略展示、折叠或记录推理过程，同时仍以 `content` 作为面向用户的最终答案。未配置解析器时，调用方拿到的是包含标签的原始文本，无法可靠地区分两部分。

## 原理：标签状态机，而不是简单字符串切分

在 vLLM 中，`MiniMaxM3ReasoningParser` 以 `<mm:think>` 和 `</mm:think>` 为边界。非流式请求会定位这两个边界，一次性得到 `(reasoning, content)`；流式请求则持续维护“当前是否处于思考块”的状态，增量输出 `DeltaMessage.reasoning` 或 `DeltaMessage.content`。

下面结合 `vllm/reasoning/minimax_m3_reasoning_parser.py` 中的代码，展开三个实现细节。

### 1. 兼容 Chat Template 预填的起始标签

`enabled` 模式的 Chat Template 会把 `<mm:think>` 写入 prompt。这个标签属于输入而非生成结果，所以模型返回的首段文本可能是 `先分析条件……</mm:think>答案`，不会再次带上 `<mm:think>`。解析器在初始化时读取请求参数，将初始状态设为“已经在 reasoning 中”：

```python
self._start_token_ids = self._encode_marker(self.start_token)
self._end_token_ids = self._encode_marker(self.end_token)
chat_kwargs = kwargs.get("chat_template_kwargs", {}) or {}
self._initial_in_reasoning = chat_kwargs.get("thinking_mode") == "enabled"
self._reasoning_active_streaming = self._initial_in_reasoning
```

非流式解析中，若初始状态为真且生成内容没有新的 `<mm:think>`，代码直接以结束标签切分，而不是把整段误判成 `content`：

```python
if self._initial_in_reasoning and self.start_token not in model_output:
    reasoning, end, content = model_output.partition(self.end_token)
    if not end:
        return model_output, None
    return reasoning, content or None
```

因此在 `thinking_mode="enabled"` 下，`计划</mm:think>最终答案` 会被解析成 `reasoning="计划"`、`content="最终答案"`。若模型还未生成结束标签，整段内容仍属于 `reasoning`；流式模式首次收到 chunk 时也会将 `_reasoning_active_streaming` 重置为这个初始状态。
这个设计让“chat模板预填”和“模型自行生成完整标签”两种输出形式对客户端表现一致。

### 2. 以文本边界做展示解析，以 token 序列做状态和计数

标签虽然在 tokenizer 中有对应词表项，但实际生成和传输并不保证它恰好作为一个完整 token 或一个完整流式 chunk 到达。例如，`</mm:think>` 可以分成 `</mm:` 与 `think>` 两个 chunk。若见到第一个 chunk 就立即输出，会把内部控制标记泄露给客户端。

展示层优先对累计的**文本**做切分：`_visible_segments` 使用 `partition()` 查找完整的开始/结束标签；若结尾只是某个标签的前缀，`_strip_partial_marker_suffix()` 会暂不展示它：

```python
reasoning, end, content_after = after_start.partition(self.end_token)
if end:
    return reasoning or None, (content_before + content_after) or None

reasoning = self._strip_partial_marker_suffix(reasoning, self.end_token)
return reasoning or None, content_before or None
```

例如累计文本为 `<mm:think>推导中</mm:` 时，`</mm:` 是结束标签的前缀，函数只返回 `推导中`；下一 chunk 到达后拼成完整的 `</mm:think>`，才切换到 `content`。`_visible_delta(previous, current)` 再只发出相对上一轮新增的可见文本，避免流式重复。

与此同时，解析器也编码开始/结束标记为 token-id 序列（而不是假设只有一个 id），用于框架内部的推理结束判断、content token 提取与 token 统计：

```python
if self._contains_token_sequence(delta_ids, self._end_token_ids):
    return True
if self._ends_with_token_sequence_prefix(input_ids, self._end_token_ids):
    return False  # 结束标记尚未完整，继续等待
```

这里“文本解析”和“token 序列判断”各司其职：前者保证 API 展示正确，后者让调度/计数逻辑能在标记被编码为多个 token 时仍正确工作。两者一起解决了 token 边界与网络 chunk 边界都不稳定的问题。

### 3. 容错处理与 reasoning token 计数

首先，解析器对模型偶发生成的开头孤立结束标签做了定向容错：只有输出**开头**的 `</mm:think>` 会被剥离，随后内容作为普通答案返回：

```python
if not self._initial_in_reasoning and model_output.startswith(self.end_token):
    content = model_output[len(self.end_token):]
    return None, content or None
```

这是一个克制的规则。比如 `正文 </mm:think> 仍是正文` 中间的非配对结束标签不会被静默删除，仍然保留在 `content`；这样既能恢复常见的“多余收尾标签”问题，也不会随意改写模型本意。

其次，`count_reasoning_tokens()` 用 `depth` 记录当前是否位于思考块内，而不是简单用“总 token 数减去标签 token 数”。初始化时，`enabled` 模式的深度从 1 开始；遇到起始标签深度加 1，遇到结束标签深度减 1，只有 `depth > 0` 的普通 token 才计入：

```python
count = 0
depth = 1 if self._initial_in_reasoning else 0
while i < len(token_ids):
    if tuple(token_ids[i : i + len(self._start_token_ids)]) == self._start_token_ids:
        depth += 1
        i += len(self._start_token_ids)
    elif tuple(token_ids[i : i + len(self._end_token_ids)]) == self._end_token_ids:
        if depth > 0:
            depth -= 1
        i += len(self._end_token_ids)
    else:
        if depth > 0:
            count += 1
        i += 1
```

这样做有两个结果：标签本身不会计为 reasoning token；在 `enabled` 模式中，即使生成文本没有再次出现起始标签，结束标签之前的 token 也会被正确计入推理消耗。它也通过深度变量保持了对重复或嵌套起始标记的稳健性。

服务启动时的配置如下：

```bash
vllm serve ${WEIGHT_PATH} \
  --reasoning-parser minimax_m3 \
  ...
```

# tool-call parser 作用和实现原理

## 作用：把模型文本还原成标准函数调用

工具调用时，模型生成的并不是 OpenAI API 中已经结构化好的 `tool_calls` JSON，而是 MiniMax-M3 约定的一种带命名空间前缀的 XML 风格文本。例如：

```xml
]<]minimax[>[<tool_call>
]<]minimax[>[<invoke name="get_weather">
]<]minimax[>[<location>Shanghai]<]minimax[>[</location>
]<]minimax[>[</invoke>
]<]minimax[>[</tool_call>
```

启用 tool-call parser 后，服务将其转为 API 中的函数名和 JSON 参数，大意如下：

```json
{
  "tool_calls": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "arguments": "{\"location\":\"Shanghai\"}"
      }
    }
  ]
}
```

这使 Agent 框架无需理解模型私有的标记格式，可直接执行函数、回传 `tool` 消息，再由模型生成下一步回复。

## 原理：Rust 状态机 + Schema 驱动的参数构造

Python 侧的 `MinimaxM3ToolParser` 是一个适配层，声明解析器名和工具调用起始标记；真正的增量语法解析在 vLLM 的 Rust tool-parser 中完成。解析器按事件读取 `<tool_call>`、`<invoke name="…">`、参数开始/结束标签和命名空间标记，并维护“正文、工具块、调用、参数嵌套”等状态。

下面结合 `vllm/tool_parsers/minimax_m3_tool_parser.py` 和 `rust/src/parser/src/tool/minimax_m3.rs` 的代码，展开几个核心能力。

### 1. Python 适配层与 Rust 流式状态机

Python 类本身只把 vLLM 的通用 `RustToolParser` 桥接到 M3 的 Rust 实现，并声明当前格式的起始标记：

```python
class MinimaxM3ToolParser(RustToolParser):
    rust_parser_name = "MinimaxM3ToolParser"
    tool_call_start_token = "]<]minimax[>[<tool_call>"
```

Rust 实现维护三个状态：普通文本 `Text`、正在解析工具块 `ToolBlock` 和完成工具块后的 `Done`。每一个 chunk 先追加到 `buffer`，再尽可能解析完整事件；没有完整事件的残片继续留在 buffer，等待下一 chunk：

```rust
enum MinimaxM3Mode {
    Text,
    ToolBlock { invoke_end_scan: MarkerScanState },
    Done,
}

fn parse_into(&mut self, chunk: &str, output: &mut ToolParserOutput) -> Result<()> {
    self.buffer.push_str(chunk);
    while let Some((event, consumed_len)) = parse_buffered_event(&self.buffer, |input| {
        parse_next_minimax_m3_event(input, &mut self.mode)
    })? {
        self.apply_event(event, output)?;
        self.buffer.drain(..consumed_len);
    }
    Ok(())
}
```

例如命名空间标记 `]<]minimax[>[<tool_call>` 即使被网络切成若干 chunk，也不会被当作普通文本输出；测试中将完整调用每 3 个字符切分，最终仍能得到一个正确的工具调用。这正是 `buffer + parse_buffered_event` 的价值。

### 2. 多调用：以完整 `<invoke>` 为最小提交单元，顺序编号

解析器进入工具块后，会反复解析 `<invoke name="…">…</invoke>`，直到遇到 `</tool_call>`。每识别到一个**完整**的 `<invoke>`，就将其转换后推入输出，并用 `emitted_tool_count` 填充 `tool_index`：

```rust
MinimaxM3Event::Invoke { name, params } => {
    let arguments = self.tool_parameters.convert_params_with_schema(&name, params);
    let arguments = serde_json::to_string(&arguments)?;
    output.push_call(ToolCallDelta {
        tool_index: self.emitted_tool_count,
        name: Some(name),
        arguments,
    });
    self.emitted_tool_count += 1;
}
```

因此，一个工具块里连续生成两个调用：

```xml
]<]minimax[>[<invoke name="get_weather">…Seattle…</invoke>
]<]minimax[>[<invoke name="get_weather">…NYC…</invoke>
```

会得到两个调用，索引依次为 `0`、`1`。源码测试也明确验证了这一点。这里需要更正一个容易产生的误解：当前 Rust 实现并非在工具名或参数尚未闭合时就输出“半截 arguments”；它以**完整的 `<invoke>` 块**为提交边界。这样可以避免客户端在收到不完整参数时过早执行工具。

此外，工具块之前的普通文本会保留，例如 `Let me check. <tool_call>…` 中的前缀会以文本事件输出；工具块结束后状态进入 `Done`，后续文本被忽略。这符合一次 assistant 回复以工具调用作为最终动作的语义。

### 3. 递归参数：从 XML 标签树到 `ParamInput`

M3 在每个结构化标签前加命名空间前缀，参数本身可以嵌套。解析单个参数时，`parameter_element()` 读取开始标签、递归读取内容、再校验同名结束标签：

```rust
fn parameter_element(input: &mut &str) -> ModalResult<ParamElement> {
    let name = open_element_tag(input)?.to_string();
    let value = element_body(input, &name)?;
    close_element_tag(input, &name)?;
    Ok(ParamElement { name, value })
}
```

`element_body()` 遇到子元素时再次调用 `parameter_element()`，叶子节点保留为 `ParamInput::Text`，非叶子节点保留为 `ParamInput::Elements`：

```rust
if input.starts_with(ELEMENT_START) {
    elements.push(parameter_element(input)?); // 递归下降
    continue;
}

if elements.is_empty() {
    Ok(ParamInput::Text(text))
} else {
    Ok(ParamInput::Elements(elements))
}
```

例如下面的模型输出表达一个嵌套对象：

```xml
]<]minimax[>[<shipping>
]<]minimax[>[<city>Singapore]<]minimax[>[</city>
]<]minimax[>[<zip>018956]<]minimax[>[</zip>
]<]minimax[>[</shipping>
```

中间结构可理解为 `ParamInput::Elements([city, zip])`，随后再由 schema 转成：

```json
{"shipping":{"city":"Singapore","zip":18956}}
```

数组也沿用同一棵标签树：当 schema 声明字段为 `array` 时，子元素按出现顺序收集为数组；对象字段则按子元素名称组装。对于“文本与子标签混合”的内容，解析器会把文本保留在 `$text` 字段，并在发生字段名冲突时自动增加 `$` 前缀，避免悄悄丢失信息。

### 4. Schema 类型转换与安全回退

解析阶段只知道标签及其文本，类型判断发生在 `convert_params_with_schema()`。构造解析器时，它会从当前请求的 `tools` 中读取每个函数的 `parameters` JSON Schema：

```rust
tool_parameters: ToolSchemas::from_tools(tools),
// 每个完整 invoke：
let arguments = self.tool_parameters.convert_params_with_schema(&name, params);
```

转换器支持 `string`、`integer`、`number`、`boolean`、`object`、`array` 等类型。例如模型文本是：

```xml
]<]minimax[>[<whole>5.0]<]minimax[>[</whole>
]<]minimax[>[<flag>true]<]minimax[>[</flag>
]<]minimax[>[<items>[1,2]]<]minimax[>[</items>
```

若工具 schema 将 `whole` 声明为 number、`flag` 声明为 boolean、`items` 声明为 array，结果会是：

```json
{"whole":5.0,"flag":true,"items":[1,2]}
```

这一步不是无条件强转：代码会先尝试按 schema 解析，未知参数、未知工具或转换失败时回退为原始字符串；而结构化输入在没有 schema 时回退为对象。因此解析失败不会凭空把值改成错误类型，调用方仍应在真正执行工具前完成自身的业务校验与权限校验。

### 5. 流式收尾与错误边界

流式过程中，尚未闭合的 `<invoke>` 不会产生工具调用；测试向解析器只输入 `<tool_call><invoke name="get_weather">` 后，输出中没有 calls。流结束时由 `finish()` 决定如何处理剩余 buffer：

```rust
match self.mode {
    MinimaxM3Mode::Text => output.push_text(&self.buffer),
    MinimaxM3Mode::ToolBlock { .. } => {
        if !self.buffer.trim_start().is_empty() {
            return Err(parsing_failed!("incomplete MiniMax M3 tool call"));
        }
    }
    MinimaxM3Mode::Done => {}
}
```

也就是说，只要工具块内没有遗留未完成的非空片段（例如只有起始标记，或完整的 `<invoke>` 后只剩空白），解析器可以正常结束；如果调用名、参数或结束标记等只到了一半，则显式报错 `incomplete MiniMax M3 tool call`。非法的参数标签也会在解析时快速失败。这个边界确保服务不会把损坏或截断的模型文本包装成看似有效的函数调用。

建议同时启用自动工具选择、推理解析和工具调用解析：

```bash
vllm serve ${WEIGHT_PATH} \
  --reasoning-parser minimax_m3 \
  --enable-auto-tool-choice \
  --tool-call-parser minimax_m3 \
  ...
```

## `tool_choice`：请求侧如何决定是否使用工具

`--enable-auto-tool-choice` 是服务端能力开关，而请求中的 `tool_choice` 才是当前这一次调用是否、以及如何使用工具的指令。以下说明以 `/v1/chat/completions` 为准：该接口中 `tool_choice` 未指定时默认值为 `"none"`。

| `tool_choice` | 含义 | 是否可能返回结构化 `tool_calls` | 所需服务端配置 |
| --- | --- | --- | --- |
| 未指定 / `"none"` | 本轮不使用工具 | 否 | 无特殊要求 |
| `"auto"` | 模型自行决定直接回答还是调用工具 | 是，取决于模型是否选择调用 | `--enable-auto-tool-choice` 和 `--tool-call-parser minimax_m3` |
| `"required"` | 要求模型调用某个可用工具 | 是 | `--tool-call-parser minimax_m3` |
| 指定函数 | 要求模型调用指定函数 | 是 | `--tool-call-parser minimax_m3` |

例如，自动工具选择请求应同时给出 `tools` 和 `tool_choice: "auto"`：

```json
{
  "model": "minimax-m3",
  "messages": [{"role": "user", "content": "查询上海天气"}],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }
  ],
  "tool_choice": "auto"
}
```

这里的职责边界是：`tools` 提供函数定义，`tool_choice` 声明本轮调用策略，`--enable-auto-tool-choice` 允许模型执行“自主选择”，而 `--tool-call-parser` 把模型生成的私有标记解析为标准 `tool_calls`。它们都不会执行函数；调用方收到 `tool_calls` 后仍需自行完成参数校验、权限控制、工具执行和结果回传。

当 `tool_choice` 未指定或显式为 `"none"` 时，vLLM 不会在响应中返回结构化 `tool_calls`。即使模型意外输出了类似工具调用的文本，服务也会避免把它解析成可执行调用，以防止幻觉调用被误执行。注意，是否将 `tools` 定义从 prompt 中排除由额外的服务端选项 `--exclude-tools-when-tool-choice-none` 控制；这不会改变“不返回结构化调用”的行为。

请求中还需要提供 `tools` 定义，并设置 `tool_choice: "auto"`（或按业务强制指定工具）。如果希望降低工具调用前的时延，可在该轮请求中将 `thinking_mode` 设为 `disabled`；需要复杂规划时则使用 `enabled` 或 `adaptive`。

## 参考代码位置

- vLLM-Ascend 的 MiniMax-M3 使用文档：`docs/source/tutorials/models/MiniMax-M3.md`，包含部署参数、三种思考模式和调用示例。
- vLLM 的推理解析器：`vllm/reasoning/minimax_m3_reasoning_parser.py`，包含非流式/流式解析、半标记处理和 reasoning token 计数。
- vLLM 的工具调用适配层：`vllm/tool_parsers/minimax_m3_tool_parser.py`；Rust 核心解析器：`rust/src/parser/src/tool/minimax_m3.rs`。
