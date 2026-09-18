# 一次 vLLM 调度中如何区分 Prefill、Decode，以及 kernel 如何获得正确数据

本文基于当前本地代码版本：

- vLLM：`/home/yjj/project/vllm`
- vLLM-Ascend：`/home/yjj/project/vllm-ascend`

讨论一次 scheduler 调度产生 mixed batch 后，从 Scheduler 到 Worker、ModelRunner、Attention Metadata、最终 kernel dispatch 的完整链路。

## 1. Scheduler 不先把请求分成 Prefill 队列和 Decode 队列

vLLM V1 Scheduler 的核心设计是统一的 token-difference 调度。源码中明确说明：Scheduler 内部没有独立的 “prefill phase” 和 “decode phase”。

每个请求主要维护：

```
request.num_prompt_tokens
# 原始 prompt token 数

request.num_computed_tokens
# 已经完成计算、已有 KV cache 的 token 数

request.num_tokens
# prompt token + 已接受的输出 token 数

request.num_tokens_with_spec
# num_tokens + speculative draft token 数
```

一次调度时，Scheduler 计算请求还需要处理多少 token：

```
num_new_tokens = (
    request.num_tokens_with_spec
    + request.num_output_placeholders
    - request.num_computed_tokens
)
```

因此，Scheduler 的直接输出是：

```
SchedulerOutput.num_scheduled_tokens = {
    request_id_1: n1,
    request_id_2: n2,
    ...
}
```

它只表达“这个请求本轮要算多少 token”，而不是直接写：

```
request_id_1: "prefill"
request_id_2: "decode"
```

## 2. 请求语义上如何判断 Prefill 和 Decode

如果要严格判断一个请求是否仍在 prefill 阶段，使用：

```
is_prefill = (
    request.num_computed_tokens
    < request.num_prompt_tokens
)

is_decode = (
    request.num_computed_tokens
    >= request.num_prompt_tokens
)
```

含义如下：

```
num_computed_tokens < num_prompt_tokens
    prompt 还没有全部计算完成
    当前请求语义上仍是 prefill

num_computed_tokens >= num_prompt_tokens
    prompt 已完成
    当前请求进入 autoregressive decode
```

例如：

```
prompt 长度 = 1000

num_computed_tokens = 0
=> 初始 prefill

num_computed_tokens = 512
=> chunked prefill

num_computed_tokens = 1000
=> prompt 已完成

下一轮生成第一个输出 token 后：
num_tokens = 1001
num_computed_tokens = 1000
=> 需要计算 1 个 token，属于 decode
```

这个语义判断在 Ascend ModelRunner 中被显式构造为每请求布尔数组：

```
is_prefilling = (
    num_computed_tokens_cpu
    < num_prompt_tokens_cpu
)
```

随后传入 `CommonAttentionMetadata`。

## 3. Prefill 语义和 Decode Kernel 并不严格一一对应

需要区分两个概念：

```
请求语义阶段：
    该请求的 prompt 是否已经计算完成？

kernel 执行类别：
    本轮请求的 query 长度和计算形态更像 prefill，还是更像 decode？
```

例如 prefix cache 命中场景：

```
prompt 长度 = 1000
本地或远端 KV cache 命中 = 999
num_computed_tokens = 999
本轮 num_scheduled_tokens = 1
```

从请求语义看：

```
999 < 1000
```

所以它仍然是 prefill。

但从计算形态看，本轮只有一个 query token，与普通 decode 非常相似。因此某些 attention backend 会让它走 decode kernel，以获得更高效的单 token paged-attention 路径。

所以，不能使用下面的规则判断请求语义：

```
num_scheduled_tokens == 1
```

因为它可能是：

```
真正的 decode
缓存命中的 prefill 尾部
chunked prefill 的 short extend
spec decode 的一部分
```

## 4. Scheduler 输出的 batch 起初可以是乱序 mixed batch

Scheduler 的执行顺序通常是：

```
先调度 RUNNING 请求
再调度 WAITING 请求
```

因此一个 batch 可能是：

```
request A: decode，1 token
request B: chunked prefill，128 tokens
request C: decode，1 token
request D: 新 prefill，256 tokens
```

此时 SchedulerOutput 中的顺序不保证是：

```
decode 在前，prefill 在后
```

这个顺序调整主要由 ModelRunner 根据 attention backend 的需要完成。

## 5. ModelRunner 对请求重排

对于需要拆分 prefill/decode kernel 的 attention backend，ModelRunner 会在更新 persistent `InputBatch` 后重排请求：

```
self.input_batch.condense()
self._may_reorder_batch(scheduler_output)
```

重排后的逻辑区域是：

```
decode → short_extend → long_extend → pure_prefill
```

具体含义：

```
decode:
    num_scheduled_tokens <= decode_threshold
    且 prompt 已经完成

short_extend:
    num_scheduled_tokens <= decode_threshold
    但 prompt 尚未完成

long_extend:
    num_scheduled_tokens > decode_threshold
    且已有历史 KV context

pure_prefill:
    num_computed_tokens == 0
    第一次计算 prompt
```

其中：

```
done_prefilling = (
    num_computed_tokens
    >= num_prompt_tokens
)
```

用于区分真正 decode 与仍处于 prompt 阶段的 extend。

默认 `decode_threshold` 为 1；开启 speculative decoding 后，通常会变为：

```
decode_threshold = 1 + num_spec_tokens
```

因为一次 decode 可能需要同时验证多个 draft token。

## 6. 重排后，输入 token 如何组织

假设重排后的请求为：

```
D1: decode，query_len = 1
D2: decode，query_len = 1
P1: chunked prefill，query_len = 4
P2: prefill，query_len = 128
```

对应：

```
num_scheduled_tokens = [1, 1, 4, 128]
```

ModelRunner 构造：

```
req_indices = np.repeat(
    np.arange(num_reqs),
    num_scheduled_tokens,
)
```

得到：

```
req_indices =
[
    0,
    1,
    2, 2, 2, 2,
    3, 3, 3, ..., 3
]
```

同时构造 cumulative query offsets：

```
query_start_loc = [0, 1, 2, 6, 134]
```

于是当前 forward 中的扁平 token 顺序是：

```
token index:
0                    -> D1 的 token
1                    -> D2 的 token
2 ~ 5                -> P1 的 4 个 token
6 ~ 133              -> P2 的 128 个 token
```

`input_ids`、`positions`、`slot_mapping`、`hidden_states`、`q`、`k`、`v` 都遵循这个 token 顺序。

也就是说，QKV projection 不会重排 token：

```
q = q_proj(hidden_states)
k = k_proj(hidden_states)
v = v_proj(hidden_states)
```

所以最终 `q` 的第一维仍与上述 flattened token 顺序严格一致。

## 7. Attention Metadata 如何生成 decode/prefill 边界

在请求重排后，attention metadata builder 根据 `query_start_loc` 计算每条请求本轮的 query length：

```
query_lens = (
    query_start_loc[1:]
    - query_start_loc[:-1]
)
```

然后得到：

```
num_decodes
num_prefills
num_decode_tokens
num_prefill_tokens
```

对于前面的例子：

```
query_start_loc = [0, 1, 2, 6, 134]

num_decodes = 2
num_prefills = 2
num_decode_tokens = 2
num_prefill_tokens = 132
```

因此 attention 中使用：

```
q[:num_decode_tokens]
```

得到：

```
D1、D2 的 token
```

使用：

```
q[num_decode_tokens:]
```

得到：

```
P1、P2 的 token
```

即：

```
q =
| D1 | D2 | P1 P1 P1 P1 | P2 ... P2 |

q[:2]
| D1 | D2 |

q[2:]
| P1 P1 P1 P1 | P2 ... P2 |
```

## 8. `q[:num_decode_tokens]` 中不一定全是语义 Decode

这是最容易混淆的点。

默认情况下，某些 backend 会将 `short_extend` 也视作 decode-like：

```
decode-like region:
    真正 decode
    以及 query_len 很短的 chunked prefill / cached prefill
```

所以：

```
q[:num_decode_tokens]
```

更准确的含义是：

```
应该使用 decode kernel 的 token
```

而不是：

```
一定来自语义 decode 请求的 token
```

同理：

```
q[num_decode_tokens:]
```

表示：

```
应该使用 prefill kernel 的 token
```

并不一定只包含“首次、无 KV 的完整 prompt prefill”；它也可能包含 long extend 或带部分 prefix cache 的 chunked prefill。

某些场景，例如 PCP，会设置：

```
treat_short_extends_as_decodes = False
```

这时即使 query 很短，只要请求语义上仍在 prefill：

```
num_computed_tokens < num_prompt_tokens
```

它仍会被放入 prefill 区域。

## 9. Attention kernel 如何知道该拿哪些数据计算

Attention kernel 不只接收 `q`，还会接收和它完全同顺序、同切片语义的 metadata。

对于 decode 部分，kernel 通常获得：

```
q[:num_decode_tokens]

block_table[:num_decodes]

seq_lens[:num_decodes]

query_start_loc[:num_decodes + 1]
```

含义：

```
q:
    当前 decode-like query token

block_table:
    每条请求在 paged KV cache 中对应的 block 映射

seq_lens:
    每条请求当前 KV context 的长度

query_start_loc:
    decode token 在扁平 q 中的请求边界
```

对于 prefill 部分，kernel 通常获得：

```
q[num_decode_tokens:]

block_table[num_decodes:]

seq_lens[num_decodes:]

rebased_prefill_query_start_loc
```

注意 prefill 部分的 cumulative offsets 需要减去前面的 decode token 数，使其从 0 开始。例如：

```
原始 query_start_loc:
[0, 1, 2, 6, 134]

num_decode_tokens = 2

prefill 对应 offsets:
[0, 4, 132]
```

这样 prefill kernel 看到的局部 token buffer 和 offsets 是一致的。

## 10. Decode kernel 和 Prefill kernel 的数据差异

Decode kernel 通常处理：

```
query_len 很短，常见为 1
读取大量历史 KV cache
attention 更偏 memory-bound
适合 paged attention / decode graph
```

它需要的数据是：

```
当前 query
paged KV cache
block table
当前 sequence length
```

Prefill kernel 通常处理：

```
query_len 较长
当前 chunk 内 token 之间也需要做 causal attention
可能存在历史 KV context
attention 更偏 compute-bound
适合 flash attention / fused attention
```

它需要的数据是：

```
当前 prefill query/key/value chunk
历史 paged KV cache
block table
chunk 的 cumulative query lengths
每条请求的总 sequence length
causal mask 或等价的 causal metadata
```

两种 kernel 都依赖同一份 request state，但切片方式和执行算法不同。

## 11. 一次 `model.forward()` 可以连续调用两个 kernel

对 mixed batch 来说，通常不是：

```
一次 model.forward() 只执行 prefill
```

或：

```
一次 model.forward() 只执行 decode
```

而是：

```
一次 model.forward()
    │
    ├── embedding / RMSNorm / Linear / MLP / MoE
    │   对扁平后的全部 token 一起计算
    │
    ├── Attention Layer
    │   ├── decode kernel(q[:num_decode_tokens], ...)
    │   └── prefill kernel(q[num_decode_tokens:], ...)
    │
    ├── 下一层 Attention
    │   ├── decode kernel(...)
    │   └── prefill kernel(...)
    │
    └── logits / sampling
```

例如 Ascend 的某些 attention 实现中，mixed `ChunkedPrefill` 会显式执行：

```
decode_out = decode_kernel(
    query[:num_decode_tokens],
    ...
)

prefill_out = prefill_kernel(
    query[num_decode_tokens:],
    ...
)
```

然后分别写回 output 的对应位置：

```
output[:num_decode_tokens] = decode_out

output[num_decode_tokens:] = prefill_out
```

因此输出顺序始终与输入 token 顺序一致。

## 12. 模型自定义 kernel 如何获取阶段信息

普通模型层一般不需要关心 prefill/decode，因为 Linear、RMSNorm、MLP、MoE 等操作直接处理完整的 flattened hidden states 即可。

如果一个模型实现了自己的 prefill/decode 专用 kernel，则可以从 forward context 读取本层 metadata：

```
attn_metadata = get_forward_context().attn_metadata
layer_metadata = attn_metadata[layer_name]
```

然后使用：

```
layer_metadata.num_decodes
layer_metadata.num_prefills
layer_metadata.num_decode_tokens
layer_metadata.prefill
layer_metadata.decode
```

进行切片和 kernel dispatch：

```
if layer_metadata.num_decodes > 0:
    decode_kernel(
        q[:layer_metadata.num_decode_tokens],
        layer_metadata.decode,
    )

if layer_metadata.num_prefills > 0:
    prefill_kernel(
        q[layer_metadata.num_decode_tokens:],
        layer_metadata.prefill,
    )
```

这也是 vLLM-Ascend 中一些 MLA、FA3、MiniMax M3 等实现采用的模式。

## 13. 总结

一次调度到 kernel 的完整关系可以概括为：

```
Scheduler
    不强制区分 prefill/decode 队列
    只决定每个请求本轮计算多少 token
    ↓
SchedulerOutput
    request_id -> num_scheduled_tokens
    ↓
Worker
    不做 prefill/decode 分类
    只把 SchedulerOutput 转给 ModelRunner
    ↓
ModelRunner
    语义阶段：
        num_computed_tokens < num_prompt_tokens
    kernel 形态：
        num_scheduled_tokens <= decode_threshold
    根据 backend 需要重排 request
    ↓
Flattened Input
    [decode-like request tokens][prefill-like request tokens]
    ↓
Attention Metadata
    num_decodes
    num_prefills
    num_decode_tokens
    block_tables
    seq_lens
    query_start_loc
    slot_mapping
    ↓
Attention / Custom Model Kernel
    q[:num_decode_tokens]       -> decode kernel
    q[num_decode_tokens:]       -> prefill kernel
```

最关键的原则是：

```
请求是否处于 Prefill：
    看 num_computed_tokens < num_prompt_tokens

token 应该走哪个 kernel：
    看本轮 query length、backend 策略、重排结果和 metadata

q 的前后切分：
    是 kernel dispatch 边界，不是绝对的请求语义边界
```