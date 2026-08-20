## 运作原理

vLLM V1 里 chunked prefill 通常默认开启。它的核心思想是：不要让一个超长 prompt 一次性占满整轮 forward，而是把 prefill 拆成多个 chunk，和 decode 请求混合调度。

每一轮调度时，scheduler 有一个总 token 预算：

```
token_budget = max_num_scheduled_tokens
通常等于 max_num_batched_tokens
```

然后大致流程是：

```
1. 优先调度 running 请求
   decode 请求一般每轮只需要 1 个 token
   正在 chunked prefill 的请求也属于 running

2. 扣掉这些请求消耗的 token_budget

3. 如果还有剩余 budget，再从 waiting 队列里调度新的 prefill 请求

4. 如果某个 prefill 请求剩余 token 太多，放不进本轮 budget，
   就只调度其中一段 chunk，后续轮继续补
```

所以：

```
max_num_batched_tokens 控制一次调度的总 token 预算
这个预算同时包含 prefill token 和 decode token
```

## Prefill Chunk Size

chunked prefill 的 chunk size 不是一个固定常量，而是**动态**算出来的。对于单个请求，一轮能 prefill 多少 token，大致是：

```
chunk_size =
min(
  当前请求剩余未计算 token 数,
  当前轮剩余 token_budget,
  long_prefill_token_threshold, 如果配置了且生效
)
```

实际还可能被 KV cache 可用空间、block 对齐、多模态 encoder budget、Mamba 约束等进一步限制。

以下面配置为例：

```
--max-model-len 133000
--max-num-batched-tokens 32768
--long-prefill-token-threshold 2048
--max-num-seqs 16
```

含义是：

```
单请求最大上下文长度: 133000
单轮总 token 预算: 32768
单个长 prefill 请求每轮最多 prefill: 2048
单轮最多调度序列数: 16
```

如果某轮已有 16 个 decode 请求，每个消耗 1 token：

```
剩余预算 = 32768 - 16 = 32752
单个长 prefill chunk = min(32752, 2048) = 2048
```

## 关键参数

```
--max-num-batched-tokens
```

一次调度/一次 forward 最多处理多少 token。它是最核心的吞吐和延迟调节旋钮。

```
--max-num-batched-tokens 32768
```

调大：

```
prefill 一轮能处理更多 token
长 prompt TTFT 可能更好
整体吞吐可能更高
但 decode ITL 可能变差
显存/KV cache 压力更大
```

调小：

```
decode 更容易被保护
ITL 更好
但长 prompt prefill 会拆更多轮
TTFT 和吞吐可能下降
--max-num-seqs
```

一次调度最多同时处理多少条序列/请求。

```
--max-num-seqs 16
```

它限制的是“请求条数”，不是 token 数。实际调度同时受两个限制：

```
请求数 <= max_num_seqs
token 总数 <= max_num_batched_tokens
```

高并发短请求时，`max_num_seqs` 更敏感；长 prompt 场景下，`max_num_batched_tokens` 更敏感。

```
--long-prefill-token-threshold
```

长 prefill 请求的单轮 chunk 上限。

```
--long-prefill-token-threshold 2048
```

如果请求剩余 prefill token 大于这个值，就最多先调度这么多 token。它的作用是避免单个长 prompt 一口气吃掉太多 budget，保护 decode 延迟。

调小：

```
长 prompt 被切得更碎
decode ITL 更稳定
TTFT 可能变差
```

调大：

```
长 prompt prefill 更快
TTFT 可能更好
decode 可能被拖慢
--enable-chunked-prefill
```

开启 chunked prefill。V1 通常默认尽可能开启。

```
--enable-chunked-prefill
```

开启后，`max_num_batched_tokens` 可以小于 `max_model_len`，长 prompt 会被拆块处理。

如果关闭 chunked prefill，则通常要求：

```
max_num_batched_tokens >= max_model_len
```

否则长 prompt 无法一次放进调度预算，可能启动或运行失败。

```
--max-num-partial-prefills
```

允许同时有多少个正在部分 prefill 的请求。

默认一般是：

```
max_num_partial_prefills = 1
```

调大后可以让多个长 prompt 同时分块 prefill，但也更容易和 decode 抢预算。

```
--max-long-partial-prefills
```

在 partial prefill 里，最多允许多少个“长 prompt”同时进行。

它通常配合 `max_num_partial_prefills` 使用。比如允许多个 partial prefill，但限制长 prompt 数量，可以让短 prompt 插队，改善短请求延迟。

**一句话总结**

chunked prefill 就是：vLLM 把长 prompt 的 prefill 拆成多个小块，每轮在 `max_num_batched_tokens` 的总预算内，优先照顾 decode，再用剩余预算做 prefill。`max_num_batched_tokens` 控制整轮预算，`long_prefill_token_threshold` 控制单个长 prefill 每轮最多吃多少，`max_num_seqs` 控制并发序列数。