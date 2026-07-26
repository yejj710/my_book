# reduce_sampling简介

`enable_reduce_sampling` 不是 vLLM/vLLM-Ascend 的对外 CLI 参数；它是 vLLM-Ascend 内部 rejection sampler / Triton kernel 里的布尔参数。真正给用户用的开关叫：

```
--additional-config '{"enable_reduce_sample": true}'
```

vLLM 主仓库里没有这个特性开关；它属于 vLLM-Ascend。vLLM-Ascend release notes 也写了这是实验特性，用来降低 TP 分布式 greedy、top-k/top-p、rejection sampling 路径的通信开销；后来又重构以支持 DFlash 和 MTP，并修过 `top_k` / `top_p` 为 `None` 的问题。

# 用法详解

**怎么用**

在线服务：

```
vllm serve /path/to/model \
  --tensor-parallel-size 4 \
  --additional-config '{"enable_reduce_sample": true}'
```

离线 Python：

```
from vllm import LLM

llm = LLM(
    model="/path/to/model",
    tensor_parallel_size=4,
    additional_config={"enable_reduce_sample": True},
)
```

注意是 `enable_reduce_sample`，不是 `enable_reduce_sampling`。默认值是 `False`。

# 原理

普通 TP 下，lm_head/vocab 是按 rank 切分的。传统采样通常要把每个 rank 的 logits 拼成全词表 logits，再做 argmax/top-k/top-p/rejection sampling，通信量接近 `batch_size * vocab_size`。

开启 reduce sampling 后，vLLM-Ascend 尽量不 gather 全词表：

- greedy：每个 rank 只算本地最大 logit 和全局 token id，然后 all-gather 这些“小结果”，再选全局最大。
- top-k/top-p：每个 rank 先做本地 top-k，all-gather 候选 token 的 logits 和全局 id，再在压缩候选集合上做 top-k/top-p 与随机采样。
- speculative decoding / rejection sampling：target logits/probs 变成 `[num_tokens, selected_vocab_size]`，另有 `target_indices` 把压缩候选位置映射回全局 vocab id；验收 draft token 时在候选集合里查 token，恢复采样时再把选中的候选 id 映射回全局 id。

一句话：它把“传全词表 logits 后采样”改成“各 rank 先局部筛选/归约，只传必要候选或局部最值”，从而降低 TP 通信和内存压力。收益主要出现在 `tensor_parallel_size > 1`，尤其是 greedy、有限 `top_k`、spec decode/rejection sampling 场景。

参考来源：vLLM-Ascend [Additional Configuration](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html)、[Release Notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html)、PR [#8308](https://github.com/vllm-project/vllm-ascend/pull/8308)、PR [#9735](https://github.com/vllm-project/vllm-ascend/pull/9735)。



## top-k/top-p 采样

真正能显著减少通信/softmax 范围的是显式配置有限 top-k，比如：

```
{
  "temperature": 1.0,
  "top_p": 0.95,
  "top_k": 20
}
```

实践上常见值是 `20 / 40 / 50`。如果目的是让 Ascend 的 reduce-sample 优化生效，`top_k=20` 是一个常见起点；TP=16 时候选集合大小约是：

```
top_k * tp_size = 20 * 16 = 320
```

而不是全 vocab，比如几十万 token。

**为什么 logits 可以按词表做 TP 切分**

最后一层 lm_head 本质是：

```
hidden: [batch, hidden_size]
lm_head weight: [hidden_size, vocab_size]
logits = hidden @ lm_head_weight
```

词表维度可以切，是因为每个 token 的 logit 都是独立的一列矩阵乘结果。

简单图：

```mermaid
flowchart LR
    H["hidden state<br/>[B, H]"]

    W0["TP0 lm_head shard<br/>vocab 0..24999"]
    W1["TP1 lm_head shard<br/>vocab 25000..49999"]
    W2["TP2 lm_head shard<br/>vocab 50000..74999"]
    W3["TP3 lm_head shard<br/>vocab 75000..99999"]

    L0["local logits TP0<br/>[B, V/4]"]
    L1["local logits TP1<br/>[B, V/4]"]
    L2["local logits TP2<br/>[B, V/4]"]
    L3["local logits TP3<br/>[B, V/4]"]

    H --> W0 --> L0
    H --> W1 --> L1
    H --> W2 --> L2
    H --> W3 --> L3

    L0 --> G["global sampling / reduce-sample"]
    L1 --> G
    L2 --> G
    L3 --> G
```



每个 TP rank 都有同一个 `hidden`，但只持有一段词表对应的 lm_head 权重：

```
rank0 算 token 0..24999 的 logits
rank1 算 token 25000..49999 的 logits
rank2 算 token 50000..74999 的 logits
rank3 算 token 75000..99999 的 logits
```

所以本地 token index 要加 offset：

```
global_token_id = local_token_id + rank * vocab_per_rank
```

在 `reduce_sample` 里，工作方式大概是：

```
1. 每个 TP rank 对自己的 local logits 做 top_k
2. 得到 local top_k values + local token ids
3. local token ids 加 rank offset，变成 global token ids
4. all_gather 所有 rank 的 top_k 候选
5. 在 top_k * tp_size 候选集合上做 top_p / softmax / sample
```

示例，假设 `TP=4, top_k=2`：

```
TP0 vocab[0..24]      -> top2: token 3,  token 17
TP1 vocab[25..49]     -> top2: token 31, token 44
TP2 vocab[50..74]     -> top2: token 52, token 70
TP3 vocab[75..99]     -> top2: token 81, token 95

gather 后候选集合:
[3, 17, 31, 44, 52, 70, 81, 95]
```

然后 sampler 只在这 8 个候选上继续处理，而不是在 100 个 token 上处理。真实场景就是把 `100` 换成几十万 vocab，把 `8` 换成 `top_k * TP`。

关键点：如果 `top_k=0`，那没有“小候选集合”，reduce-sample 很难真正 reduce；如果你只用 `top_p=0.95`，为了知道累计概率覆盖哪些 token，通常还是需要看全局排序/全局分布。

