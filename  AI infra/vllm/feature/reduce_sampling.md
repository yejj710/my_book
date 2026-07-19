`enable_reduce_sampling` 不是 vLLM/vLLM-Ascend 的对外 CLI 参数；它是 vLLM-Ascend 内部 rejection sampler / Triton kernel 里的布尔参数。真正给用户用的开关叫：

```
--additional-config '{"enable_reduce_sample": true}'
```

vLLM 主仓库里没有这个特性开关；它属于 vLLM-Ascend。vLLM-Ascend release notes 也写了这是实验特性，用来降低 TP 分布式 greedy、top-k/top-p、rejection sampling 路径的通信开销；后来又重构以支持 DFlash 和 MTP，并修过 `top_k` / `top_p` 为 `None` 的问题。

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

**原理**

普通 TP 下，lm_head/vocab 是按 rank 切分的。传统采样通常要把每个 rank 的 logits 拼成全词表 logits，再做 argmax/top-k/top-p/rejection sampling，通信量接近 `batch_size * vocab_size`。

开启 reduce sampling 后，vLLM-Ascend 尽量不 gather 全词表：

- greedy：每个 rank 只算本地最大 logit 和全局 token id，然后 all-gather 这些“小结果”，再选全局最大。
- top-k/top-p：每个 rank 先做本地 top-k，all-gather 候选 token 的 logits 和全局 id，再在压缩候选集合上做 top-k/top-p 与随机采样。
- speculative decoding / rejection sampling：target logits/probs 变成 `[num_tokens, selected_vocab_size]`，另有 `target_indices` 把压缩候选位置映射回全局 vocab id；验收 draft token 时在候选集合里查 token，恢复采样时再把选中的候选 id 映射回全局 id。

一句话：它把“传全词表 logits 后采样”改成“各 rank 先局部筛选/归约，只传必要候选或局部最值”，从而降低 TP 通信和内存压力。收益主要出现在 `tensor_parallel_size > 1`，尤其是 greedy、有限 `top_k`、spec decode/rejection sampling 场景。

参考来源：vLLM-Ascend [Additional Configuration](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/configuration/additional_config.html)、[Release Notes](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/release_notes.html)、PR [#8308](https://github.com/vllm-project/vllm-ascend/pull/8308)、PR [#9735](https://github.com/vllm-project/vllm-ascend/pull/9735)。

