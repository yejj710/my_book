# vllm ascend eagle3走读

## eagle3 + 采样过程

可以把 EAGLE3 + `num_speculative_tokens=3` 想成一个流水线：

每一轮目标模型正常跑一次，然后 draft model 追加猜 3 个 token；下一轮目标模型一次性验证这 3 个 token，决定接受几个。

**一轮大概长这样**

假设当前上下文是：

```
prefix = A B C
```

目标模型先做正常 decode，算出下一个 token，比如：

```
target normal sample -> x0
prefix = A B C x0
```

然后 EAGLE3 draft model 开始工作。它不是重新跑完整大模型，而是拿目标模型刚才产生的 hidden states、token ids、position 等信息作为输入，快速预测后面 3 个 token：

```
draft model predicts: d1 d2 d3
candidate = A B C x0 d1 d2 d3
```

代码上这一步在 [model_runner_v1.py (line 1894)](vllm-ascend/vllm_ascend/worker/model_runner_v1.py:1894) 调 `self.drafter._propose(...)`，EAGLE3 proposer 里会先处理 target hidden states，然后循环生成 draft token。核心逻辑在 [llm_base_proposer.py (line 443)](vllm/vllm/v1/spec_decode/llm_base_proposer.py:443)。

对于 MTP3，draft 不是一次只返回一个，而是返回：

```
draft_token_ids.shape = [batch_size, 3]
```

**下一轮：目标模型验证 draft**

下一轮目标模型会把上轮 draft 的 `d1 d2 d3` 一起放进目标模型跑。目标模型会得到这些位置的真实 logits，也就是：

```
q1 = target 的 P(next | A B C x0)
q2 = target 的 P(next | A B C x0 d1)
q3 = target 的 P(next | A B C x0 d1 d2)
bonus = target 的 P(next | A B C x0 d1 d2 d3)
```

然后 rejection sampler 拿：

```
draft tokens: d1 d2 d3
target logits: q1 q2 q3 + bonus
draft probs: 可选
```

来决定接受多少 draft token。入口在 [rejection_sampler.py (line 147)](/home/yejj/0240/vllm-ascend/vllm_ascend/sample/rejection_sampler.py:147)，最后调用 [rejection_sample (line 227)](/home/yejj/0240/vllm-ascend/vllm_ascend/sample/rejection_sampler.py:227)。

**接受规则**

如果是 greedy，逻辑很好理解：

```
如果 d1 == target_argmax(q1)，接受 d1
如果 d2 == target_argmax(q2)，接受 d2
如果 d3 == target_argmax(q3)，接受 d3
如果三个都接受，再额外接受 bonus token
```

所以最多一次推进 4 个 token：`3 个 draft + 1 个 bonus`。

如果中间某个不匹配，比如：

```
d1 接受
d2 拒绝
```

那输出就是：

```
接受 d1
用 target 在 q2 位置采样/选择一个替代 token r2
停止检查 d3
```

也就是说后面的 draft token 会被丢掉。

如果是 random sampling，也就是你现在的 `temperature=1.0, top_p=0.95`，理论上会用概率比做 rejection sampling：

```
接受概率 ~= min(1, target_prob(d_i) / draft_prob(d_i))
```

如果拒绝，就从 target 和 draft 的差分分布里采一个 recovered token。这里就需要 `draft_probs`。而你现在 warning 的点正是：走到了 random sampling 路径，但 `draft_probs is None`，所以只能走一个降级/近似路径。

**结合你现在配置**

你的配置是 EAGLE3 + MTP3：

```
{"method":"eagle3","num_speculative_tokens":3}
```

但没有显式配置：

```
"draft_sample_method": "probabilistic"
```

vLLM 默认是 `draft_sample_method="greedy"`，所以 draft model 只给 `d1 d2 d3`，不保留完整 `draft_probs`。这就是为什么接受流程还能跑，但 random rejection sampler 会提示“draft_probs is None”。

一句话版：

```
目标模型正常生成/验证，draft model 快速猜 3 个未来 token；
下一轮目标模型一次性验证这 3 个，按顺序接受直到第一个拒绝；
如果 3 个全接受，再吃一个 bonus token。
```
