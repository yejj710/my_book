DeepSeek V4 的注意力不再是 V3 那种纯 MLA，而是“局部滑窗 + 两种压缩长程注意力交替”的混合结构，核心叫：

- CSA：Compressed Sparse Attention，压缩稀疏注意力
- HCA：Heavily Compressed Attention，高倍率压缩注意力

整体可以理解成：

```
输入 hidden states
        │
        ├── Q：低秩投影 → Partial RoPE
        │
        ├── 局部分支：最近 128 token 的原始 KV
        │
        └── 长程分支
              ├── CSA 层：4:1 压缩 → 索引器选 Top-k
              └── HCA 层：128:1 压缩 → 对全部压缩块做注意力
                         │
         [局部 KV + 长程压缩 KV]
                         │
             Shared K=V Multi-Query Attention
                         │
                分组低秩输出投影
```

### 1. 局部滑窗分支

每个注意力层都保留最近约 128 个未压缩 token：

```
... 历史压缩表示 ... | 最近 128 个原始 token |
                              ↑
                         高精度局部注意力
```

它负责代码中的邻近依赖、短语结构和最新对话内容，避免压缩损失局部细节。

### 2. CSA：低倍率压缩 + 稀疏检索

CSA 大致流程是：

```
原始序列
   │ 每约 4 个 token 做一次可学习的加权压缩
   ▼
压缩 KV 序列，长度约为原序列的 1/4
   │
Lightning Indexer 给压缩位置打分
   │
选出与当前 Query 最相关的 Top-k 项
   ▼
只对这些压缩 KV 计算正式注意力
```

压缩不是简单平均池化，而是通过可学习权重和位置偏置，把一个小窗口汇聚为一条 KV 表示。

Lightning Indexer 是低精度、低维度的检索网络。它先粗略判断历史中的哪些压缩块与当前 Query 有关，然后正式注意力只读取 Top-k 块。因此 CSA 更像“内容寻址的长期记忆”，适合从一百万 token 中找具体信息。

### 3. HCA：高倍率压缩 + 稠密全局注意力

HCA 的结构更简单：

```
原始序列
   │ 每约 128 个 token 压缩为一项
   ▼
长度约为原序列 1/128 的压缩 KV
   │
不做 Top-k，读取此前全部压缩项
   ▼
全局稠密注意力
```

由于序列已经缩短约 128 倍，对所有压缩块做注意力也不太贵。它主要提供全局概要、主题和长距离连续性。

所以两者的分工是：

| 分支 | 压缩率   | 读取方式         | 主要作用         |
| ---- | -------- | ---------------- | ---------------- |
| 滑窗 | 不压缩   | 最近约 128 token | 局部细节         |
| CSA  | 约 4:1   | Top-k 稀疏检索   | 精确寻找远程信息 |
| HCA  | 约 128:1 | 全部压缩项       | 全局概览         |

### 4. 层之间如何排列

V4-Pro 的注意力层大体采用：

```
HCA → HCA → CSA → HCA → CSA → HCA → ...
```

也就是前面用 HCA 建立压缩全局表示，后续 CSA 与 HCA 交错。不同层分别承担“精确检索”和“全局汇总”，而不是在一个层里同时运行两种长程分支。[官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/config.json)

### 5. 每个注意力层的公共结构

CSA 和 HCA 还共享这些设计：

- **Shared K=V MQA**：只有一个共享 KV 头，而且 K、V 使用同一个表示，进一步压缩缓存。
- **Partial RoPE**：只对每个头的一部分维度应用旋转位置编码。
- **Attention Sink**：每个头有一个可学习的 sink，增强长上下文数值稳定性。
- **低秩 Q 投影**：Query 先经过低秩瓶颈再展开为多个头。
- **分组低秩输出投影**：减少大量注意力头合并回隐藏维度时的计算量。

因此一句话概括：

> DeepSeek V4 用滑窗保存局部原文，用 CSA 在远程历史里精确搜索，用 HCA 保存低分辨率的全局记忆，再让两类层交替工作。

这套结构让 V4 支持标准 1M 上下文；DeepSeek 官方称在该长度下，V4-Pro 的单 token 推理 FLOPs 约为 V3.2 的 27%，KV Cache 约为其 10%。[DeepSeek 官方发布说明](https://deepseek.com/en/news/v4-preview/)｜[Hugging Face 架构说明](https://huggingface.co/docs/transformers/en/model_doc/deepseek_v4)