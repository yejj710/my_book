# Index Cache

当前 M3 的 `index cache` 是一个**独立的、分页式的 index-K cache**；它不保存 `index_q`，也不和主 attention 的 K/V cache 共用物理 tensor。

```
hidden_states
   │
   ├─ index_q: [token, local_index_heads × D]  → 当前步计算 top-k，用完即弃
   │
   └─ index_k: [token, D]
             │ slot_mapping scatter
             ▼
index-K cache: [num_blocks, block_size, D]
```

其中 `D = sparse_index_dim`，当前 Triton kernel 的稀疏 block 大小是 128。

关键证据：

- M3 的 index cache shape 明确是 `(num_blocks, block_size, head_size)`，没有 KV-head 维；即每个 token 只存一个 `index_k` 向量。[msa_m3.py (line 124)](vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py:124)
- 这个 cache 的 spec 固定 `num_kv_heads=1`，默认 dtype 是 `bfloat16`。[msa_m3.py (line 145)](vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py:145)
- Triton 也按 `[num_blocks, 128, head_dim]` 来读取它。[msa_m3_triton.py (line 53)](vllm-ascend/vllm_ascend/models/minimax_m3/ops/msa_m3_triton.py:53)

写入过程如下：

1. M3 projection 产生 `index_q` 和 `index_k`。`index_q` 宽度是 `local_index_heads × D`，但 `index_k` 只有 `D`；这正是“多个 index-Q heads 共享一个 index-K”的结构。[minimax_m3.py (line 301)](vllm-ascend/vllm_ascend/models/minimax_m3/minimax_m3.py:301)
2. 两者经过各自 RMSNorm 和 RoPE；之后 `index_k` 与主 K/V 一起进入 `_insert_kv`。[minimax_m3.py (line 344)](vllm-ascend/vllm_ascend/models/minimax_m3/minimax_m3.py:344)
3. 主 K/V 用常规 `reshape_and_cache` 写入主 cache；`index_k` 则将 index cache 展平为 `[num_blocks × block_size, D]`，再按 `slot_mapping` 做 NPU scatter 更新。[minimax_m3.py (line 272)](vllm-ascend/vllm_ascend/models/minimax_m3/minimax_m3.py:272)

因此对于逻辑位置 `p`：

```
logical_block = p // block_size
offset        = p % block_size
physical_page = block_table[request, logical_block]

index_k_cache[physical_page, offset, :] = index_k[p, :]
```

`slot_mapping` 和 `block_table` 都来自同一份公共 attention metadata；所以 index cache 与主 K/V cache 使用**同一套逻辑 block 编号/请求映射**，但写入的是各自独立的物理 cache。[msa_m3.py (line 228)](/home/yjj/project/vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py:228)

内存分配层面也验证了这一点：

- `AscendSFAIndexerCacheSpec` 明确写着：调度器把它视为可与主 MLA cache 共享 block id 的 cache，但 model runner 为它分配独立 physical cache tensor。[kv_cache_interface.py (line 108)](/home/yjj/project/vllm-ascend/vllm_ascend/core/kv_cache_interface.py:108)
- V1 runner 先为 indexer 分配原始 K buffer，之后 view 成上述三维 shape；默认 M3 路径没有 scale tensor，因为 `scale_dim=0`。[model_runner_v1.py (line 3993)](/home/yjj/project/vllm-ascend/vllm_ascend/worker/model_runner_v1.py:3993) [model_runner_v1.py (line 4226)](/home/yjj/project/vllm-ascend/vllm_ascend/worker/model_runner_v1.py:4226)
- 最后 cache 根据 `index_cache.prefix` 绑定回 `AscendMiniMaxM3IndexerCache.kv_cache` 属性。[patch_bind_kv_cache.py (line 45)](/home/yjj/project/vllm-ascend/vllm_ascend/patch/worker/patch_bind_kv_cache.py:45)

这也修正了我们刚才讨论 TP 时的一个关键点：**当前实现没有把 `index_kv_cache` 在物理上按 TP rank 切成若干段。** 每个 rank 的 index cache 仍是完整的 `[num_blocks, 128, D]` layout。PR #13142 在 decode 中切的是 `block_table`（也就是“本 rank 要扫描哪些逻辑 block”），而传给 kernel 的 `index_kv_cache` 本身并没有 slice。[msa_m3.py (line 389)](/home/yjj/project/vllm-ascend/vllm_ascend/models/minimax_m3/msa_m3.py:389)

所以更准确地说，PR 做的是 **index-K 的访问/计算分片**，不是这份 M3 index cache 的物理存储分片。