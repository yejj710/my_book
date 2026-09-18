# vLLM 中 KV Block 的管理与 Prefix Cache

vLLM 会先把用于 KV Cache 的 GPU 显存，切成很多固定大小的 **物理 KV block**。

每个 block 可以存放固定数量的 token 的 Key 和 Value。

这个数量由 `block_size` 决定。

------

对于一条请求，vLLM 不要求它的 KV 数据在显存中连续存放。

它会维护一张请求自己的 **block table**：

```
逻辑 block 编号 → 物理 block ID
```

例如，假设一个 block 存 16 个 token：

```
逻辑 token 范围：  0 ~ 15   | 16 ~ 31
逻辑 block：          0      |    1
                       ↓           ↓
物理 block：         17      |    3
```

也就是说，请求的前 16 个 token 的 KV 放在 GPU 的物理 block `17`。

接下来的 16 个 token 的 KV 放在物理 block `3`。

它们在物理显存中可以完全不连续。

Attention kernel 会读取这张 block table，从正确的物理 block 找到 KV 数据。

这就是 vLLM 的 PagedAttention 思路。

------

请求在 prefill 或 decode 时，会不断生成新的 KV。

当前 block 没写满时，新 token 直接写入当前 block。

当前 block 写满后，vLLM 才会从全局 `BlockPool` 再申请一个新的物理 block。

所以 KV Cache 会随着序列增长按需扩容，而不是预先给每个请求分配一大片连续显存。

------

启用 prefix cache 后，系统还有另一张全局索引：

```
block_hash → physical_block
```

它用于跨请求复用已经算过的 KV。

例如：

```
请求 A 的 block table：

逻辑 block 0 → 物理 block 17
逻辑 block 1 → 物理 block 3
```

当 block `0` 和 block `1` 写满后，系统可将它们登记到 prefix cache：

```
hash(前 16 个 token)          → 物理 block 17
hash(前缀 + 第 16~31 个 token) → 物理 block 3
```

这里的 hash 不只是当前 block 的 token。

它还依赖此前的 token 前缀。

因此，即使两个 block 里的 token 看起来相同，但它们前面的上下文不同，vLLM 也不会错误地共享 KV。

------

新请求到来时，会从前向后检查其 token 前缀是否命中这些 hash。

如果命中：

```
新请求的逻辑 block 0 → 已缓存的物理 block 17
新请求的逻辑 block 1 → 已缓存的物理 block 3
```

新请求直接复用这两个物理 block。

对应前缀无需重新执行 prefill，也不必重新计算 KV。

多个请求的 block table 可以指向同一个物理 block。

------

Prefix cache 不需要等请求结束才建立。

一个 block 写满后，就可以计算 hash 并进入缓存索引。

此时原请求可能仍在继续 decode。

请求结束时，发生的是该请求对 block 的**引用解除**，而不是一定删除 block。

如果 block 已被 prefix cache 保存，它通常仍留在显存中，供之后的请求复用。

------

显存不够时，`BlockPool` 会淘汰那些：

- 已缓存；
- 当前没有被任何运行中请求引用；
- 且较适合被回收的 block。

正在被请求使用或共享的 block 不能被淘汰。

最后一个尚未写满的 block，一般不能作为跨请求复用的 prefix-cache block。

------

可以将整体关系理解为：

```
请求
  │
  ├── block table
  │     逻辑 block → 物理 block
  │
  └── 通过物理 block 读取 / 写入 KV Cache

全局 BlockPool
  │
  ├── 管理空闲物理 block 的分配和回收
  │
  └── prefix cache
        block hash → 物理 block
```

简而言之：

**block table 解决“这个请求的 KV 在哪里”。**

**prefix cache 解决“以前是否已经计算过相同前缀的 KV”。**

**BlockPool 解决“GPU 上哪些 block 可以分配、保留或淘汰”。**