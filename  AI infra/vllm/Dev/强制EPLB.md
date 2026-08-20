## 判断代码分支

以量化权重为例，如果使用量化权重，在vllm-ascend/vllm_ascend/quantization/methods目录下找到对应的FusedMoeMethod.

假设使用w8a8, 动态量化，那么对应的类是vllm-ascend/vllm_ascend/quantization/methods/w8a8_dynamic.py



## 修改 apply函数

搜索 `enable_force_load_balance` 关键字，能看到一个if分支

```py
if enable_force_load_balance:
    random_matrix = torch.rand(topk_ids.size(0), num_logical_experts, device=topk_ids.device)
    topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)
```

这里在每次 forward 中，可以把 gate 算出来的 `topk_ids` 随机替换掉，让 token 随机摊到各个 logical expert 上，达到EPLB的效果。

下面是一个常用的写法：

```py
enable_force_load_balance = True
if enable_force_load_balance:
    random_matrix = torch.randint(
        low=0,
        high=1000000,
        size=(topk_ids.size(0), num_logical_experts),
        device=topk_ids.device,
        dtype=torch.float32
    )
    topk_ids = torch.argsort(random_matrix, dim=1)[:, : topk_ids.size(1)].to(topk_ids.dtype)
```

