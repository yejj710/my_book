# 关闭冗余 expert 后跑warmup失败

## 结论摘要

这次已经越过了上一个 `param.data[8]` 的 MoE 权重加载越界问题。日志显示主模型权重和 EAGLE draft 权重都已经加载完成：

```text
Loading safetensors checkpoint shards: 100% Completed | 103/103
Loading weights took 21.22 seconds
Loading safetensors checkpoint shards: 100% Completed | 1/1
Loading weights took 0.14 seconds
```

新的失败发生在显存 profile 阶段的 EPLB warmup：

```text
worker.determine_available_memory()
  -> model_runner.profile_run()
  -> model_runner.eplb_warmup()
  -> VllmEplbAdaptor(model=self.model)
  -> self.num_local_experts = first_layer.local_num_experts

AttributeError: 'AscendMoERunner' object has no attribute 'local_num_experts'
```

核心原因是：**`num_redundant_experts=0` 只关闭了冗余副本，但 `dynamic_eplb` 仍然为 true，所以 EPLB warmup 仍会启动；当前 vLLM 0.24 的 Ascend MoE 结构把 MoE 拆成 `AscendMoERunner + routed_experts`，但 `VllmEplbAdaptor` 仍按旧版“单个 AscendFusedMoE 层同时持有运行态和权重态”的接口访问。**

## 关键日志

启动参数已确认修改为：

```text
'eplb_config': {
  'dynamic_eplb': True,
  ...
  'num_redundant_experts': 0,
  ...
}
```

随后日志确认：

```text
Dynamic EPLB is True
The number of redundant experts is 0
```

报错栈：

```text
File "/home/yejj/0240/vllm-ascend/vllm_ascend/worker/model_runner_v1.py", line 3809, in profile_run
  self.eplb_warmup()

File "/home/yejj/0240/vllm-ascend/vllm_ascend/worker/model_runner_v1.py", line 3826, in eplb_warmup
  self.eplb_adaptor = VllmEplbAdaptor(model=self.model)

File "/home/yejj/0240/vllm-ascend/vllm_ascend/eplb/adaptor/vllm_adaptor.py", line 91, in __init__
  self.num_local_experts = first_layer.local_num_experts

AttributeError: 'AscendMoERunner' object has no attribute 'local_num_experts'
```

这说明新错误不在 checkpoint 权重名或 tensor shape，而在动态 EPLB adaptor 初始化时读到了不符合预期的 MoE layer 对象。

## 代码链路

### 1. `dynamic_eplb=true` 时仍会 warmup

`/home/yejj/0240/vllm-ascend/vllm_ascend/worker/model_runner_v1.py`：

```python
def profile_run(self) -> None:
    self.eplb_warmup()
    ...

def eplb_warmup(self):
    if self.dynamic_eplb and not self.is_eplb_warmuped:
        self.is_eplb_warmuped = True
        self.eplb_adaptor = VllmEplbAdaptor(model=self.model)
        self.eplb_loader.set_adator(self.eplb_adaptor)
        self.eplb_updator.set_adaptor(self.eplb_adaptor)
        self.eplb_updator.warm_up_eplb()
```

所以只要 `self.dynamic_eplb` 为 true，profile 阶段就会初始化 `VllmEplbAdaptor`。

### 2. `num_redundant_experts=0` 不等于关闭动态 EPLB

`/home/yejj/0240/vllm-ascend/vllm_ascend/eplb/core/eplb_utils.py`：

```python
eplb_enable = eplb_config.dynamic_eplb
n_redundant = eplb_config.num_redundant_experts if eplb_enable else 0
...
if global_placement is None:
    global_placement = generate_global_placement(n_experts, ep_size, n_redundant, num_shared_experts)
...
log2phy = (
    generate_log2phy_map(...).npu()
    if eplb_enable
    else None
)
```

当 `dynamic_eplb=true`、`num_redundant_experts=0` 时，`n_redundant` 是 0，但 `eplb_enable` 仍为 true，因此仍会生成 `log2phy`，后续 `AscendMoERunner.dynamic_eplb` 也会保持 true。

这就是为什么只改 `num_redundant_experts=0` 后不再越界，但仍会进入 EPLB warmup。

### 3. Adaptor 仍按旧 MoE layer 接口取字段

`/home/yejj/0240/vllm-ascend/vllm_ascend/eplb/adaptor/vllm_adaptor.py`：

```python
self.moe_layers = VllmEplbAdaptor._registered_moe_layers
first_layer = self.moe_layers[0]
self.num_local_experts = first_layer.local_num_experts
self.ep_rank = first_layer.ep_rank
...
quant_type = QuantType.NONE if self.model.quant_config is None else layer.quant_type
...
self.param_dict[param_key] = getattr(layer, name)
...
self.log2phy_map_per_layer[local_idx] = layer.get_log2phy_map()
```

也就是说，adaptor 期望注册进来的 layer 至少有这些东西：

- `local_num_experts`
- `ep_rank`
- `quant_type`
- `w13_weight_list` / `w2_weight_list` / scale list 等 expert 权重对象
- `moe_load`
- `global_expert_map`
- `get_log2phy_map()`
- `clear_moe_load()`

单测 `/home/yejj/0240/vllm-ascend/tests/ut/eplb/adaptor/test_vllm_adaptor.py` 也正是按这个旧接口构造 mock layer，例如：

```python
layer.local_num_experts = 4
layer.ep_rank = 0
layer.quant_type = QuantType.W8A8
layer.w13_weight_list = [...]
layer.w2_weight_list = [...]
layer.moe_load = torch.randn(4)
layer.global_expert_map = ...
layer.get_log2phy_map.return_value = ...
```

### 4. 当前 0.24 路径注册的是 `AscendMoERunner`

`/home/yejj/0240/vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe.py`：

```python
class AscendMoERunner(MoERunner):
    ...
    local_num_experts = (moe_config.num_experts + self.global_redundant_expert_num) // moe_config.ep_size
    moe_config.num_local_experts = local_num_experts
    routed_experts.expert_map_manager._local_num_experts = local_num_experts
    routed_experts.expert_map_manager._expert_map = self._expert_map
    ...
    self.moe_load = torch.zeros(local_num_experts, dtype=torch.int64).npu()
    ...
    VllmEplbAdaptor.register_layer(self)
```

这里计算了局部变量 `local_num_experts`，也更新了 `moe_config` 和 `routed_experts.expert_map_manager`，但没有设置：

```python
self.local_num_experts = local_num_experts
self.ep_rank = ...
```

当前文件中也没有 `get_log2phy_map()`、`clear_moe_load()` 这些旧 adaptor 需要的方法。

更重要的是，W8A8 的 `w13_weight_list/w2_weight_list/...` 这些权重列表是在 `routed_experts` 上生成的，而不是在 `AscendMoERunner` 上。即使只补 `local_num_experts`，后面也很可能继续在：

```python
getattr(layer, "w13_weight_list")
```

处报下一个 `AttributeError`。

### 5. 旧版 0.23 路径为什么没这个问题

`/home/yejj/0240/vllm-ascend/vllm_ascend/ops/fused_moe/fused_moe_0_23_0.py` 中旧实现是 `AscendFusedMoE` 单体类：

```python
self.local_num_experts = self.global_num_experts // self.ep_size
self.expert_map_manager._local_num_experts = self.local_num_experts
...
self.moe_load = torch.zeros(self.local_num_experts, dtype=torch.int64).npu()
...
VllmEplbAdaptor.register_layer(self)

def get_log2phy_map(self):
    return self.log2phy

def clear_moe_load(self):
    ...
```

旧对象同时持有：

- expert 权重参数
- EPLB map/log2phy
- moe_load
- adaptor 所需方法

新版 0.24 的 `AscendMoERunner` 则把权重放在 `routed_experts`，运行态放在 runner。`VllmEplbAdaptor` 没跟着改，导致接口错位。

## 可能原因排序

1. **高概率：0.24 modular MoE 重构后，`VllmEplbAdaptor` 仍使用旧版 `AscendFusedMoE` 接口。**
   当前注册的是 `AscendMoERunner`，但 adaptor 直接读 `local_num_experts`，runner 没这个字段。

2. **高概率：`num_redundant_experts=0` 没关闭动态 EPLB，只关闭了冗余副本。**
   `dynamic_eplb=true` 仍会生成 `log2phy` 并执行 warmup。

3. **中概率：EPLB adaptor 单测没有覆盖真实 `AscendMoERunner + routed_experts` 组合。**
   现有单测 mock 的 layer 是旧接口形状，所以测不到这次缺字段。

4. **低概率：当前错误与 MiniMax checkpoint 本身有关。**
   权重已经加载完成，错误发生在 profile/warmup，和 checkpoint 内容关系不大。

## 临时绕过建议

如果目标是先让服务继续启动，而不是验证动态 EPLB：

```json
"eplb_config": {
  "dynamic_eplb": false,
  "num_redundant_experts": 0
}
```

同时建议去掉或改掉脚本里的：

```bash
export DYNAMIC_EPLB=true
```

只把 `num_redundant_experts` 改成 0 不够，因为 `dynamic_eplb` 仍会让 `eplb_warmup()` 启动。

## 修复方向

### 方向 A：在 `AscendMoERunner` 上补齐旧 adaptor 兼容接口

最小方向是让 `AscendMoERunner` 暴露 adaptor 所需元数据和方法：

```python
self.local_num_experts = local_num_experts
self.ep_rank = moe_config.ep_rank

def get_log2phy_map(self):
    return self.log2phy

def clear_moe_load(self):
    if self.moe_load is not None:
        self.moe_load.zero_()
    if self.multi_stage:
        self.load_counter.zero_()
```

但这还不够，adaptor 还会 `getattr(layer, "w13_weight_list")` 读取 expert 权重。因为这些权重实际在 `self.routed_experts` 上，所以还需要把权重属性代理到 `routed_experts`，例如：

```python
def get_expert_weight_attr(self, name):
    return getattr(self.routed_experts, name)
```

然后同步修改 `VllmEplbAdaptor.init_expert_param_per_layer()`，优先从 `layer` 取，取不到就从 `layer.routed_experts` 取。

### 方向 B：修改 `VllmEplbAdaptor`，显式支持 runner/routed_experts 双对象

更清晰的方向是在 adaptor 内做适配：

```python
def _expert_owner(layer):
    return getattr(layer, "routed_experts", layer)
```

读取元数据时从 runner 取：

- `local_num_experts`
- `ep_rank`
- `moe_load`
- `global_expert_map`
- `log2phy`

读取权重时从 expert owner 取：

- `w13_weight_list`
- `w2_weight_list`
- `w13_weight_scale_fp32_list`
- `w2_weight_scale_list`
- 其他量化格式对应字段

这样符合新版 MoE 的对象职责划分。

### 方向 C：如果不需要动态 EPLB，避免进入 warmup

从当前启动目标看，如果只是想跑 W8A8 + EP，最稳的短期方案是关闭动态 EPLB：

```json
"dynamic_eplb": false
```

EP 本身仍可使用基础 expert map；只是不会做动态热度收集和专家重平衡。

## 建议下一步

1. 先将 `dynamic_eplb=false` 验证服务能否继续启动。
2. 如果必须保留动态 EPLB，再修 `AscendMoERunner` 与 `VllmEplbAdaptor` 的接口错位。
3. 补一个单测：注册真实形态的 fake `AscendMoERunner`，其中权重只存在于 `runner.routed_experts`，确保 adaptor 不再假设所有字段都在同一个 layer 对象上。