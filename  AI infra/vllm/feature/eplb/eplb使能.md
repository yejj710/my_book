在 **vllm-ascend** 里，EPLB 主要通过 `--additional-config` 的 `eplb_config` 打开，不是只加原生 `--enable-eplb`。

## 动态 EPLB

```
export DYNAMIC_EPLB=true

vllm serve /mnt/weight/MiniMax/MiniMax-M3_iter_0626 \
  ... \
  --enable-expert-parallel \
  --additional-config '{
    "eplb_config": {
      "dynamic_eplb": true,
      "expert_heat_collection_interval": 600,
      "algorithm_execution_interval": 50,
      "eplb_policy_type": 2,
      "num_redundant_experts": 16,
      "eplb_heat_collection_stage": "all"
    }
  }'
```

关键点：

```
--enable-expert-parallel 必须开
DYNAMIC_EPLB=true 必须设
eplb_config.dynamic_eplb=true
eplb_policy_type=2 是推荐的 SwiftBalanceEplb
```

`num_redundant_experts` 要按模型专家数和 EP 并行规模选，要求通常是：

```
num_experts + num_redundant_experts 能被 expert-parallel size 整除
```

如果只是先试功能，可以先用文档推荐的 `16`；如果启动时报专家数量不整除，再按报错调整。

## 静态 EPLB
如果你已经有 expert map：

```
vllm serve ... \
  --enable-expert-parallel \
  --additional-config '{
    "eplb_config": {
      "expert_map_path": "/path/to/eplb.json"
    }
  }'
```

静态加载 `expert_map_path` 不需要 `DYNAMIC_EPLB=true`。

**记录 expert map**

```
export EXPERT_MAP_RECORD=true

vllm serve ... \
  --enable-expert-parallel \
  --additional-config '{
    "eplb_config": {
      "expert_map_record_path": "/path/to/eplb.json",
      "num_redundant_experts": 16,
      "expert_heat_collection_interval": 400,
      "algorithm_execution_interval": 30
    }
  }'
```

注意：vLLM 原生也有 `--enable-eplb --eplb-config`，但你这个 Ascend 路径实际运行时代码读的是 `additional_config["eplb_config"]`，所以建议按上面的 vllm-ascend 方式开。