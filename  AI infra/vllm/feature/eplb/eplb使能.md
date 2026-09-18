# EPLB

在 **vllm-ascend** 里，EPLB 主要通过 `--additional-config` 的 `eplb_config` 打开。

## 特性使用声明

数据结果显示：在多个模型测试中，平均单卡专家数为8时，若平均单卡负载token数 < 64，则开销大于收益，端到端性能呈现劣化；若平均单卡负载token数在 (64, 128) 区间内，则呈现收益开销持平，总体表现为开启后专家负载峰均比下降至 < 1.8 (具体数值与模型和ep_size有关)、性能无变化或有微小波动；若平均单卡负载token数 > 128，则端到端性能在多次实验的平均结果中出现正收益。

在此类（单卡负载token数不足128）的低负载场景下，dispatch、combine阶段的通信算子性能瓶颈为快慢卡导致的等待时延，通信量甚至头开销都不占主导地位。dispatch时延主要由attention部分的进程快慢差决定；combine时延主要由GMM部分的进程快慢差决定；GMM部分时延主要由负载计算量和专家权重搬运量决定。专家权重越大，GMM时延受EPLB影响越小；相对的负载量越大，GMM时延受EPLB影响越大。

综上，要决定是否开启EPLB，首先需根据ep_size计算平均单卡专家数。在**平均单卡专家数=8**时，若​**平均单卡负载token数 > 128**​，则推荐开启，否则不推荐。在其他情况下，可以根据上述比例粗略估算开启EPLB的阈值，如：在平均单卡专家数=16时，若平均单卡负载token数 > 256，则推荐开启。在常见场景中，**PD混部**场景通常输入负载更大且较为容易达到阈值，推荐设定“负载收集阶段”参数为​**prefill**​；在PD分离场景中，通常P实例较为容易达到负载阈值，而D节点（尤其是在限制时延且的场景下）较难达到负载阈值，通常建议“​**P开D不开**​”。



## 动态 EPLB

### 开启示例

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
```



### 冗余专家

当显存充足时，可以开启冗余专家，提升性能；其数量推荐等于ep_size；
ep_size = world_size / pp_size;
如当一共16卡不开pp的情况下，可以设置：
`"num_redundant_experts": 16`



`num_redundant_experts` 要按模型专家数和 EP 并行规模选，要求通常是：

```
num_experts + num_redundant_experts 能被 expert-parallel size 整除
```

如果只是先试功能，可以先用文档推荐的 `16`；如果启动时报专家数量不整除，再按报错调整。

### 支持的量化类型

| 量化类型  | 依赖算子 | 备注                                      |
| --------- | -------- | ----------------------------------------- |
| W4A16     |          | 暂不支持，无计划                          |
| W4A16MXFP |          | 暂不支持，无计划                          |
| W8A8      |          | 已全面支持                                |
| W8A8MXFP  |          | 已支持ND，计划RP3支持NZ                   |
| W4A8      | MegaMoE  | 已支持，必须开FusedMC2，计划RP3支持小算子 |
| W4A8MXFP  |          | 暂不支持，计划RP3                         |
| W4A4MXFP  |          | 已支持ND，计划RP3支持NZ                   |



### 推荐配置：

P节点：

```sh
"eplb_config": {
   "dynamic_eplb": true,
   "expert_heat_collection_interval": 50,
   "algorithm_execution_interval": 5,
   "eplb_policy_type": 2,
   "num_redundant_experts": 0
   }
```

D节点：

```sh
"eplb_config": {
   "dynamic_eplb": true,
   "expert_heat_collection_interval": 600,
   "algorithm_execution_interval": 50,
   "eplb_policy_type": 2,
   "num_redundant_experts": 0
   }
```

PD混部：

```sh
"eplb_config": {
"dynamic_eplb": true,
"expert_heat_collection_interval": 50,
"algorithm_execution_interval": 50,
"eplb_policy_type": 2,
"num_redundant_experts": 0,
"eplb_heat_collection_stage": "prefill"
```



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





## 强制EPLB

强制EPLB是一种用于快速估测 开启EPLB后性能上限的调测手段，但是注意开启后精度数据完全混乱，仅限**性能调优场景分析使用**

###  判断代码分支

以量化权重为例，如果使用量化权重，在vllm-ascend/vllm_ascend/quantization/methods目录下找到对应的FusedMoeMethod.

假设使用w8a8, 动态量化，那么对应的类是vllm-ascend/vllm_ascend/quantization/methods/w8a8_dynamic.py

### 修改 apply函数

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
