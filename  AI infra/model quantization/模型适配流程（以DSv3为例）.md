

## DeepSeek-V3 量化流程梳理

### 一、入口与参数解析

```
msmodelslim/cli/__main__.py :: main()
```



1. `argparse` 解析命令行参数（`model_type`, `model_path`, `save_path`, `device`, `trust_remote_code` 等）
2. 命令为 `quant` → 调用 `msmodelslim/cli/naive_quantization/__main__.py :: main(args)`


### 二、基础设施初始化

```
cli/naive_quantization/__main__.py :: main(args)
```
```python
# 1. 配置加载管理
practice_manager = YamlPracticeManager()

# 2. 数据集加载
dataset_loader = FileDatasetLoader()
vlm_dataset_loader = VLMDatasetLoader()

# 3. 量化服务代理
quant_service = QuantServiceProxy()

# 4. 模型工厂
model_factory = PluginModelFactory()

# 5. 应用初始化
app = NaiveQuantizationApplication(
    practice_manager=practice_manager,
    quant_service=quant_service,
    model_factory=model_factory,
    quant_config_export_infra=YamlQuantConfigExporter(),
)

# 6. 执行量化
app.quant(...)
```

| 对象               | 类                             | 作用                                         |
| ------------------ | ------------------------------ | -------------------------------------------- |
| `practice_manager` | `YamlPracticeManager`          | 管理量化最佳实践配置目录（`lab_practice/`）  |
| `dataset_loader`   | `FileDatasetLoader`            | 从 `lab_calib/` 加载校准数据集               |
| `quant_service`    | `QuantServiceProxy`            | 量化服务的代理，内部路由到具体实现           |
| `model_factory`    | `PluginModelFactory`           | 通过 entry_points 机制发现并实例化模型适配器 |
| `app`              | `NaiveQuantizationApplication` | 应用层，协调上面所有组件                     |

然后调用 `app.quant(model_type="DeepSeek-V3", ...)`

---

### 三、模型适配器创建

```
NaiveQuantizationApplication._quant()
  └─ PluginModelFactory.create("DeepSeek-V3", model_path, trust_remote_code)
       └─ 通过 entry_points 查表 → DeepSeekV3ModelAdapter(model_type, model_path, trust_remote_code)
```

**`DeepSeekV3ModelAdapter`** 继承链（多重接口实现）：

```
DeepSeekV3ModelAdapter
  ├─ DefaultModelAdapter → TransformersModel (tokenizer/config 加载)
  ├─ ModelInfoInterface        → get_model_type(), get_model_pedigree() → 'deepseek_v3'
  ├─ ModelSlimPipelineInterfaceV1  → 驱动 layer-wise 前向
  ├─ IterSmoothInterface       → 迭代 smooth quant
  ├─ FlexSmoothQuantInterface  → Flex SmoothQuant
  ├─ FA3QuantAdapterInterface  → 注入 FA3 激活量化占位符
  ├─ QuaRotInterface           → QuaRot 旋转量化支持
  ├─ AscendV1SaveInterface     → 保存后处理（写 config.json 量化字段）
  └─ AttentionAnalysisInterface → 注意力敏感性分析
```

---

### 四、最佳实践配置匹配

```
NaiveQuantizationApplication.get_best_practice(model_adapter, quant_type, ...)
  └─ YamlPracticeManager.iter_config('deepseek_v3')
       └─ 匹配优先级：deepseek_v3/指定quant_type > default/指定quant_type
                    > deepseek_v3/W8A8 > default/W8A8
  → 返回 PracticeConfig（包含量化算法配置）
```

默认 `quant_type = W8A8`（`DEFAULT_QUANT_TYPE`）；命令中未指定则自动填入。

---

### 五、模型初始化（按需逐层加载）

```
DeepSeekV3ModelAdapter.init_model()
```

DeepSeek-V3 层数极大，采用**延迟加载策略**：

1. 临时将 `config.num_hidden_layers = 1`，用 `SafeGenerator.get_model_from_pretrained` 加载只含 **1层** 的空壳模型（避免OOM）
2. 恢复原始层数，调用 `get_state_dict()` → 按 `model.safetensors.index.json` 的 `weight_map` 分组，逐文件 `safe_open` 加载权重
3. `auto_convert_module_fp8_to_bf16()` — 将 FP8 权重自动上转为 BF16

---

### 六、量化核心执行

```
QuantServiceProxy.quantize(quant_config, model_adapter, save_path, device)
```

代理根据 `apiversion="proxy"` 路由至 `ModelSlimV1` 服务，驱动以下核心流水：

#### 6.1 Layer-wise 前向（`generate_model_forward`）

```
DeepSeekV3ModelAdapter.generate_model_forward(model, inputs)
```

- 通过 `register_forward_pre_hook` 在 `model.model.layers[0]` 处截断前向，**只跑 embedding + position encoding**，获取第 0 层输入
- 然后逐层 `generate_decoder_layer()` 按需加载：
  - 普通层 → `load_decoder_if_not_exist()`（按需从 safetensors 加载并追加到 `module_list`）
  - 最后一层（MTP层）→ `load_mtp_if_not_load()` → 创建 MTP 层并 `wrap_mtp_decoder()`
- `yield ProcessRequest(name, block, args, kwargs)` 将每个 decoder block 的输入/输出暴露给量化算法

#### 6.2 MTP 层特殊预处理（`mtp_preprocess`）

处理 **Multi-Token Prediction** 层的输入构造：
- `remove_zero_and_shift(input_ids)` — 构造 MTP 的偏移 token ids
- 计算 `embed_tokens`, `enorm`, `hnorm`, `eh_proj` 投影后的混合 hidden states
- 拼接为 MTP decoder 真实输入

#### 6.3 子图映射配置（`get_adapter_config_for_subgraph`）

为每一层生成量化子图的融合/映射规则：

| 子图类型          | 涉及层                                                       |
| ----------------- | ------------------------------------------------------------ |
| `ov` (OKV_b融合)  | `kv_b_proj → o_proj`（含 KV head 参数）                      |
| `norm-linear` × 2 | `input_layernorm → [q_a_proj, kv_a_proj_with_mqa]` / `q_a_layernorm → q_b_proj` |
| `up-down`         | Dense 层: `up_proj→down_proj`；MoE 层: shared + 每个 routed expert |

#### 6.4 FA3 激活量化占位注入（`inject_fa3_placeholders`）

为每个 `DeepseekV3Attention` 模块：
- 注入 `fa_q` / `fa_k` / `fa_v` (FA3QuantPlaceHolder 子模块)
- **替换 `forward`**，在 `q_nope` 和 `compressed_kv` 计算后调用占位器（用于 MLA 结构的激活量化）

#### 6.5 QuaRot 支持（`get_rotate_map` / `get_ln_fuse_map`）

- 提供旋转矩阵映射和 LayerNorm 融合映射，供 QuaRot 算法使用

---

### 七、保存后处理

```
DeepSeekV3ModelAdapter.ascendv1_save_postprocess(model, save_directory)
```

扫描模型中的量化算子类型，向 `config.json` 写入 MindIE 推理引擎所需字段：

| 场景         | 写入字段                                             |
| ------------ | ---------------------------------------------------- |
| W4A8         | `quantize=w8a8_dynamic`, `moe_quantize=w4a8_dynamic` |
| W4A8C8       | 额外 `mla_quantize=w8a8`                             |
| W4A8（无C8） | `mla_quantize=w8a8_dynamic`                          |

---

### 数据流总览

```
CLI args
  │
  ▼
NaiveQuantizationApplication.quant()
  │
  ├─► PluginModelFactory → DeepSeekV3ModelAdapter
  │         │
  │         ├─ init_model()    ← 延迟逐层加载 safetensors (FP8→BF16)
  │         ├─ handle_dataset() ← tokenize 校准数据
  │         └─ generate_model_forward() ← layer-wise 前向生成器
  │
  ├─► YamlPracticeManager → PracticeConfig (量化算法+参数)
  │
  └─► QuantServiceProxy.quantize()
            │
            ▼
       [per-layer loop]
         ProcessRequest(layer_name, block, args, kwargs)
            │
            ├─ Smooth/FlexSmooth/IterSmooth 处理
            ├─ FA3 占位激活捕获
            ├─ QuaRot 旋转
            └─ W/A 量化（FakeQuant → 保存量化参数）
            │
            ▼
       ascendv1_save_postprocess() → config.json 更新
       模型权重/量化参数保存至 save_path
```