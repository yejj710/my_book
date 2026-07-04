---

## `evalscope eval` 命令调用链追踪结果

### 1) console_scripts 入口点

**文件**: [pyproject.toml](file:///home/yejiajun/project/evalscope/pyproject.toml#L26-L27)  
**行号**: 第 27 行  
**配置内容**:

```toml
[project.scripts]
evalscope = "evalscope.cli.cli:run_cmd"
```

入口点函数为 `evalscope.cli.cli:run_cmd`，即当用户在终端输入 `evalscope` 命令时，会调用 [cli.py](file:///home/yejiajun/project/evalscope/evalscope/cli/cli.py) 中的 `run_cmd()` 函数。

---

### 2) `eval` 子命令的参数解析器

**文件**: [start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py#L19-L27)  
**行号**: 第 19-27 行  
**类/方法**: `EvalCMD.define_args()` 静态方法

```python
@staticmethod
def define_args(parsers: ArgumentParser):
    from evalscope.arguments import add_argument
    parser = parsers.add_parser(EvalCMD.name)  # name = 'eval'
    add_argument(parser)
    parser.set_defaults(func=subparser_func)
```

这里通过 `parsers.add_parser('eval')` 注册了 `eval` 子命令，然后调用 [arguments.py](file:///home/yejiajun/project/evalscope/evalscope/arguments.py#L43) 中的 `add_argument()` 函数（第 43 行起）来添加所有评估相关的命令行参数（如 `--model`、`--datasets`、`--eval-backend` 等）。

在 [cli.py](file:///home/yejiajun/project/evalscope/evalscope/cli/cli.py#L19) 第 19 行，`EvalCMD.define_args(subparsers)` 被调用以注册该子命令：

```python
EvalCMD.define_args(subparsers)
```

---

### 3) `evalscope eval` 执行时调用的主函数

**文件**: [start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py#L29-L31)  
**行号**: 第 29-31 行  
**方法**: `EvalCMD.execute()`

```python
def execute(self):
    from evalscope.run import run_task
    run_task(self.args)
```

最终调用的是 [run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L19) 中的 `run_task()` 函数（第 19 行），其签名为：

```python
def run_task(task_cfg: Union[str, dict, TaskConfig, List[TaskConfig], Namespace]) -> Union[dict, List[dict]]:
```

---

### 完整调用链总结

```
终端输入: evalscope eval --model xxx --datasets yyy ...
    │
    ▼
[1] pyproject.toml:27  →  evalscope = "evalscope.cli.cli:run_cmd"
    │
    ▼
[2] cli.py:13  →  run_cmd()
    │  解析参数，调用 args.func(args) 即 subparser_func(args)
    ▼
[3] start_eval.py:7-10  →  subparser_func(args) → 返回 EvalCMD(args)
    │
    ▼
[4] start_eval.py:29-31  →  EvalCMD.execute()
    │
    ▼
[5] run.py:19  →  run_task(self.args)
```

| 环节                    | 文件绝对路径                                                 | 行号        | 函数/方法名                 |
| ----------------------- | ------------------------------------------------------------ | ----------- | --------------------------- |
| console_scripts 入口点  | `/home/yejiajun/project/evalscope/pyproject.toml`            | 第 27 行    | `evalscope.cli.cli:run_cmd` |
| eval 子命令参数解析     | `/home/yejiajun/project/evalscope/evalscope/cli/start_eval.py` | 第 19-27 行 | `EvalCMD.define_args()`     |
| eval 子命令参数详细定义 | `/home/yejiajun/project/evalscope/evalscope/arguments.py`    | 第 43 行起  | `add_argument()`            |
| eval 执行主函数         | `/home/yejiajun/project/evalscope/evalscope/cli/start_eval.py` | 第 29-31 行 | `EvalCMD.execute()`         |
| 最终业务入口            | `/home/yejiajun/project/evalscope/evalscope/run.py`          | 第 19 行    | `run_task()`                |

​    
下面是对 `evalscope eval --model qwen3-32b --api-url http://localhost:8881/v1 --datasets aime26 --limit 1` 完整执行链路的逐层追踪，包含精确的文件路径、行号、类名和方法名。

---

## 1. CLI 参数解析与转换为 TaskConfig

### 1.1 入口点

命令行入口在 [cli.py](file:///home/yejiajun/project/evalscope/evalscope/cli/cli.py#L13-L31):

```python
def run_cmd():                              # L13
    parser = argparse.ArgumentParser(...)
    ...
    EvalCMD.define_args(subparsers)         # L19  注册 eval 子命令
    args = parser.parse_args()              # L24  解析命令行参数
    cmd = args.func(args)                   # L30  调用 subparser_func → 创建 EvalCMD 实例
    cmd.execute()                           # L31  执行
```

### 1.2 EvalCMD 注册参数

[start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py#L7-L31):

- `subparser_func(args)` (L7-L10): 返回 `EvalCMD(args)` 实例
- `EvalCMD.define_args()` (L20-L27): 调用 `add_argument(parser)` 注册所有 CLI 参数
- `EvalCMD.execute()` (L29-L31): 调用 `run_task(self.args)`

### 1.3 add_argument 注册参数

[arguments.py](file:///home/yejiajun/project/evalscope/evalscope/arguments.py#L43-L99):

`add_argument()` 函数将 `--model`, `--api-url`, `--datasets`, `--limit` 等参数注册到 argparse parser。解析后得到 `argparse.Namespace` 对象，包含:
- `model = 'qwen3-32b'`
- `api_url = 'http://localhost:8881/v1'`
- `datasets = ['aime26']`
- `limit = 1.0`

### 1.4 Namespace → TaskConfig 转换

[config.py](file:///home/yejiajun/project/evalscope/evalscope/config.py#L382-L403):

`parse_task_config(task_cfg)` 函数 (L382) 检测输入类型，当为 `Namespace` 时调用 `TaskConfig.from_args(task_cfg)` (L391)。

[argument_utils.py](file:///home/yejiajun/project/evalscope/evalscope/utils/argument_utils.py#L32-L42):

`BaseArgument.from_args()` (L32-L42):
1. 将 `Namespace` 转为 dict，过滤 `None` 值，删除 `func` 键
2. 调用 `cls.from_dict(args_dict)` → 即 `TaskConfig(**args_dict)`

### 1.5 TaskConfig.__post_init__ 初始化

[config.py](file:///home/yejiajun/project/evalscope/evalscope/config.py#L185-L201):

`TaskConfig.__post_init__()` (L185) 执行关键初始化:

- `__init_model_and_id()` (L203-L222):
  - 因为 `api_url` 不为 None 且 `eval_type` 为 None → 设置 `eval_type = EvalType.OPENAI_API` (L212-L213)
  - `model_id` 未提供 → `_infer_model_id()` 返回 `safe_filename('qwen3-32b')` = `'qwen3-32b'` (L222)

- `__init_eval_data_config()` (L233-L240): 处理 `limit = 1` (float→int)

- `__init_default_generation_config()` (L242-L255):
  - 因为 `eval_type == OPENAI_API` → 默认 `generation_config = {'temperature': 0.0}` (L265)
  - 转为 `GenerateConfig` 对象 (L249)
  - 同步 `batch_size = eval_batch_size = 1` (L252)

---

## 2. 参数解析后调用的函数

[start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py#L29-L31):

```python
def execute(self):
    from evalscope.run import run_task
    run_task(self.args)          # 传入 argparse.Namespace
```

---

## 3. run_task 工作流程

### 3.1 run_task 入口

[run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L19-L26):

```python
def run_task(task_cfg):                # L19
    if isinstance(task_cfg, list):     # L22  列表则逐个执行
        return [run_task(cfg) for cfg in task_cfg]
    task_cfg = parse_task_config(task_cfg)  # L25  Namespace → TaskConfig
    return run_single_task(task_cfg)        # L26
```

### 3.2 run_single_task

[run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L29-L45):

```python
def run_single_task(task_cfg: TaskConfig):     # L29
    seed_everything(task_cfg.seed)              # L32  设置随机种子 42
    outputs = setup_work_directory(task_cfg)    # L33  创建输出目录结构
    configure_logging(...)                      # L34  配置日志

    if task_cfg.eval_backend != EvalBackend.NATIVE:  # L36
        result = run_non_native_backend(task_cfg, outputs)
    else:
        result = evaluate_model(task_cfg, outputs)   # L40  ← 走这条路径
    return result
```

### 3.3 setup_work_directory

[run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L48-L72):

创建 `OutputsStructure`，设置 `work_dir` 为 `{DEFAULT_WORK_DIR}/{timestamp}` 格式。

### 3.4 evaluate_model — 核心评估编排

[run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L112-L203):

```python
def evaluate_model(task_config, outputs):       # L112
    model = LazyModel(task_config=task_config)  # L124  懒加载模型

    evaluators = []
    for dataset_name in task_config.datasets:   # L127  遍历 ['aime26']
        benchmark = get_benchmark(dataset_name, task_config)  # L129  获取 benchmark 适配器
        evaluator = create_evaluator(           # L130  创建评估器
            benchmark=benchmark, model=model, outputs=outputs, task_config=task_config,
        )
        evaluators.append(evaluator)

    for evaluator in evaluators:                # L161
        res_dict = evaluator.eval()             # L162  ← 执行评估
        eval_results[evaluator.benchmark_name] = res_dict

    # 生成报告
    gen_table(...)                              # L170
    gen_perf_table(...)                         # L177
    gen_html_report_file(...)                   # L185
    return eval_results
```

---

## 4. aime26 数据集加载与适配器实例化

### 4.1 Benchmark 注册机制

[benchmarks/__init__.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/__init__.py#L1-L35):

通过 `glob` 扫描所有 `*_adapter.py` 文件并 `importlib.import_module()`，触发 `@register_benchmark` 装饰器，将所有 benchmark 注册到 `BENCHMARK_REGISTRY` 字典中。

### 4.2 AIME26Adapter 注册

[aime_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/aime_adapter.py#L245-L290):

```python
@register_benchmark(
    BenchmarkMeta(
        name='aime26',
        dataset_id='evalscope/aime26',
        subset_list=['default'],
        metric_list=[{'acc': {'numeric': True}}],
        few_shot_num=0,
        train_split=None,
        eval_split='test',
        prompt_template=PROMPT_TEMPLATE,   # L79-L84
    )
)
class AIME26Adapter(AIME24Adapter):    # L289
    ...
```

`AIME26Adapter` 继承自 `AIME24Adapter` (L132)，后者继承自 `DefaultDataAdapter`。

### 4.3 get_benchmark 查找与实例化

[registry.py](file:///home/yejiajun/project/evalscope/evalscope/api/registry.py#L31-L51):

```python
def get_benchmark(name, config=None):           # L31
    metadata = copy.deepcopy(BENCHMARK_REGISTRY.get(name))  # L42  查找 'aime26'
    if config is not None:
        metadata._update(config.dataset_args.get(name, {})) # L48  用 dataset_args 更新
    data_adapter_cls = metadata.data_adapter     # L50  = AIME26Adapter
    return data_adapter_cls(benchmark_meta=metadata, task_config=config)  # L51
```

### 4.4 数据集实际加载

当 `evaluator.eval()` 被调用时，首先调用 `benchmark.load_dataset()`:

[default_data_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py#L49-L67):

```python
def load_dataset(self):                         # L50
    self.test_dataset, self.fewshot_dataset = self.load()  # L62
    self._post_process_samples()                # L65  应用 prompt_template
    return self.test_dataset
```

`load()` (L69-L81) → `load_from_remote()` (L83-L95) → `load_subsets()` (L197-L230) → `load_subset()` (L232-L263):

- 使用 `RemoteDataLoader` 从 ModelScope 下载 `evalscope/aime26` 数据集
- `split='test'`, `subset='default'`, `limit=1`
- 每条记录通过 `record_to_sample()` (AIME24Adapter, L137-L141) 转换为 `Sample`:
  ```python
  def record_to_sample(self, record):
      return Sample(input=record['problem'], target=record.get('answer', ''))
  ```

`_post_process_samples()` (L125-L133) 将 `sample.input` 字符串通过 `process_sample_str_input()` (L135-L146) 转为 `List[ChatMessage]`:
- 应用 `prompt_template`: `"Solve the following math problem step by step. Put your answer inside \boxed{{}}.\n\n{question}\n\nRemember to put your answer inside \boxed{{}}."`
- 包装为 `[ChatMessageUser(content=formatted_text)]`

---

## 5. 实际评估/推理过程（模型调用循环）

### 5.1 DefaultEvaluator.eval()

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L147-L198):

```python
def eval(self):                                     # L147
    dataset_dict = {k: v for k, v in self.benchmark.load_dataset().items() if len(v) > 0}  # L160

    # Phase 1 – 构建统一工作池
    context = self._collect_work_items(dataset_dict)    # L171

    # Phase 2 – 执行线程池
    results_by_subset = self._run_pool(context)         # L179

    # Phase 3 – 聚合分数
    agg_score_dict = self._aggregate_scores(dataset_dict, context, results_by_subset)  # L183

    # Phase 4 – 生成报告
    report = self.get_report(agg_score_dict)            # L194
    return report
```

### 5.2 Phase 1: _collect_work_items

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L204-L270):

将每个样本包装为 `_WorkItem(subset='default', sample=sample)`，放入 `work_items` 列表。因为 `aime26` 的 `use_batch_scoring = False`，所以 predict + review 在池中原子执行。

### 5.3 Phase 2: _run_pool — 线程池执行

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L272-L318):

```python
def _run_pool(self, context):                       # L272
    def worker(item):                               # L291
        return self._process_work_item(item, context.model_prediction_dir)

    run_in_threads_with_progress(                   # L306
        context.work_items, worker,
        max_workers=self.task_config.eval_batch_size,  # = 1
        on_result=on_result, on_error=on_error,
    )
```

### 5.4 _process_work_item — 单样本处理

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L320-L339):

```python
def _process_work_item(self, item, model_prediction_dir):  # L320
    task_state = self._predict_sample(item.sample, model_prediction_dir) if item.needs_predict else item.task_state  # L335-L336
    sample_score = None if self.benchmark.use_batch_scoring else self._review_task_state(task_state)  # L338
    return task_state, sample_score
```

### 5.5 _predict_sample → run_inference → 模型调用

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L430-L443):

```python
def _predict_sample(self, sample, model_prediction_dir):  # L430
    task_state = self.benchmark.run_inference(model=self.model, sample=sample, output_dir=model_prediction_dir)  # L442
    return task_state
```

[default_data_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py#L434-L456):

```python
def run_inference(self, model, sample, output_dir):   # L435
    self._on_inference_start(model, sample)           # L452  空操作
    model_output = self._on_inference(model, sample)  # L453  ← 核心调用
    task_state = self._on_inference_end(model, sample, model_output, output_dir)  # L454
    return task_state
```

`_on_inference()` (L389-L405):
```python
def _on_inference(self, model, sample):               # L389
    model_output = model.generate(input=sample.input, tools=sample.tools)  # L404
    return model_output
```

### 5.6 LazyModel → Model → OpenAICompatibleAPI.generate()

[lazy_model.py](file:///home/yejiajun/project/evalscope/evalscope/api/model/lazy_model.py#L55-L79):

`LazyModel` 首次调用 `generate()` 时触发 `_ensure_loaded()` (L55):
```python
def _ensure_loaded(self):                             # L55
    model = get_model_with_task_config(task_config)   # L72
```

[model.py](file:///home/yejiajun/project/evalscope/evalscope/api/model/model.py#L298-L316):

```python
def get_model_with_task_config(task_config):          # L298
    return get_model(model=task_config.model, eval_type=task_config.eval_type, ...)
```

`get_model()` (L320-L386):
- `eval_type = 'openai_api'` → `get_model_api('openai_api')` 返回 `OpenAICompatibleAPI` 类
- 实例化 `OpenAICompatibleAPI(model_name='qwen3-32b', base_url='http://localhost:8881/v1', api_key='EMPTY', config=...)`
- 包装为 `Model(api=OpenAICompatibleAPI实例, config=..., model_args=...)`

[openai_compatible.py](file:///home/yejiajun/project/evalscope/evalscope/models/openai_compatible.py#L29-L120):

`OpenAICompatibleAPI.generate()` (L65):
1. 将 `ChatMessage` 列表转为 OpenAI 格式消息
2. 调用 `self.client.chat.completions.create(...)` 发送 HTTP 请求到 `http://localhost:8881/v1/chat/completions`
3. 解析响应，返回 `ModelOutput`

### 5.7 run_in_threads_with_progress 并发框架

[function_utils.py](file:///home/yejiajun/project/evalscope/evalscope/utils/function_utils.py#L167-L246):

使用 `ThreadPoolExecutor` 并发执行 worker，通过 tqdm 显示进度条，`max_workers=1` 时为串行执行。

---

## 6. 结果收集与指标计算

### 6.1 _review_task_state → calculate_metrics

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L445-L456):

```python
def _review_task_state(self, task_state):             # L445
    sample_score = self.benchmark.calculate_metrics(task_state=task_state)  # L455
    return sample_score
```

### 6.2 DefaultDataAdapter.calculate_metrics

[default_data_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py#L557-L630):

```python
def calculate_metrics(self, task_state):              # L558
    prediction = task_state.output.completion          # L582  获取模型输出文本
    filtered_prediction = self.filter_prediction(prediction, task_state)  # L585
    final_score = self.match_score(...)                # L615  计算分数
    return SampleScore(score=final_score, ...)         # L623
```

### 6.3 AIME24Adapter 的答案提取与评分

[aime_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/aime_adapter.py#L143-L169):

**extract_answer** (L143-L149):
```python
def extract_answer(self, prediction, task_state):     # L143
    extracted_pred = extract_answer(prediction)        # L147  从 \boxed{} 中提取
    filtered_pred = normalize_answer(extracted_pred)   # L148  数学归一化
    return filtered_pred
```

**match_score** (L151-L169):
```python
def match_score(self, original_prediction, filtered_prediction, reference, task_state):  # L151
    is_correct = grade_answer(filtered_prediction, reference)  # L162  sympy 判等
    accuracy_score = 1.0 if is_correct else 0.0                # L163
    score.value['acc'] = accuracy_score                         # L164
    return score
```

### 6.4 grade_answer — 数学等价判断

[grader.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/grader.py#L255-L307):

```python
def grade_answer(given_answer, ground_truth):         # L255
    # 1. 字符串归一化后直接比较
    # 2. sympy 简化差值判断是否为 0
```

### 6.5 _aggregate_scores — 分数聚合

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L381-L428):

```python
def _aggregate_scores(self, dataset_dict, context, results_by_subset):  # L381
    for subset in dataset_dict:
        all_scores = cached_scores + new_scores          # L419
        agg_score_dict[subset] = self.benchmark.aggregate_scores(sample_scores=all_scores)  # L426
```

`aggregate_scores()` 在 [default_data_adapter.py L688-L709](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py#L688-L709) 中使用 `get_aggregation('mean')` 计算平均分。

### 6.6 get_report — 报告生成

[evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L458-L518):

```python
def get_report(self, agg_score_dict):                 # L458
    report = self.benchmark.generate_report(scores=agg_score_dict, ...)  # L481
    report.to_json(report_file)                        # L506  保存 JSON 报告
    return report
```

---

## 完整执行链路总结

```
evalscope eval --model qwen3-32b --api-url ... --datasets aime26 --limit 1
│
├─ 1. cli.py:run_cmd() [L13]
│   └─ argparse 解析 → args.func(args) → EvalCMD(args)
│
├─ 2. start_eval.py:EvalCMD.execute() [L29]
│   └─ run_task(self.args)  ← 传入 Namespace
│
├─ 3. run.py:run_task() [L19]
│   └─ parse_task_config() [L25] → TaskConfig.from_args() → TaskConfig(model='qwen3-32b', eval_type='openai_api', ...)
│   └─ run_single_task() [L29]
│       ├─ seed_everything(42) [L32]
│       ├─ setup_work_directory() [L33]
│       └─ evaluate_model() [L40]
│
├─ 4. run.py:evaluate_model() [L112]
│   ├─ LazyModel(task_config) [L124]  ← 懒加载，首次调用时才真正创建
│   ├─ get_benchmark('aime26', task_config) [L129]
│   │   └─ registry.py [L31]: BENCHMARK_REGISTRY['aime26'] → AIME26Adapter(benchmark_meta, task_config)
│   ├─ create_evaluator(benchmark, model, outputs, task_config) [L130]
│   │   └─ registry.py [L214]: EVALUATOR_REGISTRY['default'] → DefaultEvaluator(...)
│   └─ evaluator.eval() [L162]
│
├─ 5. evaluator.py:DefaultEvaluator.eval() [L147]
│   ├─ Phase 1: benchmark.load_dataset() [L160]
│   │   └─ default_data_adapter.py:load_dataset() [L50]
│   │       └─ RemoteDataLoader 加载 evalscope/aime26, split=test, subset=default, limit=1
│   │       └─ record_to_sample() → Sample(input=problem, target=answer)
│   │       └─ _post_process_samples() → 应用 prompt_template, 转为 ChatMessageUser
│   │
│   ├─ Phase 1.5: _collect_work_items() [L171]
│   │   └─ 每个 Sample → _WorkItem(subset='default', sample=sample)
│   │
│   ├─ Phase 2: _run_pool() [L179]
│   │   └─ run_in_threads_with_progress(work_items, worker, max_workers=1) [L306]
│   │       └─ _process_work_item() [L320]
│   │           ├─ _predict_sample() [L430]
│   │           │   └─ benchmark.run_inference(model, sample, output_dir) [L442]
│   │           │       └─ default_data_adapter.py:run_inference() [L435]
│   │           │           └─ _on_inference() [L389]
│   │           │               └─ model.generate(input=sample.input) [L404]
│   │           │                   └─ Model.generate() → ModelAPI.generate()
│   │           │                       └─ OpenAICompatibleAPI.generate() [L65]
│   │           │                           └─ self.client.chat.completions.create(...) [L98]
│   │           │                               → HTTP POST http://localhost:8881/v1/chat/completions
│   │           │
│   │           └─ _review_task_state() [L445]
│   │               └─ benchmark.calculate_metrics(task_state) [L455]
│   │                   └─ default_data_adapter.py:calculate_metrics() [L558]
│   │                       ├─ filter_prediction() [L585]
│   │                       │   └─ AIME24Adapter.extract_answer() [L143]
│   │                       │       └─ extract_answer() + normalize_answer()
│   │                       └─ AIME24Adapter.match_score() [L151]
│   │                           └─ grader.py:grade_answer() [L255]
│   │                               └─ 字符串归一化 + sympy 等价判断
│   │
│   ├─ Phase 3: _aggregate_scores() [L183]
│   │   └─ benchmark.aggregate_scores(sample_scores) [L426]
│   │       └─ get_aggregation('mean') → 计算 acc 均值
│   │
│   └─ Phase 4: get_report() [L194]
│       └─ benchmark.generate_report() → ReportGenerator → Report JSON
│
└─ 6. run.py:evaluate_model() 后续 [L170-L188]
    ├─ gen_table() [L170]          ← 汇总报告表
    ├─ gen_perf_table() [L177]     ← 性能指标表
    └─ gen_html_report_file() [L185] ← HTML 交互报告
```

### 关键文件索引

| 步骤                | 文件                                                         | 关键类/方法                                                  |
| ------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| CLI 入口            | [cli.py](file:///home/yejiajun/project/evalscope/evalscope/cli/cli.py#L13) | `run_cmd()`                                                  |
| eval 子命令         | [start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py#L13) | `EvalCMD.execute()` L29                                      |
| 参数定义            | [arguments.py](file:///home/yejiajun/project/evalscope/evalscope/arguments.py#L43) | `add_argument()`                                             |
| TaskConfig          | [config.py](file:///home/yejiajun/project/evalscope/evalscope/config.py#L57) | `TaskConfig` L57, `parse_task_config()` L382                 |
| Namespace→dict      | [argument_utils.py](file:///home/yejiajun/project/evalscope/evalscope/utils/argument_utils.py#L32) | `BaseArgument.from_args()` L32                               |
| run_task            | [run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py#L19) | `run_task()` L19, `run_single_task()` L29, `evaluate_model()` L112 |
| Registry            | [registry.py](file:///home/yejiajun/project/evalscope/evalscope/api/registry.py) | `get_benchmark()` L31, `create_evaluator()` L214, `register_benchmark()` L18 |
| Benchmark 基类      | [benchmark.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/benchmark.py#L24) | `DataAdapter` L24                                            |
| BenchmarkMeta       | [meta.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/meta.py#L14) | `BenchmarkMeta` L14                                          |
| AIME26Adapter       | [aime_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/aime_adapter.py#L289) | `AIME26Adapter` L289, `AIME24Adapter` L132                   |
| DefaultDataAdapter  | [default_data_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py#L21) | `DefaultDataAdapter` L21                                     |
| DefaultEvaluator    | [evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py#L89) | `DefaultEvaluator.eval()` L147                               |
| Evaluator 抽象类    | [evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/api/evaluator/evaluator.py#L13) | `Evaluator` L13                                              |
| LazyModel           | [lazy_model.py](file:///home/yejiajun/project/evalscope/evalscope/api/model/lazy_model.py#L21) | `LazyModel` L21                                              |
| Model               | [model.py](file:///home/yejiajun/project/evalscope/evalscope/api/model/model.py#L133) | `Model.generate()` L174, `get_model()` L320                  |
| OpenAICompatibleAPI | [openai_compatible.py](file:///home/yejiajun/project/evalscope/evalscope/models/openai_compatible.py#L29) | `OpenAICompatibleAPI.generate()` L65                         |
| ModelAPI 注册       | [model_apis.py](file:///home/yejiajun/project/evalscope/evalscope/models/model_apis.py#L14) | `@register_model_api('openai_api')` L14                      |
| 线程池执行          | [function_utils.py](file:///home/yejiajun/project/evalscope/evalscope/utils/function_utils.py#L167) | `run_in_threads_with_progress()` L167                        |
| 数学评分            | [grader.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/grader.py#L255) | `grade_answer()` L255                                        |
| 数据加载            | [loader.py](file:///home/yejiajun/project/evalscope/evalscope/api/dataset/loader.py#L82) | `RemoteDataLoader.load()` L87                                |
| Benchmark 自动注册  | [benchmarks/__init__.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/__init__.py#L1) | glob + import_module                                         |


根据对 evalscope 项目的完整代码追踪，以下是 `evalscope eval --model qwen3-32b --api-url http://localhost:8881/v1 --datasets aime26 --limit 1` 的完整执行链路流程图：

---

## 完整执行链路流程图

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  终端输入: evalscope eval --model qwen3-32b --api-url ... --datasets aime26 --limit 1  │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║  阶段1: CLI 入口与参数解析                                                   ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │  [1] pyproject.toml:27                                         │
  │      console_scripts → evalscope.cli.cli:run_cmd               │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [2] cli.py:13 → run_cmd()                                     │
  │      ├─ argparse 解析命令行参数                                  │
  │      ├─ EvalCMD.define_args(subparsers)  注册 eval 子命令       │
  │      ├─ args = parser.parse_args()                              │
  │      ├─ cmd = args.func(args) → EvalCMD(args)                  │
  │      └─ cmd.execute()                                           │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [3] start_eval.py:29 → EvalCMD.execute()                      │
  │      └─ run_task(self.args)  ← 传入 argparse.Namespace         │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║  阶段2: 参数转换与任务初始化                                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │  [4] run.py:19 → run_task(args)                                │
  │      └─ parse_task_config(args)  Namespace → TaskConfig        │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [5] config.py:382 → parse_task_config()                       │
  │      └─ TaskConfig.from_args(args)                             │
  │          ├─ Namespace → dict (过滤None, 删除func)               │
  │          └─ TaskConfig(**args_dict)                             │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [6] config.py:185 → TaskConfig.__post_init__()                │
  │      ├─ eval_type = OPENAI_API  (因 api_url 不为空)            │
  │      ├─ model_id = 'qwen3-32b'                                 │
  │      ├─ limit = 1 (float→int)                                  │
  │      ├─ generation_config = {'temperature': 0.0}               │
  │      └─ batch_size = eval_batch_size = 1                       │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [7] run.py:29 → run_single_task(task_cfg)                     │
  │      ├─ seed_everything(42)                                     │
  │      ├─ setup_work_directory()  创建输出目录                    │
  │      └─ evaluate_model(task_cfg, outputs)  ← 核心入口          │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║  阶段3: 模型/Benchmark/Evaluator 初始化                                      ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │  [8] run.py:112 → evaluate_model()                             │
  └────────────────────────┬────────────────────────────────────────┘
                           │
              ┌────────────┼────────────┐
              ▼            ▼            ▼
  ┌───────────────┐ ┌──────────────┐ ┌──────────────────┐
  │ [9] LazyModel │ │ [10] get_    │ │ [11] create_     │
  │  lazy_model   │ │  benchmark   │ │  evaluator       │
  │  .py:21       │ │  registry.py │ │  registry.py:214 │
  │               │ │  :31         │ │                  │
  │ 懒加载模型    │ │ 查找 aime26  │ │ 创建             │
  │ 首次调用时    │ │ →AIME26Adapter│ │ DefaultEvaluator │
  │ 才真正实例化  │ │              │ │                  │
  └───────┬───────┘ └──────┬───────┘ └────────┬─────────┘
          │                │                   │
          │                ▼                   │
          │   ┌────────────────────────┐       │
          │   │ AIME26Adapter 继承链:  │       │
          │   │ AIME26Adapter          │       │
          │   │   → AIME24Adapter      │       │
          │   │     → DefaultDataAdapter│      │
          │   │                        │       │
          │   │ 注册信息:              │       │
          │   │ name='aime26'          │       │
          │   │ dataset_id=            │       │
          │   │  'evalscope/aime26'    │       │
          │   │ metric_list=[acc]      │       │
          │   │ few_shot_num=0         │       │
          │   │ eval_split='test'      │       │
          │   └────────────────────────┘       │
          │                                    │
          └────────────────┬───────────────────┘
                           │
                           ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║  阶段4: 核心评估循环 evaluator.eval()                                        ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │  [12] evaluator.py:147 → DefaultEvaluator.eval()               │
  └────────────────────────┬────────────────────────────────────────┘
                           │
       ┌───────────────────┼───────────────────┐
       ▼                   ▼                   ▼
  ┌──────────┐    ┌──────────────┐    ┌──────────────┐
  │ Phase 1  │    │   Phase 2   │    │  Phase 3-4   │
  │ 数据加载 │───▶│  推理+评分  │───▶│ 聚合+报告   │
  └──────────┘    └──────────────┘    └──────────────┘

═══════════════════════════════════════════════════════════════════════════════

  【Phase 1: 数据加载】
  ┌─────────────────────────────────────────────────────────────────┐
  │  [13] evaluator.py:160 → benchmark.load_dataset()              │
  │      └─ default_data_adapter.py:50 → load_dataset()            │
  │          └─ load() → load_from_remote() → load_subsets()       │
  │              └─ RemoteDataLoader                                │
  │                  从 ModelScope 下载 evalscope/aime26            │
  │                  split='test', subset='default', limit=1        │
  │                                                                 │
  │          └─ record_to_sample()  [aime_adapter.py:137]          │
  │              record → Sample(input=problem, target=answer)      │
  │                                                                 │
  │          └─ _post_process_samples()                             │
  │              应用 prompt_template:                               │
  │              "Solve the following math problem step by step.    │
  │               Put your answer inside \boxed{}."                 │
  │              → ChatMessageUser(content=formatted_text)          │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  [14] evaluator.py:171 → _collect_work_items()                 │
  │      每个 Sample → _WorkItem(subset='default', sample=sample)  │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  【Phase 2: 推理 + 评分】(每个样本)
  ┌─────────────────────────────────────────────────────────────────┐
  │  [15] evaluator.py:272 → _run_pool()                           │
  │      └─ run_in_threads_with_progress(work_items, worker,       │
  │            max_workers=1)  ← 串行执行                           │
  │                                                                 │
  │      对每个 _WorkItem 执行:                                     │
  │      ┌─────────────────────────────────────────────────────┐    │
  │      │  _process_work_item()  [evaluator.py:320]           │    │
  │      │                                                     │    │
  │      │  ┌───────────────────────────────────────────┐      │    │
  │      │  │  Step A: 推理 _predict_sample()           │      │    │
  │      │  │  [evaluator.py:430]                       │      │    │
  │      │  │                                           │      │    │
  │      │  │  benchmark.run_inference(model, sample)   │      │    │
  │      │  │    → _on_inference()                      │      │    │
  │      │  │      → model.generate(input=sample.input) │      │    │
  │      │  │        → LazyModel._ensure_loaded()       │      │    │
  │      │  │          → get_model_with_task_config()   │      │    │
  │      │  │            → get_model_api('openai_api')  │      │    │
  │      │  │              → OpenAICompatibleAPI        │      │    │
  │      │  │        → OpenAICompatibleAPI.generate()   │      │    │
  │      │  │          → self.client.chat.completions   │      │    │
  │      │  │            .create(                       │      │    │
  │      │  │              model='qwen3-32b',           │      │    │
  │      │  │              messages=[...],              │      │    │
  │      │  │              temperature=0.0              │      │    │
  │      │  │            )                              │      │    │
  │      │  │          → HTTP POST                      │      │    │
  │      │  │   http://localhost:8881/v1/chat/completions│     │    │
  │      │  │          → 返回 ModelOutput               │      │    │
  │      │  └───────────────────────────────────────────┘      │    │
  │      │                      │                                │    │
  │      │                      ▼                                │    │
  │      │  ┌───────────────────────────────────────────┐      │    │
  │      │  │  Step B: 评分 _review_task_state()        │      │    │
  │      │  │  [evaluator.py:445]                       │      │    │
  │      │  │                                           │      │    │
  │      │  │  benchmark.calculate_metrics(task_state)  │      │    │
  │      │  │    → default_data_adapter.py:558          │      │    │
  │      │  │                                           │      │    │
  │      │  │    1. filter_prediction()                 │      │    │
  │      │  │       → AIME24Adapter.extract_answer()    │      │    │
  │      │  │         → extract_answer() 从\boxed{}提取 │      │    │
  │      │  │         → normalize_answer() 数学归一化   │      │    │
  │      │  │                                           │      │    │
  │      │  │    2. match_score()                       │      │    │
  │      │  │       → AIME24Adapter.match_score()       │      │    │
  │      │  │         → grader.py:grade_answer()        │      │    │
  │      │  │           → 字符串归一化 + sympy等价判断  │      │    │
  │      │  │         → acc = 1.0 (正确) / 0.0 (错误)  │      │    │
  │      │  └───────────────────────────────────────────┘      │    │
  │      └─────────────────────────────────────────────────────┘    │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  【Phase 3: 分数聚合】
  ┌─────────────────────────────────────────────────────────────────┐
  │  [16] evaluator.py:381 → _aggregate_scores()                   │
  │      └─ benchmark.aggregate_scores(sample_scores)              │
  │          └─ get_aggregation('mean') → 计算 acc 均值            │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
  【Phase 4: 报告生成】
  ┌─────────────────────────────────────────────────────────────────┐
  │  [17] evaluator.py:458 → get_report()                          │
  │      └─ benchmark.generate_report() → Report JSON              │
  └────────────────────────┬────────────────────────────────────────┘
                           │
                           ▼
╔══════════════════════════════════════════════════════════════════════════════╗
║  阶段5: 后处理与输出                                                         ║
╚══════════════════════════════════════════════════════════════════════════════╝

  ┌─────────────────────────────────────────────────────────────────┐
  │  [18] run.py:170-188 → evaluate_model() 后续                   │
  │      ├─ gen_table()          汇总报告表                         │
  │      ├─ gen_perf_table()     性能指标表                         │
  │      └─ gen_html_report_file()  HTML 交互报告                   │
  └─────────────────────────────────────────────────────────────────┘
```

---

## 关键文件索引

| 阶段           | 文件                                                         | 关键类/方法                       | 行号      |
| -------------- | ------------------------------------------------------------ | --------------------------------- | --------- |
| CLI入口        | [cli.py](file:///home/yejiajun/project/evalscope/evalscope/cli/cli.py) | `run_cmd()`                       | L13       |
| eval子命令     | [start_eval.py](file:///home/yejiajun/project/evalscope/evalscope/cli/start_eval.py) | `EvalCMD.execute()`               | L29       |
| 参数定义       | [arguments.py](file:///home/yejiajun/project/evalscope/evalscope/arguments.py) | `add_argument()`                  | L43       |
| TaskConfig     | [config.py](file:///home/yejiajun/project/evalscope/evalscope/config.py) | `TaskConfig.__post_init__()`      | L185      |
| 任务调度       | [run.py](file:///home/yejiajun/project/evalscope/evalscope/run.py) | `run_task()` → `evaluate_model()` | L19, L112 |
| Benchmark注册  | [registry.py](file:///home/yejiajun/project/evalscope/evalscope/api/registry.py) | `get_benchmark()`                 | L31       |
| AIME26适配器   | [aime_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/aime_adapter.py) | `AIME26Adapter`                   | L289      |
| 数据适配器基类 | [default_data_adapter.py](file:///home/yejiajun/project/evalscope/evalscope/api/benchmark/adapters/default_data_adapter.py) | `DefaultDataAdapter`              | L21       |
| 评估器         | [evaluator.py](file:///home/yejiajun/project/evalscope/evalscope/evaluator/evaluator.py) | `DefaultEvaluator.eval()`         | L147      |
| 模型懒加载     | [lazy_model.py](file:///home/yejiajun/project/evalscope/evalscope/api/model/lazy_model.py) | `LazyModel`                       | L21       |
| OpenAI API调用 | [openai_compatible.py](file:///home/yejiajun/project/evalscope/evalscope/models/openai_compatible.py) | `OpenAICompatibleAPI.generate()`  | L65       |
| 数学评分       | [grader.py](file:///home/yejiajun/project/evalscope/evalscope/benchmarks/aime/grader.py) | `grade_answer()`                  | L255      |
| 线程池执行     | [function_utils.py](file:///home/yejiajun/project/evalscope/evalscope/utils/function_utils.py) | `run_in_threads_with_progress()`  | L167      |

---

## 核心数据流

```
CLI参数 (Namespace)
    │
    ▼
TaskConfig (model='qwen3-32b', eval_type=OPENAI_API, datasets=['aime26'], limit=1)
    │
    ▼
┌───────────────────────────────────────────────────────────┐
│  数据流:                                                  │
│                                                           │
│  ModelScope远程数据集                                     │
│    → record (dict: {problem, answer})                     │
│      → Sample (input=str, target=str)                     │
│        → ChatMessageUser (应用prompt_template)            │
│          → HTTP POST → 模型推理 → ModelOutput             │
│            → extract_answer (从\boxed{}提取)              │
│              → normalize_answer (数学归一化)               │
│                → grade_answer (sympy等价判断)              │
│                  → SampleScore (acc=0.0/1.0)              │
│                    → aggregate (mean) → 最终acc            │
│                      → Report JSON + HTML                 │
└───────────────────────────────────────────────────────────┘
```

整个执行链路的核心可以概括为 **5 个阶段**：**CLI解析 → 参数转换 → 组件初始化 → 推理评分循环 → 聚合报告**。其中最核心的是 Phase 2 的推理+评分循环，对每个样本依次执行模型调用（通过 OpenAI 兼容 API 发送 HTTP 请求）和答案评分（从 `\boxed{}` 提取答案后用 sympy 做数学等价判断）。