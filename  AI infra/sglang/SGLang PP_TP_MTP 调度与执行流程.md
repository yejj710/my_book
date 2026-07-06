# SGLang PP/TP/MTP 调度与执行流程

本文用于系统说明 SGLang 中请求从 HTTP 入口进入调度器、经由 TP/PP/MTP worker 执行、再返回 token/text 的完整路径。内容按“基础概念 -> 进程拓扑 -> 请求生命周期 -> Scheduler 调度 -> worker 类关系 -> TP/PP/MTP 执行细节”的顺序展开。

资料范围：

- 代码分析以本地源码为准。
- speculative decoding 的算法说明参考 SGLang 官方文档、EAGLE/EAGLE-2/EAGLE-3 论文、MTP 论文与 DeepSeek-V3 技术报告。
- SGLang 最新官方文档包含 `DFLASH`，但当前本地源码的 `SpeculativeAlgorithm` enum 和 `--speculative-algorithm` 参数尚未包含 `DFLASH`；因此本文只把 `DFLASH` 作为官方文档范围提示，不展开本地源码路径。

## 1. 核心概念

| 概念              | 源码承载                                                 | 说明                                                         |
| ----------------- | -------------------------------------------------------- | ------------------------------------------------------------ |
| Request           | `GenerateReqInput` / `TokenizedGenerateReqInput` / `Req` | 用户生成请求经过 HTTP、Tokenizer、Scheduler 后会逐步转换成不同内部结构。 |
| TokenizerManager  | `managers/tokenizer_manager.py`                          | 负责文本 tokenization、请求发送、接收 detokenized 输出。     |
| Scheduler         | `managers/scheduler.py`                                  | 每个模型 worker 进程内的调度器，管理请求队列、batch、forward、输出处理。 |
| Req               | `managers/schedule_batch.py:557`                         | Scheduler 内部的单请求状态，保存输入、输出、采样参数、KV 状态等。 |
| ScheduleBatch     | `managers/schedule_batch.py:1307`                        | Scheduler 侧 batch，保存请求列表、forward mode、KV cache 位置、输入张量等。 |
| ModelWorkerBatch  | `managers/schedule_batch.py:2489`                        | 传给 worker/model runner 的 batch，裁剪出模型 forward 需要的张量和元数据。 |
| ForwardBatch      | `model_executor/forward_batch_info.py`                   | ModelRunner 侧 forward 输入，进一步绑定 attention backend、KV pool、spec 信息等。 |
| ForwardMode       | `model_executor/forward_batch_info.py:81`                | 描述一次 forward 的语义，例如 `EXTEND`、`DECODE`、`TARGET_VERIFY`、`DRAFT_EXTEND`。 |
| TP                | Tensor Parallel                                          | 同一层内部切权重、hidden/head/vocab 维度；同一个 batch 会进入同一 PP stage 的所有 TP ranks。 |
| PP                | Pipeline Parallel                                        | 按层切模型；不同 PP stage 负责不同层，通过 `PPProxyTensors` 传 hidden states。 |
| MTP / speculative | `speculative/*`                                          | 通过 draft model 预测多个候选 token，再由 target model verify。 |

> **prefill / decode**：prefill 是处理用户 prompt 的阶段，会为整段输入建立 KV cache；decode 是后续自回归生成阶段，通常每轮只追加少量新 token，并复用 prefill 已经写好的 KV cache。
>
> **target / draft / verify**：speculative/MTP 场景中，draft model 先快速提出候选 token，target model 再验证这些候选是否可接受；verify 就是 target 对 draft 候选做确认、回退或接纳的过程。
>
> **batch**：本文里的 batch 通常不是“一个用户请求”，而是 Scheduler 在某一轮调度中选出来、准备一次送进 Worker/ModelRunner 执行的一组请求或一组 token。一个请求会先进入 prefill batch，后续每生成一个或多个 token 又会反复进入 decode/verify/draft batch。
>
> **KV cache / KV pool**：KV cache 是 attention 层保存历史 token 的 key/value 张量，用于 decode 时避免重复计算整段上下文；KV pool 是 SGLang 用来分配、回收这些 KV 存储位置的内存池。
>
> **rank**：rank 是分布式 worker 进程的编号。TP/PP 同时开启时，`global rank = tp_size * pp_rank + tp_rank`；同一个逻辑请求会在多个 rank 上协同执行，而不是被某个 rank 独占处理。
>
> **`PPProxyTensors`**：PP 按层切模型后，前一个 PP stage 不会产出最终 logits，而是把 `hidden_states`、`residual` 等中间张量封装为 `PPProxyTensors` 传给下一个 stage。
>
> **`ForwardMode`**：`ForwardMode` 描述当前 batch 的执行语义，例如 prefill/extend、decode、target verify、draft extend；它不等同于 TP/PP 拓扑，拓扑由启动参数决定。

一句话概括：

```text
TokenizerManager 管文本输入输出；
Scheduler 管请求状态和 batch；
TpModelWorker/ModelRunner 管模型执行；
TP 切层内权重；
PP 切模型层；
MTP 在 target worker 旁增加 draft worker。
```

## 2. 总体架构分层与协作关系

```mermaid
flowchart TD
    A["HTTP Server<br>entrypoints/http_server.py"] --> B["TokenizerManager<br>text -> token ids"]
    B --> C["Scheduler<br>Req / queues / batch"]
    C --> D["ScheduleBatch"]
    D --> E["ModelWorkerBatch"]
    E --> F["TpModelWorker / Spec Worker"]
    F --> G["ModelRunner"]
    G --> H["Model.forward()"]
    H --> I["Logits / PPProxyTensors"]
    I --> J["sample / process_batch_result"]
    J --> K["DetokenizerManager"]
    K --> L["HTTP response"]
```

各层职责：

| 层次           | 输入                               | 输出                        | 主要职责                                                     | 关键文件                                 |
| -------------- | ---------------------------------- | --------------------------- | ------------------------------------------------------------ | ---------------------------------------- |
| HTTP/API 层    | OpenAI/SGLang API 请求             | `GenerateReqInput`          | 协议适配、参数校验、调用 TokenizerManager。                  | `entrypoints/http_server.py`             |
| Tokenizer 层   | 文本、采样参数、多模态输入         | `TokenizedGenerateReqInput` | 文本转 token ids；维护前端请求状态；接收 detokenized 输出。  | `managers/tokenizer_manager.py`          |
| Scheduler 层   | tokenized 请求                     | `ScheduleBatch` / 输出消息  | 管理 waiting/running 状态；做 admission、batching、memory 预算、forward mode 决策。 | `managers/scheduler.py`                  |
| Batch 层       | `Req` 列表                         | `ModelWorkerBatch`          | 将请求级状态组织成一次模型 forward 所需的张量与元数据。      | `managers/schedule_batch.py`             |
| Worker 层      | `ModelWorkerBatch`                 | `GenerationBatchResult`     | 包装 target/draft worker；决定走普通 forward、verify、draft extend 等路径。 | `managers/tp_worker.py`、`speculative/*` |
| ModelRunner 层 | `ForwardBatch`                     | `ModelRunnerOutput`         | 负责分布式环境、KV pool、attention backend、模型 forward、采样。 | `model_executor/model_runner.py`         |
| Model 层       | token/position/cache/proxy tensors | logits 或 `PPProxyTensors`  | 执行模型结构本身，包括 TP linear、PP layer slicing、logits processor。 | `models/*`、`layers/*`                   |

> **admission**：admission 是 Scheduler 的“准入”动作：某个 `Req` 虽然已经在 `waiting_queue` 中，但只有当请求映射容量、KV 容量、batch 容量、chunk 限制等资源检查通过后，才会真正进入本轮 `ScheduleBatch`。

这几层不是平行组件，而是一条逐层降维的对象转换链：

```mermaid
flowchart LR
    A["GenerateReqInput<br>外部协议对象"] --> B["TokenizedGenerateReqInput<br>文本已转 token"]
    B --> C["Req<br>单请求运行状态"]
    C --> D["ScheduleBatch<br>Scheduler 侧 batch"]
    D --> E["ModelWorkerBatch<br>worker 输入"]
    E --> F["ForwardBatch<br>ModelRunner 输入"]
    F --> G["Model.forward<br>真实模型执行"]
    G --> H["GenerationBatchResult<br>next_token/logits/spec info"]
```

分层的收益：

- HTTP/Tokenizer 层不需要知道 TP、PP、KV pool 的细节，只负责把用户输入变成 tokenized 请求，并把 token 输出还原成文本。
- Scheduler 层不直接做模型数学计算，而是负责“什么时候跑、跑哪些请求、用什么 forward mode、KV 空间是否够”。
- Batch 层把请求级对象整理成张量级对象，避免 Worker/ModelRunner 反复理解复杂的请求状态。
- Worker 层承接普通 target forward 与 speculative worker 的差异，使 Scheduler 不必直接关心每种 draft model 的内部调用。
- ModelRunner 层统一处理设备、分布式 group、attention backend、KV pool、cuda graph/graph replay、sample 等运行时细节。
- Model 层只关注模型结构与算子执行，包括 TP 分片、PP 切层、logits 计算。

一轮 generation 的控制权大致这样流动：

```mermaid
sequenceDiagram
    participant TM as TokenizerManager
    participant S as Scheduler
    participant B as ScheduleBatch
    participant W as Worker
    participant MR as ModelRunner
    participant M as Model

    TM->>S: TokenizedGenerateReqInput
    S->>S: Req enters waiting_queue
    S->>B: build or update ScheduleBatch
    B->>W: get_model_worker_batch()
    W->>MR: ForwardBatch.init_new()
    MR->>M: forward()
    M-->>MR: logits or PPProxyTensors
    MR-->>W: ModelRunnerOutput
    W-->>S: GenerationBatchResult
    S->>S: update Req / KV / finish status
    S-->>TM: token outputs through Detokenizer
```

## 3. 并行拓扑：TP 与 PP 的进程模型

以 `tp_size=2, pp_size=2` 为例：

```bash
python -m sglang.launch_server \
  --model-path /path/to/model \
  --tp-size 2 \
  --pp-size 2
```

总 worker 数：

```text
world_size = tp_size * pp_size = 4
```

`ModelRunner` 初始化分布式环境时使用：

```python
rank = tp_size * pp_rank + tp_rank
```

源码位置：`model_executor/model_runner.py:965-983`。

rank 分布：

| global rank | pp_rank | tp_rank | 含义                    |
| ----------: | ------: | ------: | ----------------------- |
|           0 |       0 |       0 | 第 0 段模型，TP 第 0 片 |
|           1 |       0 |       1 | 第 0 段模型，TP 第 1 片 |
|           2 |       1 |       0 | 第 1 段模型，TP 第 0 片 |
|           3 |       1 |       1 | 第 1 段模型，TP 第 1 片 |

```mermaid
flowchart LR
    subgraph PP0["PP stage 0"]
        R0["rank0<br>pp=0,tp=0"]
        R1["rank1<br>pp=0,tp=1"]
    end

    subgraph PP1["PP stage 1"]
        R2["rank2<br>pp=1,tp=0"]
        R3["rank3<br>pp=1,tp=1"]
    end

    R0 <-->|TP group| R1
    R2 <-->|TP group| R3

    R0 -->|PP lane tp0| R2
    R1 -->|PP lane tp1| R3
```

源码对应：

| 源码                                      | 作用                                          |
| ----------------------------------------- | --------------------------------------------- |
| `entrypoints/engine.py:550-579`           | 按 `pp_rank`、`tp_rank` 启动 Scheduler 进程。 |
| `distributed/parallel_state.py:1768-1773` | 校验 `world_size == tp_size * pp_size`。      |
| `distributed/parallel_state.py:1775-1798` | 创建 TP groups。                              |
| `distributed/parallel_state.py:1962-1979` | 创建 PP groups。                              |

## 4. 请求生命周期

一次普通生成请求会经历以下结构转换：

```text
GenerateReqInput
  -> TokenizedGenerateReqInput
  -> Req
  -> ScheduleBatch
  -> ModelWorkerBatch
  -> ForwardBatch
  -> GenerationBatchResult
  -> BatchTokenIDOutput
  -> detokenized text
```

端到端时序：

```mermaid
sequenceDiagram
    participant U as User/Router
    participant H as HTTP Server
    participant TM as TokenizerManager
    participant S as Scheduler
    participant W as Worker
    participant R as ModelRunner
    participant M as Model
    participant D as DetokenizerManager

    U->>H: POST /generate
    H->>TM: GenerateReqInput
    TM->>TM: tokenize text to input_ids
    TM->>S: TokenizedGenerateReqInput
    S->>S: handle_generate_request() -> Req
    S->>S: waiting_queue -> ScheduleBatch
    S->>W: ModelWorkerBatch
    W->>R: ForwardBatch.init_new()
    R->>M: forward()
    M-->>R: logits or PPProxyTensors
    R-->>W: ModelRunnerOutput
    W-->>S: GenerationBatchResult
    S->>D: BatchTokenIDOutput
    D->>TM: text fragment / final text
    TM->>H: response
    H->>U: generated text
```

关键生命周期：

| 阶段                | 关键结构与函数                                               | 具体做什么                                                   | 为什么这样做 / 收益                                          |
| ------------------- | ------------------------------------------------------------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| HTTP 请求进入       | `entrypoints/http_server.py::generate_request()`、`GenerateReqInput` | 接收外部请求，完成 API 层参数承载。                          | 将网络协议与后端推理引擎解耦，后续层只处理结构化请求对象。   |
| Tokenizer 主流程    | `TokenizerManager.generate_request()`                        | 规范化请求，处理 request id、priority、LoRA、多模态字段、stream 状态等。 | 在进入模型进程前统一前端语义，避免 Scheduler 处理 HTTP/API 差异。 |
| 文本转 token        | `TokenizerManager._create_tokenized_object()`、`TokenizedGenerateReqInput` | 将 prompt 文本编码为 `input_ids`，并保留采样参数、请求元数据。 | 模型只接受 token ids；提前 tokenization 可让 Scheduler 专注调度与资源预算。 |
| 发送到 Scheduler    | `tokenizer_communicator_mixin.py`、ZMQ/IPC                   | 将 tokenized 请求发往一个或多个 Scheduler 进程。             | 支持多 worker、多 TP/PP rank 的进程结构，Tokenizer 与模型进程异步解耦。 |
| Scheduler 接收      | `Scheduler.recv_requests()`                                  | 拉取来自 Tokenizer 或其他控制路径的请求对象。                | 将所有外部输入收敛到 Scheduler 的事件循环，便于统一排队与处理。 |
| 请求分派            | `Scheduler.init_request_dispatcher()`                        | 根据对象类型选择 handler，例如 generate、abort、update weights。 | 避免主循环堆叠大量类型判断，使不同控制请求有独立处理路径。   |
| 创建请求状态        | `Scheduler.handle_generate_request()`、`Req`                 | 将 tokenized 请求转换为内部 `Req`，初始化输出、KV、finish、采样等状态。 | `Req` 是后续调度的最小请求单位，可跨 prefill/decode 多轮持续更新。 |
| 进入等待队列        | `_add_request_to_queue()`、`waiting_queue`                   | 将新请求放入等待队列，等待 admission 和 batching。           | 允许 Scheduler 根据 KV 空间、batch size、priority、prefix cache 等条件统一决定何时执行。 |
| 选择下一个 batch    | `Scheduler.get_next_batch_to_run()`                          | 在新 prefill 与已有 decode 之间做选择；必要时合并 last batch 到 running batch。 | 让吞吐和延迟之间可控：新请求可被 admission，已有请求也能持续 decode。 |
| 构造 prefill batch  | `_get_new_batch_prefill_raw()`、`ScheduleBatch.init_new()`   | 从 waiting queue 选请求，分配 req/token pool，构造 `ScheduleBatch`。 | 将多个请求合成一次模型 forward，提升 GPU 利用率，并集中做内存预算。 |
| 准备 forward 张量   | `ScheduleBatch.prepare_for_extend()` / `prepare_for_decode()` | 准备 `input_ids`、`seq_lens`、`out_cache_loc`、`req_pool_indices` 等张量。 | 将请求级列表状态转换为张量状态，便于 Worker/ModelRunner 直接执行。 |
| 转 worker 输入      | `ScheduleBatch.get_model_worker_batch()`、`ModelWorkerBatch` | 裁剪出模型 forward 需要的字段，如 `forward_mode`、`sampling_info`、`spec_info`。 | 降低 Worker 与 Scheduler 内部状态耦合，避免把完整 Scheduler batch 传入模型层。 |
| 执行 batch          | `Scheduler.run_batch()`、`TpModelWorker.forward_batch_generation()` | 根据是否 generation、是否 spec、是否 PP 等条件调用 target/spec worker。 | Scheduler 保持调度控制权，Worker 负责具体执行路径；spec/PP 特殊分支在这里汇合。 |
| ModelRunner forward | `ForwardBatch.init_new()`、`ModelRunner.forward()`           | 绑定 KV pool、attention metadata、forward mode，调用模型 forward。 | 将运行时环境、attention backend、cuda graph、KV cache 细节集中在 ModelRunner。 |
| 模型计算            | `Model.forward()`、`layers/*`                                | 执行 embedding、attention、MLP、norm、lm_head/logits；PP 非最后 stage 返回 proxy。 | 模型层只做结构和算子，减少对请求调度状态的依赖。             |
| 输出处理            | `Scheduler.process_batch_result()`                           | 将 `next_token_ids`、logprob、hidden states、finish 状态写回 `Req`。 | 将模型输出重新映射回请求级状态，支持继续 decode、结束请求或流式输出。 |
| 流式/最终输出       | `stream_output()`、`DetokenizerManager`、`TokenizerManager`  | 将 token ids 送 detokenizer，再回到前端请求状态。            | 让模型进程只产生 token，文本解码和 HTTP streaming 由前端层处理。 |

## 5. Scheduler 调度模型

Scheduler 的核心作用不是执行神经网络算子，而是把“请求级状态”稳定地转化为“GPU 可执行 batch”。它同时维护四类状态：

- 请求状态：请求在等待、运行、上轮刚完成、结束或被取消中的哪一种。
- 资源状态：KV cache、req pool、prefix cache、batch 容量是否允许继续接纳请求。
- 执行状态：当前 batch 应按 prefill、decode、verify、draft extend 等哪种方式执行。
- 并行状态：当前 rank 在 TP/PP 拓扑中的位置，以及是否需要参与 PP proxy 传输或 TP collective。

> **req pool / prefix cache**：req pool 在本文中主要指 `ReqToTokenPool` 管理的请求索引池，用来给每个活跃请求分配内部索引；prefix cache 是对已经计算过的 prompt 前缀 KV 的缓存，后续请求命中相同前缀时可以少算一段 prefill。
>
> **collective**：collective 是分布式通信中的集合通信操作，例如 TP group 内常见的 all-reduce/all-gather。它要求同一个 group 内的 ranks 以一致顺序进入相同通信点，否则容易出现等待、超时或死锁。

这四类状态在每轮调度中依次约束彼此：

```text
请求状态决定“有哪些请求候选”；
资源状态决定“哪些候选能被 admission”；
执行状态决定“本轮 batch 怎么 forward”；
并行状态决定“这个 rank 该跑哪一段、收发什么张量”。
```

Scheduler 的基本循环：

```text
recv_requests()
process_input_requests()
get_next_batch_to_run()
run_batch()
process_batch_result()
```

### 5.1 请求状态

请求状态回答的是：一个 `Req` 目前处于生命周期中的哪个位置。

> **chunked prefill / `chunked_req`**：当 prompt 太长或本轮 `max_prefill_tokens` 预算不足时，SGLang 不会一次性 prefill 完整 prompt，而是把同一个 `Req` 的输入拆成多轮 prefill 推进。Scheduler 用 `self.chunked_req` 记录这个尚未完成 prefill 的长请求；它不是新建的第二个请求，而是同一个请求的“下一段 prompt 还要继续算”状态。
>
> **retract / preempt**：retract 是 decode 阶段发现 KV 空间不足等情况时，把部分运行中请求从当前 decode batch 中撤回，释放或重排资源；preempt 是优先级调度下为了让更高优先级请求先运行，而暂停或挤出低优先级请求。两者都会让请求从运行态回到等待调度的状态，但触发原因不同。
>
> **EOS / stop / length finish**：EOS 是模型生成的结束 token；stop 是用户或服务端配置的停止条件；length finish 是达到最大生成长度或上下文长度上限。这些都会让请求进入 finished 状态。

| 状态容器                | 粒度            | 保存什么                                           | 谁会修改它                                                   |
| ----------------------- | --------------- | -------------------------------------------------- | ------------------------------------------------------------ |
| `waiting_queue`         | 多个 `Req`      | 已 tokenized、尚未进入模型的新请求。               | `handle_generate_request()` 添加；`get_new_batch_prefill()` 取出可运行请求。 |
| `running_batch`         | `ScheduleBatch` | 已完成 prefill、尚未结束、需要继续 decode 的请求。 | `process_batch_result_prefill()` / `get_next_batch_to_run()` 合并或过滤。 |
| `last_batch`            | `ScheduleBatch` | 上一轮刚执行完、等待结果处理或合并的 batch。       | `run_batch()` 后保存；下一轮调度时过滤并合并到 `running_batch`。 |
| `chunked_req`           | 单个 `Req`      | 被 chunked prefill 切开的长请求。                  | prefill admission 时创建/推进；最后一个 chunk 完成后清理。   |
| finished / aborted reqs | 单个 `Req`      | 已结束或被取消的请求。                             | `process_batch_result()`、abort handler、timeout 检查。      |

请求状态流转图：

```mermaid
stateDiagram-v2
    state "Waiting\nwaiting_queue" as Waiting
    state "PrefillBatch\nnormal EXTEND" as PrefillBatch
    state "ChunkedPrefill\nchunked_req active" as ChunkedPrefill
    state "Running\nrunning_batch" as Running
    state "DecodeBatch\nDECODE" as DecodeBatch
    state "Finished\nfinished/aborted" as Finished
    [*] --> Waiting: TokenizedGenerateReqInput -> Req
    Waiting --> PrefillBatch: admission succeeds and prompt fits
    Waiting --> ChunkedPrefill: admission succeeds but prompt is too long for this round
    Waiting --> Waiting: no KV/batch capacity
    PrefillBatch --> Finished: prefill-only or EOS/length
    PrefillBatch --> Running: needs decode
    ChunkedPrefill --> ChunkedPrefill: more prompt chunks remain
    ChunkedPrefill --> Running: last chunk done and needs decode
    ChunkedPrefill --> Finished: prefill-only / EOS / abort
    Running --> DecodeBatch: selected for decode
    DecodeBatch --> Running: not finished
    DecodeBatch --> Finished: EOS/length/stop
    Running --> Waiting: retract/preempt and requeue
    Waiting --> Finished: abort/timeout
    ChunkedPrefill --> Finished: abort/timeout
    Running --> Finished: abort/timeout
```

> **mixed batch / mixed chunk**：mixed batch 是同一轮模型 forward 中同时包含 extend/prefill token 和 decode token 的 batch；mixed chunk 则是 chunked prefill 与已有 decode 请求合并执行的场景，目的是在处理长 prompt 的同时不完全饿死正在生成的请求。

读图要点：

- `waiting_queue` 不是“马上会跑”的队列，而是“有资格被 admission 检查”的队列。
- `running_batch` 不是当前正在 GPU 上执行的 batch，而是“已经有 KV、后面还要 decode 的请求集合”。
- `last_batch` 是 prefill 到 decode 的过渡桥梁。上一轮 prefill 返回后，未结束请求会在下一轮调度前被过滤并合并到 `running_batch`。
- 对于长 prompt，`chunked_req` 会让同一个请求分多轮进入 prefill，这也是为什么请求状态不能只看 `waiting/running` 两个队列。
- `Chunked Prefill` 仍然属于 prefill/extend 执行语义；如果开启 mixed chunk，当前长 prompt chunk 还可能和其他请求的 decode 合并到同一个 mixed batch 中，但对这个长请求本身而言，只有最后一个 chunk 完成后才会进入 decode。

### 5.2 资源状态

资源状态回答的是：请求能不能进入 batch，以及 batch 能不能安全执行。

> **slot**：slot 是“可被占用的位置”。在本节中，request slot 通常指 `ReqToTokenPool` 里给一个请求分配的请求槽位，用来把 `Req` 映射到 token/KV 位置；batch slot 则是本轮 batch 还能不能再接纳请求的容量概念。slot 不等同于 GPU 卡，也不等同于 PP/TP rank。
>
> **micro-batch**：micro-batch 是 PP 流水线中的更小执行单元。开启 PP 时，一个大 batch 会按 `pp_max_micro_batch_size` 等约束被拆成多个 micro-batch，各 PP stage 按相同顺序处理这些 micro-batch，并通过 `mbs`、`running_mbs`、`last_mbs` 等数组记录每个流水线槽位当前对应的 batch 状态。
>
> **KV token/page**：KV token 表示 KV cache 中为某个 token 保存的 key/value 存储位置；page 是分页 KV 管理下的分配单位。SGLang 调度时通常不是只看“还能放几个请求”，还要看这些请求后续 token 对应的 KV token/page 是否够分配。
>
> **chunk capacity**：chunk capacity 是单轮 prefill 最多处理多少 prompt token 的预算，主要由 `max_prefill_tokens`、`chunked_prefill_size` 和当前剩余 KV/token 资源共同约束；超出预算的长 prompt 会留下 `chunked_req`，下一轮继续 prefill。

| 资源           | 源码对象                                                     | 作用                                        | 对调度的影响                                                 |
| -------------- | ------------------------------------------------------------ | ------------------------------------------- | ------------------------------------------------------------ |
| request slot   | `ReqToTokenPool` / `req_to_token_pool`                       | 将请求映射到 token/KV 位置。                | request slot 不足时不能 admission 新请求。                   |
| KV token/page  | `token_to_kv_pool_allocator`                                 | 分配每个 token 对应的 KV cache 位置。       | KV 不足时需要延迟、evict prefix cache、retract 或停止 admission。 |
| prefix cache   | `tree_cache`                                                 | 复用已有 prefix KV，减少 prefill token 数。 | 命中 prefix 可减少需要新分配/计算的 token；也可能触发 cache eviction。 |
| batch capacity | `max_running_requests`、`pp_max_micro_batch_size`、`batch_is_full` | 控制 batch 内请求数量。                     | 达到上限时，新请求留在 `waiting_queue`。                     |
| chunk capacity | `max_prefill_tokens`、`chunked_req`                          | 限制单轮 prefill token 数。                 | 长 prompt 被拆成多个 chunk，避免单轮占满显存/时间。          |

资源检查通常发生在 `_get_new_batch_prefill_raw()` 和 `ScheduleBatch.prepare_for_*()` 附近：

```mermaid
flowchart TD
    A["waiting_queue has Req"] --> B{"batch slot available?"}
    B -->|no| Z["keep in waiting_queue"]
    B -->|yes| C{"prefix cache hit?"}
    C -->|yes| D["reduce new tokens to compute"]
    C -->|no| E["need full/partial prefill tokens"]
    D --> F{"KV/token pool enough?"}
    E --> F
    F -->|yes| G["admit into ScheduleBatch"]
    F -->|no| H{"can evict/retract/chunk?"}
    H -->|yes| I["free or split resources"]
    I --> G
    H -->|no| Z
```

资源状态与请求状态的关系：

- 请求从 `waiting_queue` 进入 prefill batch 前，必须先通过资源检查。
- prefill/decode 完成后，若请求 finished，相关 KV 可以释放或进入 prefix cache。
- 如果 batch 已满，`running_batch.batch_is_full` 会阻止继续接纳新 prefill。
- PP 场景下 `pp_max_micro_batch_size` 会额外限制每个 micro-batch 的请求数量。

### 5.3 执行状态

执行状态回答的是：当前被选中的 batch 要按哪种 forward 语义运行。

| 执行状态                    | 主要对象                                                   | 何时出现                                 | 影响                                               |
| --------------------------- | ---------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------- |
| prefill / extend            | `ForwardMode.EXTEND`、`ScheduleBatch.prepare_for_extend()` | 新请求或 chunked prompt 进入模型。       | 输入通常较长；需要写入一段新的 KV cache。          |
| decode                      | `ForwardMode.DECODE`、`ScheduleBatch.prepare_for_decode()` | 已 prefill 的请求继续生成。              | 输入通常是上一轮 token；依赖已有 KV cache。        |
| mixed                       | `ForwardMode.MIXED`                                        | chunked prefill 与 decode 合并运行。     | 同一 batch 中同时有 extend 和 decode 语义。        |
| target verify               | `ForwardMode.TARGET_VERIFY`                                | speculative decoding 验证 draft tokens。 | target 一次验证多个候选 token。                    |
| draft extend                | `ForwardMode.DRAFT_EXTEND` / `DRAFT_EXTEND_V2`             | draft worker 为后续轮次准备候选。        | 更新 `spec_info`，为下一轮 decode/verify 服务。    |
| idle/prebuilt/split prefill | `IDLE` / `PREBUILT` / `SPLIT_PREFILL`                      | 特殊同步或 PD/PDMux 路径。               | 保持 collective/队列语义一致，或跳过普通 prefill。 |

执行状态的决策顺序：

```mermaid
flowchart TD
    A["get_next_batch_to_run()"] --> B{"new prefill batch available?"}
    B -->|yes| C["return EXTEND/MIXED ScheduleBatch"]
    B -->|no| D{"running_batch has unfinished reqs?"}
    D -->|yes| E["update_running_batch()"]
    E --> F["prepare_for_decode()"]
    F --> G["return DECODE ScheduleBatch"]
    D -->|no| H["return None / idle"]
```

执行状态与 worker 的关系：

- `ScheduleBatch.forward_mode` 决定 `ModelWorkerBatch.forward_mode`。
- `ModelRunner.forward()` 再根据 `ForwardBatch.forward_mode` 选择 `forward_extend()`、`forward_decode()`、`forward_idle()` 等路径。
- speculative decoding 会让 `spec_info` 跟随 batch，在 draft 和 target verify 之间传递候选 token、top-k、hidden states 等数据。

### 5.4 并行状态

并行状态回答的是：当前 rank 在 TP/PP 拓扑里是什么角色。

| 状态                 | 源码对象                                                     | 说明                                  | 对执行的影响                                                 |
| -------------------- | ------------------------------------------------------------ | ------------------------------------- | ------------------------------------------------------------ |
| TP group             | `tp_group`、`attn_tp_group`                                  | 同一 PP stage 内的一组 TP ranks。     | 同一个 batch 在 TP ranks 上共同执行，算子内部做 all-reduce/all-gather。 |
| PP group             | `pp_group`                                                   | 同一 TP lane 上跨 PP stage 的 ranks。 | 非 first stage 要收 proxy；非 last stage 要发 proxy；last stage 产生 logits/output。 |
| rank identity        | `tp_rank`、`pp_rank`、`gpu_id`                               | 当前进程在并行拓扑中的坐标。          | 决定加载哪些层、参与哪些通信、是否初始化 draft worker。      |
| PP micro-batch state | `mbs`、`running_mbs`、`last_mbs`、`last_rank_comm_queue`     | PP event loop 内的流水线槽位。        | 确保各 PP stage 以一致顺序收发请求/proxy/output。            |
| streams/events       | `schedule_stream`、`forward_stream`、`copy_stream`、CUDA event | 调度、forward、D2H copy 的异步协调。  | 避免 CPU/GPU 与跨 stage 通信错序。                           |

PP rank 行为分解：

```mermaid
flowchart LR
    A["first PP rank"] --> B["receive user request"]
    B --> C["run local layers"]
    C --> D["send PPProxyTensors"]
    D --> E["middle PP rank if exists"]
    E --> F["recv proxy -> run local layers -> send proxy"]
    F --> G["last PP rank"]
    G --> H["recv proxy -> run final layers"]
    H --> I["logits/sample/output"]
    I --> J["send output around PP ring"]
```

并行状态与前面三类状态的关系：

- 请求状态决定本轮有哪些请求要跑。
- 资源状态决定这些请求能不能组成 batch。
- 执行状态决定 batch 是 prefill 还是 decode。
- 并行状态决定每个 rank 对这个 batch 做哪一部分工作。

因此，同一个 `ScheduleBatch` 在不同 rank 上不是“独立请求”，而是同一个逻辑 batch 在 TP/PP 拓扑中的不同执行切片。

### 5.5 单轮调度决策

下面的图只描述单个 Scheduler 在一轮调度中做出的选择，不把 PP 通信画进去：

```mermaid
flowchart TD
    A["start loop"] --> B["recv/process input requests"]
    B --> C["merge last_batch into running_batch<br>if previous prefill produced unfinished reqs"]
    C --> D{"waiting_queue has admissible requests<br>and resource state allows prefill?"}
    D -->|yes| E["build new prefill ScheduleBatch"]
    D -->|no| F{"running_batch has unfinished decode reqs?"}
    F -->|yes| G["prepare running_batch for decode"]
    F -->|no| H["no runnable batch"]
    E --> I["run_batch(selected batch)"]
    G --> I
    I --> J["process_batch_result"]
    J --> K{"each Req finished?"}
    K -->|finished| L["stream output<br>release/cache KV"]
    K -->|not finished| M["keep in / merge to running_batch"]
    H --> A
    L --> A
    M --> A
```

读图顺序：

1. 先处理输入和上一轮遗留状态。
2. 优先尝试构造新的 prefill batch。
3. 如果没有可运行 prefill，再推进已有 decode。
4. 执行结果回写到 `Req`。
5. finished 请求释放资源；未 finished 请求继续留在运行态。

### 5.6 请求进入队列

`handle_generate_request()` 将 `TokenizedGenerateReqInput` 转换为 `Req`，并放入等待队列。`Req` 保存请求级状态，包括：

- `rid`
- `origin_input_text`
- `origin_input_ids`
- `sampling_params`
- `output_ids`
- `fill_ids`
- `kv_committed_len`
- `disagg_mode`
- `routing_key`

源码位置：`managers/schedule_batch.py:557-615`。

### 5.7 `ScheduleBatch`

`ScheduleBatch` 是 Scheduler 侧 batch，保存运行本 batch 所需的调度与张量状态：

- `reqs`
- `forward_mode`
- `input_ids`
- `req_pool_indices`
- `seq_lens`
- `out_cache_loc`
- `sampling_info`
- `global_num_tokens`
- `spec_info`

源码位置：`managers/schedule_batch.py:1307-1375`。

### 5.8 `ModelWorkerBatch`

`ScheduleBatch.get_model_worker_batch()` 将 Scheduler 侧 batch 裁剪为 worker/model runner 所需字段：

```python
return ModelWorkerBatch(
    forward_mode=self.forward_mode,
    input_ids=self.input_ids,
    req_pool_indices=self.req_pool_indices,
    seq_lens=self.seq_lens,
    out_cache_loc=self.out_cache_loc,
    sampling_info=self.sampling_info,
    spec_info=self.spec_info,
    ...
)
```

源码位置：`managers/schedule_batch.py:2319-2365`。

### 5.9 `ForwardMode`

`ForwardMode` 描述一次 forward 的语义，不描述 TP/PP 拓扑。TP/PP 是启动时确定的并行拓扑；`ForwardMode` 是当前 batch 的执行模式。

| ForwardMode                        | 语义                                     | 典型场景                 |
| ---------------------------------- | ---------------------------------------- | ------------------------ |
| `EXTEND`                           | prefill，处理 prompt 或 chunk            | 新请求进入模型           |
| `DECODE`                           | decode，一个或多个请求继续生成下一 token | 已有请求生成后续 token   |
| `MIXED`                            | chunked prefill 与 decode 混合           | 调度器合并不同阶段请求   |
| `IDLE`                             | 无实际 token，但需要参与同步             | DP/TP/PP collective 对齐 |
| `TARGET_VERIFY`                    | target model verify draft tokens         | speculative decoding     |
| `DRAFT_EXTEND` / `DRAFT_EXTEND_V2` | draft model extend                       | MTP/spec draft 阶段      |
| `PREBUILT`                         | KV 已准备好，可直接 decode               | disaggregated decode     |
| `SPLIT_PREFILL`                    | PD multiplexing 的 split prefill         | PDMux                    |

源码位置：`model_executor/forward_batch_info.py:81-121`。

## 6. Scheduler event loop

`dispatch_event_loop()` 根据 disaggregation mode、`pp_size`、overlap 等条件选择事件循环：

```text
disaggregation_mode == NULL:
  pp_size > 1 -> event_loop_pp()
  enable_overlap -> event_loop_overlap()
  else -> event_loop_normal()

disaggregation_mode == PREFILL:
  pp_size > 1 -> event_loop_pp_disagg_prefill()
  enable_overlap -> event_loop_overlap_disagg_prefill()
  else -> event_loop_normal_disagg_prefill()

disaggregation_mode == DECODE:
  pp_size > 1 -> event_loop_pp_disagg_decode()
  enable_overlap -> event_loop_overlap_disagg_decode()
  else -> event_loop_normal_disagg_decode()
```

源码位置：`managers/scheduler.py:3674-3700`。

PP 模式下 `event_loop_pp()` 的统一顺序：

```text
recv request
recv proxy
run batch
recv previous output
process previous batch result
send request
send proxy
send current output
```

源码位置：`managers/scheduler_pp_mixin.py:47-70`。

```mermaid
flowchart TD
    A["recv_requests()"] --> B["process_input_requests()"]
    B --> C["get_next_batch_to_run()"]
    C --> D{"has current batch?"}
    D -->|no| A
    D -->|yes| E{"first PP rank?"}
    E -->|no| F["recv PPProxyTensors"]
    E -->|yes| G["no proxy needed"]
    F --> H["run_batch(batch, proxy)"]
    G --> H
    H --> I{"last PP rank?"}
    I -->|no| J["send proxy to next stage"]
    I -->|yes| K["prepare output tensors"]
    K --> L["send output around PP ring"]
    L --> M["process_batch_result()"]
    J --> A
    M --> A
```

PP event loop 还维护 micro-batch 相关状态：

- `mbs`
- `last_mbs`
- `running_mbs`
- `pp_loop_size`
- `pp_async_batch_depth`
- `last_rank_comm_queue`

> **pipeline bubble**：pipeline bubble 指 PP 流水线中某些 stage 暂时没有活可做的空泡时间。例如第一个 micro-batch 还没传到后面的 stage 时，后面 stage 会等待；micro-batch 越能连续、错峰地流过各 stage，bubble 越少，GPU 利用率越高。

这些状态用于让不同 PP stage 同时处理不同 micro-batch，减少 pipeline bubble。源码位置：`managers/scheduler_pp_mixin.py::init_pp_loop_state()`。

## 7. Worker 类关系

SGLang 源码中真实对象关系如下：

```mermaid
classDiagram
    class Scheduler {
        +tp_worker
        +draft_worker
        +model_worker
        +init_tp_model_worker()
        +maybe_init_draft_worker()
        +init_model_worker()
        +run_batch()
    }

    class SchedulerPPMixin {
        +event_loop_pp()
        +_pp_recv_proxy_tensors()
        +_pp_launch_batch()
        +_pp_send_output_to_next_stage()
    }

    class BaseTpWorker {
        <<abstract>>
        +forward_batch_generation()
        +model_runner
        +get_memory_pool()
    }

    class TpModelWorker {
        +tp_rank
        +tp_size
        +pp_rank
        +pp_size
        +is_draft_worker
        +model_runner_list
        +forward_batch_generation()
    }

    class ModelRunner {
        +tp_rank
        +tp_size
        +pp_rank
        +pp_size
        +forward()
        +sample()
    }

    class BaseSpecWorker {
        <<abstract>>
        +target_worker
        +draft_worker
        +clear_cache_pool()
    }

    class BaseDraftWorker {
        <<abstract>>
        +draft()
        +draft_extend()
    }

    class EAGLEWorkerV2 {
        +target_worker
        +draft_worker
        +forward_batch_generation()
        +verify()
    }

    class MultiLayerEagleWorkerV2 {
        +target_worker
        +draft_worker
        +forward_batch_generation()
        +verify()
    }

    class StandaloneWorkerV2 {
        +target_worker
        +draft_worker
        +forward_batch_generation()
    }

    class EagleDraftWorker {
        +draft_worker: TpModelWorker
        +draft_runner
        +draft()
        +_draft_extend_for_prefill()
        +_draft_extend_for_decode()
    }

    class MultiLayerEagleDraftWorker {
        +draft_worker: TpModelWorker
        +draft_runner_list
        +draft()
        +_draft_extend_for_prefill()
        +_draft_extend_for_decode()
    }

    class StandaloneDraftWorker {
        +draft_worker: TpModelWorker
        +draft_runner
        +init_lm_head()
    }

    class EAGLEWorker {
        +target_worker
        +forward_batch_generation()
    }

    class MultiLayerEagleWorker {
        +target_worker
        +run_draft_extend_for_pp_prefill()
    }

    class StandaloneWorker {
        +target_worker
        +forward_batch_generation()
    }

    class NGRAMWorker {
        +target_worker
        +ngram_corpus
        +forward_batch_generation()
    }

    SchedulerPPMixin <|-- Scheduler
    BaseTpWorker <|-- TpModelWorker
    TpModelWorker *-- ModelRunner
    Scheduler *-- TpModelWorker : tp_worker / target
    Scheduler o-- BaseSpecWorker : spec-v2 model_worker
    Scheduler o-- TpModelWorker : no-spec model_worker
    Scheduler o-- NGRAMWorker : ngram model_worker

    BaseSpecWorker <|.. EAGLEWorkerV2
    BaseSpecWorker <|.. MultiLayerEagleWorkerV2
    EAGLEWorkerV2 <|-- StandaloneWorkerV2
    BaseDraftWorker <|.. EagleDraftWorker
    BaseDraftWorker <|.. MultiLayerEagleDraftWorker
    EagleDraftWorker <|-- StandaloneDraftWorker

    EAGLEWorkerV2 *-- EagleDraftWorker
    MultiLayerEagleWorkerV2 *-- MultiLayerEagleDraftWorker
    StandaloneWorkerV2 *-- StandaloneDraftWorker
    EagleDraftWorker *-- TpModelWorker : internal draft
    MultiLayerEagleDraftWorker *-- TpModelWorker : internal draft
    StandaloneDraftWorker *-- TpModelWorker : internal draft

    TpModelWorker <|-- EAGLEWorker : old non-overlap
    TpModelWorker <|-- MultiLayerEagleWorker : old non-overlap
    EAGLEWorker <|-- StandaloneWorker : old non-overlap
    NGRAMWorker --> TpModelWorker : target_worker
```

### 7.1 `Scheduler` 持有的 worker

`Scheduler.init_model_worker()` 的逻辑：

```python
self.init_tp_model_worker()
self.maybe_init_draft_worker()

if self.spec_algorithm.is_none() or self.draft_worker is None:
    self.model_worker = self.tp_worker
else:
    self.model_worker = self.draft_worker
```

源码位置：`managers/scheduler.py:653-661`。

不同配置下的真实类型：

| 配置                          | `tp_worker`     | `draft_worker`            | `model_worker`            |
| ----------------------------- | --------------- | ------------------------- | ------------------------- |
| 无 spec                       | `TpModelWorker` | `None`                    | `TpModelWorker`           |
| EAGLE overlap                 | `TpModelWorker` | `EAGLEWorkerV2`           | `EAGLEWorkerV2`           |
| Multi-layer EAGLE overlap     | `TpModelWorker` | `MultiLayerEagleWorkerV2` | `MultiLayerEagleWorkerV2` |
| Standalone overlap            | `TpModelWorker` | `StandaloneWorkerV2`      | `StandaloneWorkerV2`      |
| EAGLE non-overlap             | `TpModelWorker` | `EAGLEWorker`             | `EAGLEWorker`             |
| Multi-layer EAGLE non-overlap | `TpModelWorker` | `MultiLayerEagleWorker`   | `MultiLayerEagleWorker`   |
| NGRAM non-overlap             | `TpModelWorker` | `NGRAMWorker`             | `NGRAMWorker`             |

### 7.2 spec 算法到 worker 类的映射

`SpeculativeAlgorithm.create_worker()` 根据算法和 overlap 配置选择 worker：

```mermaid
flowchart TD
    A["SpeculativeAlgorithm.create_worker()"] --> B{"algorithm"}
    B -->|EAGLE + multi_layer + overlap| C["MultiLayerEagleWorkerV2"]
    B -->|EAGLE + multi_layer + non-overlap| D["MultiLayerEagleWorker"]
    B -->|EAGLE + overlap| E["EAGLEWorkerV2"]
    B -->|EAGLE + non-overlap| F["EAGLEWorker"]
    B -->|STANDALONE + overlap| G["StandaloneWorkerV2"]
    B -->|STANDALONE + non-overlap| H["StandaloneWorker"]
    B -->|NGRAM + non-overlap| I["NGRAMWorker"]
```

源码位置：`speculative/spec_info.py:52-105`。

## 8. `TpModelWorker` 与 `ModelRunner`

`TpModelWorker` 的名称强调 TP，但它同时携带 PP 信息：

```python
TpModelWorker(
    tp_rank=...,
    pp_rank=...,
    is_draft_worker=False,
)
```

源码位置：`managers/tp_worker.py:225-240`。

它创建 `ModelRunner` 时继续传入 TP/PP 信息：

```python
ModelRunner(
    tp_rank=self.tp_rank,
    tp_size=self.tp_size,
    pp_rank=self.pp_rank,
    pp_size=self.pp_size,
    is_draft_worker=self.is_draft_worker,
)
```

源码位置：`managers/tp_worker.py:357-378`。

`ModelRunner` 负责：

- 初始化 distributed environment。
- 初始化 TP/PP group。
- 加载模型。
- 初始化 KV pool、attention backend。
- 执行 `forward()`。
- 执行 sampling。

`TpModelWorker.forward_batch_generation()` 是 target worker 的主要执行入口：

```mermaid
flowchart TD
    A["ModelWorkerBatch"] --> B["ForwardBatch.init_new()"]
    B --> C{"pp_group.is_last_rank?"}
    C -->|no| D["ModelRunner.forward()"]
    D --> E["PPProxyTensors"]
    E --> F["GenerationBatchResult(pp_hidden_states_proxy_tensors)"]
    C -->|yes| G["ModelRunner.forward()"]
    G --> H["LogitsProcessorOutput"]
    H --> I{"is_verify?"}
    I -->|yes| J["return logits for verify"]
    I -->|no| K["ModelRunner.sample()"]
    K --> L["GenerationBatchResult(next_token_ids)"]
```

源码位置：`managers/tp_worker.py:460-540`。

## 9. TP 执行细节

TP 不是请求级分流。同一个 batch 会进入同一个 PP stage 内所有 TP ranks，每个 TP rank 计算权重分片。

### 9.1 `ColumnParallelLinear`

对矩阵乘：

```text
Y = X * A
```

Column parallel 将 `A` 按输出维度切分：

```text
A = [A0, A1]

rank0: Y0 = X * A0
rank1: Y1 = X * A1
```

必要时 all-gather：

```text
Y = concat(Y0, Y1)
```

源码位置：

- `layers/linear.py:286`，`ColumnParallelLinear`
- `layers/linear.py:455`，`ColumnParallelLinear.forward()`

### 9.2 `RowParallelLinear`

Row parallel 将输入/权重按输入维度切分：

```text
X = [X0, X1]
A = [A0; A1]

rank0: partial0 = X0 * A0
rank1: partial1 = X1 * A1
```

必要时 all-reduce：

```text
Y = partial0 + partial1
```

源码位置：

- `layers/linear.py:1312`，`RowParallelLinear`
- `layers/linear.py:1492`，`RowParallelLinear.forward()`

### 9.3 vocab embedding 与 logits

`VocabParallelEmbedding` 将 vocab 维度分片。每个 rank 只负责本地 vocab range，最后通过 collective 得到逻辑完整结果。

源码位置：

- `layers/vocab_parallel_embedding.py:161`，`VocabParallelEmbedding`
- `layers/vocab_parallel_embedding.py:471`，`VocabParallelEmbedding.forward()`

Logits 侧通过 `LogitsProcessor` 处理采样所需 logits，必要时 gather vocab logits：

- `layers/logits_processor.py:240`，`LogitsProcessor`
- `layers/logits_processor.py:934`，`_gather_attn_tp_logits()`

TP 执行结构：

```mermaid
flowchart TD
    B["same ModelWorkerBatch"] --> T0["TP rank0<br>weight shard 0"]
    B --> T1["TP rank1<br>weight shard 1"]
    T0 --> C0["partial result"]
    T1 --> C1["partial result"]
    C0 --> AR["all_reduce / all_gather"]
    C1 --> AR
    AR --> O["logical result for next op"]
```

## 10. PP 执行细节

PP 按层切模型。例如 32 层模型、`pp_size=2`：

```text
PP0: layers 0..15
PP1: layers 16..31
```

层切分由 `make_layers()` 完成：

```python
make_layers(num_hidden_layers, layer_fn, pp_rank=..., pp_size=...)
```

源码位置：`utils/common.py:617-658`。

`make_layers()` 会：

- 调用 `get_pp_indices()` 得到当前 stage 的 `[start_layer, end_layer)`。
- 对当前 stage 不负责的层放入 `PPMissingLayer`。
- 返回 `modules, start_layer, end_layer`。

`PPMissingLayer` 是缺失 PP 层的占位层，源码位置：`layers/utils/common.py:57-75`。

### 10.1 GLM MoE 中的 PP forward

以 `models/glm4_moe.py` 为例：

| PP rank           | 行为                                                         |
| ----------------- | ------------------------------------------------------------ |
| first PP rank     | 初始化 `embed_tokens`，从 `input_ids` 得到 `hidden_states`。 |
| non-first PP rank | 不初始化真实 embedding，从 `pp_proxy_tensors` 读取 `hidden_states` / `residual`。 |
| non-last PP rank  | 跑本 stage 层后返回 `PPProxyTensors`。                       |
| last PP rank      | 跑最后层、norm、lm_head/logits processor。                   |

关键源码：

- `models/glm4_moe.py:995`，获取 `pp_group`。
- `models/glm4_moe.py:1000-1007`，first rank 初始化 embedding，其他 rank 使用 `PPMissingLayer`。
- `models/glm4_moe.py:1010-1022`，`make_layers()` 按 PP 切层。
- `models/glm4_moe.py:1023-1026`，last rank 初始化 norm，其他 rank 使用 `PPMissingLayer`。
- `models/glm4_moe.py:1047-1050`，non-first rank 读取 `pp_proxy_tensors`。
- `models/glm4_moe.py:1089-1095`，non-last rank 返回 `PPProxyTensors`。
- `models/glm4_moe.py:1189-1194`，last rank 返回 logits processor 输出。

### 10.2 `PPProxyTensors`

`PPProxyTensors` 是 PP stage 间传递中间张量的包装类，本质是 `Dict[str, torch.Tensor]`。

源码位置：`model_executor/forward_batch_info.py:1076-1103`。

GLM MoE 中主要传：

```text
hidden_states
residual
```

PP 数据流：

```mermaid
flowchart LR
    subgraph Stage0["PP stage 0"]
        A["embed_tokens"]
        B["layers[start0:end0]"]
        C["PPProxyTensors<br>hidden_states,residual"]
    end

    subgraph Stage1["PP stage 1"]
        D["read pp_proxy_tensors"]
        E["layers[start1:end1]"]
        F["norm"]
        G["lm_head/logits"]
    end

    A --> B --> C --> D --> E --> F --> G
```

PP 模式下，非最后 stage 不能采样 token，因为它没有最终 logits；只有 last stage 完成 norm/lm_head 后才能 sample。

## 11. `tp=2, pp=2` 的 prefill/decode 示例

### 11.1 Prefill

输入：

```text
input_ids = [11, 22, 33, 44]
```

PP0:

```text
rank0: pp=0,tp=0
rank1: pp=0,tp=1

input_ids
  -> VocabParallelEmbedding
  -> layers 0..15
  -> PPProxyTensors(hidden_states, residual)
  -> send to PP1
```

PP1:

```text
rank2: pp=1,tp=0
rank3: pp=1,tp=1

recv PPProxyTensors
  -> layers 16..31
  -> norm
  -> lm_head
  -> logits
  -> sample next_token_id
```

如果采样得到：

```text
next_token_id = 777
```

Scheduler 会在输出处理阶段更新：

- `req.output_ids`
- `req.fill_ids`
- KV cache 状态
- finish 状态
- 是否进入后续 decode

### 11.2 Decode

prefill 后，如果请求尚未结束，下一步 decode 通常只输入最近生成 token：

```text
last token = 777
```

PP0:

```text
token 777
  -> layers 0..15 with KV cache
  -> PPProxyTensors(hidden_states, residual)
```

PP1:

```text
recv PPProxyTensors
  -> layers 16..31 with KV cache
  -> logits
  -> sample token 888
```

若达到 `max_new_tokens` 或 EOS，Scheduler 会结束请求并将 token ids 送往 DetokenizerManager。

## 12. MTP / speculative decoding

Speculative decoding 的目标是减少 target 大模型的逐 token 解码开销。普通 decode 每一步只产生一个 token：

```text
target forward -> sample token_1
target forward -> sample token_2
target forward -> sample token_3
```

投机推理将它拆成“草稿”和“验证”：

```text
draft model / draft mechanism 先提出多个候选 token
target model 一次性验证这些候选
接受连续正确前缀，遇到不一致则回退到 target 分布
```

核心收益：

- draft 侧通常比 target 快，能低成本提出多个候选。
- target 侧一次 forward 可以验证多个 token，减少 target forward 次数。
- 只要验证逻辑保持分布等价或足够接近，就能在保证质量的前提下提升吞吐。

### 12.1 算法谱系

SGLang 官方 speculative decoding 文档覆盖 EAGLE、EAGLE-3、MTP、Standalone、NGRAM、DFLASH 等方向。当前本地源码实际可见的算法入口如下：

| 算法/参数    | 当前源码入口                      | 是否需要 draft 能力/权重 | 核心草稿来源                                             | 适用特征                                                 |
| ------------ | --------------------------------- | -----------------------: | -------------------------------------------------------- | -------------------------------------------------------- |
| `EAGLE`      | `SpeculativeAlgorithm.EAGLE`      |                       是 | 根据 target hidden states 训练出的 draft model           | 通用模型加速；可配合 multi-layer/MTP。                   |
| `NEXTN`      | 参数层支持，随后转成 `EAGLE`      |                       是 | next-n / MTP 类 draft heads、draft modules 或 draft 权重 | MTP/next-token-chain 类模型在 SGLang 中归入 EAGLE 路径。 |
| `EAGLE3`     | `SpeculativeAlgorithm.EAGLE3`     |                       是 | 多层 feature / 更接近 target 训练分布的 draft            | 需要模型提供 EAGLE3 相关 hidden state 支持。             |
| `STANDALONE` | `SpeculativeAlgorithm.STANDALONE` |                       是 | 独立 draft model 自回归生成候选                          | 更接近经典 draft-target speculative decoding。           |
| `NGRAM`      | `SpeculativeAlgorithm.NGRAM`      |                       否 | prompt/history/external corpus 的 ngram 匹配             | 低成本，无 draft 模型；依赖文本重复性。                  |
| `DFLASH`     | 官方文档提到                      |     当前本地 enum 未包含 | 官方文档范围                                             | 本文不展开源码路径。                                     |

源码对应：

- `server_args.py:4797-4803`，`--speculative-algorithm` 支持 `EAGLE/EAGLE3/NEXTN/STANDALONE/NGRAM`。
- `server_args.py:2995-2997`，`NEXTN` 会被转换为 `EAGLE`。
- `speculative/spec_info.py:15-22`，当前 enum 为 `EAGLE/EAGLE3/STANDALONE/NGRAM/NONE`。
- `speculative/spec_info.py:52-105`，根据算法与 overlap 配置创建 worker。

### 12.2 经典 Standalone / draft-target speculative decoding

Standalone 路径对应最直观的 speculative decoding：

```text
小 draft model 连续生成 k 个候选 token
大 target model 对这 k 个 token 做一次 verify
按 target 分布接受若干 token
必要时用 target 分布采样一个回退 token
```

框架关系：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as StandaloneWorkerV2
    participant D as StandaloneDraftWorker
    participant T as target TpModelWorker

    S->>W: forward_batch_generation(batch)
    W->>D: draft k tokens
    D-->>W: draft token candidates
    W->>T: target verify candidates
    T-->>W: target logits
    W->>W: accept / reject / recover token
    W-->>S: GenerationBatchResult
```

Standalone 与 EAGLE 的主要区别：

- Standalone draft model 自己从 token 序列生成候选。
- EAGLE draft model 更多依赖 target hidden states / feature 信息进行候选预测。
- Standalone draft model 不共享 target embedding/lm_head；源码中 `StandaloneDraftWorker.init_lm_head()` 被覆盖为空。

源码位置：

- `speculative/standalone_worker_v2.py:35`，`StandaloneDraftWorker(EagleDraftWorker)`。
- `speculative/standalone_worker_v2.py:132`，`StandaloneWorkerV2(EAGLEWorkerV2)`。
- `speculative/standalone_worker_v2.py:125-129`，不共享 target embedding/lm_head。

### 12.3 EAGLE / EAGLE-2

EAGLE 的核心思想是用一个轻量 draft 模型根据 target 模型特征预测后续 token，而不是只用 token 序列自回归。EAGLE-2 进一步强调根据上下文动态调整 draft tree，而不是使用固定 tree；SGLang 官方文档中也将 EAGLE-2 作为推荐的投机推理方法之一。

可以理解为：

```text
target prefill/verify 产生 hidden states
EAGLE draft model 使用 hidden states + token 信息生成候选
target model verify 候选
接受通过验证的 token，并为下一轮准备 draft input
```

EAGLE v2 在 SGLang 中是组合式 wrapper：

```mermaid
flowchart TD
    S["Scheduler.model_worker"] --> W["EAGLEWorkerV2"]
    W --> T["target_worker: TpModelWorker"]
    W --> D["draft_worker: EagleDraftWorker"]
    D --> DT["internal draft_worker: TpModelWorker"]
    T --> TR["target ModelRunner"]
    DT --> DR["draft ModelRunner"]
```

`EAGLEWorkerV2.forward_batch_generation()` 的主路径：

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant W as EAGLEWorkerV2
    participant T as target TpModelWorker
    participant D as EagleDraftWorker

    S->>W: forward_batch_generation(ModelWorkerBatch)
    alt prefill / extend
        W->>T: target forward, capture hidden states
        T-->>W: logits_output + next_token_ids
        W->>D: _draft_extend_for_prefill(hidden_states, next_token_ids)
        D-->>W: next_draft_input
    else decode
        W->>D: draft()
        D-->>W: verify_input
        W->>T: verify target forward
        T-->>W: verified output
        W->>D: _draft_extend_for_decode()
    end
```

源码位置：

- `speculative/eagle_worker_v2.py:629`，`EAGLEWorkerV2(BaseSpecWorker)`。
- `speculative/eagle_worker_v2.py:650`，保存 target worker。
- `speculative/eagle_worker_v2.py:663-673`，构造 `EagleDraftWorker`。
- `speculative/eagle_worker_v2.py:120-157`，`EagleDraftWorker` 内部创建 draft `TpModelWorker`。
- `speculative/eagle_worker_v2.py:695-744`，prefill/decode 主路径。

### 12.4 EAGLE-3

EAGLE-3 是 EAGLE 系列的进一步改进，官方资料强调它使用更多 target model feature，并将训练/推理策略进一步贴近实际推理路径。当前源码将 `EAGLE3` 视为 EAGLE 变体：

```python
def is_eagle(self):
    return self == SpeculativeAlgorithm.EAGLE or self == SpeculativeAlgorithm.EAGLE3
```

源码位置：`speculative/spec_info.py:36-41`。

EAGLE-3 在模型实现中需要额外支持捕获特定层 hidden states。GLM/Qwen/其他模型文件中可以看到类似注释：

- `models/glm4_moe.py:1133`，EAGLE3 support。
- `models/qwen2.py`、`models/qwen3.py` 等模型也有 EAGLE3 hidden state 捕获逻辑。

执行框架上，EAGLE-3 仍然复用 EAGLE worker 路径：

```text
SpeculativeAlgorithm.EAGLE3
  -> is_eagle() == True
  -> EAGLEWorkerV2 / MultiLayerEagleWorkerV2
  -> draft worker 根据 EAGLE3 config 使用额外 hidden feature
```

与 EAGLE 的差异：

| 维度         | EAGLE                  | EAGLE-3                                                 |
| ------------ | ---------------------- | ------------------------------------------------------- |
| worker 路径  | EAGLE worker           | 复用 EAGLE worker                                       |
| feature 来源 | target hidden states   | 更多/特定层 target features                             |
| 模型要求     | 需要 EAGLE draft model | 需要 EAGLE3 draft config 和模型侧 hidden capture 支持   |
| 源码体现     | `is_eagle()`           | `is_eagle3()` 分支、`eagle_config`、`layers_to_capture` |

### 12.5 MTP / NEXTN / Multi-layer EAGLE

MTP 的思想是让模型或 draft 结构预测多个未来 token，而不是每次只预测下一个 token。MTP 论文和 DeepSeek-V3 技术报告都将 multi-token prediction 作为训练与推理加速能力：训练时为多个未来 token 建立预测目标，推理时可作为 speculative decoding 的草稿来源。

在当前 SGLang 源码中：

- CLI 参数支持 `NEXTN`。
- 参数处理阶段会将 `NEXTN` 转成 `EAGLE`。
- `enable_multi_layer_eagle` 会让 EAGLE 路径选择 `MultiLayerEagleWorker` / `MultiLayerEagleWorkerV2`。
- `TpModelWorker` 在 `is_multi_layer_eagle=True` 时会创建 `model_runner_list`，为多个 draft step 准备多个 runner。

源码位置：

- `server_args.py:2995-2997`，`NEXTN -> EAGLE`。
- `speculative/spec_info.py:60-73`，EAGLE + `enable_multi_layer_eagle` 选择 multi-layer worker。
- `managers/tp_worker.py:261-268`，`model_runner_list` 与 multi-layer EAGLE 初始化。
- `managers/tp_worker.py:380-405`，创建多个 draft `ModelRunner`。

MTP/Multi-layer EAGLE 的执行心智模型：

```mermaid
flowchart TD
    A["target hidden states"] --> B["draft runner step 0"]
    B --> C["draft token / top-k"]
    C --> D["draft runner step 1"]
    D --> E["draft token / top-k"]
    E --> F["..."]
    F --> G["target verify multiple candidates"]
```

与普通 EAGLE 的差异：

| 维度       | EAGLE                                  | Multi-layer EAGLE / MTP                             |
| ---------- | -------------------------------------- | --------------------------------------------------- |
| draft step | 通常一个 draft runner 生成若干候选     | 多个 draft runner / draft step 链式生成             |
| 源码结构   | `EagleDraftWorker.draft_worker`        | `model_runner_list` / `draft_runner_list`           |
| 关键参数   | `speculative_num_draft_tokens`、`topk` | `speculative_num_steps`、`enable_multi_layer_eagle` |
| 适用场景   | 单 draft 模型候选预测                  | 模型具备 next-n/MTP 头或多步 draft 能力             |

### 12.6 NGRAM

NGRAM 是无 draft model 的 speculative decoding。它从当前上下文、历史 token 或外部 corpus 中查找 ngram 匹配，提出候选 token，再交给 target model verify。

工作方式：

```text
从 prefix/history/corpus 中找 ngram 匹配
生成候选 token 序列
target model verify
接受匹配候选或回退
```

优点：

- 不需要加载 draft model。
- 几乎不增加模型权重显存。
- 对重复性强的文本、代码、模板化输出可能有效。

限制：

- 候选质量依赖 ngram 命中率。
- 对开放式、不重复文本加速效果有限。
- 当前源码中 NGRAM 不支持 overlap worker creation。

源码位置：

- `speculative/ngram_worker.py:25`，`NGRAMWorker`。
- `speculative/ngram_worker.py:36-40`，保存 `target_worker` 与 `target_worker.model_runner`。
- `speculative/spec_info.py:95-103`，NGRAM worker 创建与 overlap 限制。

### 12.7 worker 实现形态对比

SGLang speculative worker 有两种工程形态：

| 形态               | 代表类                                                       | 对象关系                                        | 特点                                                |
| ------------------ | ------------------------------------------------------------ | ----------------------------------------------- | --------------------------------------------------- |
| overlap/spec-v2    | `EAGLEWorkerV2`、`MultiLayerEagleWorkerV2`、`StandaloneWorkerV2` | wrapper 持有 target worker 和 draft worker      | 抽象更清晰，target/draft 可分开调度，适合 overlap。 |
| non-overlap/旧路径 | `EAGLEWorker`、`MultiLayerEagleWorker`、`StandaloneWorker`   | draft worker 继承或直接初始化为 `TpModelWorker` | 历史路径，target/draft 边界较混合。                 |
| 无 draft model     | `NGRAMWorker`                                                | 保存 target worker，不创建 draft model runner   | 低成本，依赖 ngram 命中。                           |

spec-v2 组合关系：

```mermaid
flowchart TD
    S["Scheduler.model_worker"] --> W["EAGLEWorkerV2 / MultiLayerEagleWorkerV2"]
    W --> T["target_worker: TpModelWorker"]
    W --> D["draft_worker: BaseDraftWorker"]
    D --> DT["internal draft TpModelWorker"]
    T --> TR["target ModelRunner"]
    DT --> DR["draft ModelRunner"]
```

non-overlap 继承关系：

```mermaid
classDiagram
    class TpModelWorker
    class EAGLEWorker {
        +target_worker
        +forward_batch_generation()
    }
    class MultiLayerEagleWorker {
        +target_worker
        +run_draft_extend_for_pp_prefill()
    }
    class StandaloneWorker {
        +target_worker
        +forward_batch_generation()
    }

    TpModelWorker <|-- EAGLEWorker
    TpModelWorker <|-- MultiLayerEagleWorker
    EAGLEWorker <|-- StandaloneWorker
```

## 13. PP + MTP 的组合执行

PP 场景下，draft worker 只在最后 PP stage 初始化：

```python
if self.pp_size > 1 and self.pp_rank != self.pp_size - 1:
    self.draft_worker = None
    self.external_corpus_manager = None
    return
```

源码位置：`managers/scheduler.py:612-615`。

原因：

- draft extend 需要 target 最后层 hidden states。
- draft extend 需要 next token、top-k 或 verify 相关信息。
- 非最后 PP stage 只有中间 hidden states，没有最终 logits。

对象分布：

```mermaid
flowchart LR
    subgraph PP0["非最后 PP stage"]
        A["Scheduler"]
        B["tp_worker: TpModelWorker"]
        C["draft_worker: None"]
        D["model_worker = tp_worker"]
    end

    subgraph PP1["最后 PP stage"]
        E["Scheduler"]
        F["tp_worker: TpModelWorker"]
        G["draft_worker: EAGLEWorkerV2 <br>/ MultiLayerEagleWorkerV2"]
        H["model_worker = draft_worker"]
    end

    B -->|PPProxyTensors| F
```

当前源码中，`PP + spec + disaggregation_mode=prefill` 有一条显式特殊路径。`Scheduler.run_batch()` 先绕过 `model_worker`，强制使用 target `tp_worker` 完成 PP target forward：

```python
if (
    self.pp_size > 1
    and not self.spec_algorithm.is_none()
    and self.server_args.disaggregation_mode == "prefill"
):
    batch_result = self.tp_worker.forward_batch_generation(
        worker_batch_or_batch,
        pp_proxy_tensors=pp_proxy_tensors,
    )
else:
    kwargs = {"pp_proxy_tensors": pp_proxy_tensors} if self.spec_algorithm.is_none() else {}
    batch_result = self.model_worker.forward_batch_generation(worker_batch_or_batch, **kwargs)
```

源码位置：`managers/scheduler.py:2864-2883`。

随后最后 PP stage 在 `_pp_launch_batch()` 中补跑 draft extend：

```python
result = self.run_batch(self.cur_batch, pp_proxy_tensors)
if (
    self.pp_group.is_last_rank
    and not self.spec_algorithm.is_none()
    and self.server_args.disaggregation_mode == "prefill"
    and result.logits_output is not None
    and result.logits_output.hidden_states is not None
    and (extend batch)
):
    self.draft_worker.run_draft_extend_for_pp_prefill(...)
```

源码位置：`managers/scheduler_pp_mixin.py:1150-1193`。

执行时序：

```mermaid
sequenceDiagram
    participant S0 as Scheduler PP0
    participant T0 as TpModelWorker PP0
    participant S1 as Scheduler PP1 last
    participant T1 as TpModelWorker PP1 target
    participant D1 as DraftWorker on PP1

    S0->>T0: run_batch -> target forward
    T0-->>S0: PPProxyTensors(hidden_states,residual)
    S0->>S1: send proxy tensors
    S1->>T1: run_batch -> target forward(pp_proxy_tensors)
    T1-->>S1: logits_output.hidden_states + next_token_ids
    S1->>D1: run_draft_extend_for_pp_prefill()
    D1-->>S1: update spec_info / draft metadata
    S1->>S0: send output tensors around PP ring
```

该路径说明 PP+MTP 并不是通过一个独立 `PPModelWorker` 实现，而是在 Scheduler PP event loop 中将 target PP forward 与 draft extend 拆开执行。

## 14. 输出处理

模型 forward 返回的是 token ids、logits 或 PP proxy，不是文本。生成请求输出路径：

```text
GenerationBatchResult
  -> Scheduler.process_batch_result()
  -> SchedulerOutputProcessorMixin.stream_output()
  -> DetokenizerManager
  -> TokenizerManager
  -> HTTP response
```

源码位置：

- `managers/scheduler.py:2968`，`process_batch_result()`
- `managers/scheduler_output_processor_mixin.py:904`，`stream_output()`
- `managers/scheduler_output_processor_mixin.py:932`，`stream_output_generation()`
- `managers/detokenizer_manager.py`
- `managers/tokenizer_manager.py`

## 15. 常见误区

### 15.1 TP 不是请求分流

TP 通常不是“请求 A 给 rank0，请求 B 给 rank1”。同一个 batch 会进入同一 PP stage 的所有 TP ranks；每个 TP rank 计算权重分片，并通过 collective 合并必要结果。

### 15.2 PP 不是多个完整模型

PP=2 表示一个完整模型被切成两段。PP0 通常负责前半层，PP1 负责后半层和 logits。

### 15.3 非最后 PP stage 不能采样

非最后 PP stage 只有中间 hidden states，没有最终 logits。只有最后 PP stage 完成 norm/lm_head/logits processor 后才能 sample。

### 15.4 PP stage 之间传 hidden states，不是 token 文本

普通 PP forward 中，stage 间主要传 `PPProxyTensors`，例如 `hidden_states`、`residual`。文本只存在于 Tokenizer/Detokenizer 层。

### 15.5 `TpModelWorker` 不是纯 TP worker

`TpModelWorker` 同时持有 `tp_rank/tp_size` 与 `pp_rank/pp_size`，在 PP 场景下每个 PP stage 仍然使用 `TpModelWorker` 执行本 stage target 层。

## 16. 排查入口

### 16.1 请求未进入模型

优先检查：

- `TokenizerManager.generate_request()`
- `Scheduler.recv_requests()`
- `Scheduler.handle_generate_request()`
- `_add_request_to_queue()`
- `waiting_queue`

### 16.2 卡在 PP

优先检查：

- 非 first PP rank 是否卡在 `_pp_recv_proxy_tensors()`。
- 前一个 PP rank 是否执行 `_pp_send_dict_to_next_stage(..., msg_type="proxy")`。
- last PP rank 是否执行 `_pp_send_dict_to_next_stage(..., msg_type="output")`。
- 各 PP rank 的 micro-batch 顺序是否一致。
- 各 rank 的 `forward_mode` 是否一致。

### 16.3 卡在 TP collective

优先检查：

- 同一 TP group 内所有 rank 是否进入同一类 forward。
- 张量 shape 是否一致。
- 是否某个 rank OOM 或提前异常退出。
- `all_reduce` / `all_gather` 前后日志是否有 rank 缺失。

### 16.4 MTP/spec 异常

优先检查：

- `SpeculativeAlgorithm.create_worker()` 实际选择了哪个 worker 类。
- `Scheduler.maybe_init_draft_worker()` 是否在当前 PP rank 创建 draft worker。
- spec-v2 下 `target_worker` 与 internal draft `TpModelWorker` 是否初始化成功。
- PP 场景下是否只在最后 PP stage 运行 draft extend。

## 17. 源码速查表

| 主题                                         | 文件或函数                                                   |
| -------------------------------------------- | ------------------------------------------------------------ |
| HTTP 生成入口                                | `python/sglang/srt/entrypoints/http_server.py::generate_request()` |
| Engine 进程启动                              | `python/sglang/srt/entrypoints/engine.py::_launch_scheduler_processes()` |
| 启动参数                                     | `python/sglang/srt/server_args.py`                           |
| Tokenizer 主流程                             | `python/sglang/srt/managers/tokenizer_manager.py`            |
| 请求/响应结构                                | `python/sglang/srt/managers/io_struct.py`                    |
| Scheduler 主体                               | `python/sglang/srt/managers/scheduler.py`                    |
| PP event loop                                | `python/sglang/srt/managers/scheduler_pp_mixin.py`           |
| `Req` / `ScheduleBatch` / `ModelWorkerBatch` | `python/sglang/srt/managers/schedule_batch.py`               |
| Target worker                                | `python/sglang/srt/managers/tp_worker.py::TpModelWorker`     |
| ModelRunner                                  | `python/sglang/srt/model_executor/model_runner.py`           |
| ForwardMode / ForwardBatch / PPProxyTensors  | `python/sglang/srt/model_executor/forward_batch_info.py`     |
| 分布式 group 初始化                          | `python/sglang/srt/distributed/parallel_state.py`            |
| PP 层切分                                    | `python/sglang/srt/utils/common.py::make_layers()`           |
| PP 占位层                                    | `python/sglang/srt/layers/utils/common.py::PPMissingLayer`   |
| GLM MoE PP 示例                              | `python/sglang/srt/models/glm4_moe.py`                       |
| TP 线性层                                    | `python/sglang/srt/layers/linear.py`                         |
| TP vocab embedding                           | `python/sglang/srt/layers/vocab_parallel_embedding.py`       |
| logits processor                             | `python/sglang/srt/layers/logits_processor.py`               |
| spec worker 映射                             | `python/sglang/srt/speculative/spec_info.py`                 |
| EAGLE v2 worker                              | `python/sglang/srt/speculative/eagle_worker_v2.py`           |
| Multi-layer EAGLE v2 worker                  | `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py` |
| NGRAM worker                                 | `python/sglang/srt/speculative/ngram_worker.py`              |

## 18. 官方与论文资料

| 主题                                 | 资料                                                         |
| ------------------------------------ | ------------------------------------------------------------ |
| SGLang speculative decoding 官方文档 | `https://docs.sglang.io/docs/advanced_features/speculative_decoding` |
| 经典 speculative decoding            | `https://arxiv.org/abs/2211.17192`                           |
| EAGLE                                | `https://arxiv.org/abs/2401.15077`                           |
| EAGLE-2                              | `https://arxiv.org/abs/2406.16858`                           |
| EAGLE-3                              | `https://arxiv.org/abs/2503.01840`                           |
| Multi-token prediction               | `https://arxiv.org/abs/2404.19737`                           |
| DeepSeek-V3 MTP 技术报告             | `https://arxiv.org/abs/2412.19437`                           |

## 19. 最小心智模型

```text
HTTP 请求进入 TokenizerManager；
TokenizerManager 产生 TokenizedGenerateReqInput；
Scheduler 将请求变成 Req 并放入队列；
Scheduler 组出 ScheduleBatch；
ScheduleBatch 转成 ModelWorkerBatch；
TpModelWorker/SpecWorker 调用 ModelRunner；
ModelRunner 构造 ForwardBatch 并执行模型；
TP 在每个 PP stage 内切权重；
PP 在 stage 间传 PPProxyTensors；
MTP 在 target worker 旁增加 draft worker；
最后 PP stage 产生 logits 并采样；
Scheduler 输出 token ids；
DetokenizerManager 转回文本。
```