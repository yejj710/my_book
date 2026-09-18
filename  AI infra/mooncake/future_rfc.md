
# mooncake上如何发布kv event part 1 of 3
声明：这是一个讨论issue，欢迎大家交流各自的想法~
## 背景：
当前vllm[https://github.com/vllm-project/vllm/pull/16750]和sglang[https://github.com/sgl-project/sglang/pull/6098]均已支持发布kv-event用于外部组件实现kv-cache aware调度的能力。 mooncake作为 hicache的storage-backend接入sglang，也通过kv-connect接入了vllm。使用mooncake-store存储kv-cache是业界的一个共识，同时mooncake内segment allocat、migration、tired-cache、驱逐等特性会产生一个问题，即处理请求的node不一定在本地持有该请求的kv-cache. 那么使用mooncake-store后，如何做精确的cache aware policy便是一个有待解决的问题.

一种比较简单的想法是在mooncake上实现kv publisher，由mooncake主动发布kv event，已经有一个PR实现【贴 pr】。
## store event
直接通过
### take_event api (vllm)
如果将mooncake-store做为一个backend，可以在上层实现细致的api屏蔽掉store过程，但是例如kv 驱逐、移动等行为无法被router感知到
### 独立发布kv事件

```mermaid
flowchart TD
    subgraph "gateway/router"
        HTTP_Client["HTTP Client"]
    end

    subgraph "Mooncake Conductor"
        EventManager["EventManager"]
        ZMQClient["ZMQClient"]
        KVEventHandler["KVEventHandler"]
        PrefixCacheTable["PrefixCacheTable"]
    end
    subgraph "vLLM/SGlang/etc.."
        AI_Service["AI Inference Service"]
        KV_Event["kv-event"]
    end

    %% Startup Flow
    EventManager -->|Creates & Manages| ZMQClient
    ZMQClient -->|Registers Handler| KVEventHandler
    
    %% Data Flow: Event Reception
    AI_Service -->|ZMQ SUB/DEALER Socket| ZMQClient
    AI_Service -->|Generate kv-event| KV_Event
    ZMQClient -->|Forwards Event| KVEventHandler
    
    %% Data Flow: Event Processing
    KVEventHandler -->|Processes| KV_Event
    KV_Event -->|Processed by| PrefixCacheTable
    
    %% Data Flow: Query Processing
    HTTP_Client -->|HTTP Request| EventManager
    EventManager -->|Query Cache| PrefixCacheTable
    PrefixCacheTable -->|Returns Hit Ratio| EventManager
    EventManager -->|HTTP Response| HTTP_Client

    %% Styling
    classDef component fill:#f9f,stroke:#333,stroke-width:2px;
    classDef external fill:#bbf,stroke:#333,stroke-width:2px;
    classDef data fill:#bfb,stroke:#333,stroke-width:2px;
    
    class EventManager,ZMQClient,KVEventHandler,PrefixCacheTable component;
    class AI_Service,HTTP_Client external;
    class KVEvent,BlockStored,BlockRemoved,StoredEvent,RemovedEvent,ReplayRequest data;
```





```json
{
    "tenant_id": {
        "api_server_unique_name": {
            "longest_matched": 100, // the number of longest prefix matched token among multiple DPs(if there are)
            "GPU": 20, // device pool cache, managered by inference engine (vLLM/SGLang, etc.)
            "DP": {
                0: 10,
                1: 20
            },
            // G2 cache, p2p/mooncake-master store (DRAM)
            "CPU": 60,
            // G3 cache, p2p/mooncake-master store (SSD, 3fs, nfs, dfs, etc.)
            "DISK": 10 // disk-pool space matched prefix token number
        },
        ... // other engine instance
    },
    ... // other tenant
}
```



```json
// 提供给外部组件将推理引擎的kv-event publisher信息注册给mooncake kv-indexer

/register   POST
{
    "ip": "127.0.0.1",
    "port": 5557,
    "replay_port": 5558,   // optional
    "type": "vLLM/Mooncake/SGLang",
    "modelname": "qwen2.5",
    "lora_name": None,  // (optinoal)
    "tenant_id": None,  // (optional)
}

// 提供给外部组件将推理引擎的服务注销信息注册给mooncake kv-indexer

/unregister  POST
{
    "type": "vLLM/Mooncake/SGLang",
    "modelname": "qwen2.5",
    "lora_name": "sql-adapter"
}
```







```json
{
    "instance_id": {
        // Each model service uses its own independent block_size, token_num = block_size * matched_hash_key
        "longest_matched": 100, 
        "GPU": 20, 
        "DP": {
            0: 10,
            1: 20
        },
        "CPU": 60,
        "DISK": 10
    },
    ... // other engine instance
}
```

