# DP负载问题定位

原生的vllm代码中，不会打印推理中每个DP的负载情况，直接通过日志不容易判断。

日志中只会记录API server接受请求的情况，并且默认是每个DP会启用一个API server，Debug阶段为了更方便看KV使用率、prefix命中率等指标，打开`--api_server_count 1`

## 修改代码

vllm的scheduler代码中，增加一个log日志，打印新分配的token预算是给到具体哪个DP rank。

搜索`total_num_scheduled_tokens`，应该位于Scheduler类的schedule方法，在`total_num_scheduled_tokens = sum(num_scheduled_tokens.values())` 下添加如下logger日志

```py
        # Check if the scheduling constraints are satisfied.
        total_num_scheduled_tokens = sum(num_scheduled_tokens.values())
        
        # logger.info(
        #     "Scheduler batch: dp_rank=%d/%d, tokens=%d, reqs=%d, "
        #     "from_running=%d, from_waiting_new=%d, "
        #     "from_waiting_resumed=%d, running_after=%d, waiting_after=%d",
        #     self.parallel_config.data_parallel_rank,
        #     self.parallel_config.data_parallel_size,
        #     total_num_scheduled_tokens,
        #     len(num_scheduled_tokens),
        #     len(scheduled_running_reqs),
        #     len(scheduled_new_reqs),
        #     len(scheduled_resumed_reqs),
        #     len(self.running),
        #     len(self.waiting),
        # )
```


# 线上长稳系统，如何观测 是否DPLB

查看每个DP 的 QPS 峰均比，峰均比如果和1差距很大，说明出现了负载不均问题
