# vllm上采集profile

## torch profile

采集方式非常简单，只需要在拉起服务化的时候，添加一行配置：

```sh
--profiler-config '{"profiler": "torch", "torch_profiler_dir": "{profiling 保存路径}", "torch_profiler_with_stack": false}'
```

实际推理的时候，profiling数据非常夸张，一般采集几秒钟时间就够了。vllm提供endpoint动态开关profiling采集：

```sh
curl -X POST http://127.0.0.1:8000/start_profile
curl -X POST http://127.0.0.1:8000/stop_profile
```





