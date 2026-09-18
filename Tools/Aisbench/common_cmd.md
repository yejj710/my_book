# 精度测评

### 数据集

```sh
# gpqa-diamond
ais_bench --models vllm_api_general_chat --datasets gpqa_gen_0_shot_cot_chat_prompt --debug --num-warmups 0 --dump-eval-details
# gsm8k
ais_bench --models vllm_api_general_chat --datasets gsm8k_gen_0_shot_cot_chat_prompt --debug --num-warmups 0 --dump-eval-details
# aime25
ais_bench --models vllm_api_general_chat --datasets aime2025_gen_0_shot_chat_prompt --debug --num-warmups 0 --dump-eval-details
```

###  续跑

在之前执行的目录，指定想要重跑的目录名，通过reuse参数传递

```sh
ais_bench --models vllm_api_general_chat --datasets gpqa_gen_0_shot_cot_chat_prompt --debug --num-warmups 0 --dump-eval-details --reuse 20260706_153303_bf16_no_ascendc
```

断点续跑的运行机制：

```
续跑时，AISBench 会读取历史prediction下 xxx.jsonl 和 tmp/*.jsonl 中 success=True 的记录，取它们的 "id"，再从当前待推理样本 id 列表中剔除这些 id，剩下的就是需要重新跑的用例。
```

# 性能测评


```sh
ais_bench --models vllm_api_general_stream --datasets gsm8k_gen_0_shot_cot_str_perf --debug --summarizer default_perf --mode perf --num-prompts 32
```



```sh
ais_bench --models vllm_api_chat_temp --datasets perf_gen --summarizer default_perf --mode perf --debug
```



# 性能压测工具

项目地址：[rayn-zzz/aisbench_auto_tools_prefix](https://github.com/rayn-zzz/aisbench_auto_tools_prefix)

commit-id:d7d1346d02505ae3ec78ff1d4231945285b3d0c1

修改config.py 填写自己需要的值.

几个典型场景验证：

序列长度：3.5k/1.5k 、8k/1k、16k/1k、32k/0.5k、128k/1k；

验证分为高吞吐和低时延两大场景，其中高吞吐卡TPOT 50ms，低时延卡TPOT 20ms

执行命令：

```sh
# 3.5k/1.5k
python3 aisbench_test.py --input_len 3584 --output_len 1536 --data_num 32 --concurrency 8 --request_rate 0 --test_type stream

# 8k/1k
python3 aisbench_test.py --input_len 8192 --output_len 1024 --data_num 64 --concurrency 16 --request_rate 0 --test_type stream

# 16k/1k
python3 aisbench_test.py --input_len 16384 --output_len 1024 --data_num 32 --concurrency 8 --request_rate 0 --test_type stream
```

```sh
python3 aisbench_test.py --input_len 131072 --output_len 1024 --data_num 32 --concurrency 8 --request_rate 0 --test_type stream --repeat_rate 0.9 --dataset_type prefix_cache --prefix_test --dp 4

# 0.999前缀，纯打Decode看吞吐
python3 aisbench_test.py --input_len 131072 --output_len 1024 --data_num 128 --concurrency 32 --request_rate 0 --test_type stream --repeat_rate 0.999 --dataset_type prefix_cache --prefix_test --dp 4

# 每次跑完记得清理prefix cache
curl -X POST http://127.0.0.1:1234/reset_prefix_cache
```

```sh
python3 aisbench_test.py --input_len 32768 --output_len 512 --data_num 8 --concurrency 2 --request_rate 0 --test_type stream --repeat_rate 0.9 --dataset_type prefix_cache --prefix_test
```

### prefix cache hit性能测试

几个关键点：

- `--repeat_rate 0.9` 标记相同前缀百分比
- 固定长度下，脚本会生成约 `32768 * 0.9 = 29491` token 的公共前缀，然后插入 `3` 个随机 token，再拼接后缀。
- `--prefix_test` 很重要：它会先跑公共前缀数据集做预热，否则完整数据集第一次跑时 cache 可能还没热起来，命中率和性能结果会混在一起。
- `--dp` 要填真实 DP 数。脚本会生成 `dp * prefix_num` 条 prefix 预热数据，保证各 DP 域都能预热。
- `--prefix_num` 默认是 `1`，表示 8 条数据共享同一个公共前缀；如果你想模拟多组不同 prefix，每组内部 90% 匹配，再加 `--prefix_num N`。

所以你的目标如果是“数据集 prefix 有 90% 匹配”，最小修正就是加：

```
--dataset_type prefix_cache --prefix_test --dp <实际DP数>
```
