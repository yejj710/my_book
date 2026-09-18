# 128k1k dp4 tp4

```sh
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export HCCL_OP_EXPANSION_MODE="AIV"
export LD_PRELOAD=/usr/lib/aarch64-linux-gnu/libjemalloc.so.2:$LD_PRELOAD

export VLLM_SERVER_DEV_MODE=1
# export DYNAMIC_EPLB=true
# export ASCEND_GLOBAL_LOG_LEVEL=0  plog开关


vllm serve /mnt/weight/MiniMax/MiniMax-M3_iter_0626 \
  --served-model-name minimax-m3 \
  --quantization ascend \
  --trust-remote-code \
  --max-model-len 133000 \
  --tensor-parallel-size 4 \
  --data-parallel-size 4 --api_server_count 1 \
  --max-num-batched-tokens 32768 \
  --long-prefill-token-threshold 4096 \
  --max-num-seqs 16 \
  --enable-expert-parallel \
  --distributed_executor_backend "mp" \
  --gpu-memory-utilization 0.92 \
  --reasoning-parser minimax_m3 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY"}' \
  --additional-config '{
    "enable_cpu_binding": true,
    "ascend_compilation_config": {
      "enable_static_kernel": true,
      "fuse_norm_quant": false
    },
    "multistream_overlap_shared_expert": true,
    "weight_nz_mode": 2,
    "enable_shared_expert_dp": true,
    "enable_flashcomm1": true,
    "enable_reduce_sample": true
  }' \
  --port 1234 \
  --speculative-config '{"model":"/home/data/weights/MiniMax-M3-EAGLE3/MiniMax-M3-EAGLE3/", "method":"eagle3", "num_speculative_tokens":3}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "~/prof/128k1k_725_opt_dp4_38b388_910cann", "torch_profiler_with_stack": false}' \
  > ~/logs/log_w8a8_128k_dp4.log 2>&1 &
```





