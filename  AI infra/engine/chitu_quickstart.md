# chitu 推理引擎简单试用体验

* 1. use modelscope to download `Qwen2.5-0.5B-Instruct`:

`modelscope download --model Qwen/Qwen2.5-0.5B-Instruct --local_dir ./`

* 2. build A3 image using `two-stage-docker-build.sh`

  ```sh
  cd ~/chutu_test/chitu
  
  bash ./script/two-stage-docker-build.sh \
    ascend.a3.Dockerfile chitu-a3 demo \
    --optional_deps='ascend_kernels' \
    --chitu_setup_jobs=16 \
    --enable_editable_install=false \
    --enable_cython=false \
    --enable_test=false \
    -- \
    docker run --network host --pid=host --privileged \
      --device /dev/davinci0 \
      --device /dev/davinci_manager \
      --device /dev/devmm_svm \
      --device /dev/hisi_hdc \
      -v /usr/local/dcmi:/usr/local/dcmi \
      -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
      -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
      -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
      -v /etc/ascend_install.info:/etc/ascend_install.info \
      -w /workspace/chitu
  ```

* run model servering

modify `chitu/chitu/attn_backend/npu_attn_backend.py`

add `Ascend910_9362` platform

```sh
docker run --rm --network host --pid=host --privileged \
  --device /dev/davinci0 \
  --device /dev/davinci_manager \
  --device /dev/devmm_svm \
  --device /dev/hisi_hdc \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64/:/usr/local/Ascend/driver/lib64/ \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info \
  -v /etc/ascend_install.info:/etc/ascend_install.info \
  -v /home/yejj/chutu_test/chitu:/workspace/chitu -e PYTHONPATH=/workspace/chitu \
   -v /home:/home \
  chitu-a3:demo \
  torchrun --nnodes 1 --nproc-per-node 1 -m chitu \
    serve.port=21002 \
    models=Qwen2.5-0.5B-Instruct \
    models.ckpt_dir=/home/qwen-0.5b \
    infer.attn_type=npu \
    infer.cache_type=paged \
    infer.max_batch_size=1 \
    infer.max_seq_len=512 \
    infer.prefill_chunk_size=512 \
    infer.use_cuda_graph=False \
    infer.full_warmup=False \
    infer.schedule_overlap=False
```

* run online benchmark

```sh
python benchmarks/benchmark_serving.py   --model Qwen2.5-0.5B-Instruct   --base-url http://127.0.0.1:21002   --max-concurrency 3   --num-requests 6   --warmup-requests 1    --request-rate inf   --input-len 128   --output-len 64   --tokenizer-path /home/qwen-0.5b
```

```text
========= Serving Benchmark Result (1/1) =========
Successful requests:                     2         
Benchmark duration (s):                  4.64      
Total input tokens:                      314       
Total generated tokens:                  128       
Request throughput (req/s):              0.43      
Output token throughput (tok/s):         27.61     
Total Token throughput (tok/s):          95.35     
Concurrency:                             1.51      
Max concurrent requests:                 2         
---------------Time to First Token----------------
Mean TTFT (ms):                          1254.70   
Median TTFT (ms):                        1254.70   
P90 TTFT (ms):                           2181.86   
P95 TTFT (ms):                           2297.75   
P99 TTFT (ms):                           2390.47   
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          35.71     
Median TPOT (ms):                        35.71     
P90 TPOT (ms):                           36.09     
P95 TPOT (ms):                           36.13     
P99 TPOT (ms):                           36.17     
---------------Inter-token Latency----------------
Mean ITL (ms):                           35.15     
Median ITL (ms):                         35.59     
P90 ITL (ms):                            36.77     
P95 ITL (ms):                            38.15     
P99 ITL (ms):                            40.51     
Max ITL (ms):                            54.44     
==================================================
```

