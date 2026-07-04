# install vllm

```sh
# 设置CPU分发，避免拉取默认的GPU分发torch
pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"
```

`VLLM_TARGET_DEVICE=empty pip install -v -e vllm`



# vllm-ascend

```sh
pip install -v --no-build-isolation -e vllm-ascend
```





