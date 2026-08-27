# Install 

## Install vllm

```sh
# 设置CPU分发，避免拉取默认的GPU分发torch
pip config set global.extra-index-url "https://download.pytorch.org/whl/cpu/"

VLLM_TARGET_DEVICE=empty pip install -v -e vllm

# 如果在容器内安装，和clone代码的属主不一致，通过
git config --global --add safe.directory {路径}
```

## Install vllm-ascend



```sh
git config --global --add safe.directory ~/vllm-ascend
git config --global --add safe.directory ~/vllm-ascend/csrc/third_party/catlass
 
pip install -v --no-build-isolation -e vllm-ascend
```



