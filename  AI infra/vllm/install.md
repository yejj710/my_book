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



# kill vllm进程

## 单DP

如果是正常启动的服务化，直接执行下面的命令便可以将进程关闭

```sh
pkill -f "VLLM::EngineCore"
```

## 多DP

每个DP会有自己的engingCore进程，且会有大量的fork和spawn进程，单个进程kill很麻烦，直接执行下面命令

```sh
# 第一轮：发送 SIGTERM，优雅终止所有相关进程
pkill -TERM -f '[v]llm serve' || true
pkill -TERM -f '[V]LLM::' || true
pkill -TERM -f '[E]ngineCore' || true
pkill -TERM -f '[A]PIServer' || true
pkill -TERM -f '[W]orker' || true

# 等待 8 秒，让进程有时间处理 TERM 信号并退出
sleep 8

# 第二轮：发送 SIGKILL，强制杀死仍然存活的进程（如有）
pkill -KILL -f '[v]llm serve' || true
pkill -KILL -f '[V]LLM::' || true
pkill -KILL -f '[E]ngineCore' || true
pkill -KILL -f '[A]PIServer' || true
pkill -KILL -f '[W]orker' || true
```



