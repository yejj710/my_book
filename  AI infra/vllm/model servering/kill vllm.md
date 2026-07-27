## kill 残留进程



```sh
# 第一轮：发送 SIGTERM，优雅终止所有相关进程
pkill -TERM -f '[v]llm serve' || true
pkill -TERM -f '[V]LLM::' || true
pkill -TERM -f '[E]ngineCore' || true
pkill -TERM -f '[A]PIServer' || true
pkill -TERM -f '[W]orker' || true

sleep 8

# 第二轮：发送 SIGKILL，强制杀死仍然存活的进程（如有）
pkill -KILL -f '[v]llm serve' || true
pkill -KILL -f '[V]LLM::' || true
pkill -KILL -f '[E]ngineCore' || true
pkill -KILL -f '[A]PIServer' || true
pkill -KILL -f '[W]orker' || true
```

