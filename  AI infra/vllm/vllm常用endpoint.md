# 动态profiling


```sh
/start_profile  # 开始抓torch profile
/stop_profile   # 结束抓profile
```



# prefix cache

需要开启VLLM_SERVER_DEV_MODE=1才能使用该endpoint

```
curl -X POST http://127.0.0.1:1234/reset_prefix_cache
```

