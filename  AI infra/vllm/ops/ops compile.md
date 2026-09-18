# vllm-ascend算子编译流程



## 编译链路
命令：

```
cd /home/yejj/golden_0240
pip install -v --no-build-isolation -e vllm-ascend
```

大致会走：

1. `setup.py` 读取/推断 `SOC_VERSION`，没设置就用 `npu-smi` 推断，见 [setup.py (line 141)](/home/yejj/golden_0240/vllm-ascend/setup.py:141)。
2. `build_ext.run()` 先执行 `build_aclnn`，见 [setup.py (line 411)](/home/yejj/golden_0240/vllm-ascend/setup.py:411)。
3. `build_aclnn` 调用 `bash csrc/build_aclnn.sh ROOT_DIR SOC_VERSION`，见 [setup.py (line 196)](/home/yejj/golden_0240/vllm-ascend/setup.py:196)。
4. A3 分支调用 `bash build.sh --pkg --ops="...;mega_moe;..." --soc="ascend910_93"`，见 [csrc/build_aclnn.sh (line 247)](/home/yejj/golden_0240/vllm-ascend/csrc/build_aclnn.sh:247)。
5. `build.sh` 自动优先用 Ninja，见 [csrc/build.sh (line 1406)](/home/yejj/golden_0240/vllm-ascend/csrc/build.sh:1406)，然后进入 `ENABLE_BUILT_CUSTOM` 包构建路径，见 [csrc/build.sh (line 1602)](/home/yejj/golden_0240/vllm-ascend/csrc/build.sh:1602)。
6. CMake 配置阶段会先跑 `prepare.sh` 生成 op 信息、dynamic py、binary 编译脚本；这里失败时只报通用错误 `ops prepare build failed`，真实 stdout 被收进变量没打印，见 [csrc/cmake/config.cmake (line 239)](/home/yejj/golden_0240/vllm-ascend/csrc/cmake/config.cmake:239) 和 [csrc/cmake/config.cmake (line 267)](/home/yejj/golden_0240/vllm-ascend/csrc/cmake/config.cmake:267)。
7. ACLNN `.run` 包成功后才安装到 `vllm_ascend/_cann_ops_custom`，再继续顶层 `vllm_ascend_C` 编译。

**高概率问题点**

1. `csrc/build_aclnn.sh` 现在只清 `output` 和 `build_out`，明确保留 `csrc/build`，见 [csrc/build_aclnn.sh (line 240)](/home/yejj/golden_0240/vllm-ascend/csrc/build_aclnn.sh:240)。如果你反复换 `SOC_VERSION`、CANN、Ninja/Make，很容易吃旧 CMake/Ninja 状态。建议先全量清 `csrc/build` 再复现。
2. Ninja 并发可能触发生成头顺序问题。MegaMoe 的 L2 API 包含 `aclnnInner_mega_moe.h`，CMake 给 opapi 补了 `${ASCEND_AUTOGEN_DIR}/inner`，见 [csrc/mc2/mega_moe/op_host/CMakeLists.txt (line 36)](/home/yejj/golden_0240/vllm-ascend/csrc/mc2/mega_moe/op_host/CMakeLists.txt:36)，但我没看到对生成 inner header 的显式 target 依赖。若报 `aclnnInner_mega_moe.h: No such file or directory`，先禁用 Ninja。

**建议你先执行的诊断**
在 `yjj_golden_test` 容器里先不要跑完整 pip，单独复现 MegaMoe：

```
cd /home/yejj/golden_0240/vllm-ascend/csrc
rm -rf build output build_out

export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
source ${ASCEND_HOME_PATH}/bin/setenv.bash
export SOC_VERSION=ascend910_9391   # 或你的实际 A3: ascend910_9392
export MAX_JOBS=2
export VLLM_ASCEND_USE_NINJA=false

bash build.sh --pkg --ops=mega_moe --soc=ascend910_93 -j2 -v 2>&1 | tee /tmp/build_megamoe.log
```

**解决路径**
优先方案：清理 `csrc/build`，显式设置完整 `SOC_VERSION=ascend910_9391/9392`，禁用 Ninja，低并发重编。这个最可能直接绕过旧缓存/并发生成头问题。

若报 `aclnnInner_mega_moe.h` 缺失：可保守禁用 Ninja；长期修复是在 CMake 中给 `${OPHOST_NAME}_opapi_obj` 加上对 `opbuild_gen_inner` 的显式依赖。