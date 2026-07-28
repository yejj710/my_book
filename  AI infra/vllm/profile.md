# vllm上采集profile

## torch profile

采集方式非常简单，只需要在拉起服务化的时候，添加一行配置：

```sh
--profiler-config '{"profiler": "torch", "torch_profiler_dir": "{profiling 保存路径}", "torch_profiler_with_stack": false}'
```

实际推理的时候，profiling数据非常夸张，一般采集几秒钟时间就够了。vllm提供endpoint动态开关profiling采集：

```sh
curl -X POST http://127.0.0.1:1234/start_profile
curl -X POST http://127.0.0.1:1234/stop_profile
```

采集下的文件会按照不同rank、并行策略分目录dump文件，下面是一个目录结构示例：

```bash
/home/yejj/prof/tp16_ep16
├── dp0_pp0_tp0_dcp0_ep0_rank0_2580343_20260703145033329_ascend_pt
├── dp0_pp0_tp10_dcp0_ep10_rank10_2580353_20260703145033329_ascend_pt
├── dp0_pp0_tp11_dcp0_ep11_rank11_2580354_20260703145033329_ascend_pt
├── dp0_pp0_tp12_dcp0_ep12_rank12_2580355_20260703145033329_ascend_pt
├── dp0_pp0_tp13_dcp0_ep13_rank13_2580356_20260703145033329_ascend_pt
├── dp0_pp0_tp14_dcp0_ep14_rank14_2580357_20260703145033329_ascend_pt
├── dp0_pp0_tp15_dcp0_ep15_rank15_2580358_20260703145033329_ascend_pt
├── dp0_pp0_tp1_dcp0_ep1_rank1_2580344_20260703145033329_ascend_pt
├── dp0_pp0_tp2_dcp0_ep2_rank2_2580345_20260703145033329_ascend_pt
├── dp0_pp0_tp3_dcp0_ep3_rank3_2580346_20260703145033329_ascend_pt
├── dp0_pp0_tp4_dcp0_ep4_rank4_2580347_20260703145033329_ascend_pt
├── dp0_pp0_tp5_dcp0_ep5_rank5_2580348_20260703145033329_ascend_pt
├── dp0_pp0_tp6_dcp0_ep6_rank6_2580349_20260703145033329_ascend_pt
├── dp0_pp0_tp7_dcp0_ep7_rank7_2580350_20260703145033329_ascend_pt
├── dp0_pp0_tp8_dcp0_ep8_rank8_2580351_20260703145033329_ascend_pt
├── dp0_pp0_tp9_dcp0_ep9_rank9_2580352_20260703145033329_ascend_pt
└── host127_2579648.async_llm.1783061441496889190.pt.trace.json.gz

16 directories, 1 file
```

打开一个文件，里面会有内容：

```bash
/home/yejj/prof/tp16_ep16/dp0_pp0_tp0_dcp0_ep0_rank0_2580343_20260703145033329_ascend_pt
├── ASCEND_PROFILER_OUTPUT
├── FRAMEWORK
├── logs
├── PROF_000001_20260703145033344_02580343BRDFKIHQ
├── profiler_info_0.json
└── profiler_metadata.json

4 directories, 2 files
```

## 解析

直接dump的profiling数据不能看，需要解析后才可以使用msinsight工具打开，解析脚本很简单：

```py
import sys
from pathlib import Path

from torch_npu.profiler.profiler import analyse


def analyse_subdirs(root_path):
    """Run torch_npu profiler analyse on each direct child directory."""
    root = Path(root_path).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"not a directory: {root}")

    subdirs = sorted(path for path in root.iterdir() if path.is_dir())
    if not subdirs:
        raise FileNotFoundError(f"no direct child directories found in: {root}")

    for subdir in subdirs:
        print(f"analyse: {subdir}")
        analyse(str(subdir))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: {sys.argv[0]} <profile-root-dir>")

    analyse_subdirs(sys.argv[1])

```
