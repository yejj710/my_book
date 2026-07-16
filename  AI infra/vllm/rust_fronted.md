为了追求性能，vLLM 用 Rust 重写了部分组件，`_rust_tool_parser` 就是其中之一。

这个扩展不是默认安装的，需要主动构建。以下是推荐的构建方法：

## 前置环境

安装 setuptools-rust:

`pip install setuptools-rust`

### 使用官方构建脚本（推荐）
这是最直接的方法。在 vLLM 项目根目录下，运行官方提供的 `build_rust.sh` 脚本即可：

```bash
./build_rust.sh
```

这个脚本会自动处理 Rust 代码的编译和安装

---

### 总结

| 步骤            | 操作                                                         |
| :-------------- | :----------------------------------------------------------- |
| **1. 安装依赖** | 确保已安装 Rust 工具链（`rustc`, `cargo`）                   |
| **2. 执行构建** | 在 vLLM 项目根目录运行 `./build_rust.sh`                     |
| **3. 验证结果** | 构建成功后，检查 `vllm/_rust_tool_parser.abi3.so` 文件是否存在 |
| **4. 重新安装** | 最后，执行 `pip install -e .` 或 `pip install .` 完成最终安装 |

完成这些步骤后，`vllm._rust_tool_parser` 就能正常工作。