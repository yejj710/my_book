# UV 安装

使用 `uv` 创建 Python 环境主要依靠 `uv venv` 命令，这与 Python 自带的 `venv` 模块用法类似，但速度更快，且能自动下载并管理指定版本的 Python。

以下是具体的使用步骤：

### 1. 安装 uv

在开始之前，请确保你的系统已安装 `uv`。可以通过以下方式安装：

*   **macOS / Linux**:
    
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```
*   **Windows (PowerShell)**:
    
    ```powershell
    powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    ```
* 安装后，可用 `uv --version` 验证是否成功。

### 2. 创建虚拟环境

`uv` 默认会在当前目录下创建一个名为 `.venv` 的虚拟环境。

最基本的创建命令是：
```bash
uv venv
```

你也可以为虚拟环境指定一个自定义的名称或路径：
```bash
uv venv my_env
```
这会在当前目录下创建一个名为 `my_env` 的虚拟环境。

### 3. 指定 Python 版本

`uv` 的一大优势是能方便地指定 Python 版本。如果系统找不到你指定的版本，它会自动下载。

```bash
# 使用 Python 3.11 创建环境
uv venv --python 3.11
```

### 4. 激活虚拟环境

创建完成后，需要激活环境才能在其中安装包和运行代码。

*   **macOS / Linux**:
    ```bash
    source .venv/bin/activate
    ```
    如果是自定义名称，如 `my_env`，则命令为 `source my_env/bin/activate`。
*   **Windows (PowerShell)**:
    
    ```powershell
    .venv\Scripts\Activate.ps1
    ```

激活后，终端提示符前会显示环境名称（如 `(.venv)`）。如需退出环境，可执行 `deactivate`。

### 5. 使用虚拟环境

环境激活后，你就可以使用 `uv pip install` 来安装项目所需的包了。
```bash
uv pip install requests
```

### 快速对比

| 操作                       | 命令                                      |
| :------------------------- | :---------------------------------------- |
| **创建默认环境**           | `uv venv`                                 |
| **创建指定名称环境**       | `uv venv my_env`                          |
| **创建指定Python版本环境** | `uv venv --python 3.11`                   |
| **激活环境**               | `source .venv/bin/activate` (Linux/macOS) |
| **退出环境**               | `deactivate`                              |
| **在环境中运行命令**       | `uv run <你的命令>` (推荐)                |
