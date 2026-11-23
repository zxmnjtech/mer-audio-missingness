# 环境核验

核验日期：2026-09-29。所有检查均未启动训练。原始数据位置：`E:\dataset`；项目位置：`E:\mer_fusion_project`。

## 系统与路径

| 项目 | 实测结果 |
| --- | --- |
| 操作系统 | 原生 Windows 10 专业版，10.0.19045，64 位；PowerShell 7.6.5 |
| 系统内存 | 约 31.8 GiB 物理内存；检查时空闲约 19.9 GiB |
| 数据路径 | `E:\dataset` 存在且可直接读取；非 WSL 会话，`/mnt/e/dataset` 检查不适用 |
| 项目路径 | `E:\mer_fusion_project` 原先不存在，本次新建；未覆盖既有项目 |
| E 盘空闲 | 检查时 143,956,905,984 字节，约 134.1 GiB |

## Python 与 PyTorch

`PATH` 中的 `python.exe` 指向 WindowsApps 占位程序，未能作为可用研究 Python 运行；`py` 和 `conda` 命令不在当前 `PATH` 中。检查已发现的实际解释器：

| 解释器 | Python | PyTorch / CUDA | 结论 |
| --- | --- | --- | --- |
| `D:\Anaconda\python.exe` | 3.12.4 | 已安装，但导入 `torch` 时 `c10.dll` 报 WinError 1114 | 当前不可用 |
| `D:\Anaconda\envs\llv\python.exe` | 3.7.16 | 无 PyTorch | 不选用 |
| `D:\Anaconda\envs\cudaenv\python.exe` | 3.9.18 | PyTorch 2.8.0+cpu；CUDA 不可用 | 只能 CPU |
| `D:\Anaconda\envs\mer\python.exe` | 3.10.20 | PyTorch 2.12.1+cu126；CUDA 12.6；`torch.cuda.is_available() == True` | 后续单卡实验的候选环境 |
| Codex 随附 Python | 3.12.14 | 无 PyTorch | 仅用于轻量文件审计 |

## GPU 实测

- NVIDIA GeForce RTX 4060 Ti；`nvidia-smi` 报告总显存 16,380 MiB，检查时空闲约 15,061 MiB，驱动 560.94，驱动报告的 CUDA 版本为 12.6。
- `mer` 环境中的 PyTorch 识别 1 张 GPU，总显存 17,175,150,592 字节；在 GPU 上运行四元素张量求和，结果为 `4.0`。这只验证基本 CUDA 调用，尚未验证正式训练的吞吐、稳定性或内存需求。
- `mer` 环境另有 NumPy、SciPy、pandas、openpyxl、OpenCV；基础 Anaconda 环境的 `h5py` 可用于只读查看 MATLAB v7.3 文件结构。

## 操作边界

后续程序应通过上述解释器的绝对路径运行，并把缓存、日志和模型输出写在项目目录。数据继续从 `E:\dataset` 读取，不复制整套数据，不修改原始文件。
