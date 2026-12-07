# 环境记录（第 0 步）

检查日期：2026-12-05

## 机器

| 项目 | 值 |
| --- | --- |
| 操作系统 | Windows 11 Pro 10.0.26300 |
| 显卡 | NVIDIA GeForce RTX 5080，显存 16303 MiB |
| 显卡驱动 | 610.88（驱动支持的 CUDA 运行时版本 13.3） |
| Python | 3.13.15（由 uv 0.12.6 管理） |

## 本项目的环境

位置：项目根目录下的 `.venv`（`uv venv .venv --python 3.13` 创建，已加入 `.gitignore`）。

安装命令：

```
uv pip install --python .venv\Scripts\python.exe "torch==2.15.0" "torchvision==0.29.2" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python .venv\Scripts\python.exe matplotlib pandas tqdm pyyaml
```

版本的来源：pytorch.org 的安装选择器由脚本渲染，无法直接读取；版本号来自用 `uv pip compile` 对官方 wheel 索引 `download.pytorch.org/whl/cu132` 的解析结果。选 2.15.0+cu132 是因为同一台机器上已有环境在用这个版本，并且通过了下面的冒烟测试。

| 包 | 版本 |
| --- | --- |
| torch | 2.15.0+cu132 |
| torchvision | 0.29.2+cu132 |
| numpy | 2.5.4 |
| matplotlib | 3.11.2 |
| pandas | 3.1.2 |
| tqdm | 4.70.1 |
| pyyaml | 6.0.4 |
| pillow | 13.0.0 |

## 冒烟测试

在 `.venv` 里运行，全部通过：

- `torch.cuda.is_available()` 为 True，设备名 NVIDIA GeForce RTX 5080。
- `torch.cuda.get_arch_list()` 包含 `sm_120`。
- 4096×4096 矩阵乘法（fp32）：结果有限，耗时 0.12 秒。
- bf16 autocast 下的卷积前向和矩阵乘法：输出类型为 bfloat16，结果有限。
- bf16 autocast 下的一次反向传播和 SGD 更新：正常。

## 运行注意

- 不使用 `torch.compile`。
- 数据整体放在显存里，增强在显卡上做，没有 DataLoader，也就没有 Windows 下工作进程的问题。
