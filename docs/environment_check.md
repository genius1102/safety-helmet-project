# 环境与数据检查报告

检查日期：2026-12-22。本次只做只读检查，未安装依赖、未开始训练。

## 1. 仓库

- GitHub 仓库（私有）：https://github.com/genius1102/safety-helmet-project
- 本地仓库：`D:\safety-helmet-project`（纯英文路径，避免中文路径引起底层库读取问题）
- 原始作业资料仍保留在 `D:\桌面\大数据综合应用`，相关说明已复制到 `docs/`。

## 2. 硬件与环境

| 项目 | 结果 |
| --- | --- |
| 操作系统 | Windows |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU，显存 4096 MiB |
| 驱动版本 | 566.07 |
| nvcc | 未在 PATH 中找到（PyTorch 自带 CUDA 运行时，不影响 PyTorch 使用 GPU） |
| Git | 2.31.0.windows.1 |
| GitHub CLI | 2.98.0，已登录 `genius1102` |

### Python 环境

| 环境 | 版本 | 关键包 / 状态 |
| --- | --- | --- |
| `D:\Anaconda3\python.exe`（base） | 3.10.9 | 列出 `torch 2.12.0`，但 `import torch` 失败：`c10.dll` WinError 1114，当前不可用 |
| `D:\Users\Iven\AppData\Local\Programs\Python\Python311\python.exe` | 3.11.4 | `torch 2.7.0+cu118`、`torchvision 0.22.0+cu118`、`opencv-python-headless 4.11.0.86`；**已验证 CUDA 可用，识别到 RTX 3050** |
| conda `pytorch` | 3.10.19 | `torch 2.9.1`、`torchvision 0.24.1`、`opencv-python 4.11`、`pandas 1.3.5` |
| conda `deep_learning` | 3.10.20 | `torch 2.5.1+cu121`、`torchvision 0.20.1+cu121`、`pandas 2.3.3` |
| conda `unet` | 3.9.0 | 未列出深度学习框架 |
| conda `mindspore_env` | 3.9.25 | 仅列出 `numpy 1.26.4` |

结论：**建议使用 Python 3.11 环境**（已确认 `torch + CUDA` 可用）。三个环境均未安装 `mxnet`、`gluoncv`、`ultralytics`。

## 3. 框架可行性：MXNet/GluonCV vs PyTorch

参考仓库 `njvisionpower/Safety-Helmet-Wearing-Dataset` 使用 **MXNet + GluonCV**（`train_yolo.py`、`test_yolo.py`，模型为 `darknet53` / `mobilenet1.0` / `mobilenet0.25`）。

查阅 PyPI 安装包后的结果：

- Windows 版 `mxnet` 最新只到 **1.7.0.post2（CPU 版）**；
- `mxnet-cu112` / `mxnet-cu110` / `mxnet-cu102` 均**没有 Windows 安装包**；
- Windows 版 GPU 包只有旧的 `mxnet-cu101 1.5.0`（CUDA 10.1，与当前驱动/CUDA 11.8 环境不匹配）。

因此：

- **MXNet GPU 路线在当前 Windows + RTX 3050 环境基本不可行**；
- MXNet CPU 版可安装，但用 7544 张图训练 YOLO 会非常慢；
- GluonCV 0.10.5 可在 pip 查到，但在 Python 3.11 上的兼容性尚未验证。

**已确认**：采用 **PyTorch + Ultralytics YOLO**（如 YOLOv8n / YOLO11n）在 Python 3.11 + CUDA 上训练。这是对交接文档默认 MXNet 路线的偏离；报告中应写明"参考仓库为 MXNet/GluonCV，因 Windows 无可用 GPU 版 MXNet 而改用 PyTorch 实现"。

## 4. 数据检查

| 项目 | 结果 |
| --- | --- |
| 原始数据路径 | `D:\桌面\大数据综合应用\VOC2028\VOC2028` |
| 仓库内数据副本 | `D:\safety-helmet-project\data\raw\VOC2028`（已复制，7581 张图 / 7581 XML，已被 `.gitignore` 忽略） |
| Annotations | 7581 个 XML，约 28.6 MB |
| JPEGImages | 7581 张 JPG，约 1075.3 MB |
| 类别 | `hat`（戴帽）、`person`（未戴帽的人） |
| 原始 ImageSets | `train.txt` 5457、`val.txt` 607、`trainval.txt` 6064、`test.txt` 1517 |
| 清洗后数据集 | **已提供**（2026-12-25）：7544 张图 / 94,048 个框（YOLO 格式），类别名 `helmet` / `no_helmet` |
| 仓库内清洗后副本 | `D:\safety-helmet-project\data\processed`（已复制，不入库） |
| 清洗脚本 | **未找到** `prepare_dataset.py` |
| 团队统一划分 | **已确认并提交**：`data/splits/{train,val,test}.txt`，5280 / 1131 / 1133 |

### 已确认的划分口径

- 采用数据组清洗后的 7544 张图片，0.7 : 0.15 : 0.15、seed=42 → 5280 / 1131 / 1133；
- 划分已固定到 `data/splits/`，算法一和算法二共用；
- 官方 `ImageSets/Main` 划分未采用：原始数据有 37 组重复图片，其中 16 组跨 train/val/test，存在泄漏风险；
- 数据检查结果：7544 张图片全部可读，无重复；标签 94,048 个框与 `stats.json` 一致；三个划分互不重叠。

## 5. 下一步

1. 数据划分已固定到 main 的 `data/splits/`；
2. 在 `feature/algorithm/yolo` 分支上完成 YOLO 数据配置、训练/评估/推理代码与环境安装；
3. 小 epoch smoke test 后正式训练；
4. 在测试集上做最终评估、可视化与失败案例；
5. 产出报告章节和复现记录。
