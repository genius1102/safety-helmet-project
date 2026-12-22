# 安全帽检测系统设计与实现

课程综合项目仓库（私有）：基于安全帽数据集完成数据预处理与可视化、两种及以上人工智能算法的安全帽检测与对比，以及集成算法切换、实时检测、统计可视化的"智慧大屏"系统。

> 原始数据集、模型权重、视频等大文件**不提交到 Git**，详见 [data/README.md](data/README.md) 与 `.gitignore`。

## 任务要求（来自《安全帽选题》）

- 数据预处理（清洗、增强等）与统计可视化；
- 基于人工智能算法的安全帽检测；
- 集成**两个以上算法**并对比结果；
- 完成"智慧大屏"系统：数据集统计可视化、多数据集横向比较、实时检测、算法切换；
- 报告记录训练时间、推理时间、准确率、精确率、召回率、F1 等指标；
- 五人分工，报告中写明每人贡献与心得体会。

## 团队分工（待填写成员姓名）

| 角色 | 成员 | 负责目录 |
| --- | --- | --- |
| 数据预处理与统计 | 待填写 | `data/` |
| 算法一：YOLO | 待填写 | `algorithms/yolo/` |
| 算法二：RT-DETR | 待填写 | `algorithms/<second-model>/` |
| 后端算法集成 | 待填写 | `system/backend/` |
| 前端智慧大屏 | 待填写 | `system/frontend/` |

## 仓库结构

```
safety-helmet-project/
├── README.md
├── docs/                    # 选题要求、数据集说明、环境检查、报告章节
├── data/
│   ├── README.md            # 数据与划分说明
│   ├── raw/                 # 原始数据（不入库）
│   ├── splits/              # 团队统一划分 train/val/test.txt
│   └── scripts/             # 清洗、转换、划分脚本
├── algorithms/
│   ├── yolo/                # 算法一：YOLO（当前重点）
│   └── <second-model>/      # 算法二：RT-DETR
├── evaluation/              # 统一评估脚本与对比结果
├── system/
│   ├── backend/             # 推理服务、算法集成
│   └── frontend/            # 智慧大屏前端
└── tests/                   # 测试
```

## 数据集

- 数据集：`njvisionpower/Safety-Helmet-Wearing-Dataset`（SHWD），VOC 格式，共 7581 张图 / 7581 份 XML。
- 类别映射：`hat -> 0`（已戴安全帽），`person -> 1`（未戴安全帽的人）。`person` **不是**通用人体类。
- 原始数据保存在本地 `data/raw/`（已被 `.gitignore` 忽略）。
- 团队统一划分放入 `data/splits/{train,val,test}.txt`，两个算法必须共用。
- 当前划分比例在文档间**存在冲突**（7:2:1 vs 7:1.5:1.5），且尚未生成划分文件，详见 [data/README.md](data/README.md)。

## 当前状态

- [x] 创建 GitHub 私有仓库
- [x] 初始化仓库目录结构
- [x] 复制原始数据到本地 `data/raw/`（不入库）
- [ ] 确认团队统一数据划分
- [ ] 完成环境安装（Python / 深度学习框架 / GPU）
- [ ] 算法一 YOLO 训练与评估
- [ ] 算法二实现与统一评估
- [ ] 系统集成与智慧大屏

环境与数据检查结果见 [docs/environment_check.md](docs/environment_check.md)（待补充）。

## 快速开始

待环境和数据划分确定后补充。基本约定：

- 所有实验记录：命令、随机种子、环境版本、数据划分、权重路径、指标；
- 测试集只用于最终评估，不参与调参；
- 大文件不入库，权重通过 Release / 网盘 / Git LFS 管理并记录下载方式。
