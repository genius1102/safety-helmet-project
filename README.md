# 安全帽检测系统设计与实现

课程综合项目仓库：基于安全帽数据集完成数据预处理与可视化、两种及以上人工智能算法的安全帽检测与对比，以及集成算法切换、实时检测、统计可视化的"智慧大屏"系统。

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
| 数据预处理与统计 | |`data/` |
| 算法一：YOLO | |`algorithms/yolo/` |
| 算法二：RT-DETR | |`algorithms/rtdetr/` |
| 后端算法集成 |  |`system/backend/` |
| 前端智慧大屏 |  |`system/frontend/` |

## 仓库结构

```
safety-helmet-project/
├── docs/                       # 选题要求、数据集说明、报告章节
├── data/
│   └── splits/                 # 数据集划分
├── algorithms/
│   └── yolo/                   # 算法一：YOLO
│       ├── configs/            # 训练配置
│       ├── results/
│       │   └── final/          # 最终评估结果与可视化
│       │       ├── failure_cases/
│       │       └── visualizations/
│       └── weights/
├── evaluation/                 # 统一评估
├── system/
│   ├── backend/                # 后端
│   └── frontend/               # 前端
└── tests/                      # 测试
```

## 数据集

- 数据集：`njvisionpower/Safety-Helmet-Wearing-Dataset`（SHWD），原始数据 7581 张图 / 7581 份 XML；清洗后 7544 张图 / 94,048 个标注框。
- 类别映射：0 = `helmet`（已戴安全帽，对应 SHWD 原始标注 `hat`），1 = `no_helmet`（未戴安全帽，对应 SHWD 原始标注 `person`）；以 `data/processed/data.yaml` 为准。
- 原始数据保存在本地 `data/raw/`，清洗后的 YOLO 格式数据保存在 `data/processed/`，两者均被 `.gitignore` 忽略。
- 团队统一划分已固定在 `data/splits/{train,val,test}.txt`：5280 / 1131 / 1133（0.7 : 0.15 : 0.15，seed=42），两个算法共用。

## 实验约定

- 所有实验记录：命令、随机种子、环境版本、数据划分、权重路径、指标；
- 测试集只用于最终评估，不参与调参；
- 大文件不入库，权重通过 Release / 网盘 / Git LFS 管理并记录下载方式。
