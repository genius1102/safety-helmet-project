# 安全帽检测算法一：YOLO 实现与评估

## 1. 算法方案概述

本算法是安全帽检测系统的算法一，采用 **YOLOv8n** 完成二分类目标检测：`helmet`（佩戴安全帽）和 `no_helmet`（未佩戴安全帽）。模型使用 PyTorch + Ultralytics 实现，基于官方 COCO 预训练权重 `yolov8n.pt` 微调，不直接使用 SHWD 仓库提供的安全帽预训练权重，也没有把官方模型的指标当作自己的结果。

参考仓库 `njvisionpower/Safety-Helmet-Wearing-Dataset` 使用 MXNet + GluonCV 实现 YOLOv3。本算法改用 PyTorch + Ultralytics YOLO，报告中的全部结果均来自本人重新训练的模型。

## 2. 数据集与划分

数据来自 SHWD（Safety-Helmet-Wearing-Dataset）。原始数据共 7581 张图片、7581 份 XML 标注和数据自带的 ImageSets 划分。原始数据存在 37 组 MD5 重复图片，其中 16 组跨 train/val/test；直接使用官方 ImageSets 会导致重复图片跨越训练集和测试集，因此本算法采用数据组清洗后的 7544 张图片、94,048 个标注框，以及数据组按 0.7 : 0.15 : 0.15、seed=42 生成的统一划分。

| 划分 | 图片数 | helmet 框数 | no_helmet 框数 | 总框数 |
| --- | ---: | ---: | ---: | ---: |
| train | 5280 | 5891 | 59902 | 65793 |
| val | 1131 | 1366 | 12966 | 14332 |
| test | 1133 | 1204 | 12719 | 13923 |
| 合计 | 7544 | 8461 | 85587 | 94048 |

类别映射为：`0 = helmet`（已戴安全帽，等价于交接文档中的 `hat`），`1 = no_helmet`（未戴安全帽的人，等价于 `person`）。`no_helmet` 的框数约为 `helmet` 的 10 倍，存在明显类别不均衡，因此除总体指标外还报告了分类别指标。

YOLO 训练使用框架内置的数据增强（Mosaic、HSV、翻转等）；本实验没有对数据增强参数单独调参。

## 3. 模型与训练配置

| 项目 | 设置 |
| --- | --- |
| 模型 | YOLOv8n，约 3.0M 参数、8.2 GFLOPs |
| 预训练 | 官方 COCO `yolov8n.pt` 微调 |
| 输入尺寸 | 640 × 640 |
| batch size | 8 |
| epochs | 50 |
| 优化器 | `optimizer=auto`，实际选择 AdamW(lr=0.001667, momentum=0.9) |
| 学习率与衰减 | lrf=0.01；warmup_epochs=3.0 |
| weight decay | 0.0005 |
| 随机种子 | 42，deterministic=true |
| early stopping | patience=15（本次训练未触发早停） |
| AMP / cache | AMP=true，cache=false |

参数选择依据是 YOLOv8 默认设置、参考仓库的轻量模型路线、头盔小目标特点、显存限制和可复现性，是一组初始基线。模型选择、早停和 best 权重均基于验证集；**测试集没有参与参数选择或权重选择**。

权重选择规则为验证集 fitness：

```text
fitness = 0.1 × mAP@0.5 + 0.9 × mAP@0.5:0.95
```

训练保存 `best.pt`（验证集 fitness 最高）和 `last.pt`（最后 epoch）。本次训练完整运行 50 个 epoch，fitness 最高出现在第 50 个 epoch（0.664642），因此最终使用 `best.pt`；最终验证集指标为：

| 划分 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: |
| val（epoch 50） | 0.8943 | 0.8810 | 0.9393 | 0.6341 |

训练总耗时 **7151.01 秒（约 1.99 小时）**。训练曲线如下：

![训练 loss 与验证指标曲线](../algorithms/yolo/results/final/training_results.png)

从曲线看，50 个 epoch 结束时 mAP 仍有小幅上升趋势，后续可通过延长训练、尝试更大模型或进一步调整增强策略继续提升。

## 4. 测试集评估

最终使用 `best.pt` 在团队 `test` 划分上做了一次正式评估。评估设置：`conf=0.001`、NMS `iou=0.7`、`imgsz=640`、`batch=8`；Precision / Recall / F1 取最大 F1 点，mAP 由验证器按标准 PR 曲线积分计算。

| 类别 | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 全部 | 0.9062 | 0.8721 | 0.8889 | 0.9381 | 0.6314 |
| helmet | 0.9250 | 0.8920 | 0.9082 | 0.9433 | 0.7385 |
| no_helmet | 0.8874 | 0.8523 | 0.8695 | 0.9329 | 0.5243 |

目标检测没有单一的“分类准确率”定义，本报告以 **mAP@0.5 作为准确率类指标**（0.9381），同时给出更严格的 mAP@0.5:0.95。`no_helmet` 的 mAP@0.5:0.95 低于 `helmet`，说明在更严格的定位/分类要求下，无安全帽头部仍是主要难点。

模型大小 **5.94 MB**；本次实验环境下 batch=8、imgsz=640 时平均推理耗时 **7.17 ms/张**（前处理 0.27 ms、推理 5.69 ms、后处理 1.21 ms），约 **139.5 FPS**。推理速度会随硬件和运行设置变化。

![测试集 Precision-Recall 曲线](../algorithms/yolo/results/final/test_PR_curve.png)

![测试集混淆矩阵](../algorithms/yolo/results/final/test_confusion_matrix.png)

## 5. 检测可视化

以下为测试集上的正常检测示例（蓝色框为 Ultralytics 绘制的预测框，标签为类别与置信度）：

![测试集检测示例 1](../algorithms/yolo/results/final/visualizations/000253.jpg)

![测试集检测示例 2](../algorithms/yolo/results/final/visualizations/000983.jpg)

更多测试集正常示例保存在 `algorithms/yolo/results/final/visualizations/`。

## 6. 失败案例分析

失败分析使用部署阈值 `conf=0.25`、NMS `iou=0.5`、匹配 `iou=0.5`，与正式 mAP 评估的阈值不同。该阈值下测试集匹配统计为 TP=12403、FP=2064、FN=1520，Precision=0.8573、Recall=0.8908、F1=0.8738。下表列出自动筛选并人工复核的失败案例（图像中绿色=GT、红色=预测、黄色 MISS=漏检、品红 FP=误检）：

| 类型 | 图片 | TP / FP / FN | 失败现象 |
| --- | --- | --- | --- |
| 漏检 | `failure_cases/missed_detection/PartA_01643.jpg` | 9 / 3 / 5 | 教室后排多个小头部漏检，含 4 个小目标漏检 |
| 漏检 | `failure_cases/missed_detection/part2_002051.jpg` | 3 / 7 / 5 | 施工场景人物相互遮挡、姿态复杂，同时存在漏检和误检 |
| 小目标 | `failure_cases/small_objects/000795.jpg` | 4 / 5 / 3 | 远景施工人员头部占比很小，漏检 3 个小目标 |
| 小目标 | `failure_cases/small_objects/PartA_00189.jpg` | 1 / 3 / 3 | 楼道远景小目标漏检 3 个，同时存在误检 |
| 遮挡 / 密集 | `failure_cases/occlusion_dense/PartB_01162.jpg` | 21 / 2 / 2 | 教室人群密集、头部重叠，少量遮挡头部漏检 |
| 遮挡 / 密集 | `failure_cases/occlusion_dense/PartB_02006.jpg` | 25 / 0 / 1 | 密集人群场景整体检测较好，仍有 1 个遮挡头部漏检 |
| 误检 | `failure_cases/false_positives/001306.jpg` | 3 / 1 / 1 | 头部佩戴普通帽饰/形态不确定区域被误检为 `no_helmet` |
| 误检 | `failure_cases/false_positives/000442.jpg` | 1 / 1 / 1 | 戴普通帽子的头部被误判为 `no_helmet` |

代表性失败案例：

![漏检案例](../algorithms/yolo/results/final/failure_cases/missed_detection/PartA_01643.jpg)

![小目标漏检案例](../algorithms/yolo/results/final/failure_cases/small_objects/000795.jpg)

![遮挡/密集场景案例](../algorithms/yolo/results/final/failure_cases/occlusion_dense/PartB_01162.jpg)

![误检案例](../algorithms/yolo/results/final/failure_cases/false_positives/001306.jpg)

分析：

- 小目标和远景头部的漏检最明显；脚本中“小目标”按漏检 GT 框面积占图像面积小于 0.2% 统计，部署阈值下共有 1296 个此类漏检框；
- 人群密集或头部相互遮挡时，NMS 和特征分辨率会影响相邻头部的区分；
- 普通帽子、头饰或未被标注的头部容易被误判为 `no_helmet`；
- 这些问题可通过提高输入分辨率、增加小目标/遮挡样本、延长训练或改用更大模型进一步改善。

## 7. 与 RT-DETR 的统一评估口径

算法二为 RT-DETR。为保证对比公平，两种算法应统一：

- 同一份清洗后数据和同一个 `data/splits/` 划分；
- 同一类别映射（0=helmet，1=no_helmet）；
- 同一测试集 `data/splits/test.txt`；
- 统一置信度阈值、NMS IoU 阈值和指标定义（本算法正式 mAP 评估为 `conf=0.001`、`iou=0.7`，P/R/F1 取最大 F1 点）；
- 统一推理速度的测量方式（batch、输入尺寸、是否包含前后处理、硬件环境）；
- 测试集均不参与训练和调参。

RT-DETR 的具体结果由算法二负责人补充后，与本算法结果合并对比。

## 8. 个人贡献与心得体会

个人贡献：

- 负责算法一 YOLO 的环境配置、数据接入与校验；
- 完成训练、评估、推理和可视化代码，完成模型训练、测试集评估与失败案例分析；
- 提供后端可调用的检测接口和可复现的训练/评估命令。

心得体会：

- 数据去重和统一划分是结果可信的前提，原始官方划分中的重复图片如果不处理会造成数据泄漏；
- 目标检测的 mAP、Precision、Recall、F1 并不是同一个概念，P/R/F1 还会随置信度阈值变化，报告中必须写明口径；
- 小目标、遮挡和类别不均衡是安全帽检测的主要难点；
- 在有限显存下，输入尺寸、batch、模型规模和训练时间之间需要权衡，先建立可复现的基线再逐步改进更可靠。

## 9. 复现说明

依赖安装：`pip install -r algorithms/yolo/requirements.txt`；数据准备：本地 `data/processed/`（不入库），划分文件见 `data/splits/`。

```powershell
# 训练（配置见 algorithms/yolo/configs/yolov8n_shwd.yaml）
python algorithms/yolo/train.py --config algorithms/yolo/configs/yolov8n_shwd.yaml

# 最终测试集评估
python algorithms/yolo/evaluate.py --weights algorithms/yolo/weights/best.pt --split test --conf 0.001 --iou 0.7

# 测试集可视化与失败案例
python algorithms/yolo/visualize.py --weights algorithms/yolo/weights/best.pt --split test --conf 0.25 --iou 0.5 --out-dir algorithms/yolo/results/final
```

最终权重 `algorithms/yolo/weights/best.pt` 不提交到 Git；测试集指标、训练曲线、测试集曲线、可视化与失败案例保存在 `algorithms/yolo/results/final/`。完整指标见 `algorithms/yolo/results/final/metrics_test.json`。
