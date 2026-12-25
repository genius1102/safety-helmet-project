# YOLO 最终评估结果

## 模型

- 模型：YOLOv8n，基于官方 COCO 预训练权重微调；
- 最终权重：`algorithms/yolo/weights/best.pt`（权重不入库）；
- 权重大小：6,230,122 字节（约 5.94 MB）；
- 权重 SHA256：`58d14a4b82cd14f825f2ea3d863fea053e05f6a85119e911c7dc7b09c24ca389`；
- 选择方式：验证集 fitness 最高（`0.1*mAP@0.5 + 0.9*mAP@0.5:0.95`）；
- 最好 epoch：50 / 50；
- 训练时间：7151.01 秒（约 1.99 小时）。

## 测试集指标

评估设置：`split=test`、`imgsz=640`、`batch=8`、`conf=0.001`、NMS `iou=0.7`，P/R/F1 取最大 F1 点。测试集为 1133 张图片、13,923 个标注框，只用于最终评估。

| 指标 | 全部 | helmet | no_helmet |
| --- | ---: | ---: | ---: |
| Precision | 0.9062 | 0.9250 | 0.8874 |
| Recall | 0.8721 | 0.8920 | 0.8523 |
| F1 | 0.8889 | 0.9082 | 0.8695 |
| mAP@0.5 | 0.9381 | 0.9433 | 0.9329 |
| mAP@0.5:0.95 | 0.6314 | 0.7385 | 0.5243 |

目标检测中通常以 mAP 作为准确率类指标；上表 mAP@0.5 为 0.9381。

推理信息：模型大小 5.94 MB；平均 7.17 ms/张（前处理 0.27 ms、推理 5.69 ms、后处理 1.21 ms），约 139.5 FPS（本次实验环境下、batch=8、imgsz=640；速度随硬件变化）。

## 失败案例与可视化

- `visualizations/`：6 张正常检测示例；
- `failure_cases/`：8 张失败案例，包含漏检、小目标漏检、遮挡/密集和误检；
- 失败案例分析阈值：`conf=0.25`、NMS `iou=0.5`、匹配 `iou=0.5`；
- 固定阈值下的匹配统计：TP=12403、FP=2064、FN=1520，Precision=0.8573、Recall=0.8908、F1=0.8738。该统计用于错误分析，不等同于上表的 mAP 评估口径。

## 文件说明

| 文件 | 内容 |
| --- | --- |
| `metrics_test.json` | 测试集评估指标（仓库相对路径，无本机路径信息） |
| `training_history.csv` | 每个 epoch 的训练/验证指标 |
| `training_results.png` | 训练 loss 和验证指标曲线 |
| `test_PR_curve.png` | 测试集 PR 曲线 |
| `test_F1_curve.png` / `test_P_curve.png` / `test_R_curve.png` | 测试集 F1/P/R 曲线 |
| `test_confusion_matrix.png` / `test_confusion_matrix_normalized.png` | 测试集混淆矩阵 |
| `visualizations/` | 正常检测可视化 |
| `failure_cases/` | 漏检、小目标、遮挡/密集、误检失败案例 |
| `analysis_summary.json` | 可视化/失败案例分析汇总 |
| `per_image_metrics.csv` | 逐图 TP/FP/FN 统计 |

完整算法说明见 `docs/yolo_section.md`。
