# 算法一：YOLO 安全帽检测

## 实现方案

- 模型：Ultralytics **YOLOv8n**，基于 COCO 预训练权重 `yolov8n.pt` 微调（报告中需写明）；不直接使用 SHWD 仓库的官方安全帽权重；
- 数据：SHWD 清洗后的 YOLO 格式数据，位于本地 `data/processed/`（不入库）；
- 划分：团队统一划分 `data/splits/{train,val,test}.txt`，test 只做最终评估；
- 类别：`0 = helmet`（戴安全帽，≡ `hat`），`1 = no_helmet`（未戴安全帽，≡ `person`）。

## 目录结构

```
algorithms/yolo/
├── common.py
├── train.py
├── evaluate.py
├── infer.py
├── configs/
│   └── yolov8n_shwd.yaml
├── requirements.txt
├── weights/       # 权重不入库，仅保留 .gitkeep；best.pt 供后端使用
└── results/       # 训练/评估/推理结果（不入库）
```

## 环境

- Python 3.11；
- PyTorch / torchvision（按所在机器选择匹配的 CUDA 版本）；
- `pip install -r algorithms/yolo/requirements.txt`。

依赖版本见 `requirements.txt`。本实现使用 PyTorch，不沿用参考仓库的 MXNet/GluonCV 路线，报告中需说明原因与差异。

## 数据准备

本地需有清洗后的数据集 `data/processed/`（不入库），结构如下：

```
data/processed/
├── images/{train,val,test}/
├── labels/{train,val,test}/
├── data.yaml
├── split.json
├── stats/
└── vis/
```

`data/processed/data.yaml` 中应包含 `train/val/test` 和 `names`（当前为 `helmet` / `no_helmet`）。训练脚本会自动把相对路径解析到仓库根目录。

## 训练

默认配置在 `configs/yolov8n_shwd.yaml`（YOLOv8n、640 输入、batch 8、50 epochs、seed 42）。

```powershell
python algorithms/yolo/train.py --config algorithms/yolo/configs/yolov8n_shwd.yaml
```

先做小规模 smoke test（1 epoch、5% 数据、320 输入）：

```powershell
python algorithms/yolo/train.py --smoke
```

如果 `algorithms/yolo/weights/yolov8n.pt` 不存在，脚本会自动下载官方预训练权重。训练结果默认保存在 `algorithms/yolo/results/runs/` 下，包含 `weights/best.pt`、`weights/last.pt`、`training_meta.json` 和 Ultralytics 自动生成的曲线/日志。

## 评估

```powershell
python algorithms/yolo/evaluate.py --weights algorithms/yolo/results/runs/yolov8n_shwd/weights/best.pt --split test
```

输出 `mAP@0.5`、`mAP@0.5:0.95`、Precision、Recall、F1、推理时间、FPS、模型大小和每类指标，并写入 `metrics.json`。`test` 只用于最终评估。

评估默认使用 `conf=0.001`、`iou=0.7`，与标准验证口径一致；Precision / Recall / F1 取最大 F1 点。部署推理仍使用 `conf=0.25`、`iou=0.5`。如团队统一采用其他阈值，可在评估时通过参数覆盖。

## 推理接口

供系统后端调用：

```python
from algorithms.yolo.infer import HelmetDetector, detect

detector = HelmetDetector(weights="algorithms/yolo/weights/best.pt")
detections = detector.detect("test.jpg")
# [{"bbox": [x1, y1, x2, y2], "label": "helmet", "score": 0.93}, ...]

# 或便捷函数（按参数缓存模型）
detections = detect("test.jpg", weights="algorithms/yolo/weights/best.pt")
```

命令行单图推理：

```powershell
python algorithms/yolo/infer.py --weights algorithms/yolo/weights/best.pt --source test.jpg
```

输出 `bbox` 为原图像素坐标，`label` 为 `helmet` 或 `no_helmet`，`score` 为置信度；默认 `conf=0.25`、`iou=0.5`、`imgsz=640`。

## 最终结果

最终权重保存在本地 `algorithms/yolo/weights/best.pt`（不入库）。测试集指标、训练曲线、测试集曲线、正常检测示例和失败案例保存在 `algorithms/yolo/results/final/`；完整算法说明和评估结论见 `docs/yolo_section.md`。

## 可视化与失败案例

最终模型确定后，在 `test` 划分上运行：

```powershell
python algorithms/yolo/visualize.py --weights algorithms/yolo/results/runs/yolov8n_shwd/weights/best.pt --split test --out-dir algorithms/yolo/results/final
```

输出包括：

- `visualizations/`：正常检测结果示例；
- `failure_cases/<类别>/`：漏检、小目标漏检、遮挡/密集、误检案例；
- `analysis_summary.json`：统计汇总和所选案例；
- `per_image_metrics.csv`：逐图 TP/FP/FN 等统计。

`visualize.py` 中的 `conf`、`iou` 应与最终 `evaluate.py` 评估保持一致；该脚本统计的 TP/FP/FN 是固定阈值下的匹配统计，mAP 仍以 `evaluate.py` 的 `metrics.json` 为准。

## 约束

- 不使用官方预训练模型指标冒充自己的结果；
- 使用预训练权重时须在报告中写明"基于预训练权重微调"；
- 测试集不参与调参；
- 不提交数据集、权重、视频等大文件到 Git。
