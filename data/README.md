# 数据说明

## 数据来源与类别

| 项目 | 说明 |
| --- | --- |
| 数据集 | Safety-Helmet-Wearing-Dataset（SHWD） |
| 原始格式 | PASCAL VOC XML + JPG |
| 原始规模 | 7581 张图 / 7581 份标注（本地 `data/raw/VOC2028`） |
| 清洗后规模 | 7544 张图 / 94,048 个标注框（本地 `data/processed/`） |
| 类别映射 | 0 = `helmet`（已戴安全帽，≡ 交接文档的 `hat`）；1 = `no_helmet`（未戴安全帽，≡ 交接文档的 `person`） |

> `no_helmet`/`person` 的语义是“未佩戴安全帽的人”，不是通用人体类。当前 `data/processed/data.yaml` 使用 `helmet` / `no_helmet` 这两个名称，数值 ID 不变。

## 目录约定

```
data/
├── raw/            # 原始数据（不入库）
│   └── VOC2028/
│       ├── Annotations/
│       ├── ImageSets/
│       └── JPEGImages/
├── processed/      # 清洗后的 YOLO 格式数据（不入库）
│   ├── images/{train,val,test}/
│   ├── labels/{train,val,test}/
│   ├── data.yaml
│   ├── split.json
│   ├── stats/
│   └── vis/
├── splits/         # 团队统一划分（入库，文本文件）
│   ├── train.txt
│   ├── val.txt
│   └── test.txt
└── scripts/        # 清洗/转换/划分脚本
```

`data/raw/` 和 `data/processed/` 已加入 `.gitignore`，请勿提交图片、标注、压缩包或完整数据集。

## 统一划分（已固定）

- 数据版本：数据组清洗后的 7544 张图片、94,048 个标注框；
- 划分比例：`0.7 : 0.15 : 0.15`，seed=42 → **train 5280 / val 1131 / test 1133**；
- 划分文件：`data/splits/train.txt`、`val.txt`、`test.txt`，每行一个图片文件名 stem（不含扩展名），由数据组 `split.json` 导出；
- 图片和标签目录：`data/processed/images|labels/{train,val,test}/`；
- 两个算法（YOLO、RT-DETR）共用这套划分，**test 只用于最终评估**。

原始 `ImageSets/Main` 划分（train 5457 / val 607 / test 1517）没有采用：原始数据有 37 组 MD5 重复图片，其中 16 组跨 train/val/test，直接使用会导致数据泄漏。清洗后的划分没有重复图片，划分之间无重叠。

## 数据检查结果（已完成）

- [x] 7544 张图片全部可读、无损坏
- [x] 图片与标签一一对应，无缺失、无多余
- [x] 三个划分之间无重叠，无 MD5 重复
- [x] 标注文件格式合法，共 94,048 个框，与 `stats.json` 一致
- [x] 类别分布：0 = helmet（8,461 框），1 = no_helmet（85,587 框）
- [ ] 数据组 `prepare_dataset.py` 尚未提供（报告复现需要）
