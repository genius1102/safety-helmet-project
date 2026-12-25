# 数据划分

团队统一的 train/val/test 划分，YOLO 与 RT-DETR 共用。

| 文件 | 图片数 | 比例 |
| --- | --- | --- |
| `train.txt` | 5280 | 70% |
| `val.txt` | 1131 | 15% |
| `test.txt` | 1133 | 15% |

- 数据版本：清洗后的 7544 张图片；
- 随机种子：42；
- 每行一个图片文件名 stem（不含扩展名），对应本地 `data/processed/images/<split>/<stem>.jpg` 和 `data/processed/labels/<split>/<stem>.txt`；
- 由数据组 `split.json` 导出；
- 三个文件互不重叠，`test.txt` 只用于最终评估。
