# Safety-Helmet-Wearing-Dataset 数据集说明（清洗后）

## 1. 基本信息

| 项目         | 内容                                                         |
| ------------ | ------------------------------------------------------------ |
| 数据集名称   | Safety-Helmet-Wearing-Dataset                                |
| 来源         | https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset |
| 任务         | 安全帽佩戴检测（目标检测）                                   |
| 原始标注格式 | PASCAL VOC XML                                               |
| 转换后格式   | YOLO txt                                                     |
| 用途         | 本项目唯一数据集，用于训练/验证/测试                         |

## 2. 原始目录结构

```
VOC2028/
├── Annotations/     # VOC 格式 XML 标注
├── ImageSets/       # 划分列表
└── JPEGImages/      # 原始图像 .jpg
```

## 3. 类别定义

| YOLO ID | 原始标注名 | 含义                                   |
| ------- | ---------- | -------------------------------------- |
| 0       | hat        | 已戴安全帽                             |
| 1       | person     | 未戴安全帽的人（注意：不是通用人体类） |

## 4. 清洗与转换要点（对应 `prepare_dataset.py`）

- 配对检查：只处理 `Annotations` 与 `JPEGImages` 同名配对
- 损坏检测：`Image.verify()` 过滤损坏图
- MD5 去重：重复图只保留首张
- 标注解析：读取 `size/width/height` 与 `object/bndbox`
- 越界裁剪：坐标裁剪到 `[0,w]`、`[0,h]`
- 无效框丢弃：`x2<=x1` 或 `y2<=y1`
- 极小框过滤：`MIN_BOX_SIDE=4` 且 `MIN_BOX_AREA_NORM=0.0005`
- 类别映射：`hat→0`，`person→1`
- VOC → YOLO 归一化：
  - `cx=(x1+x2)/2/w`，`cy=(y1+y2)/2/h`
  - `bw=(x2-x1)/w`，`bh=(y2-y1)/h`
- 划分：`SPLIT_RATIO=(0.7,0.15,0.15)`，`SEED=42`
- 不做训练期增强：由 YOLO 内置处理
- 输出：`dataset/images|labels/{train,val,test}`、`data.yaml`、`split.json`、`stats/`、`vis/`

```yaml
names:
  0: helmet
  1: no_helmet
```

## 5. 数据统计（stats/stats.json 实际输出）

| 统计项                         | 数值                                                         |
| ------------------------------ | ------------------------------------------------------------ |
| xml_total                      | 7,581                                                        |
| img_total                      | 7,581                                                        |
| orphan_ann                     | 0                                                            |
| orphan_img                     | 0                                                            |
| valid_images                   | 7,544                                                        |
| valid_boxes                    | 94,048                                                       |
| tiny_box                       | 26,236                                                       |
| duplicate                      | 37                                                           |
| class_hat（过滤前原始统计）    | 9,003                                                        |
| class_person（过滤前原始统计） | 111,281                                                      |
| split_train                    | 5,280                                                        |
| split_val                      | 1,131                                                        |
| split_test                     | 1,133                                                        |
| boxes_per_img_avg              | 12.47                                                        |
| resolution_top10               | 1200×800(120)、800×533(102)、500×333(99)、600×400(99)、800×600(53)、600×450(53)、500×375(52)、1280×720(51)、900×600(39)、400×300(38) |

> `class_hat/person` 为极小框过滤前的原始类别计数；`valid_boxes=94,048` 为过滤后有效框总数，口径不同。

## 6. 已知问题

1. `person` 类语义是“未戴帽的人”，不可当通用人体类使用
2. `hat` 是小目标，`person` 是大人体框，评估需分类别看
3. 类别不均衡（过滤前 hat 9,003 vs person 111,281），训练需加权/过采样
4. 场景有限，跨场景泛化需说明
5. 标注质量需抽样可视化复核（`dataset/vis/`）

## 7. 交付物

```
dataset/
├── images/      # 原图，按 train/val/test 分好
├── labels/      # 对应的 YOLO txt，按 train/val/test 分好
├── vis/         # 抽样画框的可视化复核图
├── stats/       # stats.json 和 stats.csv（EDA 统计结果）
├── split.json   # 记录哪些文件名分到了 train/val/test
└── data.yaml    # YOLO 训练配置文件（names/path 等）
```

- 清洗后数据集：`dataset/images|labels/{train,val,test}`
- 配置文件：`dataset/data.yaml`
- 划分文件：`dataset/split.json`
- 统计结果：`dataset/stats/stats.json`、`stats.csv`
- 可视化复核：`dataset/vis/`
- 清洗脚本：`prepare_dataset.py`
- 本说明文档
