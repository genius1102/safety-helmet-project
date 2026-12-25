#!/usr/bin/env python
"""生成 YOLO 检测可视化和失败案例。

默认应在最终模型确定后用于 test 划分；开发阶段可用 val 划分和 smoke 权重验证脚本。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import ROOT, resolve_model_path, resolve_path, write_json  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 YOLO 检测可视化和失败案例")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--small-area-ratio", type=float, default=0.002)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out-dir", default="algorithms/yolo/results/final")
    parser.add_argument("--good-num", type=int, default=6)
    parser.add_argument("--case-num", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 张，调试用")
    return parser.parse_args()


def box_iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def load_gt(label_path: Path, width: int, height: int) -> np.ndarray:
    if not label_path.is_file():
        return np.zeros((0, 5), dtype=float)
    rows = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = map(float, parts[1:])
        x1 = max(0.0, (cx - bw / 2) * width)
        y1 = max(0.0, (cy - bh / 2) * height)
        x2 = min(float(width), (cx + bw / 2) * width)
        y2 = min(float(height), (cy + bh / 2) * height)
        if x2 > x1 and y2 > y1:
            rows.append([cls_id, x1, y1, x2, y2])
    return np.array(rows, dtype=float).reshape(-1, 5)


def match_boxes(
    gt: np.ndarray, pred: np.ndarray, iou_thr: float
) -> tuple[set[int], set[int]]:
    """按类别做贪心 IoU 匹配。pred 列为 [class, x1, y1, x2, y2, score]。"""
    matched_gt: set[int] = set()
    matched_pred: set[int] = set()
    if len(gt) == 0 or len(pred) == 0:
        return matched_gt, matched_pred

    gt_cls = gt[:, 0].astype(int)
    pred_cls = pred[:, 0].astype(int)
    for cls_id in sorted(set(gt_cls) & set(pred_cls)):
        gi = np.where(gt_cls == cls_id)[0]
        pi = np.where(pred_cls == cls_id)[0]
        ious = box_iou_matrix(gt[gi, 1:5], pred[pi, 1:5])
        pairs = [
            (float(ious[i, j]), int(gi[i]), int(pi[j]))
            for i in range(len(gi))
            for j in range(len(pi))
            if ious[i, j] >= iou_thr
        ]
        pairs.sort(reverse=True)
        used_gi: set[int] = set()
        used_pi: set[int] = set()
        for _, g, p in pairs:
            if g in used_gi or p in used_pi:
                continue
            used_gi.add(g)
            used_pi.add(p)
            matched_gt.add(g)
            matched_pred.add(p)
    return matched_gt, matched_pred


def _gt_overlap_pairs(gt: np.ndarray) -> int:
    if len(gt) < 2:
        return 0
    ious = box_iou_matrix(gt[:, 1:5], gt[:, 1:5])
    iu = np.triu_indices(len(gt), k=1)
    return int((ious[iu] > 0.2).sum())


def _text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int],
    scale: float,
    thickness: int,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (0, 0, 0),
        thickness + 3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_predictions(
    image: np.ndarray,
    pred: np.ndarray,
    names: dict[int, str],
) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    scale = max(0.42, min(0.9, w / 1900))
    thickness = max(1, round(scale * 2))
    class_colors = {0: (0, 200, 0), 1: (0, 0, 255)}
    for row in sorted(pred.tolist(), key=lambda r: (r[2] - r[1]) * (r[3] - r[2])):
        cls_id = int(row[0])
        x1, y1, x2, y2 = [int(round(v)) for v in row[1:5]]
        score = float(row[5])
        color = class_colors.get(cls_id, (255, 128, 0))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        label = f"{names.get(cls_id, cls_id)} {score:.2f}"
        _text(canvas, label, (x1, max(14, y1 - 5)), color, scale, thickness)
    return canvas


def draw_failure(
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    matched_gt: set[int],
    matched_pred: set[int],
    names: dict[int, str],
    header: str,
) -> np.ndarray:
    canvas = image.copy()
    h, w = canvas.shape[:2]
    scale = max(0.42, min(0.9, w / 1900))
    thickness = max(1, round(scale * 2))
    thick = thickness + 1

    # 所有真值框：绿色细框；所有预测框：红色细框。
    for row in gt.tolist():
        x1, y1, x2, y2 = [int(round(v)) for v in row[1:5]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 200, 0), thickness)
    for row in pred.tolist():
        x1, y1, x2, y2 = [int(round(v)) for v in row[1:5]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 0, 255), thickness)

    # 漏检的真值框：黄色粗框 + MISS；误检的预测框：品红色粗框 + FP。
    for idx, row in enumerate(gt.tolist()):
        if idx in matched_gt:
            continue
        cls_id = int(row[0])
        x1, y1, x2, y2 = [int(round(v)) for v in row[1:5]]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), thick)
        _text(
            canvas,
            f"MISS {names.get(cls_id, cls_id)}",
            (x1, max(14, y1 - 5)),
            (0, 255, 255),
            scale,
            thick,
        )
    for idx, row in enumerate(pred.tolist()):
        if idx in matched_pred:
            continue
        cls_id = int(row[0])
        x1, y1, x2, y2 = [int(round(v)) for v in row[1:5]]
        score = float(row[5])
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (255, 0, 255), thick)
        _text(
            canvas,
            f"FP {names.get(cls_id, cls_id)} {score:.2f}",
            (x1, max(14, y1 - 5)),
            (255, 0, 255),
            scale,
            thick,
        )

    _text(canvas, header, (10, 28), (255, 255, 255), max(0.55, scale), max(2, thickness))
    return canvas


def main() -> None:
    args = parse_args()
    weights_path = resolve_model_path(args.weights)
    if not weights_path.is_file():
        raise SystemExit(f"权重文件不存在: {weights_path}")
    if args.split == "test":
        print("注意：正在使用 test 划分；失败案例分析应在最终评估之后进行，不能用于调参。")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    names = {int(k): str(v) for k, v in model.names.items()}
    split_file = ROOT / "data" / "splits" / f"{args.split}.txt"
    stems = [s.strip() for s in split_file.read_text(encoding="utf-8").splitlines() if s.strip()]
    if args.limit > 0:
        stems = stems[: args.limit]

    out_dir = resolve_path(args.out_dir)
    vis_dir = out_dir / "visualizations"
    fail_root = out_dir / "failure_cases"
    vis_dir.mkdir(parents=True, exist_ok=True)
    fail_root.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    totals = {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0}
    per_class = {c: {"gt": 0, "pred": 0, "tp": 0, "fp": 0, "fn": 0} for c in names}
    small_missed_total = 0
    total_overlap_pairs = 0

    for i, stem in enumerate(stems, 1):
        image_path = ROOT / "data" / "processed" / "images" / args.split / f"{stem}.jpg"
        label_path = ROOT / "data" / "processed" / "labels" / args.split / f"{stem}.txt"
        if not image_path.is_file():
            continue
        result = model.predict(
            source=str(image_path),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        height, width = result.orig_shape
        gt = load_gt(label_path, width, height)
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            pred = np.zeros((0, 6), dtype=float)
        else:
            pred = np.column_stack(
                (
                    boxes.cls.detach().cpu().numpy(),
                    boxes.xyxy.detach().cpu().numpy(),
                    boxes.conf.detach().cpu().numpy(),
                )
            ).astype(float)

        matched_gt, matched_pred = match_boxes(gt, pred, args.match_iou)
        tp = len(matched_gt)
        fp = len(pred) - len(matched_pred)
        fn = len(gt) - len(matched_gt)

        gt_cls = gt[:, 0].astype(int) if len(gt) else np.array([], dtype=int)
        pred_cls = pred[:, 0].astype(int) if len(pred) else np.array([], dtype=int)
        matched_gt_cls = [int(gt[i, 0]) for i in matched_gt]
        matched_pred_cls = [int(pred[i, 0]) for i in matched_pred]

        small_missed = 0
        area_threshold = args.small_area_ratio * width * height
        for idx in range(len(gt)):
            if idx in matched_gt:
                continue
            area = (gt[idx, 3] - gt[idx, 1]) * (gt[idx, 4] - gt[idx, 2])
            if area < area_threshold:
                small_missed += 1
        overlap_pairs = _gt_overlap_pairs(gt)

        fp_scores = [float(pred[i, 5]) for i in range(len(pred)) if i not in matched_pred]
        max_fp_conf = max(fp_scores) if fp_scores else 0.0

        total_gt_c, total_pred_c = len(gt), len(pred)
        totals["gt"] += total_gt_c
        totals["pred"] += total_pred_c
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        small_missed_total += small_missed
        total_overlap_pairs += overlap_pairs
        for cls_id, stats in per_class.items():
            stats["gt"] += int((gt_cls == cls_id).sum())
            stats["pred"] += int((pred_cls == cls_id).sum())
            stats["tp"] += sum(1 for c in matched_gt_cls if c == cls_id)
            stats["fp"] += int(((pred_cls == cls_id).sum()) - sum(1 for c in matched_pred_cls if c == cls_id))
            stats["fn"] += int(((gt_cls == cls_id).sum()) - sum(1 for c in matched_gt_cls if c == cls_id))

        records.append(
            {
                "stem": stem,
                "image_path": image_path,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "gt_count": total_gt_c,
                "pred_count": total_pred_c,
                "small_missed": small_missed,
                "overlap_pairs": overlap_pairs,
                "max_fp_conf": max_fp_conf,
                "gt": gt,
                "pred": pred,
                "matched_gt": matched_gt,
                "matched_pred": matched_pred,
            }
        )
        if i % 50 == 0 or i == len(stems):
            print(f"已分析 {i}/{len(stems)} 张")

    # 正常检测示例：优先选择没有误检和漏检、目标数量适中的图片。
    normal = [
        r
        for r in records
        if r["fp"] == 0 and r["fn"] == 0 and 1 <= r["tp"] <= 10
    ]
    normal.sort(key=lambda r: (abs(r["tp"] - 4), -r["tp"]))
    if len(normal) < args.good_num:
        normal = [r for r in records if r["fp"] == 0 and r["fn"] == 0 and r["tp"] > 0]
        normal.sort(key=lambda r: r["tp"], reverse=True)
    if len(normal) < args.good_num:
        used = {r["stem"] for r in normal}
        extra = sorted(
            [r for r in records if r["stem"] not in used],
            key=lambda r: (r["tp"] - r["fp"] - r["fn"], r["tp"]),
            reverse=True,
        )
        normal.extend(extra[: args.good_num - len(normal)])
    normal = normal[: args.good_num]

    selected: list[dict[str, Any]] = []
    used: set[str] = set()
    categories: list[tuple[str, list[dict[str, Any]], str]] = [
        (
            "missed_detection",
            [r for r in records if r["fn"] > 0 and r["gt_count"] <= 15],
            "fn",
        ),
        (
            "small_objects",
            [r for r in records if r["small_missed"] > 0 and r["gt_count"] <= 15],
            "small_missed",
        ),
        (
            "occlusion_dense",
            [
                r
                for r in records
                if r["fn"] > 0 and r["overlap_pairs"] > 0 and r["gt_count"] <= 30
            ],
            "overlap_pairs",
        ),
        (
            "false_positives",
            [r for r in records if r["fp"] > 0 and r["fp"] <= 5],
            "max_fp_conf",
        ),
    ]
    # 如果某个类别在限制条件内没有候选，则放宽到该类别全部记录。
    all_by_category = {
        "missed_detection": [r for r in records if r["fn"] > 0],
        "small_objects": [r for r in records if r["small_missed"] > 0],
        "occlusion_dense": [
            r for r in records if r["fn"] > 0 and r["overlap_pairs"] > 0
        ],
        "false_positives": [r for r in records if r["fp"] > 0],
    }
    categories = [
        (category, candidates or all_by_category[category], key)
        for category, candidates, key in categories
    ]
    for category, candidates, key in categories:
        ordered = sorted(candidates, key=lambda r: (r[key], r["fn"], r["fp"]), reverse=True)
        chosen = 0
        for r in ordered:
            if r["stem"] in used:
                continue
            (fail_root / category).mkdir(parents=True, exist_ok=True)
            image = cv2.imread(str(r["image_path"]))
            if image is None:
                continue
            header = (
                f"{r['stem']} | TP={r['tp']} FP={r['fp']} FN={r['fn']} "
                f"small_missed={r['small_missed']} overlap={r['overlap_pairs']}"
            )
            canvas = draw_failure(
                image,
                r["gt"],
                r["pred"],
                r["matched_gt"],
                r["matched_pred"],
                names,
                header,
            )
            out_path = fail_root / category / f"{r['stem']}.jpg"
            cv2.imwrite(str(out_path), canvas, [cv2.IMWRITE_JPEG_QUALITY, 95])
            selected.append(
                {
                    "category": category,
                    "stem": r["stem"],
                    "image": str(out_path.relative_to(out_dir)),
                    "tp": r["tp"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                    "gt_count": r["gt_count"],
                    "pred_count": r["pred_count"],
                    "small_missed": r["small_missed"],
                    "overlap_pairs": r["overlap_pairs"],
                    "max_fp_conf": r["max_fp_conf"],
                }
            )
            used.add(r["stem"])
            chosen += 1
            if chosen >= args.case_num:
                break

    # 正常检测示例使用 Ultralytics 自带绘图。
    normal_summary = []
    for r in normal:
        result = model.predict(
            source=str(r["image_path"]),
            conf=args.conf,
            iou=args.iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )[0]
        plotted = result.plot()
        out_path = vis_dir / f"{r['stem']}.jpg"
        cv2.imwrite(str(out_path), plotted, [cv2.IMWRITE_JPEG_QUALITY, 95])
        normal_summary.append(
            {
                "stem": r["stem"],
                "image": str(out_path.relative_to(out_dir)),
                "tp": r["tp"],
                "fp": r["fp"],
                "fn": r["fn"],
            }
        )

    precision = totals["tp"] / max(totals["tp"] + totals["fp"], 1)
    recall = totals["tp"] / max(totals["tp"] + totals["fn"], 1)
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
    summary = {
        "weights": str(weights_path),
        "split": args.split,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "match_iou": args.match_iou,
        "small_area_ratio": args.small_area_ratio,
        "images_analyzed": len(records),
        "totals": {
            **totals,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "small_missed": small_missed_total,
            "gt_overlap_pairs": total_overlap_pairs,
        },
        "per_class": per_class,
        "selected_normal": normal_summary,
        "selected_failures": selected,
        "notes": {
            "colors": "GT=绿色, 预测=红色, MISS=黄色, FP=品红色；正常示例为 Ultralytics 绘图。",
            "metrics": "totals 为固定 conf/iou 下贪心 IoU 匹配统计，不等同于 AP/mAP，mAP 以 evaluate.py 为准。",
            "failure_categories": {
                "missed_detection": "漏检数量最多的图片；",
                "small_objects": "存在面积占比小于阈值的漏检目标；",
                "occlusion_dense": "真值框重叠较多且存在漏检；",
                "false_positives": "误检置信度较高。",
            },
        },
    }
    write_json(out_dir / "analysis_summary.json", summary)

    csv_path = out_dir / "per_image_metrics.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "stem",
                "gt_count",
                "pred_count",
                "tp",
                "fp",
                "fn",
                "small_missed",
                "overlap_pairs",
                "max_fp_conf",
            ],
        )
        writer.writeheader()
        for r in records:
            writer.writerow(
                {
                    "stem": r["stem"],
                    "gt_count": r["gt_count"],
                    "pred_count": r["pred_count"],
                    "tp": r["tp"],
                    "fp": r["fp"],
                    "fn": r["fn"],
                    "small_missed": r["small_missed"],
                    "overlap_pairs": r["overlap_pairs"],
                    "max_fp_conf": round(r["max_fp_conf"], 4),
                }
            )

    print("\n=== 可视化/失败案例统计 ===")
    print(f"分析图片: {len(records)}，GT: {totals['gt']}，预测: {totals['pred']}")
    print(f"TP={totals['tp']} FP={totals['fp']} FN={totals['fn']}")
    print(f"Precision={precision:.4f} Recall={recall:.4f} F1={f1:.4f}")
    print(f"正常示例: {len(normal_summary)} 张，失败案例: {len(selected)} 张")
    print(f"汇总文件: {out_dir / 'analysis_summary.json'}")
    print(f"逐图统计: {csv_path}")


if __name__ == "__main__":
    main()
