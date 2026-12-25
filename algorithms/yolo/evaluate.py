#!/usr/bin/env python
"""在团队统一划分上评估 YOLO 安全帽检测模型。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    ROOT,
    resolve_model_path,
    resolve_path,
    write_json,
)

DEFAULT_DATA = ROOT / "data" / "processed" / "data.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="评估 YOLO 安全帽检测模型")
    parser.add_argument("--weights", required=True, help="待评估的权重文件")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="数据集配置 yaml")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument(
        "--conf",
        type=float,
        default=0.001,
        help="评估时保留预测的置信度下限；默认 0.001 以计算完整 mAP/max-F1",
    )
    parser.add_argument("--iou", type=float, default=0.7, help="NMS IoU 阈值，默认 0.7")
    parser.add_argument("--project", default="algorithms/yolo/results/eval")
    parser.add_argument("--name", help="评估输出目录名")
    return parser.parse_args()


def f1_score(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def main() -> None:
    args = parse_args()
    weights_path = resolve_model_path(args.weights)
    if not weights_path.is_file():
        raise SystemExit(f"权重文件不存在: {weights_path}")
    data_path = resolve_path(args.data)
    if not data_path.is_file():
        raise SystemExit(f"数据配置不存在: {data_path}")

    project = resolve_path(args.project)
    name = args.name or f"{weights_path.stem}_{args.split}"
    if args.split == "test":
        print("注意：正在使用 test 划分；test 只应用于最终评估，不能用于调参。")

    from ultralytics import YOLO

    model = YOLO(str(weights_path))
    metrics = model.val(
        data=str(data_path),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        conf=args.conf,
        iou=args.iou,
        project=str(project),
        name=name,
        exist_ok=True,
        plots=True,
        save_json=False,
        verbose=True,
    )

    box = metrics.box
    precision = float(box.mp)
    recall = float(box.mr)
    per_class: list[dict[str, Any]] = []
    names = getattr(metrics, "names", None) or model.names
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for class_id, class_name in sorted(items):
        p_i, r_i, ap50_i, ap_i = box.class_result(int(class_id))
        p_i, r_i = float(p_i), float(r_i)
        per_class.append(
            {
                "class_id": int(class_id),
                "class_name": str(class_name),
                "precision": p_i,
                "recall": r_i,
                "f1": f1_score(p_i, r_i),
                "mAP50": float(ap50_i),
                "mAP50_95": float(ap_i),
            }
        )

    speed_raw = getattr(metrics, "speed", None) or {}
    speed = (
        {str(k): float(v) for k, v in speed_raw.items() if str(k) != "loss"}
        if isinstance(speed_raw, dict)
        else {}
    )
    total_ms = sum(speed.values()) if speed else None
    eval_dir = Path(getattr(metrics, "save_dir", project / name))

    training_meta_path = weights_path.parent.parent / "training_meta.json"
    training_time_seconds = None
    if training_meta_path.is_file():
        try:
            training_time_seconds = json.loads(
                training_meta_path.read_text(encoding="utf-8")
            ).get("duration_seconds")
        except Exception:
            training_time_seconds = None

    split_file = ROOT / "data" / "splits" / f"{args.split}.txt"
    split_images = None
    if split_file.is_file():
        split_images = sum(1 for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip())

    result = {
        "weights": str(weights_path),
        "model_size_mb": round(weights_path.stat().st_size / (1024 * 1024), 3),
        "data": str(data_path),
        "split": args.split,
        "split_images": split_images,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "conf_threshold": args.conf,
        "iou_threshold": args.iou,
        "map50": float(box.map50),
        "map50_95": float(box.map),
        "map75": float(box.map75),
        "precision": precision,
        "recall": recall,
        "f1": f1_score(precision, recall),
        "per_class": per_class,
        "speed_ms_per_image": speed,
        "speed_total_ms_per_image": total_ms,
        "fps": (1000.0 / total_ms) if total_ms else None,
        "training_time_seconds": training_time_seconds,
        "eval_dir": str(eval_dir),
        "results_dict": {str(k): float(v) for k, v in metrics.results_dict.items()},
    }
    write_json(eval_dir / "metrics.json", result)

    print("\n=== 评估结果 ===")
    print(f"划分: {args.split}（{split_images if split_images is not None else '?'} 张）")
    print(f"mAP@0.5: {result['map50']:.4f}")
    print(f"mAP@0.5:0.95: {result['map50_95']:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {result['f1']:.4f}")
    if speed:
        print(f"推理时间: {total_ms:.2f} ms/张，FPS: {result['fps']:.1f}")
    print(f"模型大小: {result['model_size_mb']:.2f} MB")
    print(f"结果已保存: {eval_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
