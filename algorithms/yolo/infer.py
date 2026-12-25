#!/usr/bin/env python
"""安全帽检测推理接口。

供系统后端调用的核心接口：

    detector = HelmetDetector(weights="algorithms/yolo/weights/best.pt")
    detections = detector.detect(image)

返回格式：

    [{"bbox": [x1, y1, x2, y2], "label": "helmet", "score": 0.93}, ...]

其中 bbox 为原图像素坐标。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    WEIGHTS_DIR,
    resolve_model_path,
    resolve_path,
    write_json,
)

DEFAULT_WEIGHTS = WEIGHTS_DIR / "best.pt"
_DETECTORS: dict[tuple[Any, ...], "HelmetDetector"] = {}


def _parse_results(results: Any) -> list[dict[str, Any]]:
    detections: list[dict[str, Any]] = []
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        names = result.names
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confs = boxes.conf.detach().cpu().numpy()
        classes = boxes.cls.detach().cpu().numpy().astype(int)
        for box, score, class_id in zip(xyxy, confs, classes):
            detections.append(
                {
                    "bbox": [round(float(v), 2) for v in box.tolist()],
                    "label": str(names[int(class_id)]),
                    "score": round(float(score), 4),
                }
            )
    return detections


class HelmetDetector:
    """封装 YOLO 模型，提供图像到检测框列表的接口。"""

    def __init__(
        self,
        weights: str | Path | None = None,
        device: str | int = 0,
        conf: float = 0.25,
        iou: float = 0.5,
        imgsz: int = 640,
    ) -> None:
        weights_path = resolve_model_path(weights or DEFAULT_WEIGHTS)
        if not weights_path.is_file():
            raise FileNotFoundError(f"权重文件不存在: {weights_path}")

        from ultralytics import YOLO

        self.weights_path = weights_path
        self.device = device
        self.conf = conf
        self.iou = iou
        self.imgsz = imgsz
        self.model = YOLO(str(weights_path))
        self.names = self.model.names

    def predict(self, image: Any) -> Any:
        """返回 Ultralytics 原始 Results 列表。"""
        return self.model.predict(
            source=image,
            conf=self.conf,
            iou=self.iou,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )

    def detect(self, image: Any) -> list[dict[str, Any]]:
        """对单张图像做检测。

        image 可以是图片路径、PIL.Image 或 numpy 数组（numpy 图像按 BGR 处理）。
        """
        results = self.predict(image)
        return _parse_results(results)


def detect(
    image: Any,
    weights: str | Path | None = None,
    device: str | int = 0,
    conf: float = 0.25,
    iou: float = 0.5,
    imgsz: int = 640,
) -> list[dict[str, Any]]:
    """便捷的单图检测函数，按参数缓存已加载的模型。"""
    key = (str(weights), str(device), float(conf), float(iou), int(imgsz))
    detector = _DETECTORS.get(key)
    if detector is None:
        detector = HelmetDetector(
            weights=weights,
            device=device,
            conf=conf,
            iou=iou,
            imgsz=imgsz,
        )
        _DETECTORS[key] = detector
    return detector.detect(image)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLO 安全帽检测单图推理")
    parser.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    parser.add_argument("--source", required=True, help="输入图片路径")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--save-dir", default="algorithms/yolo/results/predict")
    parser.add_argument("--json-out", help="检测结果 JSON 输出路径")
    parser.add_argument("--no-image", action="store_true", help="不保存可视化图片")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    detector = HelmetDetector(
        weights=args.weights,
        device=args.device,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
    )
    results = detector.predict(args.source)
    detections = _parse_results(results)

    print(f"检测到 {len(detections)} 个目标:")
    for item in detections:
        print(json.dumps(item, ensure_ascii=False))

    if args.json_out:
        write_json(resolve_path(args.json_out), detections)
    if not args.no_image:
        save_dir = resolve_path(args.save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        source_stem = Path(args.source).stem
        out_path = save_dir / f"{source_stem}_pred.jpg"
        annotated = results[0].plot()
        cv2.imwrite(str(out_path), annotated)
        print(f"可视化结果: {out_path}")


if __name__ == "__main__":
    main()
