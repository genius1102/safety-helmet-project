#!/usr/bin/env python
"""训练 YOLOv8n 安全帽检测模型。"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (  # noqa: E402
    YOLO_DIR,
    collect_environment,
    load_yaml,
    resolve_model_path,
    resolve_path,
    sha256_file,
    write_json,
)

DEFAULT_CONFIG = YOLO_DIR / "configs" / "yolov8n_shwd.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 YOLOv8n 安全帽检测模型")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG), help="训练配置文件")
    parser.add_argument("--data", help="覆盖数据配置 yaml 路径")
    parser.add_argument("--model", help="覆盖模型/预训练权重（默认 yolov8n.pt）")
    parser.add_argument("--epochs", type=int, help="覆盖训练轮数")
    parser.add_argument("--imgsz", type=int, help="覆盖输入尺寸")
    parser.add_argument("--batch", type=int, help="覆盖 batch size")
    parser.add_argument("--device", help="覆盖训练设备，如 0 或 cpu")
    parser.add_argument("--workers", type=int, help="覆盖 DataLoader worker 数")
    parser.add_argument("--name", help="覆盖运行名称")
    parser.add_argument("--project", help="覆盖结果保存目录")
    parser.add_argument("--fraction", type=float, help="覆盖数据集使用比例")
    parser.add_argument("--seed", type=int, help="覆盖随机种子")
    parser.add_argument("--patience", type=int, help="覆盖早停耐心轮数")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="小规模快速训练（1 epoch、5%% 数据、320 输入），用于验证流程",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config_path = resolve_path(args.config)
    if not config_path.is_file():
        raise SystemExit(f"训练配置文件不存在: {config_path}")

    cfg = load_yaml(config_path)
    if args.smoke:
        cfg.update(
            {
                "epochs": 1,
                "fraction": 0.05,
                "imgsz": 320,
                "batch": 8,
                "workers": 2,
                "name": "smoke_yolov8n",
                "plots": False,
            }
        )

    for key in (
        "data",
        "model",
        "epochs",
        "imgsz",
        "batch",
        "device",
        "workers",
        "name",
        "project",
        "fraction",
        "seed",
        "patience",
    ):
        value = getattr(args, key)
        if value is not None:
            cfg[key] = value

    if "model" not in cfg or "data" not in cfg:
        raise SystemExit("配置缺少 model 或 data")

    data_path = resolve_path(cfg["data"])
    if not data_path.is_file():
        raise SystemExit(f"数据配置不存在: {data_path}")
    cfg["data"] = str(data_path)
    if "project" in cfg:
        cfg["project"] = str(resolve_path(cfg["project"]))

    model_path = resolve_model_path(cfg.pop("model"))
    if not model_path.is_file():
        print(f"未找到 {model_path}，尝试下载官方 YOLOv8n 预训练权重...")
        from ultralytics.utils.downloads import attempt_download_asset

        attempt_download_asset(str(model_path))
        if not model_path.is_file():
            raise SystemExit(f"预训练权重下载失败: {model_path}")

    print(f"数据配置: {data_path}")
    print(f"初始权重: {model_path}")
    print(f"训练配置: {config_path}")

    from ultralytics import YOLO

    started_at = datetime.now().astimezone()
    t0 = time.perf_counter()
    model = YOLO(str(model_path))
    model.train(**cfg)
    elapsed = time.perf_counter() - t0
    finished_at = datetime.now().astimezone()

    trainer = getattr(model, "trainer", None)
    if trainer is not None and getattr(trainer, "save_dir", None) is not None:
        save_dir = Path(trainer.save_dir)
    else:
        project = Path(cfg.get("project", YOLO_DIR / "results" / "runs"))
        save_dir = project / str(cfg.get("name", "run"))

    metadata = {
        "algorithm": "yolov8n",
        "started_at": started_at.isoformat(timespec="seconds"),
        "finished_at": finished_at.isoformat(timespec="seconds"),
        "duration_seconds": round(elapsed, 2),
        "duration_hours": round(elapsed / 3600, 4),
        "command": [sys.executable, *sys.argv],
        "config_file": str(config_path),
        "config": cfg,
        "data": str(data_path),
        "pretrained_weight": str(model_path),
        "pretrained_weight_sha256": sha256_file(model_path),
        "save_dir": str(save_dir),
        "best_weight": str(save_dir / "weights" / "best.pt"),
        "last_weight": str(save_dir / "weights" / "last.pt"),
        "environment": collect_environment(),
    }
    write_json(save_dir / "training_meta.json", metadata)

    print(f"训练完成，用时 {elapsed:.1f} 秒（{elapsed / 3600:.2f} 小时）")
    print(f"结果目录: {save_dir}")
    print(f"最好权重: {save_dir / 'weights' / 'best.pt'}")
    print(f"最后权重: {save_dir / 'weights' / 'last.pt'}")
    print(f"训练元数据: {save_dir / 'training_meta.json'}")


if __name__ == "__main__":
    main()
