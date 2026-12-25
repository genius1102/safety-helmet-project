"""算法一（YOLO）的公共路径与工具函数。"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from pathlib import Path
from typing import Any

import yaml

YOLO_DIR = Path(__file__).resolve().parent
ROOT = YOLO_DIR.parents[1]
CONFIGS_DIR = YOLO_DIR / "configs"
WEIGHTS_DIR = YOLO_DIR / "weights"
RESULTS_DIR = YOLO_DIR / "results"


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve_path(value: str | Path) -> Path:
    """将仓库相对路径解析为绝对路径。"""
    p = Path(value).expanduser()
    if not p.is_absolute():
        p = ROOT / p
    return p.resolve()


def resolve_model_path(value: str | Path) -> Path:
    """解析模型或权重路径；简单文件名优先使用算法目录下的 weights/。"""
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    candidates = [ROOT / p, YOLO_DIR / p, WEIGHTS_DIR / p.name]
    for c in candidates:
        if c.exists():
            return c.resolve()
    if len(p.parts) == 1:
        return (WEIGHTS_DIR / p.name).resolve()
    return (ROOT / p).resolve()


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_environment() -> dict[str, Any]:
    info: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:  # pragma: no cover - 仅用于记录环境信息
        info["torch_error"] = str(e)
    for name, key in (
        ("ultralytics", "ultralytics"),
        ("torchvision", "torchvision"),
        ("numpy", "numpy"),
        ("cv2", "opencv"),
    ):
        try:
            mod = __import__(name)
            info[key] = getattr(mod, "__version__", "unknown")
        except Exception:
            pass
    return info


def write_json(path: str | Path, data: Any) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
