import torch
torch.backends.cudnn.enabled = False
from ultralytics import RTDETR
import numpy as np

m = RTDETR("runs/detect/runs/rtdetr/smoke/weights/best.pt")
r = m.val(data="dataset/data.yaml", split="test", imgsz=640, device=0, workers=0,
          conf=0.25, iou=0.45, verbose=False)

names = m.names
print("类别 | Precision | Recall | F1 | mAP50 | mAP50-95")
for i, cid in enumerate(r.box.ap_class_index):
    p = r.box.p[i] if i < len(r.box.p) else 0
    rc = r.box.r[i] if i < len(r.box.r) else 0
    f1 = 2 * p * rc / (p + rc + 1e-9)
    mp50 = r.box.ap50[i]
    mp = r.box.ap[i]
    print(f"{names[cid]} | {p:.4f} | {rc:.4f} | {f1:.4f} | {mp50:.4f} | {mp:.4f}")

print("\n整体 mAP50:", r.box.map50, " mAP50-95:", r.box.map)