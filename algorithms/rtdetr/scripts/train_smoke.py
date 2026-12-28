import torch
torch.backends.cudnn.enabled = False
from ultralytics import RTDETR

model = RTDETR("rtdetr-l.pt")
model.train(
    data="dataset/data.yaml",
    epochs=30,
    imgsz=640,
    batch=4,
    device=0,
    workers=0,
    amp=False,
    project="runs/rtdetr",
    name="smoke",
)