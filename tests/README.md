# 测试

放置数据一致性、推理接口等测试。

## YOLO 单元测试

```powershell
python -m unittest discover -s tests -p "test_*.py" -v
```

已包含 `tests/test_yolo_utils.py`：测试 IoU 计算、按类别框匹配、标签加载和 F1 计算。
