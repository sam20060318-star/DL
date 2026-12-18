"""步驟 5：把第一個人的框換成 YOLO 格式，一步一步印出來，再和 config.to_yolo 的結果對照。
本例：圖 600×400，fbox [19,61,120,260] → 中心 (79,191) → 0 0.131667 0.477500 0.200000 0.650000"""
import json
from PIL import Image
from config import dataset, to_yolo

record = json.loads((dataset / "annotation_val.odgt").open(encoding="utf-8").readline())
W, H = Image.open(dataset / "images" / "val" / (record["ID"] + ".jpg")).size
box = record["gtboxes"][0]
x, y, w, h = box["fbox"]
x1, y1, x2, y2 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)    # 先裁到圖片範圍
print("圖片大小：", W, H)
print("原始 fbox：", [x, y, w, h])
print("裁切後：", (x1, y1, x2, y2), " 中心：", ((x1 + x2) / 2, (y1 + y2) / 2))
print("YOLO：", to_yolo(box, W, H))
