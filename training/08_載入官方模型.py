"""步驟 8：載入 Ultralytics 官方 YOLO26m（COCO 80 類）。YOLO(路徑) 會從 checkpoint 還原網路架構和權重。"""
from config import official_path
from ultralytics import YOLO
import ultralytics

print("Ultralytics:", ultralytics.__version__)
pretrained = YOLO(str(official_path))
print("COCO class count:", len(pretrained.names))
print("First 10 classes:", dict(list(pretrained.names.items())[:10]))
