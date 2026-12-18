"""步驟 10：載入在 CrowdHuman 上訓練好的 best.pt。單一類別訓練時名稱顯示為 item，實際代表 person。
best.pt = 驗證成績最好的那一輪（拿來推論）；last.pt = 最後一輪（中斷後接續訓練用）。"""
from config import best_path
from ultralytics import YOLO

trained = YOLO(str(best_path))
print("Loaded:", best_path)
print("Classes:", trained.names)
