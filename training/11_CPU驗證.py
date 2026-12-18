"""步驟 11：用 CPU 在練習的 2 張驗證圖（22 個人）上跑 val，算 Precision、Recall、mAP。
只有 2 張圖，只能確認流程能跑，不能代表模型的真實能力（正式測試見 testing/）。"""
from config import best_path, yaml_path, output
from ultralytics import YOLO

metrics = YOLO(str(best_path)).val(data=str(yaml_path), imgsz=320, batch=1, device="cpu", workers=0,
                                   plots=False, project=str(output), name="val", exist_ok=True)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
