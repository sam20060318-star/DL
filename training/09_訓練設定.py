"""步驟 9：正式訓練 base_m960 用的參數，以及當時的訓練紀錄。
正式資料：CrowdHuman T1 14,481 張訓練、T1mon 500 張驗證。optimizer=auto 時，實際學習率由 Ultralytics 決定，不能只看 lr0。
真正的 train 呼叫保持註解，執行這個檔不會開始訓練（約 7.8 小時、需要 GPU）。"""
import csv
import json
from config import full_data, original_run, output

train_config = {
    "data": str(full_data), "epochs": 20, "imgsz": 960, "batch": 3, "device": 0, "workers": 6,
    "optimizer": "auto", "single_cls": True, "amp": True, "close_mosaic": 3, "max_det": 500,
    "seed": 20261208, "deterministic": False, "project": str(output), "name": "train_example",
}
print(json.dumps(train_config, ensure_ascii=False, indent=2))
# 正式訓練的方式：
# from ultralytics import YOLO
# from config import official_path
# YOLO(str(official_path)).train(**train_config)

with (original_run / "results.csv").open(encoding="utf-8") as file:
    history = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(file)]
for row in (history[0], history[-1]):
    print({k: row[k] for k in ("epoch", "train/box_loss", "val/box_loss", "metrics/mAP50-95(B)")})
print("Training time in hours:", round(float(history[-1]["time"]) / 3600, 2))
print("Formal training data YAML:\n" + full_data.read_text(encoding="utf-8"))
