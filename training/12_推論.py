"""步驟 12：對練習驗證圖做推論，conf=.25 以上的框才保留。
每張圖一個 Results：boxes.xyxy 是 [N,4]、boxes.conf 是 [N]。畫好框的圖存到練習資料夾的 predict/。"""
from pathlib import Path
from config import best_path, dataset, output
from ultralytics import YOLO

results = YOLO(str(best_path)).predict(source=str(dataset / "images" / "val"), imgsz=320, conf=0.25, device="cpu",
                                       save=True, save_txt=True, save_conf=True, project=str(output), name="predict", exist_ok=True)
for r in results:
    print(Path(r.path).name, "boxes:", len(r.boxes), " xyxy:", tuple(r.boxes.xyxy.shape), " conf:", tuple(r.boxes.conf.shape))
print("圖片存在：", output / "predict")
