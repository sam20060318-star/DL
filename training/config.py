"""共用設定（原 notebook 第 1、6 格）：檔案路徑、環境變數、標註轉換函式。其他每個檔都會 import 這個檔。
Path 用來管理路徑，/ 把路徑和檔名連起來。output 是獨立的練習資料夾，避免覆蓋之前做的東西。"""
from pathlib import Path
import os
import sys

root = Path.home() / "Documents/ChatGPT/專題/MetroGuard"      # MetroGuard 專題根目錄
claude = Path.home() / "Documents/claude"                      # 正式實驗資料夾
output = root / "runs/learning_yolo_20261218/full_notebook"     # 練習輸出（不在這個 repo 裡）
output.mkdir(parents=True, exist_ok=True)

zip_path = root / "crowdhuman_practice_raw.zip"                 # 練習資料：T1、T1mon 各兩張（不上傳 GitHub）
if not zip_path.exists():
    zip_path = root / "data/archives/crowdhuman_practice_raw.zip"
official_path = root / "yolo26m.pt"                              # Ultralytics 官方 COCO 權重
if not official_path.exists():
    official_path = claude / "weights_yolo/yolo26m.pt"
best_path = root / "best.pt"                                     # 我們在 CrowdHuman 上訓練好的權重
if not best_path.exists():
    best_path = claude / "runs/yolo26/train/base_m960/weights/best.pt"

dataset = output / "crowdhuman_practice"                         # 解壓縮後的資料根目錄
yaml_path = dataset / "data.yaml"
full_data = claude / "data/yolo_crowdhuman/crowdhuman.yaml"     # 正式訓練用的資料設定
original_run = claude / "runs/yolo26/train/base_m960"            # 正式訓練的輸出資料夾

# 必須在 import ultralytics 之前設定
os.environ["YOLO_CONFIG_DIR"] = str(output / "ultralytics")
os.environ["YOLO_AUTOINSTALL"] = "false"
os.environ["CUDA_VISIBLE_DEVICES"] = ""      # 只用 CPU
sys.dont_write_bytecode = True


def to_yolo(box, W, H):
    """CrowdHuman 一個人的標註 → YOLO 一行文字；不需要的框回傳 None。
    規則：tag 不是 person、或 extra.ignore = 1 → 跳過；裁到圖片範圍後寬或高 < 2 px → 跳過。
    YOLO 格式：class cx/W cy/H w/W h/H（都在 0–1 之間，取六位小數）。"""
    if box["tag"] != "person":
        return None
    if (box.get("extra") or {}).get("ignore", 0) == 1:
        return None
    x, y, w, h = box["fbox"]                     # 全身框：左上角 (x, y)、寬 w、高 h
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(W, x + w), min(H, y + h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return None
    cx = (x1 + x2) / 2 / W
    cy = (y1 + y2) / 2 / H
    nw = (x2 - x1) / W
    nh = (y2 - y1) / H
    return f"0 {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}"
