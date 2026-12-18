"""步驟 1：確認練習資料、官方權重、訓練好的權重都找得到。exists 檢查檔案是否存在。"""
from config import zip_path, official_path, best_path
import sys

for path in (zip_path, official_path, best_path):
    print(path, path.exists())
    assert path.is_file(), path
print("Python:", sys.executable)
