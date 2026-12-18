"""步驟 2：解壓縮練習資料。ZipFile 以讀取模式開啟，with 結束後自動關閉；extractall 解到練習資料夾。"""
import zipfile
from config import zip_path, output, dataset

with zipfile.ZipFile(zip_path, "r") as z:
    print(z.namelist())
    z.extractall(output)
print("Dataset:", dataset)
