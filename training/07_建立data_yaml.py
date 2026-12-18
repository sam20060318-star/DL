"""步驟 7：寫 data.yaml。path = 資料根目錄；train / val = 圖片子目錄；names 把類別 0 對應到 person。
YOLO 會用同檔名，從 images/ 找到 labels/ 裡的標註。"""
from config import dataset, yaml_path

yaml_text = f"""path: {dataset.as_posix()}
train: images/train
val: images/val
names:
  0: person
"""
yaml_path.write_text(yaml_text, encoding="utf-8")
print(yaml_path)
print(yaml_text)
