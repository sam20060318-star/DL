"""步驟 3：讀 ODGT 標註。ODGT 每一行是一張圖的 JSON：ID 對應圖檔名，gtboxes 是每個人的標註。
fbox = 全身框、vbox = 可見框、hbox = 頭部框，格式都是 [x, y, w, h]。"""
import json
from config import dataset

with (dataset / "annotation_val.odgt").open(encoding="utf-8") as file:
    record = json.loads(file.readline())
print("ID:", record["ID"])
print("人數：", len(record["gtboxes"]))
print("第一個人:", json.dumps(record["gtboxes"][0], ensure_ascii=False, indent=2))
