"""步驟 4：在圖上畫出第一個人的全身框（紅色）和可見框（綠色），存成 PNG。
CrowdHuman 的框是 [x, y, w, h]：左上角 (x, y)、右下角 (x+w, y+h)。"""
import json
from PIL import Image, ImageDraw
from config import dataset, output

record = json.loads((dataset / "annotation_val.odgt").open(encoding="utf-8").readline())
image = Image.open(dataset / "images" / "val" / (record["ID"] + ".jpg")).convert("RGB")
draw = ImageDraw.Draw(image)
person = record["gtboxes"][0]
for key, color in (("fbox", "red"), ("vbox", "lime")):
    x, y, w, h = person[key]
    draw.rectangle((x, y, x + w, y + h), outline=color, width=3)
out = output / "04_標註.png"
image.save(out)
print("圖片大小：", image.size, " 存檔：", out)
