"""步驟 6：把 train、val 的所有標註轉成 YOLO 標註檔（一張圖一個同名 .txt，每人一行），再檢查格式。
預期：train 2 張 28 個人、val 2 張 22 個人。"""
import json
from PIL import Image
from config import dataset, to_yolo

for split in ["train", "val"]:
    label_dir = dataset / "labels" / split
    label_dir.mkdir(parents=True, exist_ok=True)
    total, n_img = 0, 0
    with (dataset / f"annotation_{split}.odgt").open(encoding="utf-8") as file:
        for line in file:
            rec = json.loads(line)
            with Image.open(dataset / "images" / split / (rec["ID"] + ".jpg")) as im:
                W, H = im.size
            rows = [r for r in (to_yolo(b, W, H) for b in rec["gtboxes"]) if r is not None]
            (label_dir / (rec["ID"] + ".txt")).write_text("\n".join(rows), encoding="utf-8")
            total += len(rows); n_img += 1
    print(split, "圖片數:", n_img, "人體標註數:", total)

# 檢查：圖片和標註同名；每行 5 個數；類別 0；中心在 [0,1]；寬高在 (0,1]
for split in ["train", "val"]:
    pictures = sorted((dataset / "images" / split).glob("*.jpg"))
    labels = sorted((dataset / "labels" / split).glob("*.txt"))
    assert {p.stem for p in pictures} == {p.stem for p in labels}
    count = 0
    for f in labels:
        for line in f.read_text(encoding="utf-8").splitlines():
            cls, cx, cy, w, h = map(float, line.split())
            assert cls == 0 and 0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1
            count += 1
    print(split, len(pictures), "images,", count, "GT boxes")
print("All checks passed.")
