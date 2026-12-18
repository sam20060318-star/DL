"""測試 1：整體能力。讀訓練時每一輪的驗證成績（T1mon 500 張），畫 mAP50-95 曲線。
它把所有人平均在一起，看不出被擋住的人表現如何 → 所以要做測試 2。"""
import csv
from common_eval import claude, OUT, setup_plot

rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(open(claude / "runs/yolo26/train/base_m960/results.csv", encoding="utf-8"))]
for k in ["epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"]:
    print(f"{k:24s}", rows[-1][k])
plt = setup_plot()
plt.figure(figsize=(6, 3))
plt.plot([int(float(r["epoch"])) for r in rows], [float(r["metrics/mAP50-95(B)"]) for r in rows], marker="o", ms=3)
plt.xlabel("epoch"); plt.ylabel("mAP50-95"); plt.title("驗證集 mAP50-95 每一輪的變化"); plt.grid(alpha=.3); plt.tight_layout()
plt.savefig(OUT / "02_1_mAP曲線.png", dpi=150); print("圖：", OUT / "02_1_mAP曲線.png")
