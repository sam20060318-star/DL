"""測試 5：人工遮擋實驗（讀已存好的結果 data/occ_scores.csv；原實驗要用 GPU 重新偵測）。
197 個原本清楚的人：PERSON = 用別人的圖塊遮、BLOCK = 用灰色方塊遮、BESIDE = 旁邊貼一個人但不擋（對照組）。
yolo = 加 SLR 前的分數，slr = 加 SLR 後的分數。"""
import csv
import numpy as np
from common_eval import HERE, OUT, setup_plot

rows = list(csv.DictReader(open(HERE / "data/occ_scores.csv", encoding="utf-8")))
print("目標人數：", len({r["t"] for r in rows}))
T = {}
for r in rows: T.setdefault((r["mode"], float(r["vis"])), []).append((float(r["yolo"]), float(r["slr"])))
print(f"{'條件':8s}{'露出':>6s}{'人數':>6s}{'加SLR前 ≥.25':>14s}{'加SLR後 ≥.25':>14s}")
for k in sorted(T, key=lambda k: (["base", "BESIDE", "PERSON", "BLOCK"].index(k[0]), -k[1])):
    a = np.array(T[k]); print(f"{k[0]:8s}{k[1]:6.1f}{len(a):6d}{100*(a[:,0]>=.25).mean():14.1f}{100*(a[:,1]>=.25).mean():14.1f}")

plt = setup_plot(); plt.figure(figsize=(6, 3.5))
for mode, name in (("PERSON", "被其他人擋住"), ("BLOCK", "被灰色方塊擋住")):
    vs = sorted({k[1] for k in T if k[0] == mode}); plt.plot(vs, [100 * (np.array(T[mode, v])[:, 0] >= .25).mean() for v in vs], marker="o", label=name)
plt.axhline(100 * (np.array(T["BESIDE", 1.0])[:, 0] >= .25).mean(), ls="--", c="gray", label="對照：旁邊有人但不擋")
plt.xlabel("露出比例"); plt.ylabel("分數 ≥ .25 的比例（%）"); plt.title("加 SLR 前：只改遮擋，分數就往下掉")
plt.legend(fontsize=8); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(OUT / "02_5_人工遮擋.png", dpi=150); print("圖：", OUT / "02_5_人工遮擋.png")
