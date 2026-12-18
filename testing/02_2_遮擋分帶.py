"""測試 2：依遮擋程度分帶。同一個模型，分別只評「露出 >= 65%」「重度 20–65%」「露出 <= 30%」的人。
用法：python 02_2_遮擋分帶.py [模型代號 ...]（不給就跑 common_eval.MODELS 的三個）"""
import sys
import numpy as np
from common_eval import ids, gt_of, det_of, score_image, recall_at, mr2, MODELS, BANDS, OUT, setup_plot

models = {m: MODELS.get(m, m) for m in sys.argv[1:]} or MODELS
RES = {}
for m in models:
    for bn, band in BANDS.items():
        U, F = [], []
        for i in ids:
            g, vis, ign = gt_of(i); u, f = score_image(det_of(m, i), g, vis, ign, band); U.append(u); F.append(f)
        RES[m, bn] = (recall_at(U, F, 1), recall_at(U, F, 3.5), mr2(U, F), sum(map(len, U)))
print(f"{'':16s}" + "".join(f"{bn:>24s}" for bn in BANDS))
for m, name in models.items():
    print(f"{name:14s}" + "".join("   @1 %5.1f @3.5 %5.1f MR %5.1f" % RES[m, bn][:3] for bn in BANDS))
print("人數：", {bn: RES[next(iter(models)), bn][3] for bn in BANDS})

plt = setup_plot(); x = np.arange(len(BANDS)); w = .8 / len(models)
plt.figure(figsize=(7, 3.5))
for k, (m, name) in enumerate(models.items()):
    bars = plt.bar(x + (k - (len(models) - 1) / 2) * w, [RES[m, bn][0] for bn in BANDS], w, label=name)
    plt.bar_label(bars, fmt="%.1f", fontsize=8)
plt.xticks(x, list(BANDS)); plt.ylabel("@1 找到的人（%）"); plt.ylim(50, 100)
plt.title("IMG-937：每張 1 個誤檢時的找到率"); plt.legend(fontsize=8); plt.grid(axis="y", alpha=.3); plt.tight_layout()
plt.savefig(OUT / "02_2_分帶.png", dpi=150); print("圖：", OUT / "02_2_分帶.png")
