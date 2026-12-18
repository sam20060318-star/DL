"""測試 3：錯誤分類（用加 SLR 之前的 base_960_nms，門檻 .25）。
(a) 漏掉的人：在 .05–.25 的框裡有 IoU >= .5 的框 → 「有框但分數低」；沒有 → 「沒有框」。
(b) 誤檢：重複框（那個人已經有框了）／位置不準（IoU .1–.5）／背景。"""
import numpy as np
from common_eval import ids, gt_of, det_of, score_image, iou, ioa, BANDS

MODEL, THR = "base_960_nms", .25

def miss_types(band):
    low = none = total = 0
    for i in ids:
        g, vis, ign = gt_of(i); d = det_of(MODEL, i)
        u, _ = score_image(d[d[:, 4] >= THR], g, vis, ign, band)
        care = (vis >= band[0]) & (vis <= band[1]) & ((g[:, 3] - g[:, 1]) >= 50)
        missed = g[care][u == 0]; total += care.sum()
        if not len(missed): continue
        lowbox = d[(d[:, 4] < THR) & ((d[:, 3] - d[:, 1]) >= 40)]
        has = (iou(missed, lowbox).max(1) >= .5) if len(lowbox) else np.zeros(len(missed), bool)
        low += has.sum(); none += (~has).sum()
    return total, low, none

print("(a) 漏掉的人")
for bn in ["重度20–65%", "露出≤30%", "露出≥65%"]:
    total, low, none = miss_types(BANDS[bn]); miss = low + none
    print(f"  {bn:10s} 人數 {total:6d}  漏掉 {miss:5d}（{100*miss/total:4.1f}%）  有框但分數低 {low:5d}（{100*low/miss:4.1f}%）  沒有框 {none:4d}（{100*none/miss:4.1f}%）")

dup = loc = bg = 0
for i in ids:
    g, vis, ign = gt_of(i); d = det_of(MODEL, i); d = d[(d[:, 4] >= THR) & ((d[:, 3] - d[:, 1]) >= 40)]
    d = d[np.argsort(-d[:, 4], kind="stable")]
    if not len(d): continue
    I = iou(d, g) if len(g) else np.zeros((len(d), 0)); taken = np.zeros(len(g), bool)
    A = ioa(d, ign).max(1) if len(ign) else np.zeros(len(d))
    for k in range(len(d)):
        if len(g) and np.where(~taken, I[k], -1).max() >= .5: taken[np.where(~taken, I[k], -1).argmax()] = True; continue
        if A[k] >= .5: continue
        best = I[k].max() if len(g) else 0
        if best >= .5: dup += 1
        elif best >= .1: loc += 1
        else: bg += 1
n = dup + loc + bg
print(f"(b) 誤檢 {n}：重複框 {dup}（{100*dup/n:.1f}%）、位置不準 {loc}（{100*loc/n:.1f}%）、背景 {bg}（{100*bg/n:.1f}%）")
