"""測試 4：同樣 IoU（框一樣準）時，清楚的人和重度遮擋的人，分數差多少（base_960_nms，加 SLR 之前）。
每個人取 IoU 最高的那個框，依 IoU 分組算平均分數。
另外兩個檢查（看 IoU .8–.9 這一組）：
  (1) 95% 信賴區間：每次隨機重抽 937 張圖、重算差距，做 1,000 次，取中間 95% → 判斷是不是偶然。
  (2) 再依身高分組 → 排除「被擋住的人只是比較小」這個解釋。"""
import numpy as np
from common_eval import ids, gt_of, det_of, iou

R = []   # 每個人一列：圖片編號、IoU、身高、是否重度遮擋、分數
for n, i in enumerate(ids):
    g, vis, ign = gt_of(i); d = det_of("base_960_nms", i); h = g[:, 3] - g[:, 1]
    if not len(d) or not len(g): continue
    I = iou(d, g); j = I.argmax(0); best = I[j, np.arange(len(g))]
    for p in range(len(g)):
        if h[p] < 50 or best[p] < .5: continue
        if vis[p] >= .65: R.append((n, best[p], h[p], 0, d[j[p], 4]))       # 清楚
        elif vis[p] >= .2: R.append((n, best[p], h[p], 1, d[j[p], 4]))      # 重度 20–65%
R = np.array(R)
clear, heavy = R[:, 3] == 0, R[:, 3] == 1

print("依 IoU 分組的平均分數")
print(f"{'IoU':10s}{'清楚：人數':>10s}{'平均分數':>8s}{'重度：人數':>10s}{'平均分數':>8s}")
edges = [.5, .6, .7, .8, .9, 1.01]
for lo, hi in zip(edges[:-1], edges[1:]):
    k = (R[:, 1] >= lo) & (R[:, 1] < hi)
    print(f"{lo:.1f}–{min(hi, 1):.1f}  {(k & clear).sum():10d}{R[k & clear, 4].mean():8.2f}{(k & heavy).sum():10d}{R[k & heavy, 4].mean():8.2f}")

m = (R[:, 1] >= .8) & (R[:, 1] < .9)
gap = R[m & clear, 4].mean() - R[m & heavy, 4].mean()
rng = np.random.default_rng(0); imgs = np.unique(R[m, 0]).astype(int)
rows = {k: np.where(m & (R[:, 0] == k))[0] for k in imgs}
G = []
for _ in range(1000):
    x = R[np.concatenate([rows[k] for k in rng.choice(imgs, len(imgs))])]
    G.append(x[x[:, 3] == 0, 4].mean() - x[x[:, 3] == 1, 4].mean())
print(f"\n(1) IoU .8–.9：清楚 − 重度 = {gap:.3f}，95% 信賴區間 [{np.percentile(G, 2.5):.3f}, {np.percentile(G, 97.5):.3f}]（不含 0 → 不是偶然）")

print("\n(2) IoU .8–.9，再依身高分組")
for lo, hi, name in ((50, 100, "50–100"), (100, 200, "100–200"), (200, 400, "200–400"), (400, 1e9, "400 以上")):
    k = m & (R[:, 2] >= lo) & (R[:, 2] < hi); a, c = R[k & clear, 4], R[k & heavy, 4]
    print(f"  身高 {name:8s} 清楚 {a.mean():.2f}（{len(a)} 人）  重度 {c.mean():.2f}（{len(c)} 人）  差 {a.mean() - c.mean():+.2f}")
