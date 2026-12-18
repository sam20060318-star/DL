"""測試 4：同樣 IoU（框一樣準）時，清楚的人和重度遮擋的人，分數差多少（base_960_nms）。
每個人取 IoU 最高的那個框，依 IoU 分組算平均分數。"""
import numpy as np
from common_eval import ids, gt_of, det_of, iou

edges = [.5, .6, .7, .8, .9, 1.01]
acc = {k: [[] for _ in range(len(edges) - 1)] for k in ("清楚", "重度")}
for i in ids:
    g, vis, ign = gt_of(i); d = det_of("base_960_nms", i); h = g[:, 3] - g[:, 1]
    if not len(d) or not len(g): continue
    I = iou(d, g); j = I.argmax(0); best = I[j, np.arange(len(g))]
    for p in range(len(g)):
        if h[p] < 50 or best[p] < .5: continue
        grp = "清楚" if vis[p] >= .65 else ("重度" if vis[p] >= .2 else None)
        if grp: acc[grp][np.searchsorted(edges, best[p], side="right") - 1].append(d[j[p], 4])
print(f"{'IoU':10s}{'清楚：人數':>10s}{'平均分數':>8s}{'重度：人數':>10s}{'平均分數':>8s}")
for b in range(len(edges) - 1):
    a, c = acc["清楚"][b], acc["重度"][b]
    print(f"{edges[b]:.1f}–{min(edges[b+1], 1):.1f}  {len(a):10d}{np.mean(a):8.2f}{len(c):10d}{np.mean(c):8.2f}")
