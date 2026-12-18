"""02 系列共用：路徑、讀標註、讀偵測結果、IoU、評分規則。其他 02_*.py 都 import 這個檔。
評分規則（和 CityPersons／Caltech 論文相同）：
1. 只評身高 >= 50 px、露出比例落在這一帶的人（care）。
2. 框依分數由高到低，和「還沒被配對的 care 人」比 IoU，>= .5 就算找到，一個人只能被找到一次。
3. 沒配到的框：和不在這一帶的人 IoU >= .5，或落在忽略區（IoA >= .5）→ 不算對也不算錯；其餘算誤檢。
"""
from pathlib import Path
import json, glob
import numpy as np
from PIL import Image

claude = Path.home() / "Documents/claude"
PRED = claude / "runs/yolo26/dpool/predictions"          # 每個模型、每張圖一個 .npz（bboxes, scores；只存分數 >= .05）
HERE = Path(__file__).resolve().parent
OUT = HERE / "輸出"; OUT.mkdir(exist_ok=True)              # 圖表存這裡

MODELS = {"base_960_e2e": "一對一頭", "base_960_nms": "一對多頭＋NMS", "fast1280": "版本 C（＋SLR）"}
BANDS = {"露出≥65%": (.65, 1.01), "重度20–65%": (.2, .65), "露出≤30%": (-1e-9, .3)}

# IMG-937：CrowdHuman 官方驗證集（val）中的 937 張，沒有用來訓練、也沒有用來挑訓練輪數
ids = open(claude / "runs/yolo26/dpool/list_DP.txt", encoding="utf-8").read().split()
_want = set(ids); GT = {}
for p in glob.glob(str(claude / "data/CrowdHuman/*.odgt")):
    for line in open(p, encoding="utf-8"):
        q = json.loads(line)
        if q["ID"] in _want: GT[q["ID"]] = q["gtboxes"]
SIZE = {i: Image.open(claude / f"data/CrowdHuman/Images/{i}.jpg").size for i in ids}


def gt_of(i):
    """回傳：有效的人的全身框 (x1,y1,x2,y2)、露出比例、忽略區框"""
    g = GT[i]
    b = np.array([x["fbox"] for x in g], float).reshape(-1, 4)
    v = np.array([x["vbox"] for x in g], float).reshape(-1, 4)
    ok = np.array([x["tag"] == "person" and not x.get("extra", {}).get("ignore", 0) for x in g], bool)
    vis = v[:, 2:].prod(1) / np.maximum(b[:, 2:].prod(1), 1)     # 露出比例 = 可見框面積 / 全身框面積
    b[:, 2:] += b[:, :2]                                           # (x, y, w, h) → (x1, y1, x2, y2)
    W, H = SIZE[i]; b[:, 0::2] = b[:, 0::2].clip(0, W); b[:, 1::2] = b[:, 1::2].clip(0, H)
    return b[ok], vis[ok], b[~ok]


def det_of(model, i):
    """回傳 [N, 5]：x1, y1, x2, y2, score"""
    z = np.load(PRED / f"{model}__{i.replace(',', '_')}.npz")
    d = np.c_[z["bboxes"], z["scores"]].astype(float)
    W, H = SIZE[i]; d[:, [0, 2]] = d[:, [0, 2]].clip(0, W); d[:, [1, 3]] = d[:, [1, 3]].clip(0, H)
    return d


def iou(a, b):
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = (rb - lt).clip(0).prod(2)
    A = (a[:, 2:4] - a[:, :2]).prod(1); B = (b[:, 2:4] - b[:, :2]).prod(1)
    return inter / (A[:, None] + B[None] - inter + 1e-9)


def ioa(a, b):
    """a 和 b 重疊的面積 ÷ a 自己的面積（用來判斷框是否落在忽略區裡）"""
    lt = np.maximum(a[:, None, :2], b[None, :, :2]); rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    return (rb - lt).clip(0).prod(2) / ((a[:, 2:4] - a[:, :2]).prod(1)[:, None] + 1e-9)


def score_image(d, g, vis, ign, band):
    """回傳：每個 care 人被找到時的分數（0 = 沒找到）、每個誤檢框的分數"""
    h = g[:, 3] - g[:, 1]
    care = (vis >= band[0]) & (vis <= band[1]) & (h >= 50)
    d = d[(d[:, 3] - d[:, 1]) >= 40]
    d = d[np.argsort(-d[:, 4], kind="stable")]
    found = np.zeros(len(g)); fp = []
    I = iou(d, g) if len(d) and len(g) else np.zeros((len(d), len(g)))
    A = ioa(d, ign).max(1) if len(d) and len(ign) else np.zeros(len(d))
    for k in range(len(d)):
        r = np.where(care & (found == 0), I[k], -1)
        if len(g) and r.max() >= .5:
            found[r.argmax()] = d[k, 4]; continue
        if (len(g) and (np.where(~care, I[k], -1) >= .5).any()) or A[k] >= .5:
            continue                                                 # 不算對也不算錯
        fp.append(d[k, 4])
    return found[care], np.array(fp)


P9 = np.logspace(-2, 0, 9)   # 每張 0.01 ~ 1 個誤檢，取 9 個點


def recall_at(U, F, per_img):
    """每張圖允許 per_img 個誤檢時，找到幾 % 的人（@1、@3.5）"""
    u = np.concatenate(U); f = np.sort(np.concatenate(F))[::-1]
    t = f[min(int(per_img * len(U)), len(f) - 1)] if len(f) else 0
    return 100 * (u > t).mean()


def mr2(U, F):
    """MR-2：9 個點的漏檢率取對數平均，越低越好"""
    u = np.concatenate(U); f = np.sort(np.concatenate(F))[::-1]
    miss = [1 - (u > (f[min(int(p * len(U)), len(f) - 1)] if len(f) else 0)).mean() for p in P9]
    return 100 * np.exp(np.mean(np.log(np.maximum(miss, 1e-10))))


def setup_plot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["Microsoft JhengHei", "DejaVu Sans"]; plt.rcParams["axes.unicode_minus"] = False
    return plt
