from pathlib import Path
import sys, cv2, torch, torchvision, torch.nn.functional as F
from ultralytics import YOLO
IMG = sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "Documents/claude/data/mot20_hold/MOT20/train/MOT20-03/img1/000001.jpg")  # 不給路徑就用 MOT20-03 第 1 張
img = cv2.imread(IMG); print("原圖", img.shape)
net = YOLO(str(Path.home() / "Documents/claude/runs/yolo26/train/base_m960/weights/best.pt")).model.eval(); hd = net.model[-1]; hd.end2end = False
net = net.fuse(verbose=False)
feats = {}; hd.register_forward_pre_hook(lambda m, i: feats.__setitem__("x", list(i[0])))
H, W = 736, 1280; a, b = img.shape[:2]; r = min(H/a, W/b); nh, nw = round(a*r), round(b*r); top, left = (H-nh)//2, (W-nw)//2
x = torch.from_numpy(img).permute(2,0,1)[None].flip(1).float()
x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False).round()
buf = torch.full((1,3,H,W), 114/255.); buf[:,:,top:top+nh,left:left+nw] = x/255
print("縮放比 r=%.4f 新尺寸 %dx%d 上補 %d 左補 %d 輸入 %s" % (r, nh, nw, top, left, tuple(buf.shape)))
with torch.no_grad(): y = net(buf)
y = (y[0] if isinstance(y,(tuple,list)) else y)[0]
print("P3-P5:", [tuple(f.shape) for f in feats["x"]]); print("偵測頭輸出", tuple(y.shape))
s, i = y[4].topk(3000); keep = (s >= .05).sum().item()
bx = y[:4, i].T; bx = torch.cat([bx[:,:2]-bx[:,2:]/2, bx[:,:2]+bx[:,2:]/2],1)
k = torchvision.ops.nms(bx[:keep], s[:keep], .7)[:500]
print("前3000中 ≥.05:", keep, " NMS後:", len(k), " 其中 ≥.25:", (s[k]>=.25).sum().item(), " ≥.6:", (s[k]>=.6).sum().item())
