"""一次執行全部測試：01 看形狀 → 02_1 ~ 02_5。每個測試仍是獨立的檔案，這裡只是依序呼叫。
用法：python run_all.py              （全部）
      python run_all.py 02_3 02_4    （只跑指定的，寫開頭編號就好）
在 Jupyter：%run run_all.py"""
import subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
steps = sorted(p.name for p in HERE.glob("0*.py"))
want = sys.argv[1:]
if want: steps = [s for s in steps if any(s.startswith(w) for w in want)]
for s in steps:
    print(f"\n{'=' * 20} {s} {'=' * 20}", flush=True)
    t = time.time()
    # 子程式的輸出逐行轉印出來，在 Jupyter 裡才看得到
    r = subprocess.Popen([sys.executable, "-X", "utf8", "-W", "ignore", s], cwd=HERE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    for line in r.stdout: print(line, end="", flush=True)
    r.wait()
    print(f"--- {s}：{'完成' if r.returncode == 0 else '失敗（錯誤碼 %d）' % r.returncode}，{time.time() - t:.0f} 秒", flush=True)
print("\n圖表在：", HERE / "輸出")
