# 訓練篇：YOLO26m 從 CrowdHuman 標註到推論

MetroGuard 專題（擁擠月台重度遮擋行人偵測）的 YOLO26m 訓練流程，拆成 12 個步驟，一個步驟一個檔。
共用的路徑設定和標註轉換函式放在 `config.py`。

![訓練流程](figures/YOLO26m_實際訓練流程_橫式.png)

## 環境
- Python 3.10、PyTorch 2.1、Ultralytics 8.4（conda 環境 `mrt-local`）。
- 練習步驟只用 CPU。正式訓練需要 GPU（RTX 4050 Laptop 6 GB 約 7.8 小時）。

## 執行方式
依編號順序執行，每個檔都可以單獨重跑：

```powershell
cd training
& "C:\Users\user\anaconda3\envs\mrt-local\python.exe" -X utf8 01_檢查檔案.py
```

## 步驟
| 檔案 | 做什麼 |
|---|---|
| `config.py` | 路徑、環境變數、`to_yolo()` 標註轉換函式（其他檔都會 import） |
| `01_檢查檔案.py` | 確認練習資料、官方權重、訓練好的權重都找得到 |
| `02_解壓縮.py` | 解壓縮練習資料（T1、T1mon 各 2 張） |
| `03_讀取標註.py` | 讀 CrowdHuman 的 ODGT 標註：fbox／vbox／hbox |
| `04_畫出標註.py` | 在圖上畫出全身框和可見框 |
| `05_轉成YOLO格式.py` | 一個框一步一步換成 YOLO 格式 |
| `06_轉換全部標註.py` | 全部標註轉成 YOLO 的 .txt，並檢查格式 |
| `07_建立data_yaml.py` | 寫資料設定檔 data.yaml |
| `08_載入官方模型.py` | 載入 Ultralytics 官方 YOLO26m（COCO 80 類） |
| `09_訓練設定.py` | 正式訓練的參數與當時的訓練紀錄（訓練呼叫保持註解） |
| `10_載入訓練好的模型.py` | 載入在 CrowdHuman 上訓練好的 best.pt |
| `11_CPU驗證.py` | 在 2 張練習圖上跑驗證（只確認流程） |
| `12_推論.py` | 對練習圖做推論並存圖 |

資料從標註到評估的完整流程：

![資料流程](figures/YOLO26m_實際資料至評估流程_直式.png)

## 正式訓練設定（base_m960）
| 項目 | 設定 |
|---|---|
| 起點 | YOLO26m COCO 預訓練權重 |
| 資料 | CrowdHuman train 切出的 T1 14,481 張訓練、T1mon 500 張驗證；全身框、單一類別 person |
| 參數 | 輸入 960、20 輪、batch 3、optimizer auto、seed 20261208、close_mosaic 3、AMP |
| 結果 | 驗證集 mAP50 0.894、mAP50-95 0.611；訓練約 7.83 小時 |

## 不在這個 repo 裡的檔案
| 檔案 | 原因 | 取得方式 |
|---|---|---|
| CrowdHuman 圖片與標註、練習 zip | 資料集授權不允許轉散布 | https://www.crowdhuman.org/ |
| `yolo26m.pt` | Ultralytics 官方權重 | https://docs.ultralytics.com/ |
| `best.pt` | 檔案大，且以非商業資料集訓練 | 需要時向作者索取 |

## 自我檢查
1. ODGT 的 fbox 與 YOLO 的正規化 xywh 各代表什麼？
2. 為什麼圖片和標註檔要同名？data.yaml 怎麼把資料連起來？
3. train、val、predict 各做什麼？best.pt 和 last.pt 什麼時候用？
4. 為什麼 2 張練習圖的驗證結果只能確認流程？

<details><summary>答案</summary>

1. fbox 是全身框：左上角座標加上像素寬高；YOLO 用相對於圖片大小的中心座標和寬高（0–1）。
2. Ultralytics 用同檔名把圖片對到標註；data.yaml 指定資料根目錄、train／val 子目錄和類別名稱。
3. train 更新權重；val 用標註評分；predict 輸出偵測框。best.pt 用來推論或再微調；last.pt 用來接續中斷的訓練。
4. 資料量太小，而且這兩張圖訓練時已經用來挑輪數，不能代表模型在新資料上的表現。

</details>
