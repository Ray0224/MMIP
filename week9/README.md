# RoadCare AI — MMIP Week 9

本專案為道路損壞辨識與通報示範系統，整合 Gradio 網頁介面、文字意圖分流、影像描述、YOLO 道路損壞偵測，以及多輪對話報修流程。

> **模型檔案說明**：GitHub 收錄程式碼、Notebook、實驗報告、測試資料、實驗結果，以及可正常推送的自行訓練權重。公開的 **Qwen2.5-0.5B-Instruct** 基礎模型快取約 953 MB，未包含在 GitHub，首次使用時需連網下載。學校作業平台另有完整壓縮檔繳交版本。

## 1. 專案功能

- **方法 A — Prompt Engineering**：透過提示詞進行文字意圖分流。
- **方法 B — LoRA SFT**：使用微調後的 Qwen 模型進行意圖分流。
- **方法 C — Constrained Decoding**：限制模型輸出符合指定的結構化格式。
- **方法 D — 本地分類器**：使用本地模型進行意圖分流；此處為課程實作，並非官方 System One 服務。
- **影像處理**：使用 BLIP 產生影像描述，並透過 YOLO 偵測道路裂縫與坑洞。
- **多輪對話**：蒐集報修內容與地點、確認資訊，並建立本機示範案件。

## 2. 取得專案

若已經取得 MMIP Repository：

```powershell
cd MMIP\week9
```

若使用 GitHub 網頁的 **Code → Download ZIP**，請解壓縮後進入 `week9` 資料夾。

## 3. 模型來源與放置位置

預期的資料夾結構如下：

```text
week9/
├── README.md
├── app.py
├── week9_core.py
├── week9.ipynb
├── requirements_week9.txt
└── data/
    ├── models/
    │   ├── hf_cache/                # 公開模型下載快取（由 Hugging Face 自動建立）
    │   ├── sft_lora/                # 方法 B：LoRA adapter 與設定檔
    │   ├── road_yolo/
    │   │   └── best.pt              # YOLO 道路損壞偵測權重
    │   └── system_one_local/        # 方法 D：本地分類器權重與設定檔
    ├── processed/
    └── results/
```

### 3.1 Qwen 基礎模型（需連網下載）

- 模型：**Qwen2.5-0.5B-Instruct**
- 官方來源：https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct
- 用途：方法 A、B、C 的基礎語言模型；方法 B 的 LoRA adapter 不能取代基礎模型。

本專案不提供 Qwen 大型快取。程式若透過 Transformers 使用模型 ID 載入，首次執行會由 Hugging Face 下載所需檔案。依下方啟動方式設定 `HF_HOME`，可將快取集中在 `week9/data/models/hf_cache/`。**不需要手動建立 `models--Qwen--...` 等快取內部資料夾。**

### 3.2 BLIP 影像描述模型（需連網下載）

- 模型：**BLIP Image Captioning Base**
- 官方來源：https://huggingface.co/Salesforce/blip-image-captioning-base
- 用途：將輸入的道路影像轉成文字描述。

首次使用影像描述功能時，可能另外下載 BLIP 權重，因此需要額外磁碟空間與網路連線。

### 3.3 專案提供的模型權重

以下檔案預計隨本次 GitHub 提交提供；**請以 GitHub 上實際存在的檔案為準**：

| 模型 | 相對路徑 | 用途 |
| --- | --- | --- |
| LoRA SFT | `data/models/sft_lora/` | 方法 B 的微調權重及設定 |
| YOLO | `data/models/road_yolo/best.pt` | 道路損壞偵測 |
| 本地分類器 | `data/models/system_one_local/` | 方法 D 的權重及設定 |

下載 GitHub Repository 後，上述檔案應已位於正確位置，不需要另外下載。請保留 LoRA 和本地分類器資料夾中的 `adapter_config.json`、`adapter_model.safetensors` 及其他設定檔。

**D-v2 補充實驗**：Repository 保留 `MMIP_Week9_D_v2.ipynb`、`d_system_one_v2.py` 與相關實驗結果，但不提供 `data/models/system_one_local_v2/` 權重。若需重新執行 D-v2 推論，必須重新訓練或另行取得權重。

## 4. 安裝環境

原始開發環境：

- Windows 10
- Python 3.11（Conda 環境：`MMIP`）
- PyTorch 2.5.1+cu121
- NVIDIA RTX 2060 6 GB

建議先建立或啟用相容的 Python 環境，在 `week9` 目錄執行：

```powershell
pip install -r requirements_week9.txt
```

使用 NVIDIA GPU 時，請確認 PyTorch、CUDA 和顯示卡驅動相容。不同系統可能需要調整套件版本。

## 5. 啟動網站

以下指令適用於 **Windows PowerShell**（不是 CMD）。請先切換到 `week9` 資料夾，再逐行執行：

```powershell
$env:USE_TF="0"
$env:HF_HOME=(Join-Path (Get-Location) 'data\models\hf_cache')
$env:ROAD_YOLO_WEIGHTS=(Join-Path (Get-Location) 'data\models\road_yolo\best.pt')
python app.py
```

第一次執行請保持網路連線，等待所需公開模型下載完成。啟動成功後，開啟終端機顯示的 Gradio 網址，通常是 http://127.0.0.1:7860 。

若使用 **Windows CMD**，對應的環境變數寫法為：

```cmd
set USE_TF=0
set HF_HOME=%CD%\data\models\hf_cache
set ROAD_YOLO_WEIGHTS=%CD%\data\models\road_yolo\best.pt
python app.py
```

> 若下載路徑或模型載入方式與目前程式版本不符，請以 `week9_core.py` 的實際實作為準。

## 6. 實驗資料與成果

- `week9.ipynb`：第九週主要 Notebook。
- `MMIP_Week9_D_safe_training.ipynb`、`MMIP_Week9_D_v2.ipynb`：方法 D 的補充訓練與實驗紀錄。
- `data/benchmark.csv`、`data/image_benchmark.csv`：測試資料。
- `data/results/`：Benchmark、測試紀錄及部分輸出影像。
- `RoadCare_AI_Week9_Concise_Report.docx`：實驗報告與系統架構說明。

## 7. 注意事項

1. 本系統建立的道路通報案件僅為**本機示範紀錄**，不會直接送交政府道路報修平台。
2. `data/results/demo_tickets.json` 為本機案件資料，可能含使用者輸入資訊，因此不納入 GitHub。
3. Qwen 與 BLIP 的模型檔案需額外下載；若離線使用，請先完成首次下載。
4. GitHub 一般 Git 推送對單一超過 100 MB 的檔案有限制，因此不提交 Qwen 的大型公開模型快取。
