# MMIP 第十週作業包說明

**請先看根目錄的 `week10.ipynb` 與 `MMIP_Week10_實驗報告.docx`。**

## 評分項目與對應檔案

| 老師作業 | 檔案 |
|---|---|
| 作業一：200+ Embeddings、多輪 RAG、Reference | `qa/qa_dataset.csv`（324 問句、81 不同知識事實）、`qa/benchmark.csv`、Notebook 第 1 章 |
| 作業一進階：Chunk/Overlap/Top-K、Prompt、UI | `results/chunk_overlap_topk.csv`、`results/prompting_comparison.csv`、Notebook ipywidgets |
| 作業二：自行錄製有聲與無聲影片，VideoRAG | `video/*.mp4`（**僅合成示範，不是本人錄製**）、`video/README_Replace_Videos.md`、Notebook 第 2 章 |
| 作業三：RAGAS/ARES 等評估、VideoRAG 評估 | `results/qa_retrieval_benchmark.csv`、`results/ragas_inspired_proxy.csv`、`results/video_eval.csv`、Notebook 第 3 章 |
| 作業四：GraphRAG、至少 20 QA | `graph/span_nodes.csv`、`graph/span_edges.csv`、`graph/span_benchmark.csv`（26 題） |

## 使用方法（Windows）

1. 解壓到 `D:\project\MMIP\week10`，或任何你喜歡的專案目錄。維持 `week10.ipynb` 和 `data/` 同層。
2. 開啟 Anaconda Prompt 並執行 `conda activate MMIP`。
3. `python -m pip install -r data/requirements.txt`。
4. JupyterLab 以 MMIP kernel 開啟 `week10.ipynb`，選單 `Run > Run All Cells`。
5. 查看 `data/results/metrics_summary.json` 與各項 CSV；Word 報告記錄了本次離線實驗成果。

## 必須自行完成／需要選用的事項

- **自行錄製兩部影片：**老師要求真人自行錄製，有聲與無聲操作各一，請按 `video/README_Replace_Videos.md` 更換示範影片並重新測試。
- **正式 RAGAS：**目前有 `run_real_ragas_faithfulness()` 程式入口，但沒有 API Key，未執行 RAGAS LLM Judge。`ragas_inspired_proxy.csv` **不是 RAGAS 官方分數**。可設定 `GEMINI_API_KEY`、安裝 ragas/google-genai，再開啟 Notebook 的 `RUN_PAID_RAGAS` 開關。
- **選用真實語意 Embedding：**Notebook 可把 `USE_MULTILINGUAL_E5=True`，下載預訓練多語言 E5 模型，通常會比純 TF-IDF+SVD 更適合自然語言檢索。第一次下載需要網路。
- **SPAN 原文：**人工 Graph 資料已提供；如需核對原論文，`source/SPAN_source_notes.md` 含官方 PDF 連結。因本環境無法下載該論文的 PDF，因此未將 PDF 內嵌。

## 使用內容的誠實性說明

這是能在無 API、無預訓練模型權重狀況下跑通的可重現基線。不可將離線 `extractive` 回答說成 Gemini 生成、將 HSV 影片分析說成完整 VideoRAG 論文重現、將 Rule-based GraphQA 說成 Microsoft GraphRAG 全域圖推理，或將合成影片說成使用者自行拍攝。
