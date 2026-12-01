# RAG 小專案：課程知識問答助手

用 RAG（檢索增強生成）讓模型「只根據我整理的課程摘要」回答問題，資料裡沒有的就說沒有。

> 狀態（2026-12-01）：**已部署上線** → Demo：https://rag-mini-winny.onrender.com
> 流程：Kaggle notebook 驗證 → 整理成 `rag_demo.py` → FastAPI 服務化 → Docker 容器化 → GitHub Actions CI（冒煙測試）→ 發布至 GHCR → 部署至 Render。
>
> ⏳ 使用免費方案，閒置一段時間會休眠，第一次開啟可能要等約 50 秒。

## 它做什麼

~~~
問題 ──嵌入(query)──▶ Chroma 書架 ──取最像的 3 塊──▶ 組成提示詞 ──▶ Gemini 生成 ──▶ 答案
                          ▲
   摘要（依標題切塊）──嵌入(document)┘
~~~

| 步驟 | 做法 |
|---|---|
| 切塊 | 依 Markdown 標題切（`##` 章、`###` 節），一塊一個主題 |
| 嵌入 | `gemini-embedding-001`；文件用 document 模式、問題用 query 模式，兩邊用同一個模型 |
| 書架 | Chroma（記憶體內，程式結束就清空）；距離越小越相似 |
| 生成 | `gemini-3.1-flash-lite`；提示詞要求「只能根據資料回答，沒有就說資料中沒有找到」 |
| 容錯 | 模型暫時忙碌（503）、逾時時自動重試 |

## 怎麼跑

~~~bash
pip install -r requirements.txt
export GOOGLE_API_KEY=你的金鑰          # 只從環境變數讀；Codespaces 請放在 Secrets
python rag_demo.py ask "為什麼正式環境不用 latest？"
python rag_demo.py test                 # 跑 tests/questions.json 全部題目
~~~

沒有金鑰也能先看流程（假嵌入，檢索品質不代表真實結果）：

~~~bash
python rag_demo.py test --fake-embed --retrieval-only
~~~

## 資料與授權

- `data/cloud_deploy_summary.md`：**我自己整理的**課程摘要（6 條核心觀念、3 題面試備答），是公開版唯一的資料來源。
- `private_docs/`：選用。課程教材屬老師的智慧財產，**不在本 repo**，已列入 `.gitignore`。放入 `.md` 檔後腳本會一併載入（過短、過長的段落會被略過）。

## 測試報告（2026-11-30）

方法：每題先寫「我的標準答案要點」，再比對模型回答，分成：一致、部分涵蓋、錯誤、幻覺（答了資料裡沒有的內容）。

**Codespaces 實跑（`python rag_demo.py test`，公開版資料：摘要 9 塊）**

| # | 題目 | 檢索第 1 名距離 | 結果 |
|---|---|---|---|
| 1 | 為什麼要用多階段建置 | — | 略過（需要私有教材；Kaggle 版加入教材後為「部分涵蓋」） |
| 2 | 為什麼金鑰不能寫進 Dockerfile | 0.461 | 部分涵蓋（缺「映像會被下載」、`.dockerignore`） |
| 3 | 正式環境為什麼不要用 latest | 0.365 | 一致（含「批號」比喻） |
| 4 | CI 流程要怎麼處理 API 金鑰 | 0.326 | 大致一致（缺「先寫忽略清單」） |
| 5 | PaaS 和自己用 Docker 部署怎麼選 | 0.375 | 一致 |
| 6 | Kubernetes 的 Pod 要怎麼設定副本數（近距離反例） | 0.720 | 正確回答「資料中沒有找到」 |
| 7 | 怎麼用 Terraform 建立 AWS 的 VPC（遠距離反例） | 0.808 | 正確回答「資料中沒有找到」 |

**結果：0 錯誤、0 幻覺；兩題反例都正確拒答。** Kaggle notebook（摘要 9 塊＋教材 39 塊）的結論相同。

觀察：
- 「部分涵蓋」的缺漏主要是資料沒收：`.dockerignore`、「映像會被下載」不在公開版資料中，模型沒有自行補上，符合「只根據資料回答」的要求。
- 兩種反例刻意設計：「主題相近但細節不存在」（資料提到 K8s，但沒有 Pod 操作）與「完全無關」。
- 檢索距離（本次 7 題的觀察，**不是通用門檻**）：明確命中約 0.33～0.38；相關但分散在多塊約 0.46；資料裡沒有但主題相近約 0.72；完全無關約 0.81 以上。

## v2：API 服務與雲端部署（2026-12-01）

把 `rag_demo.py` 驗證過的流程包成 FastAPI 服務，沿用我在 codespaces-lab 練過的容器化與 CI 流程。

| 端點 | 用途 |
|---|---|
| `GET /healthz` | 健康檢查（容器、CI、部署平台都靠它） |
| `GET /version` | 回報 commit SHA 與模式（live／mock），回溯後確認版本 |
| `POST /api/ask` | `{"question": "..."}` → 回答＋參考段落（來源、小節、距離） |
| `GET /` | 簡單的問答網頁 |

**兩種模式**
- live：有 `GOOGLE_API_KEY` → Gemini 嵌入檢索＋生成回答
- mock：沒有金鑰（例如 CI）→ 離線嵌入做檢索，只回傳段落；回應帶 `is_mock` 與 `reason`，不會「看起來正常其實是示範模式」
- 金鑰失效、模型忙碌時降級並回報原因，服務不中斷

~~~bash
uvicorn app.main:app --port 8000                      # 本機
docker build -t rag-mini . && docker run -p 8000:8000 -e GOOGLE_API_KEY rag-mini
~~~

**CI（GitHub Actions）**：建映像 → 冒煙測試（不放金鑰：確認服務啟動、版本正確、處於示範模式、書架找得到 3 段）→ 通過才以 commit SHA 推到 GHCR。私有教材被 `.dockerignore` 排除，不會進映像。

**部署（Render）**

~~~
GitHub push → Actions：建置＋冒煙測試 → GHCR（標籤：commit SHA、latest）→ Render 拉指定 SHA 的映像 → 對外服務
~~~

- Render 直接使用 CI 測過的映像（Existing Image），不在平台上重新建置，確保「測過的就是上線的」。
- 正式部署指定**完整 commit SHA**，不用 `latest`：出問題時能追溯是哪一版，也能換回舊 SHA 回溯。
- 金鑰只在 Render 的環境變數注入，不在映像與程式碼中；健康檢查路徑 `/healthz`。
- 上線驗證（12/1，手機從外部網路測試）：正題「正式環境為什麼不要用 latest？」回答有根據；反例「Kubernetes 的 Pod 要怎麼設定副本數？」正確回答「資料中沒有找到」。

## 除錯紀錄

- **模型下架**：`gemini-2.5-flash` 對新用戶回 404，改用 `gemini-3.1-flash-lite`。
- **Google 暫時忙碌**：生成端常見 503 與 ReadTimeout，加入自動重試（最多 5 次、每次 20 秒）後，7 題都順利完成。
- **首次發布 GHCR 被拒（denied）**：建置與冒煙測試都通過，只有推送被拒。比對兩個 repo 的 Actions 權限設定一致（都靠 workflow 的 `packages: write`），並發現套件其實已建立、只是沒有標籤，判斷為首次建立套件時的暫時性錯誤；重跑後通過。
- **金鑰 401**：在 Codespaces 回 `401 ACCESS_TOKEN_TYPE_UNSUPPORTED`。先懷疑新的 `AQ.` 金鑰格式不被支援（升級 SDK 無效），最後比對金鑰長度發現 Codespaces 的是 106、Kaggle 的是 53，原來是貼上時貼了兩次。教訓：先檢查實際狀態（長度、開頭），不要只看錯誤訊息猜原因。程式也改成遇到 401/400/404 直接停下顯示原因。

## 限制（誠實版）

- 題目少（7 問）、每題只用一種問法；同一個主題換問法，距離會變。
- 每次執行的回答用字略有不同（生成模型的特性），結果是依當次輸出判讀。
- 第 3、4、5 題的標準答案與資料出自同一份摘要，通過代表「找對段落並轉述」，不代表理解或推理能力。
- 「引用」顯示的是檢索到的前 3 塊，不是模型真正用到的；答案是「沒有找到」時，引用仍會列出不相關的段落。
- 書架存在記憶體，每次啟動都重建（需要呼叫嵌入 API）；免費方案休眠後醒來也會重建，所以第一次回應較慢。
- Demo 是公開網址，每次提問都會使用我的 Gemini API 額度，目前沒有做次數限制；若額度用完或金鑰移除，服務會自動切到示範模式（只顯示檢索段落）。
- Render 目前手動指定 SHA 更新版本，尚未自動部署。
- 模型名稱會隨 Google 調整而下架，需要時請改 `rag_demo.py` 的 `GEN_MODEL`。

## 金鑰與隱私

- 金鑰只從環境變數 `GOOGLE_API_KEY` 讀取，不寫進程式碼、不印出；`.gitignore` 已排除 `.env`。
- 送進 Google API 的是資料段落與問題；請勿放入身分證字號、電話、帳號等個資。

## 之後想做

- ~~包成 FastAPI、Docker 封裝、部署上線~~（2026-12-01 完成）
- 加入其他課程（資料分析與視覺化、Kaggle 深度學習實戰），以 `source` 標籤區分科目。
- 公開 Demo 加上次數限制，避免額度被濫用。
- 書架改成啟動時自動建好或存檔，避免每次重建。
- 擴充測試：每題多種問法、需要推理的題目，並加上檢索距離門檻（先蒐集更多資料再決定數值）。
