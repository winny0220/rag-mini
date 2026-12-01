"""RAG 問答服務（v2）：把 rag_demo.py 驗證過的流程包成 API。

模式：
- live：有 GOOGLE_API_KEY → Gemini 嵌入檢索 + Gemini 生成回答
- mock：沒有金鑰（例如 CI）→ 離線嵌入做檢索，只回傳找到的段落，不生成回答

錯誤處理沿用 codespaces-lab 的原則：
- 執行期錯誤（金鑰失效、模型忙碌、網路中斷）→ 降級並回報原因，服務不中斷
- 回應一律帶 is_mock 與 reason，避免「看起來正常其實是示範模式」
"""
import logging
import os

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import rag_demo as rag

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("app")

GIT_SHA = os.getenv("GIT_SHA", "dev")  # 建置時由 CI 寫入，用來證明「線上跑的是哪一版」
MOCK_ANSWER = "【示範模式】目前沒有連上模型，以下只列出檢索到的段落。設定 GOOGLE_API_KEY 後即可取得生成的回答。"


def _make_client():
    """有金鑰才建立 Gemini 客戶端；沒有金鑰回傳 None（不像 CLI 版直接結束程式）。"""
    key = os.getenv("GOOGLE_API_KEY")
    if not key:
        return None
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))


def _build_state():
    """啟動時建書架（記憶體內，每次啟動重建）。live 建失敗就降級成 mock，服務照樣起來。"""
    chunks = rag.load_chunks()
    client = _make_client()
    if client is not None:
        try:
            embed_fn = rag.GeminiEmbedding(client)
            col = rag.build_shelf(embed_fn, chunks)
            return dict(mode="live", reason=None, client=client, embed_fn=embed_fn, col=col, n=len(chunks))
        except Exception as exc:  # 金鑰失效、網路中斷：降級，不讓整個服務起不來
            log.error("live 書架建置失敗，改用示範模式：%s", type(exc).__name__)
            reason = f"嵌入失敗（{type(exc).__name__}），改用示範模式"
    else:
        reason = "未設定 GOOGLE_API_KEY"
    embed_fn = rag.FakeEmbedding()
    col = rag.build_shelf(embed_fn, chunks)
    return dict(mode="mock", reason=reason, client=None, embed_fn=embed_fn, col=col, n=len(chunks))


STATE = _build_state()
log.info("startup version=%s mode=%s chunks=%d", GIT_SHA, STATE["mode"], STATE["n"])  # 絕不記錄金鑰

app = FastAPI(title="RAG 課程知識問答助手")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=500)


@app.get("/healthz")
def healthz() -> dict[str, str]:
    """健康檢查：容器、CI 與部署平台都靠它判斷服務是否活著。"""
    return {"status": "ok"}


@app.get("/version")
def version() -> dict[str, object]:
    """版本資訊：回溯後用它確認實際執行的版本與模式。"""
    return {"git_sha": GIT_SHA, "mode": STATE["mode"], "chunks": STATE["n"]}


@app.post("/api/ask")
def api_ask(req: AskRequest) -> dict[str, object]:
    s = STATE
    try:
        hits = rag.retrieve(s["col"], s["embed_fn"], req.question)
    except Exception as exc:
        log.error("檢索失敗：%s", type(exc).__name__)
        return {"answer": None, "sources": [], "is_mock": s["mode"] == "mock",
                "reason": f"檢索失敗（{type(exc).__name__}）"}

    sources = [{"source": m["source"], "section": m["section"], "distance": round(d, 3), "text": doc}
               for doc, m, d in hits]

    if s["mode"] == "mock":
        return {"answer": MOCK_ANSWER, "sources": sources, "is_mock": True, "reason": s["reason"]}

    try:  # API 版縮短重試，避免使用者等太久
        answer = rag.generate(s["client"], rag.build_prompt(req.question, hits), tries=2, wait=5)
    except Exception as exc:  # 401/404 等重試也沒用的錯誤
        log.error("生成失敗：%s", type(exc).__name__)
        return {"answer": None, "sources": sources, "is_mock": False,
                "reason": f"生成失敗（{type(exc).__name__}），請看檢索到的段落"}
    return {"answer": answer, "sources": sources, "is_mock": False, "reason": None}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RAG 課程知識問答助手</title>
<h1>RAG 課程知識問答助手</h1>
<p>只根據我整理的「雲端部署與容器化」課程摘要回答；資料裡沒有的會說沒有。</p>
<textarea id="q" rows="3" style="width:100%">正式環境為什麼不要用 latest？</textarea>
<button onclick="send()">送出</button><pre id="a" style="white-space:pre-wrap"></pre>
<script>
async function send() {
  const a = document.getElementById('a'); a.textContent = '查詢中…';
  try {
    const r = await fetch('/api/ask', {method:'POST', headers:{'Content-Type':'application/json'},
      body: JSON.stringify({question: document.getElementById('q').value})});
    if (!r.ok) { a.textContent = '請求失敗：HTTP ' + r.status; return; }
    const d = await r.json();
    let out = (d.is_mock ? '[示範模式：' + d.reason + ']\\n' : '') + (d.answer || d.reason || '') + '\\n\\n參考段落：\\n';
    for (const s of d.sources) out += '・' + s.source + '／' + s.section + '（距離 ' + s.distance + '）\\n';
    a.textContent = out;
  } catch (e) { a.textContent = '連線失敗：' + e; }
}
</script>"""
