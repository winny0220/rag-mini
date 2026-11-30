"""RAG 小專案：用自己整理的課程摘要回答問題（Gemini 嵌入與生成 + Chroma）。

用法：
    export GOOGLE_API_KEY=...            # 只從環境變數讀，不寫進程式碼
    python rag_demo.py ask "為什麼正式環境不用 latest？"
    python rag_demo.py test              # 跑 tests/questions.json 的全部題目
    python rag_demo.py ask "..." --fake-embed --retrieval-only   # 不需要金鑰的離線演練

資料：
    data/cloud_deploy_summary.md   公開版資料（我自己整理的摘要）
    private_docs/*.md              選用；私有教材放這裡，已被 .gitignore 排除
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")   # 關掉 chromadb 遙測（0.6.3 會印無害的錯誤訊息）
import logging
import chromadb
from chromadb import Documents, EmbeddingFunction, Embeddings

logging.getLogger("chromadb.telemetry.product.posthog").setLevel(logging.CRITICAL)

ROOT = Path(__file__).parent
PUBLIC_DATA = ROOT / "data" / "cloud_deploy_summary.md"
PRIVATE_DIR = ROOT / "private_docs"
QUESTIONS = ROOT / "tests" / "questions.json"

EMBED_MODEL = "models/gemini-embedding-001"
GEN_MODEL = "gemini-3.1-flash-lite"   # 2025 以前的 2.x 模型對新用戶已下架
COLLECTION = "cloud_deploy"
MIN_PRIVATE_CHARS, MAX_PRIVATE_CHARS = 120, 2500


# ---------- 1. 切塊：依 Markdown 標題（## 章、### 節） ----------
def chunk_markdown(text: str, source: str) -> list[dict]:
    chunks, state = [], {"chapter": "", "section": "章首", "buf": []}

    def flush():
        body = "\n".join(state["buf"]).strip()
        if body and state["chapter"]:   # 第一個 ## 之前的檔案標題不算內容
            chunks.append({"source": source, "chapter": state["chapter"],
                           "section": state["section"], "text": body})
        state["buf"] = []

    for line in text.splitlines():
        if line.startswith("## "):
            flush()
            state["chapter"], state["section"] = line[3:].strip(), "章首"
        elif line.startswith("### "):
            flush()
            state["section"] = line[4:].strip()
        else:
            state["buf"].append(line)
    flush()
    return chunks


def load_chunks() -> list[dict]:
    chunks = chunk_markdown(PUBLIC_DATA.read_text(encoding="utf-8"), "摘要")
    if PRIVATE_DIR.is_dir():
        for path in sorted(PRIVATE_DIR.glob("*.md")):
            for c in chunk_markdown(path.read_text(encoding="utf-8"), "私有教材"):
                n = len(c["text"])
                if c["section"] in ("章首", "學習目標"):
                    continue
                if n < MIN_PRIVATE_CHARS or n > MAX_PRIVATE_CHARS:
                    continue
                chunks.append(c)
    return chunks


# ---------- 2. 嵌入：文件用 document 模式，問題用 query 模式 ----------
class GeminiEmbedding(EmbeddingFunction):
    def __init__(self, client):
        self.client = client
        self.document_mode = True

    def __call__(self, input: Documents) -> Embeddings:
        from google.genai import types
        task = "retrieval_document" if self.document_mode else "retrieval_query"
        for attempt in range(4):
            try:
                r = self.client.models.embed_content(
                    model=EMBED_MODEL, contents=input,
                    config=types.EmbedContentConfig(task_type=task))
                return [e.values for e in r.embeddings]
            except Exception as e:  # 503 忙碌、逾時：等一下再試
                from google.genai import errors
                if isinstance(e, errors.ClientError) or attempt == 3:
                    raise   # 401/400/404 這類錯誤重試也沒用，直接停下顯示原因
                print(f"嵌入失敗（{type(e).__name__}），10 秒後重試", file=sys.stderr)
                time.sleep(10)


class FakeEmbedding(EmbeddingFunction):
    """離線演練用：字元雙連詞雜湊。只用來檢查程式流程，檢索品質不代表真實結果。"""
    def __init__(self):
        self.document_mode = True

    def __call__(self, input: Documents) -> Embeddings:
        out = []
        for t in input:
            v = [0.0] * 256
            for a, b in zip(t, t[1:]):
                v[zlib.crc32(f"{a}{b}".encode()) % 256] += 1.0
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / norm for x in v])
        return out


# ---------- 3. 建書架、檢索、生成 ----------
def build_shelf(embed_fn, chunks):
    client = chromadb.Client(chromadb.config.Settings(anonymized_telemetry=False))
    col = client.get_or_create_collection(name=COLLECTION, embedding_function=embed_fn)
    embed_fn.document_mode = True
    B = 20
    for s in range(0, len(chunks), B):
        part = chunks[s:s + B]
        col.upsert(
            documents=[c["text"] for c in part],
            metadatas=[{"source": c["source"], "chapter": c["chapter"], "section": c["section"]} for c in part],
            ids=[f"{c['source']}-{s + i}" for i, c in enumerate(part)],
        )
    return col


def retrieve(col, embed_fn, question, n=3):
    embed_fn.document_mode = False
    r = col.query(query_texts=[question], n_results=n)
    return list(zip(r["documents"][0], r["metadatas"][0], r["distances"][0]))


def build_prompt(question, hits):
    ctx = "\n\n".join(f"【來源：{m['source']}・{m['section']}】\n{d}" for d, m, _ in hits)
    return f"""你是課程助教。只能根據【資料】回答，用繁體中文，3 句內。
資料裡沒有答案就說「資料中沒有找到」，不要自己補。

【資料】
{ctx}

【問題】{question}"""


def generate(client, prompt, tries=5, wait=20):
    import httpx
    from google.genai import errors
    for i in range(tries):
        try:
            return client.models.generate_content(model=GEN_MODEL, contents=prompt).text
        except (errors.ServerError, httpx.TimeoutException) as e:
            print(f"第 {i + 1} 次失敗（{type(e).__name__}），{wait} 秒後重試", file=sys.stderr)
            time.sleep(wait)
    return "（模型暫時忙碌，請稍後再試）"


def make_client():
    key = os.environ.get("GOOGLE_API_KEY")
    if not key:
        sys.exit("找不到環境變數 GOOGLE_API_KEY（金鑰只從環境變數讀取，不要寫進程式碼）")
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))


def answer(question, col, embed_fn, client, retrieval_only):
    hits = retrieve(col, embed_fn, question)
    for d, m, dist in hits:
        print(f"  [{m['source']}/{m['chapter'][:12]}] {m['section'][:24]}  距離 {dist:.3f}")
    if retrieval_only:
        return None
    return generate(client, build_prompt(question, hits))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["ask", "test"])
    p.add_argument("question", nargs="?")
    p.add_argument("--fake-embed", action="store_true", help="離線演練，不呼叫嵌入 API")
    p.add_argument("--retrieval-only", action="store_true", help="只做檢索，不呼叫生成模型")
    args = p.parse_args()

    client = None if args.fake_embed and args.retrieval_only else make_client()
    embed_fn = FakeEmbedding() if args.fake_embed else GeminiEmbedding(client)
    chunks = load_chunks()
    print(f"載入 {len(chunks)} 塊（" + "、".join(sorted({c['source'] for c in chunks})) + "）")
    col = build_shelf(embed_fn, chunks)

    if args.command == "ask":
        if not args.question:
            sys.exit("請提供問題：python rag_demo.py ask \"你的問題\"")
        print("\n問題：", args.question)
        a = answer(args.question, col, embed_fn, client, args.retrieval_only)
        if a:
            print("回答：", a)
        return

    has_private = any(c["source"] == "私有教材" for c in chunks)
    for t in json.loads(QUESTIONS.read_text(encoding="utf-8")):
        if t["needs_private_docs"] and not has_private:
            print(f"\n[{t['id']}] 略過（需要 private_docs/ 私有教材）：{t['question']}")
            continue
        print(f"\n[{t['id']}] 問題：{t['question']}")
        a = answer(t["question"], col, embed_fn, client, args.retrieval_only)
        if a:
            print("回答：", a)
        print("標準答案要點：", t["standard_points"])
        time.sleep(2)


if __name__ == "__main__":
    main()
