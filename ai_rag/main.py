from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from core.config import get_settings
from core.ingestion import ingest_file
from core.query_engine import query_knowledge_base
from core.siliconflow_client import chat
from core.document_loader import SUPPORTED_SUFFIXES

app = FastAPI(title="FastAPI + LlamaIndex RAG 知识库系统", version="1.0.0")

DEBUG_HTML = """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>RAG 知识库调试页</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 1080px; margin: 32px auto; padding: 0 16px; color: #1f2937; }
    h1 { margin-bottom: 8px; }
    section { border: 1px solid #e5e7eb; border-radius: 10px; padding: 18px; margin: 18px 0; }
    label { display: block; font-weight: 700; margin: 10px 0 6px; }
    input, textarea { width: 100%; box-sizing: border-box; padding: 10px; border: 1px solid #d1d5db; border-radius: 8px; }
    textarea { min-height: 120px; font-family: Consolas, monospace; }
    button { margin-top: 12px; padding: 10px 18px; border: 0; border-radius: 8px; background: #2563eb; color: white; cursor: pointer; }
    button:disabled { background: #9ca3af; }
    pre { white-space: pre-wrap; word-break: break-word; background: #111827; color: #e5e7eb; padding: 14px; border-radius: 8px; }
    .hint { color: #6b7280; font-size: 14px; }
  </style>
</head>
<body>
  <h1>RAG 知识库调试页</h1>
  <p class="hint">支持上传 PDF/DOCX、执行知识库问答、查看 Prompt 和来源片段。</p>

  <section>
    <h2>1. 上传文档入库</h2>
    <input id="file" type="file" accept=".pdf,.docx" />
    <button onclick="uploadFile()">上传并入库</button>
    <pre id="uploadResult">等待上传...</pre>
  </section>

  <section>
    <h2>2. 知识库问答</h2>
    <label>问题</label>
    <input id="question" placeholder="请输入你的问题" />
    <label>Top K</label>
    <input id="topK" type="number" value="5" min="1" max="20" />
    <label>Prompt 模板，必须保留 {context} 和 {question}</label>
    <textarea id="promptTemplate">你是一个严谨的知识库问答助手。请只根据下面的知识库内容回答用户问题。
如果知识库内容无法支持答案，请直接说明未在知识库中找到依据。

知识库内容：
{context}

用户问题：
{question}

请给出清晰、准确、可追溯的回答。</textarea>
    <button onclick="queryKb()">开始查询</button>
    <h3>回答</h3>
    <pre id="answer">等待查询...</pre>
    <h3>完整返回</h3>
    <pre id="queryResult">等待查询...</pre>
  </section>

  <section>
    <h2>3. 直接调用 Chat API</h2>
    <label>消息 JSON</label>
    <textarea id="chatMessages">[{"role":"system","content":"你是一个有用的助手"},{"role":"user","content":"你好"}]</textarea>
    <button onclick="chatModel()">调用模型</button>
    <pre id="chatResult">等待调用...</pre>
  </section>

  <script>
    async function uploadFile() {
      const fileInput = document.getElementById('file');
      const out = document.getElementById('uploadResult');
      if (!fileInput.files.length) { out.textContent = '请先选择 PDF 或 DOCX 文件'; return; }
      const formData = new FormData();
      formData.append('file', fileInput.files[0]);
      out.textContent = '上传入库中...';
      try {
        const res = await fetch('/documents/upload', { method: 'POST', body: formData });
        const data = await res.json();
        out.textContent = JSON.stringify(data, null, 2);
      } catch (e) { out.textContent = String(e); }
    }

    async function queryKb() {
      const out = document.getElementById('queryResult');
      const answer = document.getElementById('answer');
      out.textContent = '查询中...';
      answer.textContent = '查询中...';
      try {
        const res = await fetch('/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            question: document.getElementById('question').value,
            top_k: Number(document.getElementById('topK').value || 5),
            prompt_template: document.getElementById('promptTemplate').value
          })
        });
        const data = await res.json();
        answer.textContent = data.answer || JSON.stringify(data, null, 2);
        out.textContent = JSON.stringify(data, null, 2);
      } catch (e) { out.textContent = String(e); answer.textContent = String(e); }
    }

    async function chatModel() {
      const out = document.getElementById('chatResult');
      out.textContent = '调用中...';
      try {
        const messages = JSON.parse(document.getElementById('chatMessages').value);
        const res = await fetch('/chat', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ messages })
        });
        const data = await res.json();
        out.textContent = JSON.stringify(data, null, 2);
      } catch (e) { out.textContent = String(e); }
    }
  </script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DEBUG_HTML


@app.get("/debug", response_class=HTMLResponse)
def debug() -> str:
    return DEBUG_HTML


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=20)
    prompt_template: str | None = None


class ChatRequest(BaseModel):
    messages: list[dict[str, str]]
    model: str | None = None
    temperature: float = Field(default=0.2, ge=0, le=2)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)) -> dict:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise HTTPException(status_code=400, detail="仅支持 PDF 和 DOCX 文件")

    settings = get_settings()
    upload_dir = Path(settings.upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved_path = upload_dir / Path(file.filename).name

    content = await file.read()
    saved_path.write_bytes(content)

    try:
        result = ingest_file(saved_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"文档入库失败：{exc}") from exc

    return {"message": "文档上传并入库成功", **result}


@app.post("/query")
def query(request: QueryRequest) -> dict:
    try:
        return query_knowledge_base(
            request.question,
            top_k=request.top_k,
            prompt_template=request.prompt_template,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"知识库查询失败：{exc}") from exc


@app.post("/chat")
def siliconflow_chat(request: ChatRequest) -> dict:
    try:
        return chat(
            messages=request.messages,
            model=request.model,
            temperature=request.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"模型调用失败：{exc}") from exc
