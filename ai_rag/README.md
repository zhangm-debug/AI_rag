# FastAPI + LlamaIndex RAG 知识库系统

这是一个基于 **FastAPI + LlamaIndex + Milvus + 硅基流动大模型** 的 RAG 知识库系统，支持上传 PDF/DOCX 文档、自动分块、写入远程 Milvus 向量库，并通过“向量检索 + BM25 关键词检索”的混合检索方式召回知识片段，最后结合自定义 Prompt 模板调用大模型生成最终回答。

## 功能特性

- 支持 PDF 文档加载：`llama-index-readers-smart-pdf-loader`
- 支持 DOCX 文档加载：`llama-index-readers-file`
- 支持文档自动分块，并为每个分块写入可回溯 metadata
- 支持远程 Milvus 向量库写入和检索
- 支持硅基流动 Chat Completions 大模型调用
- 支持硅基流动 Embeddings 向量模型调用
- 支持“向量检索 + BM25”混合检索
- 支持可配置 Prompt 模板
- 内置简单 Web 调试页面
- 支持查看最终回答、Prompt、召回片段和 metadata

## 项目结构

```text
.
├── main.py                         # FastAPI 入口和调试页面
├── requirements.txt                # Python 依赖
├── .env.example                    # 环境变量示例
├── core/
│   ├── __init__.py
│   ├── config.py                   # 系统配置
│   ├── document_loader.py          # PDF/DOCX 文档加载
│   ├── chunker.py                  # 文档分块和 metadata 补充
│   ├── embeddings.py               # 硅基流动 Embedding 封装
│   ├── llm.py                      # LlamaIndex LLM 配置
│   ├── siliconflow_client.py       # 硅基流动 Chat API 调用
│   ├── vector_store.py             # Milvus 向量库配置
│   ├── ingestion.py                # 文档入库流程
│   ├── retriever.py                # 向量 + BM25 混合检索
│   ├── postprocessor.py            # 检索结果后处理过滤
│   ├── prompt_template.py          # Prompt 模板渲染
│   └── query_engine.py             # RAG 问答流程
├── uploads/                        # 上传文件保存目录
└── storage/                        # LlamaIndex 本地 docstore/index metadata
```

## 环境要求

- Python 3.10+
- 可访问远程 Milvus 服务
- 可访问硅基流动 API

当前默认配置：

```text
Milvus Host: 49.232.193.22
Milvus Port: 19530
Milvus Collection: rag_knowledge_base
LLM Model: deepseek-ai/DeepSeek-V3.2
Embedding Model: BAAI/bge-m3
```

## 安装与启动

### 1. 创建虚拟环境

```powershell
cd d:\ai_rag
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

如果使用 conda：

```powershell
conda create -n ai_rag python=3.10 -y
conda activate ai_rag
```

### 2. 安装依赖

```powershell
pip install -r requirements.txt
```

### 3. 配置环境变量

可以复制 `.env.example` 为 `.env`：

```powershell
copy .env.example .env
```

核心配置项：

```env
SILICONFLOW_API_KEY=你的硅基流动API_KEY
SILICONFLOW_BASE_URL=https://api.siliconflow.cn/v1
LLM_MODEL=deepseek-ai/DeepSeek-V3.2
EMBED_MODEL=BAAI/bge-m3
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION=rag_knowledge_base
MILVUS_DIM=1024
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=5
UPLOAD_DIR=uploads
STORAGE_DIR=storage
```

### 4. 启动服务

```powershell
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

启动后访问：

```text
http://127.0.0.1:8000/debug
```

或：

```text
http://127.0.0.1:8000/
```

## 调试页面说明

内置调试页面提供三块功能：

1. 上传文档入库
   - 选择 PDF 或 DOCX
   - 点击上传
   - 系统自动加载、分块、生成向量、写入 Milvus，并保存本地 docstore

2. 知识库问答
   - 输入问题
   - 设置 Top K
   - 可直接编辑 Prompt 模板
   - 返回最终答案、实际 Prompt、召回来源和 metadata

3. 直接调用 Chat API
   - 输入 messages JSON
   - 直接测试硅基流动大模型接口

## API 说明

### 健康检查

```http
GET /health
```

返回：

```json
{
  "status": "ok"
}
```

### 上传文档

```http
POST /documents/upload
Content-Type: multipart/form-data
```

参数：

| 参数 | 类型 | 说明 |
|---|---|---|
| file | File | PDF 或 DOCX 文件 |

返回示例：

```json
{
  "message": "文档上传并入库成功",
  "file_path": "D:\\ai_rag\\uploads\\demo.docx",
  "documents": 1,
  "chunks": 12,
  "metadata_preview": {
    "source_file": "demo.docx",
    "source_path": "D:\\ai_rag\\uploads\\demo.docx",
    "file_type": "docx",
    "document_index": 0,
    "ingest_batch_id": "xxxx",
    "chunk_index": 0,
    "chunk_id": "xxxx"
  }
}
```

### 知识库问答

```http
POST /query
Content-Type: application/json
```

请求示例：

```json
{
  "question": "这份报告主要分析了什么？",
  "top_k": 5,
  "prompt_template": "你是知识库助手，请根据资料回答问题。\n资料：\n{context}\n\n问题：{question}"
}
```

返回示例：

```json
{
  "answer": "最终回答内容",
  "prompt": "实际发送给大模型的完整 Prompt",
  "sources": [
    {
      "score": 0.83,
      "text": "召回的文本片段",
      "metadata": {
        "source_file": "demo.docx",
        "source_path": "D:\\ai_rag\\uploads\\demo.docx",
        "file_type": "docx",
        "chunk_index": 0,
        "chunk_id": "xxxx"
      }
    }
  ],
  "retrieved_count": 5,
  "postprocessed_count": 3,
  "raw_llm_response": {}
}
```

### 直接调用大模型

```http
POST /chat
Content-Type: application/json
```

请求示例：

```json
{
  "messages": [
    {"role": "system", "content": "你是一个有用的助手"},
    {"role": "user", "content": "你好"}
  ],
  "temperature": 0.2
}
```

## 上传文档流程

```mermaid
flowchart TD
    A[用户在调试页选择 PDF/DOCX] --> B[POST /documents/upload]
    B --> C[保存原始文件到 uploads]
    C --> D{判断文件类型}
    D -->|PDF| E[SmartPDFLoader 加载 PDF]
    D -->|DOCX| F[DocxReader 加载 DOCX]
    E --> G[生成 LlamaIndex Document]
    F --> G
    G --> H[SentenceSplitter 文档分块]
    H --> I[为每个 chunk 写入 metadata]
    I --> J[调用硅基流动 Embedding API]
    J --> K[向量写入远程 Milvus]
    I --> L[节点写入本地 docstore]
    K --> M[持久化 storage]
    L --> M
    M --> N[返回入库结果]
```

### 入库时保存的 metadata

每个分块都会写入 metadata，便于后续回溯来源：

| 字段 | 说明 |
|---|---|
| source_file | 原始文件名 |
| source_path | 原始文件路径 |
| file_type | 文件类型，pdf/docx |
| document_index | 文档序号 |
| ingest_batch_id | 本次入库批次 ID |
| chunk_index | 分块序号 |
| chunk_id | 分块节点 ID |

## 问答流程

```mermaid
flowchart TD
    A[用户输入问题] --> B[POST /query]
    B --> C[加载远程 Milvus 向量索引]
    B --> D[加载本地 docstore]
    C --> E[硅基流动 Embedding 将问题向量化]
    E --> F[Milvus 向量相似度检索]
    D --> G{docstore 是否有文本节点}
    G -->|有| H[BM25 关键词检索]
    G -->|无| I[退化为纯向量检索]
    F --> J[QueryFusionRetriever 融合排序]
    H --> J
    I --> K[获得召回片段]
    J --> P[后处理器两层分数过滤]
    P --> K
    K --> L[拼接 context]
    L --> M[渲染 Prompt 模板]
    M --> N[调用硅基流动 Chat Completions]
    N --> O[返回 answer + prompt + sources + metadata]
```

## RAG 总体架构

```mermaid
flowchart LR
    U[用户/调试页面] --> API[FastAPI]
    API --> Loader[文档加载器]
    Loader --> Splitter[分块器]
    Splitter --> Embed[硅基流动 Embedding]
    Embed --> Milvus[(远程 Milvus 向量库)]
    Splitter --> Docstore[(本地 docstore)]

    U --> Query[知识库问题]
    Query --> API
    API --> EmbedQ[问题向量化]
    EmbedQ --> Milvus
    API --> BM25[BM25 检索]
    Docstore --> BM25
    Milvus --> Fusion[融合排序]
    BM25 --> Fusion
    Fusion --> Post[后处理过滤]
    Post --> Prompt[Prompt 模板]
    Prompt --> LLM[硅基流动大模型]
    LLM --> Answer[最终回答]
```

## Prompt 模板机制

默认 Prompt 位于 `core/config.py`：

```text
你是一个严谨的知识库问答助手。请只根据下面的知识库内容回答用户问题。
如果知识库内容无法支持答案，请直接说明未在知识库中找到依据。

知识库内容：
{context}

用户问题：
{question}

请给出清晰、准确、可追溯的回答。
```

模板中必须保留两个占位符：

| 占位符 | 说明 |
|---|---|
| `{context}` | 混合检索召回的知识库文本 |
| `{question}` | 用户输入的问题 |

调试页面和 `/query` 接口都可以传入自定义 `prompt_template`，用于控制最终回答风格。

## 算法能力说明

### 1. 文档分块能力

系统使用 LlamaIndex 的 `SentenceSplitter` 对文档进行切分。

默认参数：

```text
chunk_size = 800
chunk_overlap = 120
```

能力特点：

- 将长文档拆成适合向量化和大模型上下文输入的小块
- 通过 overlap 保留上下文连续性，减少边界信息丢失
- 每个 chunk 都带有来源 metadata，便于定位原文

### 2. 向量检索能力

向量检索流程：

1. 使用硅基流动 Embedding 模型将文本转换成向量
2. 将文档向量写入 Milvus
3. 查询时将问题转换成向量
4. 在 Milvus 中进行相似度搜索

能力特点：

- 擅长语义相似问题
- 用户问题和原文不完全一致时也能召回相关内容
- 适合长文本、自然语言问答、语义搜索

示例：

```text
问题：这份报告讲的是哪个时间段？
原文：本次分析覆盖 9 月 30 日至 10 月 7 日...
```

即使问题没有完全匹配原文字面表达，也可以通过语义相似召回。

### 3. BM25 关键词检索能力

BM25 是经典关键词检索算法，依赖本地 `storage/docstore.json` 中保存的文本节点。

能力特点：

- 擅长精确关键词匹配
- 对编号、专有名词、时间、数值更敏感
- 能弥补纯向量检索对精确词召回不足的问题

示例：

```text
问题：1130 平盘阶段的数据是什么？
```

BM25 对 `1130`、`平盘` 这类关键词会更敏感。

### 4. 混合检索能力

系统使用 LlamaIndex 的 `QueryFusionRetriever` 融合：

- Milvus 向量检索结果
- BM25 关键词检索结果

融合方式：

```text
mode = reciprocal_rerank
```

能力特点：

- 同时利用语义召回和关键词召回
- 提高召回稳定性
- 对中文报告、技术文档、指标数据类文档更友好
- 当本地 docstore 为空时，会自动退化为纯向量检索，避免 BM25 空语料报错

### 5. 后处理过滤能力

混合检索后，系统会经过 `ScoreFilterPostprocessor` 做两层过滤，进一步剔除低质量召回片段。

第一层：绝对分数阈值。

```text
rerank_absolute_score_threshold = 0.28
```

作用：过滤掉明显不相关的文档片段。分数低于 `0.28` 的节点会被直接丢弃。

示例：

```text
原始分数：[0.85, 0.72, 0.45, 0.23, 0.15]
过滤后：  [0.85, 0.72, 0.45]
```

第二层：相对分数差异。

```text
rerank_relative_score_threshold = 0.5
```

作用：确保文档质量连续，避免质量断层。系统会以最高分文档为基准，计算：

```text
相对差异 = (最高分 - 当前分) / 最高分
```

如果相对差异超过 `50%`，说明质量下降明显，停止继续添加后续文档。

示例：

```text
文档A: 0.85，基准，保留
文档B: 0.72，差异 15.3%，保留
文档C: 0.45，差异 47.1%，保留
文档D: 0.35，差异 58.8%，停止
```

为什么使用相对差异：

- 能适应不同检索器的分数分布
- 在高分区间和低分区间都能工作
- 更符合对召回质量断层的判断

当前后处理器是轻量分数过滤器，不依赖本地重排模型。如果后续需要 `SentenceTransformerRerank`，可以在该过滤器之前或之后继续接入语义重排序。

### 6. Prompt 控制能力

系统不会直接把检索结果原样返回，而是：

1. 检索相关文本片段
2. 拼接为 `context`
3. 渲染用户配置的 Prompt 模板
4. 交给大模型生成最终答案

这样可以控制：

- 回答风格
- 是否只基于知识库回答
- 是否输出来源依据
- 是否输出结构化结果
- 是否要求无法回答时明确说明

## 本地 storage 和远程 Milvus 的关系

系统同时使用两个存储：

| 存储 | 位置 | 用途 |
|---|---|---|
| Milvus | 远程 `49.232.193.22:19530` | 保存向量，用于语义检索 |
| storage | 本地 `./storage` | 保存 docstore 和 index metadata，用于 BM25 和来源回溯 |

注意：

- `storage` 目录存在不代表向量写在本地
- 向量数据写入远程 Milvus
- `storage/docstore.json` 保存文本节点，是 BM25 必需的数据
- 如果 `docstore.json` 是 `{}`，BM25 没有语料，会退化为纯向量检索

## 常见问题

### 1. 为什么出现 `No module named 'pkg_resources'`？

缺少 `setuptools`。已在依赖中添加：

```text
setuptools==75.6.0
```

执行：

```powershell
pip install setuptools==75.6.0
```

### 2. 为什么提示没有 PyTorch/TensorFlow/Flax？

这是 `transformers` 的提示，不是错误。当前项目使用线上硅基流动模型，不需要本地运行 PyTorch 模型，可以忽略。

### 3. 为什么出现本地 `milvus_llamaindex.db`？

这是 Milvus Lite 的本地数据库。之前如果没有显式使用远程 `uri`，LlamaIndex 可能会默认创建本地 Milvus Lite。

当前系统已经使用：

```text
http://49.232.193.22:19530
```

作为远程 Milvus 地址。

### 4. 为什么 `docstore.json` 之前是空的？

因为旧入库逻辑只把向量写入 Milvus，没有显式把节点写入本地 docstore。

当前入库逻辑已增加：

```python
storage_context.docstore.add_documents(nodes)
```

重新上传文档后，`storage/docstore.json` 会保存文本节点。

### 5. 为什么 BM25 有时不会启用？

如果本地 docstore 为空，系统会自动退化为纯向量检索。

重新上传文档并确认 `storage/docstore.json` 有内容后，BM25 会参与混合检索。

## 开发建议

- 修改 Prompt：优先通过调试页面测试，再固化到 `.env` 或 `core/config.py`
- 修改分块大小：调整 `CHUNK_SIZE` 和 `CHUNK_OVERLAP`
- 更换集合：修改 `MILVUS_COLLECTION`
- 重新构建知识库：清理远程 Milvus collection，并删除本地 `storage` 后重新上传
- 生产环境不要把 API Key 写死在代码里，建议使用 `.env` 或系统环境变量
