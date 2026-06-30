from pathlib import Path

from llama_index.core import VectorStoreIndex

from core.chunker import build_nodes
from core.config import get_settings
from core.document_loader import load_document
from core.vector_store import configure_llama_index, get_storage_context


def ingest_file(file_path: str | Path) -> dict:
    configure_llama_index()
    settings = get_settings()
    # 第一步：把原始 PDF/DOCX 加载为 LlamaIndex Document，并补充文档级 metadata。
    documents = load_document(file_path)
    # 第二步：把 Document 切成节点，节点会同时用于向量入库和 BM25 关键词检索。
    nodes = build_nodes(documents)

    storage_context = get_storage_context()
    # BM25 依赖本地 docstore 中的原文节点，必须显式保存，否则只能做纯向量检索。
    storage_context.docstore.add_documents(nodes)
    # VectorStoreIndex 会调用 Embedding 模型生成向量，并把向量写入远程 Milvus。
    index = VectorStoreIndex(nodes=nodes, storage_context=storage_context, show_progress=False)
    # 持久化 docstore/index metadata，后续查询时用于 BM25 检索和来源回溯。
    index.storage_context.persist(persist_dir=settings.storage_dir)

    return {
        "file_path": str(Path(file_path).resolve()),
        "documents": len(documents),
        "chunks": len(nodes),
        "metadata_preview": nodes[0].metadata if nodes else {},
    }
