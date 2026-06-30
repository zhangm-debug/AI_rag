from pathlib import Path

from llama_index.core import Settings, StorageContext, VectorStoreIndex, load_index_from_storage
from llama_index.vector_stores.milvus import MilvusVectorStore

from core.config import get_settings
from core.embeddings import get_embedding_model
from core.llm import get_llm


def configure_llama_index() -> None:
    # 全局注册 LLM 和 Embedding，LlamaIndex 后续建索引、检索和生成都会使用这里的配置。
    Settings.llm = get_llm()
    Settings.embed_model = get_embedding_model()


def get_vector_store() -> MilvusVectorStore:
    settings = get_settings()
    # 显式使用远程 Milvus URI，避免 LlamaIndex 默认创建本地 Milvus Lite 数据库。
    return MilvusVectorStore(
        uri=f"http://{settings.milvus_host}:{settings.milvus_port}",
        collection_name=settings.milvus_collection,
        dim=settings.milvus_dim,
        overwrite=False,
        similarity_metric="COSINE",
        index_config={
            "index_type": "AUTOINDEX",
            "metric_type": "COSINE",
        },
        search_config={
            "metric_type": "COSINE",
            "params": {},
        },
    )


def get_storage_context() -> StorageContext:
    settings = get_settings()
    vector_store = get_vector_store()
    storage_path = Path(settings.storage_dir)
    if storage_path.exists():
        # storage 保存的是 docstore/index metadata，用于 BM25 和来源回溯；向量仍在远程 Milvus。
        return StorageContext.from_defaults(vector_store=vector_store, persist_dir=settings.storage_dir)
    return StorageContext.from_defaults(vector_store=vector_store)


def get_index() -> VectorStoreIndex:
    configure_llama_index()
    storage_context = get_storage_context()
    if Path(get_settings().storage_dir).exists():
        # 从本地 metadata 恢复索引结构，同时继续绑定远程 Milvus 作为向量库。
        return load_index_from_storage(storage_context=storage_context)
    return VectorStoreIndex.from_vector_store(vector_store=get_vector_store(), storage_context=storage_context)
