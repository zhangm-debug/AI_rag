import os
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    siliconflow_api_key: str = os.getenv("SILICONFLOW_API_KEY",)
    siliconflow_base_url: str = "https://api.siliconflow.cn/v1"
    llm_model: str = "deepseek-ai/DeepSeek-V3.2"
    embed_model: str = "BAAI/bge-m3"

    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    milvus_collection: str = "rag_knowledge_base"
    milvus_dim: int = 1024

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    rerank_absolute_score_threshold: float = 0.28
    rerank_relative_score_threshold: float = 0.5

    upload_dir: str = "uploads"
    storage_dir: str = "storage"
    rag_prompt_template: str = """你是一个严谨的知识库问答助手。请只根据下面的知识库内容回答用户问题。
如果知识库内容无法支持答案，请直接说明未在知识库中找到依据。

知识库内容：
{context}

用户问题：
{question}

请给出清晰、准确、可追溯的回答。"""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
