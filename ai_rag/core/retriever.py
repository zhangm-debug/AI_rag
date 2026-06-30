from llama_index.core import QueryBundle
from llama_index.core.retrievers import BaseRetriever, QueryFusionRetriever
from llama_index.core.schema import NodeWithScore
from llama_index.retrievers.bm25 import BM25Retriever

from core.config import get_settings
from core.vector_store import get_index


class HybridRetriever(BaseRetriever):
    def __init__(self, top_k: int | None = None) -> None:
        self.settings = get_settings()
        self.top_k = top_k or self.settings.top_k
        self.index = get_index()
        # 第一条检索链路：基于 Milvus 的向量语义检索，适合召回语义相近但字面不完全匹配的内容。
        self.vector_retriever = self.index.as_retriever(similarity_top_k=self.top_k)
        docstore_docs = getattr(self.index.docstore, "docs", {}) or {}

        if docstore_docs:
            # 第二条检索链路：BM25 关键词检索，适合召回编号、时间、指标、专有名词等精确匹配内容。
            bm25_retriever = BM25Retriever.from_defaults(
                docstore=self.index.docstore,
                similarity_top_k=self.top_k,
            )
            self.retriever = QueryFusionRetriever(
                retrievers=[self.vector_retriever, bm25_retriever],
                similarity_top_k=self.top_k,
                num_queries=1,
                # reciprocal_rerank 会综合两路检索结果排名，兼顾语义相关性和关键词命中。
                mode="reciprocal_rerank",
                use_async=False,
            )
        else:
            # 如果本地 docstore 为空，BM25 没有语料，自动退化为纯向量检索。
            self.retriever = self.vector_retriever

        super().__init__()

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        return self.retriever.retrieve(query_bundle)


def get_hybrid_retriever(top_k: int | None = None) -> HybridRetriever:
    return HybridRetriever(top_k=top_k)
