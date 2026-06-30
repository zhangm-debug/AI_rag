from typing import Any, List

from llama_index.core.base.embeddings.base import BaseEmbedding
from pydantic import Field
import requests

from core.config import get_settings


class SiliconFlowEmbedding(BaseEmbedding):
    api_key: str = Field(default_factory=lambda: get_settings().siliconflow_api_key)
    model: str = Field(default_factory=lambda: get_settings().embed_model)
    base_url: str = Field(default_factory=lambda: get_settings().siliconflow_base_url)

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _embed(self, texts: List[str]) -> List[List[float]]:
        response = requests.post(
            f"{self.base_url}/embeddings",
            headers=self._headers(),
            json={"model": self.model, "input": texts},
            timeout=120,
        )
        response.raise_for_status()
        data = response.json()["data"]
        return [item["embedding"] for item in data]

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._embed([query])[0]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._embed([text])[0]

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._embed(texts)


def get_embedding_model(**kwargs: Any) -> SiliconFlowEmbedding:
    return SiliconFlowEmbedding(**kwargs)
