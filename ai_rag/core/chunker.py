from pathlib import Path

from llama_index.core import Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import BaseNode

from core.config import get_settings


def build_nodes(documents: list[Document]) -> list[BaseNode]:
    settings = get_settings()
    # SentenceSplitter 会尽量按句子边界切分，chunk_overlap 用来保留相邻分块的上下文连续性。
    splitter = SentenceSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
    nodes = splitter.get_nodes_from_documents(documents, show_progress=False)

    # 为每个分块补充 chunk 级 metadata，方便回答时定位到具体分块和原始文件。
    for chunk_index, node in enumerate(nodes):
        source_path = node.metadata.get("source_path", "")
        path = Path(source_path) if source_path else None
        node.metadata.update(
            {
                "chunk_index": chunk_index,
                "chunk_id": node.node_id,
                "source_file": node.metadata.get("source_file") or (path.name if path else ""),
                "source_path": source_path,
                "file_type": node.metadata.get("file_type") or (path.suffix.lower().lstrip(".") if path else ""),
            }
        )
    return nodes
