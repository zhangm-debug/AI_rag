from pathlib import Path
from typing import Iterable
from uuid import uuid4

from llama_index.core import Document
from llama_index.readers.file import DocxReader
from llama_index.readers.smart_pdf_loader import SmartPDFLoader


SUPPORTED_SUFFIXES = {".pdf", ".docx"}


def _normalize_documents(docs: Iterable[Document], file_path: Path) -> list[Document]:
    # 统一补充文档级 metadata，后续分块、检索、回答时都依赖这些字段回溯来源。
    normalized = []
    # 同一次上传生成同一个批次 ID，方便后续按批次排查或删除数据。
    batch_id = str(uuid4())
    for index, doc in enumerate(docs):
        metadata = dict(doc.metadata or {})
        metadata.update(
            {
                "source_file": file_path.name,
                "source_path": str(file_path.resolve()),
                "file_type": file_path.suffix.lower().lstrip("."),
                "document_index": index,
                "ingest_batch_id": batch_id,
            }
        )
        doc.metadata = metadata
        doc.excluded_llm_metadata_keys = []
        doc.excluded_embed_metadata_keys = []
        normalized.append(doc)
    return normalized


def load_document(file_path: str | Path) -> list[Document]:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(f"仅支持 PDF 和 DOCX 文件，当前文件类型：{suffix}")

    if suffix == ".pdf":
        # PDF 使用 SmartPDFLoader，适合解析版面结构较复杂的 PDF 文档。
        loader = SmartPDFLoader()
        docs = loader.load_data(str(path))
    else:
        # DOCX 使用 LlamaIndex 文件读取器中的 DocxReader。
        loader = DocxReader()
        docs = loader.load_data(path)

    return _normalize_documents(docs, path)
